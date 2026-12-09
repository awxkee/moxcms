/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
#[cfg(feature = "in_place")]
use crate::InPlaceTransformExecutor;
use crate::conversions::rgbxyz::TransformMatrixShaperOptimized;
use crate::conversions::rgbxyz_fixed::TransformMatrixShaperFpOptVec;
use crate::helpers::boxed_array;
use crate::{CmsError, Layout, TransformExecutor};
use std::sync::Arc;

/// Pixels converted per iteration: lookups of the whole group are issued before
/// any store, so they overlap.
const GROUP: usize = 8;

/// Fixed point matrix shaper specialized for 8-bit storage.
///
/// The linearization table is merged with the adaptation matrix: each entry holds
/// the linear value already multiplied by its matrix column, and the rounding bias
/// is folded into the first channel. Summing one entry per channel yields
/// the matrix product, ready to be shifted back.
pub(crate) struct MatrixShaperU8Q2_13 {
    pub(crate) linear: [Box<[[i32; 4]; 256]>; 3],
    pub(crate) gamma: Box<[u8; 65536]>,
    pub(crate) gamma_lut: usize,
}

impl MatrixShaperU8Q2_13 {
    pub(crate) fn new<const PRECISION: i32>(
        profile: TransformMatrixShaperFpOptVec<i16, i16, u8>,
        gamma_lut: usize,
    ) -> Self {
        assert!(profile.linear.len() >= 256);
        let t = profile.adaptation_matrix.transpose();
        let rnd = 1i32 << (PRECISION - 1);
        let mut linear = [(); 3].map(|_| boxed_array::<[i32; 4], 256>([0; 4]));
        for (c, table) in linear.iter_mut().enumerate() {
            let bias = if c == 0 { rnd } else { 0 };
            for (dst, &l) in table.iter_mut().zip(profile.linear.iter()) {
                let l = l as i32;
                *dst = [
                    bias + l * t.v[c][0] as i32,
                    bias + l * t.v[c][1] as i32,
                    bias + l * t.v[c][2] as i32,
                    0,
                ];
            }
        }
        Self {
            linear,
            gamma: profile.gamma,
            gamma_lut,
        }
    }

    /// Converts one pixel. Source and destination pixels are little endian words,
    /// so each is loaded and stored at once.
    #[inline(always)]
    fn convert<const SRC_LAYOUT: u8, const DST_LAYOUT: u8>(
        &self,
        px: u32,
        kernel: &impl Fn(&[i32; 4], &[i32; 4], &[i32; 4]) -> u64,
    ) -> u32 {
        let src_cn = Layout::from(SRC_LAYOUT);
        let dst_cn = Layout::from(DST_LAYOUT);
        let [tr, tg, tb] = &self.linear;
        let x = kernel(
            &tr[(px >> (src_cn.r_i() * 8)) as u8 as usize],
            &tg[(px >> (src_cn.g_i() * 8)) as u8 as usize],
            &tb[(px >> (src_cn.b_i() * 8)) as u8 as usize],
        );
        let mut v = ((self.gamma[x as u16 as usize] as u32) << (dst_cn.r_i() * 8))
            | ((self.gamma[(x >> 16) as u16 as usize] as u32) << (dst_cn.g_i() * 8))
            | ((self.gamma[(x >> 32) as u16 as usize] as u32) << (dst_cn.b_i() * 8));
        if dst_cn.channels() == 4 {
            let a = if src_cn.channels() == 4 {
                (px >> (src_cn.a_i() * 8)) as u8
            } else {
                u8::MAX
            };
            v |= (a as u32) << (dst_cn.a_i() * 8);
        }
        v
    }

    /// Runs the transform over `src`.
    ///
    /// `kernel` receives the table entries of one pixel and returns positions
    /// in the gamma table packed as `r | g << 16 | b << 32`, already clamped.
    #[inline(always)]
    pub(crate) fn transform<const SRC_LAYOUT: u8, const DST_LAYOUT: u8>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        kernel: impl Fn(&[i32; 4], &[i32; 4], &[i32; 4]) -> u64,
    ) -> Result<(), CmsError> {
        let src_cn = Layout::from(SRC_LAYOUT);
        let dst_cn = Layout::from(DST_LAYOUT);
        let src_channels = src_cn.channels();
        let dst_channels = dst_cn.channels();

        if src.len() / src_channels != dst.len() / dst_channels {
            return Err(CmsError::LaneSizeMismatch);
        }
        if !src.len().is_multiple_of(src_channels) {
            return Err(CmsError::LaneMultipleOfChannels);
        }
        if !dst.len().is_multiple_of(dst_channels) {
            return Err(CmsError::LaneMultipleOfChannels);
        }

        let convert = |px: u32| self.convert::<SRC_LAYOUT, DST_LAYOUT>(px, &kernel);

        let mut src_iter = src.chunks_exact(src_channels * GROUP);
        let mut dst_iter = dst.chunks_exact_mut(dst_channels * GROUP);

        for (src, dst) in (&mut src_iter).zip(&mut dst_iter) {
            let group = map_group(src, src_channels, convert);
            store_group(dst, dst_channels, group);
        }

        for (src, dst) in src_iter
            .remainder()
            .chunks_exact(src_channels)
            .zip(dst_iter.into_remainder().chunks_exact_mut(dst_channels))
        {
            let mut px = [0u8; 4];
            px[..src_channels].copy_from_slice(src);
            let v = convert(u32::from_le_bytes(px));
            dst.copy_from_slice(&v.to_le_bytes()[..dst_channels]);
        }

        Ok(())
    }

    /// Same as [Self::transform], the result replaces the source.
    #[cfg(feature = "in_place")]
    #[inline(always)]
    pub(crate) fn transform_in_place<const LAYOUT: u8>(
        &self,
        in_out: &mut [u8],
        kernel: impl Fn(&[i32; 4], &[i32; 4], &[i32; 4]) -> u64,
    ) -> Result<(), CmsError> {
        let channels = Layout::from(LAYOUT).channels();

        if !in_out.len().is_multiple_of(channels) {
            return Err(CmsError::LaneMultipleOfChannels);
        }

        let convert = |px: u32| self.convert::<LAYOUT, LAYOUT>(px, &kernel);

        let mut iter = in_out.chunks_exact_mut(channels * GROUP);

        // The whole group is loaded before it is stored, so overlapping words
        // of 3 channel pixels never see converted data.
        for dst in &mut iter {
            let group = map_group(dst, channels, convert);
            store_group(dst, channels, group);
        }

        for dst in iter.into_remainder().chunks_exact_mut(channels) {
            let mut px = [0u8; 4];
            px[..channels].copy_from_slice(dst);
            let v = convert(u32::from_le_bytes(px));
            dst.copy_from_slice(&v.to_le_bytes()[..channels]);
        }

        Ok(())
    }
}

/// Loads [GROUP] pixels as little endian words and converts each with `f`.
///
/// Whole words are loaded for 3 channels as well: the spare byte belongs to
/// the next pixel of the group and is ignored.
#[inline(always)]
fn map_group(src: &[u8], channels: usize, f: impl Fn(u32) -> u32) -> [u32; GROUP] {
    let mut group = [0u32; GROUP];
    if channels == 4 {
        for (v, px) in group.iter_mut().zip(src.as_chunks::<4>().0) {
            *v = f(u32::from_le_bytes(*px));
        }
    } else {
        for (k, v) in group.iter_mut().enumerate().take(GROUP - 1) {
            if let Some(px) = src[k * 3..].first_chunk::<4>() {
                *v = f(u32::from_le_bytes(*px));
            }
        }
        let px = &src[(GROUP - 1) * 3..];
        group[GROUP - 1] = f(u32::from_le_bytes([px[0], px[1], px[2], 0]));
    }
    group
}

/// Stores [GROUP] pixels given as little endian words.
///
/// Whole words are stored for 3 channels as well: the spare byte is overwritten
/// by the next pixel of the group.
#[inline(always)]
fn store_group(dst: &mut [u8], channels: usize, group: [u32; GROUP]) {
    if channels == 4 {
        for (dst, v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(group) {
            *dst = v.to_le_bytes();
        }
    } else {
        for (k, v) in group.iter().enumerate().take(GROUP - 1) {
            dst[k * 3..k * 3 + 4].copy_from_slice(&v.to_le_bytes());
        }
        dst[(GROUP - 1) * 3..].copy_from_slice(&group[GROUP - 1].to_le_bytes()[..3]);
    }
}

macro_rules! create_rgb_xyz_q2_13_u8_executor {
    ($dep_name: ident, $dependant: ident) => {
        pub(crate) fn $dep_name<const LINEAR_CAP: usize, const PRECISION: i32>(
            src_layout: Layout,
            dst_layout: Layout,
            profile: TransformMatrixShaperOptimized<u8, LINEAR_CAP>,
            gamma_lut: usize,
            bit_depth: usize,
        ) -> Result<Arc<dyn TransformExecutor<u8> + Send + Sync>, CmsError> {
            let q2_13_profile = profile.to_q2_13_i::<i16, PRECISION>(gamma_lut, bit_depth);
            let profile = MatrixShaperU8Q2_13::new::<PRECISION>(q2_13_profile, gamma_lut);
            if (src_layout == Layout::Rgba) && (dst_layout == Layout::Rgba) {
                return Ok(Arc::new($dependant::<
                    { Layout::Rgba as u8 },
                    { Layout::Rgba as u8 },
                    PRECISION,
                > {
                    profile,
                }));
            } else if (src_layout == Layout::Rgb) && (dst_layout == Layout::Rgba) {
                return Ok(Arc::new($dependant::<
                    { Layout::Rgb as u8 },
                    { Layout::Rgba as u8 },
                    PRECISION,
                > {
                    profile,
                }));
            } else if (src_layout == Layout::Rgba) && (dst_layout == Layout::Rgb) {
                return Ok(Arc::new($dependant::<
                    { Layout::Rgba as u8 },
                    { Layout::Rgb as u8 },
                    PRECISION,
                > {
                    profile,
                }));
            } else if (src_layout == Layout::Rgb) && (dst_layout == Layout::Rgb) {
                return Ok(Arc::new($dependant::<
                    { Layout::Rgb as u8 },
                    { Layout::Rgb as u8 },
                    PRECISION,
                > {
                    profile,
                }));
            }
            Err(CmsError::UnsupportedProfileConnection)
        }
    };
}

#[cfg(feature = "in_place")]
macro_rules! create_rgb_xyz_q2_13_u8_in_place_executor {
    ($dep_name: ident, $dependant: ident) => {
        pub(crate) fn $dep_name<const LINEAR_CAP: usize, const PRECISION: i32>(
            layout: Layout,
            profile: TransformMatrixShaperOptimized<u8, LINEAR_CAP>,
            gamma_lut: usize,
            bit_depth: usize,
        ) -> Result<Arc<dyn InPlaceTransformExecutor<u8> + Send + Sync>, CmsError> {
            let q2_13_profile = profile.to_q2_13_i::<i16, PRECISION>(gamma_lut, bit_depth);
            let profile = MatrixShaperU8Q2_13::new::<PRECISION>(q2_13_profile, gamma_lut);
            if layout == Layout::Rgba {
                return Ok(Arc::new($dependant::<
                    { Layout::Rgba as u8 },
                    { Layout::Rgba as u8 },
                    PRECISION,
                > {
                    profile,
                }));
            } else if layout == Layout::Rgb {
                return Ok(Arc::new($dependant::<
                    { Layout::Rgb as u8 },
                    { Layout::Rgb as u8 },
                    PRECISION,
                > {
                    profile,
                }));
            }
            Err(CmsError::UnsupportedProfileConnection)
        }
    };
}

#[cfg(all(target_arch = "aarch64", feature = "neon_shaper_fixed_point_paths"))]
use crate::conversions::neon::TransformShaperQ2_13NeonU8;

#[cfg(all(target_arch = "aarch64", feature = "neon_shaper_fixed_point_paths"))]
create_rgb_xyz_q2_13_u8_executor!(make_rgb_xyz_q2_13_u8_neon, TransformShaperQ2_13NeonU8);

#[cfg(all(
    feature = "in_place",
    all(target_arch = "aarch64", feature = "neon_shaper_fixed_point_paths")
))]
create_rgb_xyz_q2_13_u8_in_place_executor!(
    make_rgb_xyz_q2_13_u8_in_place_neon,
    TransformShaperQ2_13NeonU8
);

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    feature = "sse_shaper_fixed_point_paths"
))]
use crate::conversions::sse::TransformShaperQ2_13SseU8;

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    feature = "sse_shaper_fixed_point_paths"
))]
create_rgb_xyz_q2_13_u8_executor!(make_rgb_xyz_q2_13_u8_sse_41, TransformShaperQ2_13SseU8);

#[cfg(all(
    feature = "in_place",
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        feature = "sse_shaper_fixed_point_paths"
    )
))]
create_rgb_xyz_q2_13_u8_in_place_executor!(
    make_rgb_xyz_q2_13_u8_in_place_sse_41,
    TransformShaperQ2_13SseU8
);

#[cfg(all(target_arch = "x86_64", feature = "avx_shaper_fixed_point_paths"))]
use crate::conversions::avx::TransformShaperQ2_13AvxU8;

#[cfg(all(target_arch = "x86_64", feature = "avx_shaper_fixed_point_paths"))]
create_rgb_xyz_q2_13_u8_executor!(make_rgb_xyz_q2_13_u8_avx2, TransformShaperQ2_13AvxU8);

#[cfg(all(
    feature = "in_place",
    all(target_arch = "x86_64", feature = "avx_shaper_fixed_point_paths")
))]
create_rgb_xyz_q2_13_u8_in_place_executor!(
    make_rgb_xyz_q2_13_u8_in_place_avx2,
    TransformShaperQ2_13AvxU8
);
