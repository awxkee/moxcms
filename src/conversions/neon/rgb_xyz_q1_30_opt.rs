/*
 * // Copyright (c) Radzivon Bartoshyk 3/2025. All rights reserved.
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
#![cfg(feature = "neon_shaper_fixed_point_paths")]
use crate::conversions::rgbxyz::Q1_30_FRACTION;
use crate::conversions::rgbxyz_fixed::TransformMatrixShaperFpOptVec;
use crate::conversions::simd::aarch64::{vld1q_dup_s32, vld1q_s32};
use crate::transform::PointeeSizeExpressible;
use crate::{CmsError, Layout, TransformExecutor};
use num_traits::AsPrimitive;
use std::arch::aarch64::*;

const GROUP: usize = 4;

pub(crate) struct TransformShaperQ1_30NeonOpt<T: Copy, const SRC_LAYOUT: u8, const DST_LAYOUT: u8> {
    pub(crate) profile: TransformMatrixShaperFpOptVec<i32, i32, T>,
    pub(crate) bit_depth: usize,
}

impl<
    T: Copy + PointeeSizeExpressible + 'static + Default,
    const SRC_LAYOUT: u8,
    const DST_LAYOUT: u8,
> TransformShaperQ1_30NeonOpt<T, SRC_LAYOUT, DST_LAYOUT>
where
    u32: AsPrimitive<T>,
{
    // Evaluate the same three products in RGB order. Keep each pixel's
    // positions together when moving them from NEON to the gamma lookups.
    #[inline]
    #[target_feature(enable = "rdm")]
    fn converter(&self) -> impl Fn(&[T]) -> [T; 4] + '_ {
        let src = Layout::from(SRC_LAYOUT);
        let dst = Layout::from(DST_LAYOUT);
        let opaque: T = ((1 << self.bit_depth) - 1).as_();
        let linear = &self.profile.linear;
        assert_lut_min_len!(T, linear.len());
        let gamma = &self.profile.gamma;
        let t = self.profile.adaptation_matrix.transpose();
        let [m0, m1, m2] = t.v.map(|[x, y, z]| vld1q_s32(&[x, y, z, 0]));

        move |px| {
            let r = vld1q_dup_s32(&linear[px[src.r_i()]._as_usize()]);
            let g = vld1q_dup_s32(&linear[px[src.g_i()]._as_usize()]);
            let b = vld1q_dup_s32(&linear[px[src.b_i()]._as_usize()]);
            let v = vqrdmlahq_s32(vqrdmlahq_s32(vqrdmulhq_s32(r, m0), g, m1), b, m2);
            let idx = vqrshrun_n_s32::<{ Q1_30_FRACTION as i32 }>(v);
            #[cfg(target_endian = "little")]
            let [i, j, k] = {
                let word = vget_lane_u64::<0>(vreinterpret_u64_u16(idx));
                [word as u16, (word >> 16) as u16, (word >> 32) as u16]
            };
            #[cfg(target_endian = "big")]
            let [i, j, k] = [
                vget_lane_u16::<0>(idx),
                vget_lane_u16::<1>(idx),
                vget_lane_u16::<2>(idx),
            ];
            let a = if src.channels() == 4 && dst.channels() == 4 {
                px[src.a_i()]
            } else {
                opaque
            };
            [gamma[i as usize], gamma[j as usize], gamma[k as usize], a]
        }
    }

    #[inline(always)]
    fn store(dst: &mut [T], colors: [[T; 4]; GROUP]) {
        let channels = Layout::from(DST_LAYOUT).channels();
        if T::IS_U16 && channels == 3 {
            // Write whole words. The next pixel replaces the spare lane,
            // so only the last pixel needs a three-channel store.
            for (k, px) in colors[..GROUP - 1].iter().enumerate() {
                dst[3 * k..3 * k + 4].copy_from_slice(px);
            }
            dst[3 * (GROUP - 1)..].copy_from_slice(&colors[GROUP - 1][..3]);
        } else {
            for (out, px) in dst.chunks_exact_mut(channels).zip(colors) {
                out.copy_from_slice(&px[..channels]);
            }
        }
    }

    #[target_feature(enable = "rdm")]
    fn transform_impl(&self, src: &[T], dst: &mut [T]) -> Result<(), CmsError> {
        let src_channels = Layout::from(SRC_LAYOUT).channels();
        let dst_channels = Layout::from(DST_LAYOUT).channels();
        if src.len() / src_channels != dst.len() / dst_channels {
            return Err(CmsError::LaneSizeMismatch);
        }
        if !src.len().is_multiple_of(src_channels) || !dst.len().is_multiple_of(dst_channels) {
            return Err(CmsError::LaneMultipleOfChannels);
        }

        let convert = self.converter();
        let mut input = src.chunks_exact(src_channels * GROUP);
        let mut output = dst.chunks_exact_mut(dst_channels * GROUP);
        for (src, dst) in (&mut input).zip(&mut output) {
            let mut colors = [[T::default(); 4]; GROUP];
            for (out, px) in colors.iter_mut().zip(src.chunks_exact(src_channels)) {
                *out = convert(px);
            }
            Self::store(dst, colors);
        }
        for (px, out) in input
            .remainder()
            .chunks_exact(src_channels)
            .zip(output.into_remainder().chunks_exact_mut(dst_channels))
        {
            out.copy_from_slice(&convert(px)[..dst_channels]);
        }
        Ok(())
    }

    #[cfg(feature = "in_place")]
    #[target_feature(enable = "rdm")]
    fn transform_in_place_impl(&self, in_out: &mut [T]) -> Result<(), CmsError> {
        assert_eq!(
            SRC_LAYOUT, DST_LAYOUT,
            "This is in-place transform, layout must not diverge"
        );
        let channels = Layout::from(SRC_LAYOUT).channels();
        if !in_out.len().is_multiple_of(channels) {
            return Err(CmsError::LaneMultipleOfChannels);
        }

        let convert = self.converter();
        let mut groups = in_out.chunks_exact_mut(channels * GROUP);
        for group in &mut groups {
            // Read every input, including alpha, before storing the group.
            let mut colors = [[T::default(); 4]; GROUP];
            for (out, px) in colors.iter_mut().zip(group.chunks_exact(channels)) {
                *out = convert(px);
            }
            Self::store(group, colors);
        }
        for px in groups.into_remainder().chunks_exact_mut(channels) {
            px.copy_from_slice(&convert(px)[..channels]);
        }
        Ok(())
    }
}

impl<
    T: Copy + PointeeSizeExpressible + 'static + Default,
    const SRC_LAYOUT: u8,
    const DST_LAYOUT: u8,
> TransformExecutor<T> for TransformShaperQ1_30NeonOpt<T, SRC_LAYOUT, DST_LAYOUT>
where
    u32: AsPrimitive<T>,
{
    fn transform(&self, src: &[T], dst: &mut [T]) -> Result<(), CmsError> {
        unsafe { self.transform_impl(src, dst) }
    }
}

#[cfg(feature = "in_place")]
use crate::InPlaceTransformExecutor;

#[cfg(feature = "in_place")]
impl<
    T: Copy + PointeeSizeExpressible + 'static + Default,
    const SRC_LAYOUT: u8,
    const DST_LAYOUT: u8,
> InPlaceTransformExecutor<T> for TransformShaperQ1_30NeonOpt<T, SRC_LAYOUT, DST_LAYOUT>
where
    u32: AsPrimitive<T>,
{
    fn transform(&self, in_out: &mut [T]) -> Result<(), CmsError> {
        unsafe { self.transform_in_place_impl(in_out) }
    }
}

#[test]
fn q1_30_matches_rounded_scalar() {
    use crate::conversions::rgbxyz::TransformMatrixShaperOptimized;
    use crate::helpers::boxed_array;

    if !std::arch::is_aarch64_feature_detected!("rdm") {
        return;
    }

    fn check<const SRC: u8, const DST: u8>(bits: usize, size: usize) {
        let max = ((1u32 << bits) - 1) as u16;
        let mut linear = boxed_array::<f32, 65536>(0.);
        for (i, v) in linear[..=max as usize].iter_mut().enumerate() {
            *v = i as f32 / max as f32;
        }
        // Expose every position, including the last one used for upper clipping.
        let mut gamma = boxed_array::<u16, 65536>(0);
        for (i, v) in gamma[..size].iter_mut().enumerate() {
            *v = i as u16;
        }
        let profile = TransformMatrixShaperOptimized {
            linear,
            gamma,
            adaptation_matrix: crate::Matrix3f {
                v: [[1.5, -0.3, -0.2], [-0.1, 1.25, -0.15], [-0.2, -0.1, 1.3]],
            },
        }
        .into_q1_30_n::<i32, 30>(size);

        let mut input = Vec::new();
        let mut expected = Vec::new();
        for px in [
            [max, 0, 0, 0],
            [0, max, 0, 1],
            [0, 0, max, 2],
            [173, 81, 208, max],
            // These cross a gamma index boundary if a product loses rounding
            // at 10, 12 and 16 bits respectively.
            [35, 125, 251, 3],
            [41, 143, 287, 4],
            [0, 1, 2, 5],
            [max, max, max, 6],
            [max, 0, max, 13],
            [max / 5, max / 3, max / 2, 127],
            [1, 3, 2, max - 1],
        ] {
            input.extend_from_slice(&px[..Layout::from(SRC).channels()]);
            for row in profile.adaptation_matrix.v {
                // Round each signed RDM product, then round the sum to a gamma index.
                let mut sum = 0i64;
                for (c, v) in row.into_iter().zip(px) {
                    let product = c as i64 * profile.linear[v as usize] as i64;
                    sum += (product + (1 << 30)) >> 31;
                }
                expected.push(((sum + 128) >> 8).clamp(0, size as i64 - 1) as u16);
            }
            if Layout::from(DST).has_alpha() {
                expected.push(if Layout::from(SRC).has_alpha() {
                    px[3]
                } else {
                    max
                });
            }
        }
        let t = TransformShaperQ1_30NeonOpt::<u16, SRC, DST> {
            profile,
            bit_depth: bits,
        };
        let mut output = vec![0; expected.len()];
        TransformExecutor::transform(&t, &input, &mut output).unwrap();
        assert_eq!(output, expected, "{bits} bits, {SRC} -> {DST}");
        #[cfg(feature = "in_place")]
        if SRC == DST {
            InPlaceTransformExecutor::transform(&t, &mut input).unwrap();
            assert_eq!(input, expected, "{bits} bits, {SRC} in place");
        }
    }

    const RGB: u8 = Layout::Rgb as u8;
    const RGBA: u8 = Layout::Rgba as u8;
    for (bits, size) in [(10, 8192), (12, 16384), (16, 65536)] {
        check::<RGB, RGB>(bits, size);
        check::<RGB, RGBA>(bits, size);
        check::<RGBA, RGB>(bits, size);
        check::<RGBA, RGBA>(bits, size);
    }
}
