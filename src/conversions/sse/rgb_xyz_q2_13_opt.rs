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
#![cfg(feature = "sse_shaper_fixed_point_paths")]
use crate::conversions::rgbxyz_fixed::TransformMatrixShaperPremultiplied;
use crate::conversions::simd::x86::{_mm_load_ss, _mm_loadu_si128, _mm_storeu_si128};
use crate::conversions::sse::SseAlignedU16;
use crate::transform::PointeeSizeExpressible;
use crate::{CmsError, Layout, TransformExecutor};
use num_traits::AsPrimitive;
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline]
#[allow(dead_code)]
#[target_feature(enable = "sse,sse2")]
pub(crate) fn _xmm_load_epi32(f: &i32) -> __m128i {
    // safe transmute would require `bytemuck` dependency,
    // but this optimizes into the same code as a transmute:
    // https://rust.godbolt.org/z/Pfqb7YG7c
    let float_ref = f32::from_ne_bytes(f.to_ne_bytes());
    _mm_castps_si128(_mm_load_ss(&float_ref))
}

pub(crate) struct TransformShaperQ2_13OptSse<
    T: Copy,
    const SRC_LAYOUT: u8,
    const DST_LAYOUT: u8,
    const PRECISION: i32,
> {
    pub(crate) profile: TransformMatrixShaperPremultiplied<T>,
    pub(crate) bit_depth: usize,
    pub(crate) gamma_lut: usize,
}

impl<
    T: Copy + PointeeSizeExpressible + 'static,
    const SRC_LAYOUT: u8,
    const DST_LAYOUT: u8,
    const PRECISION: i32,
> TransformShaperQ2_13OptSse<T, SRC_LAYOUT, DST_LAYOUT, PRECISION>
where
    u32: AsPrimitive<T>,
{
    /// Positions in the gamma table of a pixel, in the even 16-bit lanes:
    /// the sum of the 3 table entries of its channels, without the fraction.
    #[inline]
    #[target_feature(enable = "sse4.1")]
    fn positions(&self, px: &[T], cn: Layout) -> SseAlignedU16 {
        let [t0, t1, t2] = &self.profile.linear;
        let mask = t0.len() - 1;
        let r = _mm_loadu_si128(&t0[px[cn.r_i()]._as_usize() & mask]);
        let g = _mm_loadu_si128(&t1[px[cn.g_i()]._as_usize() & mask]);
        let b = _mm_loadu_si128(&t2[px[cn.b_i()]._as_usize() & mask]);

        let mut v = _mm_add_epi32(_mm_add_epi32(r, g), b);
        v = _mm_sra_epi32(v, _mm_cvtsi32_si128(self.profile.precision));
        v = _mm_max_epi32(v, _mm_setzero_si128());
        v = _mm_min_epi32(v, _mm_set1_epi32(self.gamma_lut as i32 - 1));

        let mut positions = SseAlignedU16([0; 8]);
        _mm_storeu_si128(&mut positions.0, v);
        positions
    }

    /// The tables are indexed under a mask, their sizes are a power of 2.
    fn check_tables(&self) {
        let [t0, t1, t2] = &self.profile.linear;
        assert!(t0.len().is_power_of_two() && t1.len() == t0.len() && t2.len() == t0.len());
    }

    #[target_feature(enable = "sse4.1")]
    fn transform_impl(&self, src: &[T], dst: &mut [T]) -> Result<(), CmsError> {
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
        self.check_tables();

        let max_colors = ((1 << self.bit_depth) - 1).as_();
        let gamma = &self.profile.gamma;

        for (src, dst) in src
            .chunks_exact(src_channels)
            .zip(dst.chunks_exact_mut(dst_channels))
        {
            let v = self.positions(src, src_cn).0;
            dst[dst_cn.r_i()] = gamma[v[0] as usize];
            dst[dst_cn.g_i()] = gamma[v[2] as usize];
            dst[dst_cn.b_i()] = gamma[v[4] as usize];
            if dst_channels == 4 {
                dst[dst_cn.a_i()] = if src_channels == 4 {
                    src[src_cn.a_i()]
                } else {
                    max_colors
                };
            }
        }

        Ok(())
    }

    #[cfg(feature = "in_place")]
    #[target_feature(enable = "sse4.1")]
    fn transform_in_place_impl(&self, in_out: &mut [T]) -> Result<(), CmsError> {
        assert_eq!(
            SRC_LAYOUT, DST_LAYOUT,
            "This is in-place transform, layout must not diverge"
        );
        let cn = Layout::from(SRC_LAYOUT);
        let channels = cn.channels();

        if !in_out.len().is_multiple_of(channels) {
            return Err(CmsError::LaneMultipleOfChannels);
        }
        self.check_tables();

        let gamma = &self.profile.gamma;

        // Alpha stays as it is.
        for px in in_out.chunks_exact_mut(channels) {
            let v = self.positions(px, cn).0;
            px[cn.r_i()] = gamma[v[0] as usize];
            px[cn.g_i()] = gamma[v[2] as usize];
            px[cn.b_i()] = gamma[v[4] as usize];
        }

        Ok(())
    }
}

impl<
    T: Copy + PointeeSizeExpressible + 'static + Default,
    const SRC_LAYOUT: u8,
    const DST_LAYOUT: u8,
    const PRECISION: i32,
> TransformExecutor<T> for TransformShaperQ2_13OptSse<T, SRC_LAYOUT, DST_LAYOUT, PRECISION>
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
    const PRECISION: i32,
> InPlaceTransformExecutor<T> for TransformShaperQ2_13OptSse<T, SRC_LAYOUT, DST_LAYOUT, PRECISION>
where
    u32: AsPrimitive<T>,
{
    fn transform(&self, in_out: &mut [T]) -> Result<(), CmsError> {
        unsafe { self.transform_in_place_impl(in_out) }
    }
}
