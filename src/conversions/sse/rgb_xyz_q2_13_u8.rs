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
#![cfg(feature = "sse_shaper_fixed_point_paths")]
#[cfg(feature = "in_place")]
use crate::InPlaceTransformExecutor;
use crate::conversions::rgb_xyz_q2_13_u8::MatrixShaperU8Q2_13;
use crate::conversions::simd::x86::_mm_loadu_si128;
use crate::conversions::simd::x86::{_mm_gamma_rgb_x8, _mm_gamma_rgba_x8};
use crate::{CmsError, TransformExecutor};
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub(crate) struct TransformShaperQ2_13SseU8<
    const SRC_LAYOUT: u8,
    const DST_LAYOUT: u8,
    const PRECISION: i32,
> {
    pub(crate) profile: MatrixShaperU8Q2_13,
}

impl<const SRC_LAYOUT: u8, const DST_LAYOUT: u8, const PRECISION: i32>
    TransformShaperQ2_13SseU8<SRC_LAYOUT, DST_LAYOUT, PRECISION>
{
    #[target_feature(enable = "sse4.1")]
    fn transform_impl(&self, src: &[u8], dst: &mut [u8]) -> Result<(), CmsError> {
        let v_max_value = _mm_set1_epi16((self.profile.gamma_lut - 1) as u16 as i16);
        self.profile.transform::<SRC_LAYOUT, DST_LAYOUT>(
            src,
            dst,
            |r, g, b| {
                let v = _mm_add_epi32(
                    _mm_add_epi32(_mm_loadu_si128(r), _mm_loadu_si128(g)),
                    _mm_loadu_si128(b),
                );
                let v = _mm_srai_epi32::<PRECISION>(v);
                let v = _mm_min_epu16(_mm_packus_epi32(v, v), v_max_value);
                #[cfg(target_arch = "x86_64")]
                {
                    _mm_cvtsi128_si64(v) as u64
                }
                #[cfg(target_arch = "x86")]
                {
                    let lo = _mm_cvtsi128_si32(v) as u32 as u64;
                    let hi = _mm_cvtsi128_si32(_mm_srli_si128::<4>(v)) as u32 as u64;
                    lo | (hi << 32)
                }
            },
            |gamma, x, dst| _mm_gamma_rgb_x8(gamma, x, dst),
            Some(|gamma: &_, x: &_, px: &_, opaque, dst: &mut _| {
                _mm_gamma_rgba_x8(gamma, x, px, opaque, dst)
            }),
        )
    }

    #[cfg(feature = "in_place")]
    #[target_feature(enable = "sse4.1")]
    fn transform_in_place_impl(&self, in_out: &mut [u8]) -> Result<(), CmsError> {
        let v_max_value = _mm_set1_epi16((self.profile.gamma_lut - 1) as u16 as i16);
        self.profile.transform_in_place::<SRC_LAYOUT>(
            in_out,
            |r, g, b| {
                let v = _mm_add_epi32(
                    _mm_add_epi32(_mm_loadu_si128(r), _mm_loadu_si128(g)),
                    _mm_loadu_si128(b),
                );
                let v = _mm_srai_epi32::<PRECISION>(v);
                let v = _mm_min_epu16(_mm_packus_epi32(v, v), v_max_value);
                #[cfg(target_arch = "x86_64")]
                {
                    _mm_cvtsi128_si64(v) as u64
                }
                #[cfg(target_arch = "x86")]
                {
                    let lo = _mm_cvtsi128_si32(v) as u32 as u64;
                    let hi = _mm_cvtsi128_si32(_mm_srli_si128::<4>(v)) as u32 as u64;
                    lo | (hi << 32)
                }
            },
            |gamma, x, dst| _mm_gamma_rgb_x8(gamma, x, dst),
            Some(|gamma: &_, x: &_, px: &_, opaque, dst: &mut _| {
                _mm_gamma_rgba_x8(gamma, x, px, opaque, dst)
            }),
        )
    }
}

impl<const SRC_LAYOUT: u8, const DST_LAYOUT: u8, const PRECISION: i32> TransformExecutor<u8>
    for TransformShaperQ2_13SseU8<SRC_LAYOUT, DST_LAYOUT, PRECISION>
{
    fn transform(&self, src: &[u8], dst: &mut [u8]) -> Result<(), CmsError> {
        unsafe { self.transform_impl(src, dst) }
    }
}

#[cfg(feature = "in_place")]
impl<const SRC_LAYOUT: u8, const DST_LAYOUT: u8, const PRECISION: i32> InPlaceTransformExecutor<u8>
    for TransformShaperQ2_13SseU8<SRC_LAYOUT, DST_LAYOUT, PRECISION>
{
    fn transform(&self, in_out: &mut [u8]) -> Result<(), CmsError> {
        assert_eq!(
            SRC_LAYOUT, DST_LAYOUT,
            "This is in-place transform, layout must not diverge"
        );
        unsafe { self.transform_in_place_impl(in_out) }
    }
}
