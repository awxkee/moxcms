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
#![cfg(feature = "neon_shaper_paths")]
#[cfg(feature = "in_place")]
use crate::InPlaceTransformExecutor;
use crate::conversions::rgb_xyz_opt_u8::MatrixShaperU8Float;
use crate::conversions::rgb_xyz_u8::{Positions, SHARED_GAMMA_RGBA, gamma_rgb_group};
use crate::conversions::simd::aarch64::vld1q_f32;
use crate::{CmsError, TransformExecutor};
use std::arch::aarch64::*;

pub(crate) struct TransformShaperRgbOptNeonU8<const SRC_LAYOUT: u8, const DST_LAYOUT: u8> {
    pub(crate) profile: MatrixShaperU8Float,
}

impl<const SRC_LAYOUT: u8, const DST_LAYOUT: u8>
    TransformShaperRgbOptNeonU8<SRC_LAYOUT, DST_LAYOUT>
{
    #[target_feature(enable = "neon")]
    fn transform_impl(&self, src: &[u8], dst: &mut [u8]) -> Result<(), CmsError> {
        let v_scale = vdupq_n_f32((self.profile.gamma_lut - 1) as f32);
        self.profile.transform::<SRC_LAYOUT, DST_LAYOUT>(
            src,
            dst,
            |r, g, b| {
                let v = vaddq_f32(vaddq_f32(vld1q_f32(r), vld1q_f32(g)), vld1q_f32(b));
                // Unsigned conversion saturates negative values to zero.
                let v = vmulq_f32(v, v_scale);
                let v = vcvtnq_u32_f32(vminq_f32(v, v_scale));
                vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(v)))
            },
            |gamma, x, dst| gamma_rgb_group(gamma, x, <[f32; 4]>::SHIFTS, dst),
            SHARED_GAMMA_RGBA,
        )
    }

    #[cfg(feature = "in_place")]
    #[target_feature(enable = "neon")]
    fn transform_in_place_impl(&self, in_out: &mut [u8]) -> Result<(), CmsError> {
        let v_scale = vdupq_n_f32((self.profile.gamma_lut - 1) as f32);
        self.profile.transform_in_place::<SRC_LAYOUT>(
            in_out,
            |r, g, b| {
                let v = vaddq_f32(vaddq_f32(vld1q_f32(r), vld1q_f32(g)), vld1q_f32(b));
                // Unsigned conversion saturates negative values to zero.
                let v = vmulq_f32(v, v_scale);
                let v = vcvtnq_u32_f32(vminq_f32(v, v_scale));
                vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(v)))
            },
            |gamma, x, dst| gamma_rgb_group(gamma, x, <[f32; 4]>::SHIFTS, dst),
            SHARED_GAMMA_RGBA,
        )
    }
}

impl<const SRC_LAYOUT: u8, const DST_LAYOUT: u8> TransformExecutor<u8>
    for TransformShaperRgbOptNeonU8<SRC_LAYOUT, DST_LAYOUT>
{
    fn transform(&self, src: &[u8], dst: &mut [u8]) -> Result<(), CmsError> {
        unsafe { self.transform_impl(src, dst) }
    }
}

#[cfg(feature = "in_place")]
impl<const SRC_LAYOUT: u8, const DST_LAYOUT: u8> InPlaceTransformExecutor<u8>
    for TransformShaperRgbOptNeonU8<SRC_LAYOUT, DST_LAYOUT>
{
    fn transform(&self, in_out: &mut [u8]) -> Result<(), CmsError> {
        assert_eq!(
            SRC_LAYOUT, DST_LAYOUT,
            "This is in-place transform, layout must not diverge"
        );
        unsafe { self.transform_in_place_impl(in_out) }
    }
}
