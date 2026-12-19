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
#![cfg(feature = "avx_shaper_fixed_point_paths")]
#[cfg(feature = "in_place")]
use crate::InPlaceTransformExecutor;
use crate::conversions::rgb_xyz_q2_13_u8::{MatrixShaperU8Q2_13, sum_positions};
use crate::conversions::simd::x86::{_mm_gamma_rgb_x8, _mm_gamma_rgba_x8};
use crate::{CmsError, Layout, TransformExecutor};

pub(crate) struct TransformShaperQ2_13AvxU8<const SRC_LAYOUT: u8, const DST_LAYOUT: u8> {
    pub(crate) profile: MatrixShaperU8Q2_13,
}

impl<const SRC_LAYOUT: u8, const DST_LAYOUT: u8> TransformShaperQ2_13AvxU8<SRC_LAYOUT, DST_LAYOUT> {
    #[target_feature(enable = "avx2")]
    fn transform_impl(&self, src: &[u8], dst: &mut [u8]) -> Result<(), CmsError> {
        self.profile.transform::<SRC_LAYOUT, DST_LAYOUT>(
            src,
            dst,
            sum_positions,
            |gamma, x, dst| _mm_gamma_rgb_x8(gamma, x, dst),
            // With opaque source the shared stage vectorizes to the faster code here.
            (SRC_LAYOUT == Layout::Rgba as u8).then_some(
                |gamma: &_, x: &_, px: &_, opaque, dst: &mut _| {
                    _mm_gamma_rgba_x8(gamma, x, px, opaque, dst)
                },
            ),
        )
    }

    #[cfg(feature = "in_place")]
    #[target_feature(enable = "avx2")]
    fn transform_in_place_impl(&self, in_out: &mut [u8]) -> Result<(), CmsError> {
        self.profile.transform_in_place::<SRC_LAYOUT>(
            in_out,
            sum_positions,
            |gamma, x, dst| _mm_gamma_rgb_x8(gamma, x, dst),
            Some(|gamma: &_, x: &_, px: &_, opaque, dst: &mut _| {
                _mm_gamma_rgba_x8(gamma, x, px, opaque, dst)
            }),
        )
    }
}

impl<const SRC_LAYOUT: u8, const DST_LAYOUT: u8> TransformExecutor<u8>
    for TransformShaperQ2_13AvxU8<SRC_LAYOUT, DST_LAYOUT>
{
    fn transform(&self, src: &[u8], dst: &mut [u8]) -> Result<(), CmsError> {
        unsafe { self.transform_impl(src, dst) }
    }
}

#[cfg(feature = "in_place")]
impl<const SRC_LAYOUT: u8, const DST_LAYOUT: u8> InPlaceTransformExecutor<u8>
    for TransformShaperQ2_13AvxU8<SRC_LAYOUT, DST_LAYOUT>
{
    fn transform(&self, in_out: &mut [u8]) -> Result<(), CmsError> {
        assert_eq!(
            SRC_LAYOUT, DST_LAYOUT,
            "This is in-place transform, layout must not diverge"
        );
        unsafe { self.transform_in_place_impl(in_out) }
    }
}
