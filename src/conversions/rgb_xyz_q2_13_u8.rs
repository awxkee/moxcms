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
use crate::conversions::rgb_xyz_u8::MatrixShaperU8;
use crate::conversions::rgbxyz::TransformMatrixShaperOptimized;
use crate::conversions::rgbxyz_fixed::TransformMatrixShaperFpOptVec;
use crate::helpers::boxed_array;
use crate::{CmsError, Layout, TransformExecutor};
use std::sync::Arc;

/// Fixed point matrix shaper for 8-bit storage, the rounding bias is folded
/// into the first channel of the table, so the sum is ready to be shifted back.
pub(crate) type MatrixShaperU8Q2_13 = MatrixShaperU8<i32>;

impl MatrixShaperU8<i32> {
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
