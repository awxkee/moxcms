/*
 * // Copyright (c) Radzivon Bartoshyk 6/2025. All rights reserved.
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
#![cfg(feature = "lut")]
use crate::backend::{Backend, BackendStage};
use crate::{CmsError, Lab, Xyz};

/// Upper bound of normalized PCS Lab after the v2 -> v4 rescale.
///
/// Legacy (v2/lut16) Lab stores 1.0 at 0xFF00, and 0xFFFF is still legal
/// (L* ≈ 100.4, a*/b* ≈ +128). After scaling by 65535/65280 such a value is
/// slightly above 1.0, so the clamp must not cut it to 1.0 or round-trips through
/// v2 Lab lose their top code value.
const PCS_LAB_MAX: f32 = 65535.0 / 65280.0;

/// Builds a PCS Lab value with each normalized channel clamped to its legal range.
///
/// Stages before Lab -> XYZ (e.g. an mAB matrix followed by identity B curves,
/// which are skipped) can emit values outside the encodable range; decoding those
/// gives nonsensical Lab such as a* = +228. XYZ PCS is intentionally left unbounded.
#[inline(always)]
pub(crate) fn clamped_pcs_lab(l: f32, a: f32, b: f32) -> Lab {
    Lab::new(
        l.clamp(0.0, PCS_LAB_MAX),
        a.clamp(0.0, PCS_LAB_MAX),
        b.clamp(0.0, PCS_LAB_MAX),
    )
}

#[derive(Default)]
pub(crate) struct StageLabToXyz {}

impl BackendStage for StageLabToXyz {
    #[inline(always)]
    fn transform_in(&self, backend: impl Backend, dst: &mut [f32]) -> Result<(), CmsError> {
        for dst in dst.as_chunks_mut::<3>().0.iter_mut() {
            let lab = clamped_pcs_lab(dst[0], dst[1], dst[2]);
            let xyz = lab.to_pcs_xyz_in(backend);
            dst[0] = xyz.x;
            dst[1] = xyz.y;
            dst[2] = xyz.z;
        }
        Ok(())
    }
}

#[derive(Default)]
pub(crate) struct StageXyzToLab {}

impl BackendStage for StageXyzToLab {
    #[inline(always)]
    fn transform_in(&self, backend: impl Backend, dst: &mut [f32]) -> Result<(), CmsError> {
        for dst in dst.as_chunks_mut::<3>().0.iter_mut() {
            let xyz = Xyz::new(dst[0], dst[1], dst[2]);
            let lab = Lab::from_pcs_xyz_in(backend, xyz);
            dst[0] = lab.l;
            dst[1] = lab.a;
            dst[2] = lab.b;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::InPlaceStage;
    use crate::backend::{Kernel, dispatch};

    fn lab_to_xyz(v: [f32; 3]) -> [f32; 3] {
        let mut v = v;
        StageLabToXyz::default().transform(&mut v).unwrap();
        v
    }

    #[test]
    fn lab_to_xyz_clamps_out_of_range_pcs_lab() {
        assert_eq!(
            lab_to_xyz([0.013, 1.396, -0.024]),
            lab_to_xyz([0.013, PCS_LAB_MAX, 0.0])
        );
        assert_eq!(
            lab_to_xyz([-0.5, 0.5, 2.0]),
            lab_to_xyz([0.0, 0.5, PCS_LAB_MAX])
        );
    }

    #[test]
    fn lab_to_xyz_keeps_v2_lab_top_code_value() {
        // 0xFFFF in v2 Lab rescales to 65535/65280 and must not be cut to 1.0.
        assert_ne!(lab_to_xyz([PCS_LAB_MAX; 3]), lab_to_xyz([1.0; 3]));
        // In-range values are untouched.
        let lab = [0.5, 0.25, 0.75];
        // The stage runs with the backend that the processor has.
        struct Unclamped(Lab);
        impl Kernel for Unclamped {
            type Output = Xyz;
            #[inline(always)]
            fn run(self, backend: impl Backend) -> Xyz {
                self.0.to_pcs_xyz_in(backend)
            }
        }
        let expected = dispatch(Unclamped(Lab::new(lab[0], lab[1], lab[2])));
        assert_eq!(lab_to_xyz(lab), [expected.x, expected.y, expected.z]);
    }
}
