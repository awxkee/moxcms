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
#![cfg(feature = "lut")]
use crate::backend::{Backend, BackendStage};
use crate::conversions::grid_resampler::GridResampler;
use crate::conversions::lut3x4::create_lut3_samples_norm;
use crate::err::try_vec;
use crate::safe_math::SafeMul;
use crate::{
    CmsError, Cube, DataColorSpace, InPlaceStage, InterpolationMethod, LutMultidimensionalType,
    MalformedSize, Matrix3d, Matrix3f, TransformOptions, Vector3d, Vector3f,
};

#[allow(unused)]
struct ACurves3<'a> {
    curve0: Box<[f32; 65536]>,
    curve1: Box<[f32; 65536]>,
    curve2: Box<[f32; 65536]>,
    clut: &'a [f32],
    grid_size: [u8; 3],
    interpolation_method: InterpolationMethod,
    depth: usize,
}

#[allow(unused)]
struct ACurves3Optimized<'a> {
    clut: &'a [f32],
    grid_size: [u8; 3],
    interpolation_method: InterpolationMethod,
}

#[allow(unused)]
impl ACurves3<'_> {
    fn transform_impl<Fetch: Fn(f32, f32, f32) -> Vector3f>(
        &self,
        dst: &mut [f32],
        fetch: Fetch,
    ) -> Result<(), CmsError> {
        let scale_value = (self.depth - 1) as f32;

        for dst in dst.as_chunks_mut::<3>().0.iter_mut() {
            let a0 = (dst[0] * scale_value).round().min(scale_value) as u16;
            let a1 = (dst[1] * scale_value).round().min(scale_value) as u16;
            let a2 = (dst[2] * scale_value).round().min(scale_value) as u16;
            let b0 = self.curve0[a0 as usize];
            let b1 = self.curve1[a1 as usize];
            let b2 = self.curve2[a2 as usize];
            let interpolated = fetch(b0, b1, b2);
            dst[0] = interpolated.v[0];
            dst[1] = interpolated.v[1];
            dst[2] = interpolated.v[2];
        }
        Ok(())
    }
}

#[allow(unused)]
impl ACurves3Optimized<'_> {
    fn transform_impl<Fetch: Fn(f32, f32, f32) -> Vector3f>(
        &self,
        dst: &mut [f32],
        fetch: Fetch,
    ) -> Result<(), CmsError> {
        for dst in dst.as_chunks_mut::<3>().0.iter_mut() {
            let a0 = dst[0];
            let a1 = dst[1];
            let a2 = dst[2];
            let interpolated = fetch(a0, a1, a2);
            dst[0] = interpolated.v[0];
            dst[1] = interpolated.v[1];
            dst[2] = interpolated.v[2];
        }
        Ok(())
    }
}

impl InPlaceStage for ACurves3<'_> {
    fn transform(&self, dst: &mut [f32]) -> Result<(), CmsError> {
        let lut = Cube::new_cube(self.clut, self.grid_size, 3)?;

        match self.interpolation_method {
            #[cfg(feature = "options")]
            InterpolationMethod::Tetrahedral => {
                self.transform_impl(dst, |x, y, z| lut.tetra_vec3(x, y, z))?;
            }
            #[cfg(feature = "options")]
            InterpolationMethod::Pyramid => {
                self.transform_impl(dst, |x, y, z| lut.pyramid_vec3(x, y, z))?;
            }
            #[cfg(feature = "options")]
            InterpolationMethod::Prism => {
                self.transform_impl(dst, |x, y, z| lut.prism_vec3(x, y, z))?;
            }
            InterpolationMethod::Linear => {
                self.transform_impl(dst, |x, y, z| lut.trilinear_vec3(x, y, z))?;
            }
        }
        Ok(())
    }
}

impl InPlaceStage for ACurves3Optimized<'_> {
    fn transform(&self, dst: &mut [f32]) -> Result<(), CmsError> {
        let lut = Cube::new_cube(self.clut, self.grid_size, 3)?;

        match self.interpolation_method {
            #[cfg(feature = "options")]
            InterpolationMethod::Tetrahedral => {
                self.transform_impl(dst, |x, y, z| lut.tetra_vec3(x, y, z))?;
            }
            #[cfg(feature = "options")]
            InterpolationMethod::Pyramid => {
                self.transform_impl(dst, |x, y, z| lut.pyramid_vec3(x, y, z))?;
            }
            #[cfg(feature = "options")]
            InterpolationMethod::Prism => {
                self.transform_impl(dst, |x, y, z| lut.prism_vec3(x, y, z))?;
            }
            InterpolationMethod::Linear => {
                self.transform_impl(dst, |x, y, z| lut.trilinear_vec3(x, y, z))?;
            }
        }
        Ok(())
    }
}

#[allow(unused)]
struct ACurves3Inverse<'a> {
    curve0: Box<[f32; 65536]>,
    curve1: Box<[f32; 65536]>,
    curve2: Box<[f32; 65536]>,
    clut: &'a [f32],
    grid_size: [u8; 3],
    interpolation_method: InterpolationMethod,
    pcs: DataColorSpace,
    depth: usize,
}

#[allow(unused)]
impl ACurves3Inverse<'_> {
    fn transform_impl<Fetch: Fn(f32, f32, f32) -> Vector3f>(
        &self,
        dst: &mut [f32],
        fetch: Fetch,
    ) -> Result<(), CmsError> {
        let scale_value = (self.depth as u32 - 1u32) as f32;

        for dst in dst.as_chunks_mut::<3>().0.iter_mut() {
            let interpolated = fetch(dst[0], dst[1], dst[2]);
            let a0 = (interpolated.v[0] * scale_value).round().min(scale_value) as u16;
            let a1 = (interpolated.v[1] * scale_value).round().min(scale_value) as u16;
            let a2 = (interpolated.v[2] * scale_value).round().min(scale_value) as u16;
            let b0 = self.curve0[a0 as usize];
            let b1 = self.curve1[a1 as usize];
            let b2 = self.curve2[a2 as usize];
            dst[0] = b0;
            dst[1] = b1;
            dst[2] = b2;
        }
        Ok(())
    }
}

impl InPlaceStage for ACurves3Inverse<'_> {
    fn transform(&self, dst: &mut [f32]) -> Result<(), CmsError> {
        let lut = Cube::new_cube(self.clut, self.grid_size, 3)?;

        // If PCS is LAB then linear interpolation should be used
        if self.pcs == DataColorSpace::Lab || self.pcs == DataColorSpace::Xyz {
            return self.transform_impl(dst, |x, y, z| lut.trilinear_vec3(x, y, z));
        }

        match self.interpolation_method {
            #[cfg(feature = "options")]
            InterpolationMethod::Tetrahedral => {
                self.transform_impl(dst, |x, y, z| lut.tetra_vec3(x, y, z))?;
            }
            #[cfg(feature = "options")]
            InterpolationMethod::Pyramid => {
                self.transform_impl(dst, |x, y, z| lut.pyramid_vec3(x, y, z))?;
            }
            #[cfg(feature = "options")]
            InterpolationMethod::Prism => {
                self.transform_impl(dst, |x, y, z| lut.prism_vec3(x, y, z))?;
            }
            InterpolationMethod::Linear => {
                self.transform_impl(dst, |x, y, z| lut.trilinear_vec3(x, y, z))?;
            }
        }
        Ok(())
    }
}

/// Tables of the curves of 3 channels. Channels of the same curve share its
/// table: that is the usual case, and a table is costly to build.
pub(crate) struct CurveTables {
    tables: Vec<Box<[f32; 65536]>>,
    channels: [usize; 3],
}

impl CurveTables {
    pub(crate) fn new(curves: &[crate::ToneReprCurve]) -> Result<Self, CmsError> {
        if curves.len() != 3 {
            return Err(CmsError::InvalidTrcCurve);
        }
        let mut tables = Vec::with_capacity(3);
        let mut channels = [0usize; 3];
        for (c, curve) in curves.iter().enumerate() {
            channels[c] = match curves[..c].iter().position(|other| other == curve) {
                Some(same) => channels[same],
                None => {
                    let table = curve.build_linearize_table::<u16, 65536, 13>();
                    tables.push(table.ok_or(CmsError::InvalidTrcCurve)?);
                    tables.len() - 1
                }
            };
        }
        Ok(Self { tables, channels })
    }

    #[inline(always)]
    fn channels(&self) -> [&[f32; 65536]; 3] {
        self.channels.map(|c| &*self.tables[c])
    }

    /// The entry of a table of `scale + 1` entries the nearest to `x`.
    #[inline(always)]
    fn index(x: f32, scale: f32) -> usize {
        // What is below zero is the first entry, not a number is the last one.
        (x * scale + 0.5).min(scale) as u16 as usize
    }
}

pub(crate) struct MCurves3 {
    pub(crate) curves: CurveTables,
    pub(crate) matrix: Matrix3f,
    pub(crate) bias: Vector3f,
    pub(crate) inverse: bool,
    pub(crate) depth: usize,
}

impl MCurves3 {
    #[inline(always)]
    fn execute_matrix_stage(&self, backend: impl Backend, dst: &mut [f32]) {
        let m = self.matrix;
        let b = self.bias;

        if !m.test_equality(Matrix3f::IDENTITY) || !b.eq(&Vector3f::default()) {
            for dst in dst.as_chunks_mut::<3>().0.iter_mut() {
                let x = dst[0];
                let y = dst[1];
                let z = dst[2];
                dst[0] = backend.mla(
                    backend.mla(backend.mla(b.v[0], x, m.v[0][0]), y, m.v[0][1]),
                    z,
                    m.v[0][2],
                );
                dst[1] = backend.mla(
                    backend.mla(backend.mla(b.v[1], x, m.v[1][0]), y, m.v[1][1]),
                    z,
                    m.v[1][2],
                );
                dst[2] = backend.mla(
                    backend.mla(backend.mla(b.v[2], x, m.v[2][0]), y, m.v[2][1]),
                    z,
                    m.v[2][2],
                );
            }
        }
    }
}

impl BackendStage for MCurves3 {
    #[inline(always)]
    fn transform_in(&self, backend: impl Backend, dst: &mut [f32]) -> Result<(), CmsError> {
        let scale_value = (self.depth - 1) as f32;

        if self.inverse {
            self.execute_matrix_stage(backend, dst);
        }

        let [curve0, curve1, curve2] = self.curves.channels();
        for dst in dst.as_chunks_mut::<3>().0.iter_mut() {
            dst[0] = curve0[CurveTables::index(dst[0], scale_value)];
            dst[1] = curve1[CurveTables::index(dst[1], scale_value)];
            dst[2] = curve2[CurveTables::index(dst[2], scale_value)];
        }

        if !self.inverse {
            self.execute_matrix_stage(backend, dst);
        }

        Ok(())
    }
}

pub(crate) struct BCurves3<const DEPTH: usize> {
    pub(crate) curves: CurveTables,
}

impl<const DEPTH: usize> InPlaceStage for BCurves3<DEPTH> {
    fn transform(&self, dst: &mut [f32]) -> Result<(), CmsError> {
        let scale_value = (DEPTH - 1) as f32;

        let [curve0, curve1, curve2] = self.curves.channels();
        for dst in dst.as_chunks_mut::<3>().0.iter_mut() {
            dst[0] = curve0[CurveTables::index(dst[0], scale_value)];
            dst[1] = curve1[CurveTables::index(dst[1], scale_value)];
            dst[2] = curve2[CurveTables::index(dst[2], scale_value)];
        }

        Ok(())
    }
}

/// Makes the grid of `SAMPLES` nodes an axis, the first input is the outermost one.
pub(crate) fn prepare_mab_3x3<const SAMPLES: usize>(
    mab: &LutMultidimensionalType,
    options: TransformOptions,
) -> Result<Vec<f32>, CmsError> {
    let mut lut = prepare_mab_3x3_table::<SAMPLES>(mab, options)?;
    finish_mab_3x3(mab, &mut lut)?;
    Ok(lut)
}

/// A curves and the table of [prepare_mab_3x3].
fn prepare_mab_3x3_table<const SAMPLES: usize>(
    mab: &LutMultidimensionalType,
    options: TransformOptions,
) -> Result<Vec<f32>, CmsError> {
    const LERP_DEPTH: usize = 65536;
    const BP: usize = 13;
    const DEPTH: usize = 8192;

    if mab.num_input_channels != 3 || mab.num_output_channels != 3 {
        return Err(CmsError::UnsupportedProfileConnection);
    }
    if mab.a_curves.len() == 3 && mab.clut.is_some() {
        let clut = &mab.clut.as_ref().map(|x| x.to_clut_f32()).unwrap();
        let lut_grid = (mab.grid_points[0] as usize)
            .safe_mul(mab.grid_points[1] as usize)?
            .safe_mul(mab.grid_points[2] as usize)?
            .safe_mul(mab.num_output_channels as usize)?;
        if clut.len() != lut_grid {
            return Err(CmsError::MalformedCurveLutTable(MalformedSize {
                size: clut.len(),
                expected: lut_grid,
            }));
        }

        let all_curves_linear = mab.a_curves.iter().all(|curve| curve.is_linear());
        let grid_size = [mab.grid_points[0], mab.grid_points[1], mab.grid_points[2]];

        // The grid of the table, if the resampler can make it.
        let resample = |curve: &dyn Fn(usize, &mut [f32])| -> Result<Option<Vec<f32>>, CmsError> {
            let size = grid_size.map(|g| g as usize);
            let method = options.interpolation_method;
            let Some(mut grid) = GridResampler::new(&size, SAMPLES, false, method, curve)? else {
                return Ok(None);
            };
            let mut lut = try_vec![0f32; SAMPLES * SAMPLES * SAMPLES * 3];
            grid.whole(clut, &mut lut)?;
            Ok(Some(lut))
        };

        if all_curves_linear {
            if let Some(lut) = resample(&|_, _| {})? {
                return Ok(lut);
            }
            let mut lut = create_lut3_samples_norm::<SAMPLES>();
            let l = ACurves3Optimized {
                clut,
                grid_size,
                interpolation_method: options.interpolation_method,
            };
            l.transform(&mut lut)?;
            Ok(lut)
        } else {
            let curves: Result<Vec<_>, _> = mab
                .a_curves
                .iter()
                .map(|c| {
                    c.build_linearize_table::<u16, LERP_DEPTH, BP>()
                        .ok_or(CmsError::InvalidTrcCurve)
                })
                .collect();

            let curves: [Box<[f32; 65536]>; 3] =
                curves?.try_into().map_err(|_| CmsError::InvalidTrcCurve)?;
            let scale_value = (DEPTH - 1) as f32;
            let curve = |axis: usize, values: &mut [f32]| {
                for x in values {
                    *x = curves[axis][(*x * scale_value).round().min(scale_value) as u16 as usize];
                }
            };
            if let Some(lut) = resample(&curve)? {
                return Ok(lut);
            }
            let mut lut = create_lut3_samples_norm::<SAMPLES>();
            let [curve0, curve1, curve2] = curves;
            let l = ACurves3 {
                curve0,
                curve1,
                curve2,
                clut,
                grid_size,
                interpolation_method: options.interpolation_method,
                depth: DEPTH,
            };
            l.transform(&mut lut)?;
            Ok(lut)
        }
    } else {
        Ok(create_lut3_samples_norm::<SAMPLES>())
    }
}

/// M curves, the matrix and B curves of [prepare_mab_3x3].
fn finish_mab_3x3(mab: &LutMultidimensionalType, lut: &mut [f32]) -> Result<(), CmsError> {
    const DEPTH: usize = 8192;

    if mab.m_curves.len() == 3 {
        let all_curves_linear = mab.m_curves.iter().all(|curve| curve.is_linear());
        if !all_curves_linear
            || !mab.matrix.test_equality(Matrix3d::IDENTITY)
            || mab.bias.ne(&Vector3d::default())
        {
            let curves = CurveTables::new(&mab.m_curves)?;
            let matrix = mab.matrix.to_f32();
            let bias: Vector3f = mab.bias.cast();
            let m_curves = MCurves3 {
                curves,
                matrix,
                bias,
                inverse: false,
                depth: DEPTH,
            };
            m_curves.transform(lut)?;
        }
    }

    if mab.b_curves.len() == 3 {
        const DEPTH: usize = 8192;
        let all_curves_linear = mab.b_curves.iter().all(|curve| curve.is_linear());
        if !all_curves_linear {
            let curves = CurveTables::new(&mab.b_curves)?;

            let b_curves = BCurves3::<DEPTH> { curves };
            b_curves.transform(lut)?;
        }
    } else {
        return Err(CmsError::InvalidAtoBLut);
    }

    Ok(())
}

pub(crate) fn prepare_mba_3x3(
    mab: &LutMultidimensionalType,
    lut: &mut [f32],
    options: TransformOptions,
    pcs: DataColorSpace,
) -> Result<(), CmsError> {
    if mab.num_input_channels != 3 || mab.num_output_channels != 3 {
        return Err(CmsError::UnsupportedProfileConnection);
    }
    const LERP_DEPTH: usize = 65536;
    const BP: usize = 13;
    const DEPTH: usize = 8192;

    if mab.b_curves.len() == 3 {
        let all_curves_linear = mab.b_curves.iter().all(|curve| curve.is_linear());
        if !all_curves_linear {
            let curves = CurveTables::new(&mab.b_curves)?;
            let b_curves = BCurves3::<DEPTH> { curves };
            b_curves.transform(lut)?;
        }
    } else {
        return Err(CmsError::InvalidAtoBLut);
    }

    if mab.m_curves.len() == 3 {
        let all_curves_linear = mab.m_curves.iter().all(|curve| curve.is_linear());
        if !all_curves_linear
            || !mab.matrix.test_equality(Matrix3d::IDENTITY)
            || mab.bias.ne(&Vector3d::default())
        {
            let curves = CurveTables::new(&mab.m_curves)?;

            let matrix = mab.matrix.to_f32();
            let bias: Vector3f = mab.bias.cast();
            let m_curves = MCurves3 {
                curves,
                matrix,
                bias,
                inverse: true,
                depth: DEPTH,
            };
            m_curves.transform(lut)?;
        }
    }

    if mab.a_curves.len() == 3 && mab.clut.is_some() {
        let clut = &mab.clut.as_ref().map(|x| x.to_clut_f32()).unwrap();
        let lut_grid = (mab.grid_points[0] as usize)
            .safe_mul(mab.grid_points[1] as usize)?
            .safe_mul(mab.grid_points[2] as usize)?
            .safe_mul(mab.num_output_channels as usize)?;
        if clut.len() != lut_grid {
            return Err(CmsError::MalformedCurveLutTable(MalformedSize {
                size: clut.len(),
                expected: lut_grid,
            }));
        }

        let all_curves_linear = mab.a_curves.iter().all(|curve| curve.is_linear());
        let grid_size = [mab.grid_points[0], mab.grid_points[1], mab.grid_points[2]];

        if all_curves_linear {
            let l = ACurves3Optimized {
                clut,
                grid_size,
                interpolation_method: if pcs == DataColorSpace::Lab {
                    InterpolationMethod::Linear
                } else {
                    options.interpolation_method
                },
            };
            l.transform(lut)?;
        } else {
            let curves: Result<Vec<_>, _> = mab
                .a_curves
                .iter()
                .map(|c| {
                    c.build_linearize_table::<u16, LERP_DEPTH, BP>()
                        .ok_or(CmsError::InvalidTrcCurve)
                })
                .collect();

            let [curve0, curve1, curve2] =
                curves?.try_into().map_err(|_| CmsError::InvalidTrcCurve)?;
            let l = ACurves3Inverse {
                curve0,
                curve1,
                curve2,
                clut,
                grid_size,
                interpolation_method: options.interpolation_method,
                pcs,
                depth: DEPTH,
            };
            l.transform(lut)?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ColorProfile, DataColorSpace, Layout, LutWarehouse, ProfileClass, ProfileVersion,
        RenderingIntent, ToneReprCurve,
    };

    // Regression for awxkee/moxcms#225: an mAB RGB -> Lab profile with identity
    // B curves skips BCurves3, so the matrix output reaches Lab -> XYZ unclamped.
    #[test]
    fn mab_lab_pcs_clamps_out_of_range_matrix_output() {
        let identity = || {
            vec![
                ToneReprCurve::Lut(vec![0, 65535]),
                ToneReprCurve::Lut(vec![0, 65535]),
                ToneReprCurve::Lut(vec![0, 65535]),
            ]
        };
        let mab = LutMultidimensionalType {
            num_input_channels: 3,
            num_output_channels: 3,
            grid_points: [0; 16],
            clut: None,
            a_curves: vec![],
            m_curves: identity(),
            b_curves: identity(),
            // Maps (0.542, 0.013, 0.791) -> (0.013, 1.396, -0.024).
            matrix: Matrix3d {
                v: [
                    [0.0, 1.0, 0.0],
                    [1.690308, -1.690308, 0.0],
                    [0.0, 0.676102, -0.676102],
                ],
            },
            bias: Vector3d {
                v: [0.0, 0.501999, 0.501999],
            },
        };

        let mut src = ColorProfile::new_srgb();
        src.version_internal = ProfileVersion::V4_3;
        src.profile_class = ProfileClass::InputDevice;
        src.color_space = DataColorSpace::Rgb;
        src.pcs = DataColorSpace::Lab;
        src.lut_a_to_b_perceptual = Some(LutWarehouse::Multidimensional(mab));
        src.red_colorant = Default::default();
        src.green_colorant = Default::default();
        src.blue_colorant = Default::default();
        src.red_trc = None;
        src.green_trc = None;
        src.blue_trc = None;

        let dst = ColorProfile::new_srgb();
        let xform = src
            .create_transform_8bit(
                Layout::Rgb,
                &dst,
                Layout::Rgb,
                TransformOptions {
                    rendering_intent: RenderingIntent::Perceptual,
                    ..Default::default()
                },
            )
            .unwrap();

        let mut output = [0u8; 3];
        xform.transform(&[138u8, 3, 202], &mut output).unwrap();
        // Clamped Lab ≈ (1.3, +128, -128) -> sRGB ≈ [0, 0, 200].
        // Unclamped Lab ≈ (1.3, +228, -134) gave ≈ [177, 0, 211].
        assert!(output[0] <= 10, "red should be near zero, got {output:?}");
        assert!(
            (185..=215).contains(&output[2]),
            "blue should be near 200, got {output:?}"
        );
    }

    /// The resampled grid must be the grid that the A curves stage makes node by node,
    /// also when the table has a different size along every axis.
    #[test]
    fn grid_matches_a_curves_stage() {
        use crate::conversions::grid_resampler::all_methods;
        use crate::profile::LutStore;
        const SAMPLES: usize = 7;
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as u16
        };
        let grid = [3u8, 2, 4];
        let nodes: usize = grid.iter().map(|&g| g as usize).product();
        let table: Vec<u16> = (0..nodes * 3).map(|_| rnd()).collect();
        let clut = LutStore::Store16(table.clone()).to_clut_f32();
        let mut grid_points = [0u8; 16];
        grid_points[..3].copy_from_slice(&grid);
        let cases = all_methods()
            .into_iter()
            .flat_map(|m| [(m, true), (m, false)]);
        for (interpolation_method, linear) in cases {
            let mut a_curves = Vec::new();
            for _ in 0..3 {
                // Not monotonic unless linear.
                let curve = if linear {
                    vec![]
                } else {
                    (0..5).map(|_| rnd()).collect()
                };
                a_curves.push(ToneReprCurve::Lut(curve));
            }
            let mab = LutMultidimensionalType {
                num_input_channels: 3,
                num_output_channels: 3,
                grid_points,
                clut: Some(LutStore::Store16(table.clone())),
                a_curves,
                m_curves: vec![],
                b_curves: (0..3).map(|_| ToneReprCurve::Lut(vec![])).collect(),
                matrix: Matrix3d::IDENTITY,
                bias: Vector3d::default(),
            };
            let options = TransformOptions {
                interpolation_method,
                ..Default::default()
            };
            let mut expected = create_lut3_samples_norm::<SAMPLES>();
            if linear {
                let stage = ACurves3Optimized {
                    clut: &clut,
                    grid_size: grid,
                    interpolation_method,
                };
                stage.transform(&mut expected).unwrap();
            } else {
                let mut curves = mab
                    .a_curves
                    .iter()
                    .map(|curve| curve.build_linearize_table::<u16, 65536, 13>().unwrap());
                let [curve0, curve1, curve2] = std::array::from_fn(|_| curves.next().unwrap());
                let stage = ACurves3 {
                    curve0,
                    curve1,
                    curve2,
                    clut: &clut,
                    grid_size: grid,
                    interpolation_method,
                    depth: 8192,
                };
                stage.transform(&mut expected).unwrap();
            }
            let grid = prepare_mab_3x3::<SAMPLES>(&mab, options).unwrap();
            assert_eq!(grid.len(), expected.len());
            for (i, (a, b)) in grid.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-4,
                    "{interpolation_method:?}, linear {linear}, node value {i}: {a} != {b}"
                );
            }
        }
    }

    #[test]
    fn curve_tables_share_equal_curves() {
        let gamma = ToneReprCurve::Parametric(vec![2.2]);
        let other = ToneReprCurve::Parametric(vec![1.8]);
        let shared = CurveTables::new(&[gamma.clone(), other.clone(), gamma.clone()]).unwrap();
        assert_eq!(shared.tables.len(), 2);
        assert_eq!(shared.channels, [0, 1, 0]);
        let table =
            |curve: &ToneReprCurve| curve.build_linearize_table::<u16, 65536, 13>().unwrap();
        let [c0, c1, c2] = shared.channels();
        assert_eq!(c0[..8192], table(&gamma)[..8192]);
        assert_eq!(c1[..8192], table(&other)[..8192]);
        assert_eq!(c2[..8192], c0[..8192]);
        assert!(CurveTables::new(&[gamma, other]).is_err());

        // The nearest entry; out of range and not a number stay in the table,
        // as they did with `round`.
        assert_eq!(CurveTables::index(0.5, 8191.), 4096);
        assert_eq!(CurveTables::index(1., 8191.), 8191);
        assert_eq!(CurveTables::index(7., 8191.), 8191);
        assert_eq!(CurveTables::index(-1., 8191.), 0);
        assert_eq!(CurveTables::index(f32::NAN, 8191.), 8191);
    }
}
