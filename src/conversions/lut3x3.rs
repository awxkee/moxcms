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
use crate::conversions::grid_resampler::GridResampler;
#[cfg(feature = "any_to_any")]
use crate::conversions::katana::{KatanaFinalStage, KatanaInitialStage};
use crate::conversions::lut3x4::create_lut3_samples_norm;
use crate::err::{MalformedSize, try_vec};
use crate::matrix::{Matrix3f, Vector3f};
use crate::profile::LutDataType;
use crate::safe_math::{SafeMul, SafePowi};
use crate::trc::{lut_interp_linear_float, lut_interp_linear_float_all};
use crate::*;
#[cfg(feature = "any_to_any")]
use num_traits::AsPrimitive;

#[derive(Default)]
struct Lut3x3 {
    matrix: Matrix3f,
    has_matrix: bool,
    input: [Vec<f32>; 3],
    clut: Vec<f32>,
    grid_size: u8,
    gamma: [Vec<f32>; 3],
    interpolation_method: InterpolationMethod,
}

#[cfg(feature = "any_to_any")]
struct KatanaLut3x3<T: Copy + Default> {
    matrix: Matrix3f,
    has_matrix: bool,
    input: [Vec<f32>; 3],
    clut: Vec<f32>,
    grid_size: u8,
    gamma: [Vec<f32>; 3],
    interpolation_method: InterpolationMethod,
    pcs: DataColorSpace,
    /// Layout of the device side: the source for an input stage, the destination for an output stage.
    /// `Layout::Rgba` carries alpha in the 4th channel, which the LUT does not process.
    layout: Layout,
    _phantom: std::marker::PhantomData<T>,
    bit_depth: usize,
}

fn make_lut_3x3(
    lut: &LutDataType,
    options: TransformOptions,
    input_color_space: DataColorSpace,
    is_input_pcs: bool,
) -> Result<Lut3x3, CmsError> {
    let clut_length: usize = (lut.num_clut_grid_points as usize)
        .safe_powi(lut.num_input_channels as u32)?
        .safe_mul(lut.num_output_channels as usize)?;

    let lin_table = lut.input_table.to_clut_f32();

    if lin_table.len() < lut.num_input_table_entries as usize * 3 {
        return Err(CmsError::MalformedCurveLutTable(MalformedSize {
            size: lin_table.len(),
            expected: lut.num_input_table_entries as usize * 3,
        }));
    }

    let lin_curve0 = lin_table[..lut.num_input_table_entries as usize].to_vec();
    let lin_curve1 = lin_table
        [lut.num_input_table_entries as usize..lut.num_input_table_entries as usize * 2]
        .to_vec();
    let lin_curve2 = lin_table
        [lut.num_input_table_entries as usize * 2..lut.num_input_table_entries as usize * 3]
        .to_vec();

    let clut_table = lut.clut_table.to_clut_f32();
    if clut_table.len() != clut_length {
        return Err(CmsError::MalformedClut(MalformedSize {
            size: clut_table.len(),
            expected: clut_length,
        }));
    }

    let gamma_curves = lut.output_table.to_clut_f32();

    if gamma_curves.len() < lut.num_output_table_entries as usize * 3 {
        return Err(CmsError::MalformedCurveLutTable(MalformedSize {
            size: gamma_curves.len(),
            expected: lut.num_output_table_entries as usize * 3,
        }));
    }

    let gamma_curve0 = gamma_curves[..lut.num_output_table_entries as usize].to_vec();
    let gamma_curve1 = gamma_curves
        [lut.num_output_table_entries as usize..lut.num_output_table_entries as usize * 2]
        .to_vec();
    let gamma_curve2 = gamma_curves
        [lut.num_output_table_entries as usize * 2..lut.num_output_table_entries as usize * 3]
        .to_vec();

    let matrix_f = lut.matrix.to_f32();
    let has_matrix = is_input_pcs
        && lut.matrix != Matrix3d::IDENTITY
        && input_color_space == DataColorSpace::Xyz;

    let transform = Lut3x3 {
        matrix: matrix_f,
        has_matrix,
        input: [lin_curve0, lin_curve1, lin_curve2],
        gamma: [gamma_curve0, gamma_curve1, gamma_curve2],
        interpolation_method: options.interpolation_method,
        clut: clut_table,
        grid_size: lut.num_clut_grid_points,
    };

    Ok(transform)
}

pub(crate) fn stage_lut_3x3(
    lut: &LutDataType,
    options: TransformOptions,
    input_color_space: DataColorSpace,
    is_input_pcs: bool,
) -> Result<Box<dyn Stage>, CmsError> {
    let transform = make_lut_3x3(lut, options, input_color_space, is_input_pcs)?;
    Ok(Box::new(transform))
}

pub(crate) fn create_lut3x3(
    lut: &LutDataType,
    src: &[f32],
    options: TransformOptions,
    input_color_space: DataColorSpace,
    is_input_pcs: bool,
) -> Result<Vec<f32>, CmsError> {
    if lut.num_input_channels != 3 || lut.num_output_channels != 3 {
        return Err(CmsError::UnsupportedProfileConnection);
    }

    let mut dest = try_vec![0.; src.len()];

    let lut_stage = stage_lut_3x3(lut, options, input_color_space, is_input_pcs)?;
    lut_stage.transform(src, &mut dest)?;
    Ok(dest)
}

/// The table sampled on a regular grid of `SAMPLES` nodes an axis, the first input
/// is the outermost one.
pub(crate) fn create_lut3x3_grid<const SAMPLES: usize>(
    lut: &LutDataType,
    options: TransformOptions,
    input_color_space: DataColorSpace,
    is_input_pcs: bool,
) -> Result<Vec<f32>, CmsError> {
    if lut.num_input_channels != 3 || lut.num_output_channels != 3 {
        return Err(CmsError::UnsupportedProfileConnection);
    }
    let lut = make_lut_3x3(lut, options, input_color_space, is_input_pcs)?;
    let mut dest = try_vec![0.; SAMPLES * SAMPLES * SAMPLES * 3];

    // Inputs of the table are on a regular grid too, unless a matrix mixes them first.
    let curves = lut.input.iter().chain(lut.gamma.iter());
    let on_grid = !lut.has_matrix && curves.clone().all(|curve| !curve.is_empty());
    let size = [lut.grid_size as usize; 3];
    let curve =
        |axis: usize, values: &mut [f32]| lut_interp_linear_float_all(values, &lut.input[axis]);
    if on_grid
        && let Some(mut grid) =
            GridResampler::new(&size, SAMPLES, false, lut.interpolation_method, curve)?
    {
        grid.set_output_curves(lut.gamma);
        grid.whole(&lut.clut, &mut dest)?;
        return Ok(dest);
    }

    lut.transform(&create_lut3_samples_norm::<SAMPLES>(), &mut dest)?;
    Ok(dest)
}

#[cfg(feature = "any_to_any")]
pub(crate) fn katana_input_stage_lut_3x3<
    T: Copy + Default + AsPrimitive<f32> + PointeeSizeExpressible + Send + Sync,
>(
    src_layout: Layout,
    lut: &LutDataType,
    options: TransformOptions,
    input_color_space: DataColorSpace,
    is_input_pcs: bool,
    bit_depth: usize,
) -> Result<Box<dyn KatanaInitialStage<f32, T> + Send + Sync>, CmsError>
where
    f32: AsPrimitive<T>,
{
    if lut.num_input_channels != 3 || lut.num_output_channels != 3 {
        return Err(CmsError::UnsupportedProfileConnection);
    }
    if src_layout != Layout::Rgb && src_layout != Layout::Rgba {
        return Err(CmsError::InvalidLayout);
    }
    let lut = make_lut_3x3(lut, options, input_color_space, is_input_pcs)?;

    let transform = KatanaLut3x3::<T> {
        matrix: lut.matrix,
        has_matrix: lut.has_matrix,
        input: lut.input,
        gamma: lut.gamma,
        interpolation_method: lut.interpolation_method,
        clut: lut.clut,
        grid_size: lut.grid_size,
        pcs: input_color_space,
        layout: src_layout,
        _phantom: std::marker::PhantomData,
        bit_depth,
    };

    Ok(Box::new(transform))
}

#[cfg(feature = "any_to_any")]
pub(crate) fn katana_output_stage_lut_3x3<
    T: Copy + Default + AsPrimitive<f32> + PointeeSizeExpressible + Send + Sync,
>(
    dst_layout: Layout,
    lut: &LutDataType,
    options: TransformOptions,
    pcs: DataColorSpace,
    bit_depth: usize,
) -> Result<Box<dyn KatanaFinalStage<f32, T> + Send + Sync>, CmsError>
where
    f32: AsPrimitive<T>,
{
    if lut.num_input_channels != 3 || lut.num_output_channels != 3 {
        return Err(CmsError::UnsupportedProfileConnection);
    }
    if dst_layout != Layout::Rgb && dst_layout != Layout::Rgba {
        return Err(CmsError::InvalidLayout);
    }
    let lut = make_lut_3x3(lut, options, pcs, true)?;

    let transform = KatanaLut3x3::<T> {
        matrix: lut.matrix,
        has_matrix: lut.has_matrix,
        input: lut.input,
        gamma: lut.gamma,
        interpolation_method: lut.interpolation_method,
        clut: lut.clut,
        grid_size: lut.grid_size,
        pcs,
        layout: dst_layout,
        _phantom: std::marker::PhantomData,
        bit_depth,
    };

    Ok(Box::new(transform))
}

impl Lut3x3 {
    fn transform_impl<Fetch: Fn(f32, f32, f32) -> Vector3f>(
        &self,
        src: &[f32],
        dst: &mut [f32],
        fetch: Fetch,
    ) -> Result<(), CmsError> {
        if self.has_matrix {
            self.transform_loop::<Fetch, true>(src, dst, &fetch)
        } else {
            self.transform_loop::<Fetch, false>(src, dst, &fetch)
        }
    }

    #[inline(always)]
    fn transform_loop<Fetch: Fn(f32, f32, f32) -> Vector3f, const HAS_MATRIX: bool>(
        &self,
        src: &[f32],
        dst: &mut [f32],
        fetch: &Fetch,
    ) -> Result<(), CmsError> {
        let linearization_0 = &self.input[0];
        let linearization_1 = &self.input[1];
        let linearization_2 = &self.input[2];
        for (dest, src) in dst
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<3>().0.iter())
        {
            debug_assert!(self.grid_size as i32 >= 1);
            let (in_x, in_y, in_z) = if HAS_MATRIX {
                let m = self.matrix.mul_vector(Vector3f {
                    v: [src[0], src[1], src[2]],
                });
                (
                    m.v[0].clamp(0.0, 1.0),
                    m.v[1].clamp(0.0, 1.0),
                    m.v[2].clamp(0.0, 1.0),
                )
            } else {
                (src[0], src[1], src[2])
            };
            let linear_x = lut_interp_linear_float(in_x, linearization_0);
            let linear_y = lut_interp_linear_float(in_y, linearization_1);
            let linear_z = lut_interp_linear_float(in_z, linearization_2);

            let clut = fetch(linear_x, linear_y, linear_z);

            let pcs_x = lut_interp_linear_float(clut.v[0], &self.gamma[0]);
            let pcs_y = lut_interp_linear_float(clut.v[1], &self.gamma[1]);
            let pcs_z = lut_interp_linear_float(clut.v[2], &self.gamma[2]);
            dest[0] = pcs_x;
            dest[1] = pcs_y;
            dest[2] = pcs_z;
        }
        Ok(())
    }
}

impl Stage for Lut3x3 {
    fn transform(&self, src: &[f32], dst: &mut [f32]) -> Result<(), CmsError> {
        let l_tbl = Cube::new(&self.clut, self.grid_size as usize, 3)?;

        match self.interpolation_method {
            #[cfg(feature = "options")]
            InterpolationMethod::Tetrahedral => {
                self.transform_impl(src, dst, |x, y, z| l_tbl.tetra_vec3(x, y, z))?;
            }
            #[cfg(feature = "options")]
            InterpolationMethod::Pyramid => {
                self.transform_impl(src, dst, |x, y, z| l_tbl.pyramid_vec3(x, y, z))?;
            }
            #[cfg(feature = "options")]
            InterpolationMethod::Prism => {
                self.transform_impl(src, dst, |x, y, z| l_tbl.prism_vec3(x, y, z))?;
            }
            InterpolationMethod::Linear => {
                self.transform_impl(src, dst, |x, y, z| l_tbl.trilinear_vec3(x, y, z))?;
            }
        }
        Ok(())
    }
}

#[cfg(feature = "any_to_any")]
impl<T: Copy + Default + PointeeSizeExpressible + AsPrimitive<f32>> KatanaLut3x3<T>
where
    f32: AsPrimitive<T>,
{
    fn to_pcs_impl<Fetch: Fn(f32, f32, f32) -> Vector3f>(
        &self,
        input: &[T],
        fetch: Fetch,
    ) -> Result<Vec<f32>, CmsError> {
        match self.layout {
            Layout::Rgb => self.to_pcs_layout::<Fetch, 3>(input, &fetch),
            Layout::Rgba => self.to_pcs_layout::<Fetch, 4>(input, &fetch),
            _ => Err(CmsError::InvalidLayout),
        }
    }

    #[inline(always)]
    fn to_pcs_layout<Fetch: Fn(f32, f32, f32) -> Vector3f, const CN: usize>(
        &self,
        input: &[T],
        fetch: &Fetch,
    ) -> Result<Vec<f32>, CmsError> {
        if !input.len().is_multiple_of(CN) {
            return Err(CmsError::LaneMultipleOfChannels);
        }
        if self.has_matrix {
            self.to_pcs_loop::<Fetch, true, CN>(input, fetch)
        } else {
            self.to_pcs_loop::<Fetch, false, CN>(input, fetch)
        }
    }

    #[inline(always)]
    fn to_pcs_loop<
        Fetch: Fn(f32, f32, f32) -> Vector3f,
        const HAS_MATRIX: bool,
        const CN: usize,
    >(
        &self,
        input: &[T],
        fetch: &Fetch,
    ) -> Result<Vec<f32>, CmsError> {
        let normalizing_value = if T::FINITE {
            1.0 / ((1u32 << self.bit_depth) - 1) as f32
        } else {
            1.0
        };
        let mut dst = try_vec![0.; input.len() / CN * 3];
        let linearization_0 = &self.input[0];
        let linearization_1 = &self.input[1];
        let linearization_2 = &self.input[2];
        for (dest, src) in dst
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(input.as_chunks::<CN>().0.iter())
        {
            let mut input = Vector3f {
                v: [
                    src[0].as_() * normalizing_value,
                    src[1].as_() * normalizing_value,
                    src[2].as_() * normalizing_value,
                ],
            };
            if HAS_MATRIX {
                input = self.matrix.mul_vector(input);
                input.v = input.v.map(|value| value.clamp(0.0, 1.0));
            }
            let linear_x = lut_interp_linear_float(input.v[0], linearization_0);
            let linear_y = lut_interp_linear_float(input.v[1], linearization_1);
            let linear_z = lut_interp_linear_float(input.v[2], linearization_2);

            let clut = fetch(linear_x, linear_y, linear_z);

            let pcs_x = lut_interp_linear_float(clut.v[0], &self.gamma[0]);
            let pcs_y = lut_interp_linear_float(clut.v[1], &self.gamma[1]);
            let pcs_z = lut_interp_linear_float(clut.v[2], &self.gamma[2]);
            dest[0] = pcs_x;
            dest[1] = pcs_y;
            dest[2] = pcs_z;
        }
        Ok(dst)
    }

    fn to_output<Fetch: Fn(f32, f32, f32) -> Vector3f>(
        &self,
        src: &[f32],
        dst: &mut [T],
        fetch: Fetch,
    ) -> Result<(), CmsError> {
        match self.layout {
            Layout::Rgb => self.to_output_layout::<Fetch, 3>(src, dst, &fetch),
            Layout::Rgba => self.to_output_layout::<Fetch, 4>(src, dst, &fetch),
            _ => Err(CmsError::InvalidLayout),
        }
    }

    #[inline(always)]
    fn to_output_layout<Fetch: Fn(f32, f32, f32) -> Vector3f, const CN: usize>(
        &self,
        src: &[f32],
        dst: &mut [T],
        fetch: &Fetch,
    ) -> Result<(), CmsError> {
        if !src.len().is_multiple_of(3) {
            return Err(CmsError::LaneMultipleOfChannels);
        }
        if !dst.len().is_multiple_of(CN) {
            return Err(CmsError::LaneMultipleOfChannels);
        }
        if dst.len() / CN != src.len() / 3 {
            return Err(CmsError::LaneSizeMismatch);
        }
        if self.has_matrix {
            self.to_output_loop::<Fetch, true, CN>(src, dst, fetch)
        } else {
            self.to_output_loop::<Fetch, false, CN>(src, dst, fetch)
        }
    }

    #[inline(always)]
    fn to_output_loop<
        Fetch: Fn(f32, f32, f32) -> Vector3f,
        const HAS_MATRIX: bool,
        const CN: usize,
    >(
        &self,
        src: &[f32],
        dst: &mut [T],
        fetch: &Fetch,
    ) -> Result<(), CmsError> {
        let norm_value = if T::FINITE {
            ((1u32 << self.bit_depth) - 1) as f32
        } else {
            1.0
        };

        let linearization_0 = &self.input[0];
        let linearization_1 = &self.input[1];
        let linearization_2 = &self.input[2];
        for (dest, src) in dst
            .as_chunks_mut::<CN>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<3>().0.iter())
        {
            let (in_x, in_y, in_z) = if HAS_MATRIX {
                let m = self.matrix.mul_vector(Vector3f {
                    v: [src[0], src[1], src[2]],
                });
                (
                    m.v[0].clamp(0.0, 1.0),
                    m.v[1].clamp(0.0, 1.0),
                    m.v[2].clamp(0.0, 1.0),
                )
            } else {
                (src[0], src[1], src[2])
            };
            let linear_x = lut_interp_linear_float(in_x, linearization_0);
            let linear_y = lut_interp_linear_float(in_y, linearization_1);
            let linear_z = lut_interp_linear_float(in_z, linearization_2);

            let clut = fetch(linear_x, linear_y, linear_z);

            let pcs_x = lut_interp_linear_float(clut.v[0], &self.gamma[0]);
            let pcs_y = lut_interp_linear_float(clut.v[1], &self.gamma[1]);
            let pcs_z = lut_interp_linear_float(clut.v[2], &self.gamma[2]);

            if T::FINITE {
                dest[0] = (pcs_x * norm_value).round().max(0.0).min(norm_value).as_();
                dest[1] = (pcs_y * norm_value).round().max(0.0).min(norm_value).as_();
                dest[2] = (pcs_z * norm_value).round().max(0.0).min(norm_value).as_();
            } else {
                dest[0] = pcs_x.as_();
                dest[1] = pcs_y.as_();
                dest[2] = pcs_z.as_();
            }
            if CN == 4 {
                // Opaque by default; the alpha finalizer copies the source alpha when it has one.
                dest[3] = norm_value.as_();
            }
        }
        Ok(())
    }
}

#[cfg(feature = "any_to_any")]
impl<T: Copy + Default + PointeeSizeExpressible + AsPrimitive<f32>> KatanaInitialStage<f32, T>
    for KatanaLut3x3<T>
where
    f32: AsPrimitive<T>,
{
    fn to_pcs(&self, input: &[T]) -> Result<Vec<f32>, CmsError> {
        let l_tbl = Cube::new(&self.clut, self.grid_size as usize, 3)?;

        match self.interpolation_method {
            #[cfg(feature = "options")]
            InterpolationMethod::Tetrahedral => {
                self.to_pcs_impl(input, |x, y, z| l_tbl.tetra_vec3(x, y, z))
            }
            #[cfg(feature = "options")]
            InterpolationMethod::Pyramid => {
                self.to_pcs_impl(input, |x, y, z| l_tbl.pyramid_vec3(x, y, z))
            }
            #[cfg(feature = "options")]
            InterpolationMethod::Prism => {
                self.to_pcs_impl(input, |x, y, z| l_tbl.prism_vec3(x, y, z))
            }
            InterpolationMethod::Linear => {
                self.to_pcs_impl(input, |x, y, z| l_tbl.trilinear_vec3(x, y, z))
            }
        }
    }
}

#[cfg(feature = "any_to_any")]
impl<T: Copy + Default + PointeeSizeExpressible + AsPrimitive<f32>> KatanaFinalStage<f32, T>
    for KatanaLut3x3<T>
where
    f32: AsPrimitive<T>,
{
    fn to_output(&self, src: &mut [f32], dst: &mut [T]) -> Result<(), CmsError> {
        let l_tbl = Cube::new(&self.clut, self.grid_size as usize, 3)?;

        // If PCS is LAB then linear interpolation should be used
        if self.pcs == DataColorSpace::Lab || self.pcs == DataColorSpace::Xyz {
            return self.to_output(src, dst, |x, y, z| l_tbl.trilinear_vec3(x, y, z));
        }

        match self.interpolation_method {
            #[cfg(feature = "options")]
            InterpolationMethod::Tetrahedral => {
                self.to_output(src, dst, |x, y, z| l_tbl.tetra_vec3(x, y, z))
            }
            #[cfg(feature = "options")]
            InterpolationMethod::Pyramid => {
                self.to_output(src, dst, |x, y, z| l_tbl.pyramid_vec3(x, y, z))
            }
            #[cfg(feature = "options")]
            InterpolationMethod::Prism => {
                self.to_output(src, dst, |x, y, z| l_tbl.prism_vec3(x, y, z))
            }
            InterpolationMethod::Linear => {
                self.to_output(src, dst, |x, y, z| l_tbl.trilinear_vec3(x, y, z))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::{LutStore, LutType};

    fn make_test_lut3x3_data() -> LutDataType {
        // Non-symmetric, non-diagonal matrix with both positive and negative off-diagonal terms
        let matrix = Matrix3d {
            v: [[1.2, -0.2, 0.1], [-0.1, 1.1, 0.2], [0.05, -0.15, 1.05]],
        };
        let input_table = LutStore::Store16(vec![0, 65535, 0, 65535, 0, 65535]);
        let output_table = LutStore::Store16(vec![0, 65535, 0, 65535, 0, 65535]);
        let mut clut = Vec::new();
        // 2x2x2 cube mapping (r, g, b) to (r, g, b)
        for r in 0..2 {
            for g in 0..2 {
                for b in 0..2 {
                    clut.push(if r == 1 { 65535 } else { 0 });
                    clut.push(if g == 1 { 65535 } else { 0 });
                    clut.push(if b == 1 { 65535 } else { 0 });
                }
            }
        }
        LutDataType {
            num_input_channels: 3,
            num_output_channels: 3,
            num_clut_grid_points: 2,
            matrix,
            num_input_table_entries: 2,
            num_output_table_entries: 2,
            input_table,
            clut_table: LutStore::Store16(clut),
            output_table,
            lut_type: LutType::Lut16,
        }
    }

    #[test]
    fn test_lut3x3_matrix_application() {
        let lut_data = make_test_lut3x3_data();

        // 1. In-range matrix application and channel mixing
        // M * [0.4, 0.5, 0.6] = [0.44, 0.63, 0.575]
        let stage = stage_lut_3x3(
            &lut_data,
            TransformOptions::default(),
            DataColorSpace::Xyz,
            true,
        )
        .unwrap();
        let src = [0.4f32, 0.5f32, 0.6f32];
        let mut dst = [0.0f32; 3];
        stage.transform(&src, &mut dst).unwrap();
        assert!(
            (dst[0] - 0.44).abs() < 1e-4,
            "Expected ~0.44 but got {}",
            dst[0]
        );
        assert!(
            (dst[1] - 0.63).abs() < 1e-4,
            "Expected ~0.63 but got {}",
            dst[1]
        );
        assert!(
            (dst[2] - 0.575).abs() < 1e-4,
            "Expected ~0.575 but got {}",
            dst[2]
        );

        // 2. Lower clamping to 0.0: M * [0.1, 0.9, 0.1] = [-0.05, 1.00, -0.025] -> [0.0, 1.0, 0.0]
        let src_lower = [0.1f32, 0.9f32, 0.1f32];
        stage.transform(&src_lower, &mut dst).unwrap();
        assert!(
            (dst[0] - 0.0).abs() < 1e-4,
            "Expected 0.0 lower clamp but got {}",
            dst[0]
        );
        assert!(
            (dst[1] - 1.0).abs() < 1e-4,
            "Expected 1.0 but got {}",
            dst[1]
        );
        assert!(
            (dst[2] - 0.0).abs() < 1e-4,
            "Expected 0.0 lower clamp but got {}",
            dst[2]
        );

        // 3. Upper clamping to 1.0: M * [0.9, 0.1, 0.8] = [1.14, 0.18, 0.87] -> [1.0, 0.18, 0.87]
        let src_upper = [0.9f32, 0.1f32, 0.8f32];
        stage.transform(&src_upper, &mut dst).unwrap();
        assert!(
            (dst[0] - 1.0).abs() < 1e-4,
            "Expected 1.0 upper clamp but got {}",
            dst[0]
        );
        assert!(
            (dst[1] - 0.18).abs() < 1e-4,
            "Expected ~0.18 but got {}",
            dst[1]
        );
        assert!(
            (dst[2] - 0.87).abs() < 1e-4,
            "Expected ~0.87 but got {}",
            dst[2]
        );

        // 4. Gating test: matrix NOT applied when pcs == DataColorSpace::Lab
        let stage_lab = stage_lut_3x3(
            &lut_data,
            TransformOptions::default(),
            DataColorSpace::Lab,
            true,
        )
        .unwrap();
        stage_lab.transform(&src, &mut dst).unwrap();
        assert!(
            (dst[0] - 0.4).abs() < 1e-4,
            "Expected 0.4 without matrix but got {}",
            dst[0]
        );
        assert!(
            (dst[1] - 0.5).abs() < 1e-4,
            "Expected 0.5 without matrix but got {}",
            dst[1]
        );
        assert!(
            (dst[2] - 0.6).abs() < 1e-4,
            "Expected 0.6 without matrix but got {}",
            dst[2]
        );

        // 5. Gating test: matrix NOT applied when is_input_pcs == false
        let stage_not_pcs = stage_lut_3x3(
            &lut_data,
            TransformOptions::default(),
            DataColorSpace::Xyz,
            false,
        )
        .unwrap();
        stage_not_pcs.transform(&src, &mut dst).unwrap();
        assert!(
            (dst[0] - 0.4).abs() < 1e-4,
            "Expected 0.4 without matrix but got {}",
            dst[0]
        );
        assert!(
            (dst[1] - 0.5).abs() < 1e-4,
            "Expected 0.5 without matrix but got {}",
            dst[1]
        );
        assert!(
            (dst[2] - 0.6).abs() < 1e-4,
            "Expected 0.6 without matrix but got {}",
            dst[2]
        );
    }

    #[cfg(feature = "any_to_any")]
    #[test]
    fn test_katana_stages_matrix_application() {
        let lut_data = make_test_lut3x3_data();
        let mut src = [0.4f32, 0.5f32, 0.6f32];

        // katana_output_stage_lut_3x3 has is_input_pcs = true -> matrix MUST be applied
        let output_stage = katana_output_stage_lut_3x3::<f32>(
            Layout::Rgb,
            &lut_data,
            TransformOptions::default(),
            DataColorSpace::Xyz,
            8,
        )
        .unwrap();
        let mut dst = [0.0f32; 3];
        output_stage.to_output(&mut src, &mut dst).unwrap();
        assert!(
            (dst[0] - 0.44).abs() < 1e-4,
            "Expected ~0.44 but got {}",
            dst[0]
        );
        assert!(
            (dst[1] - 0.63).abs() < 1e-4,
            "Expected ~0.63 but got {}",
            dst[1]
        );
        assert!(
            (dst[2] - 0.575).abs() < 1e-4,
            "Expected ~0.575 but got {}",
            dst[2]
        );

        // katana_input_stage_lut_3x3 has is_input_pcs = false -> matrix must NOT be applied
        let input_stage = katana_input_stage_lut_3x3::<f32>(
            Layout::Rgb,
            &lut_data,
            TransformOptions::default(),
            DataColorSpace::Xyz,
            false,
            8,
        )
        .unwrap();
        let dst_vec = input_stage.to_pcs(&src).unwrap();
        assert!(
            (dst_vec[0] - 0.4).abs() < 1e-4,
            "Expected 0.4 without matrix but got {}",
            dst_vec[0]
        );
        assert!(
            (dst_vec[1] - 0.5).abs() < 1e-4,
            "Expected 0.5 without matrix but got {}",
            dst_vec[1]
        );
        assert!(
            (dst_vec[2] - 0.6).abs() < 1e-4,
            "Expected 0.6 without matrix but got {}",
            dst_vec[2]
        );
    }

    /// The resampled grid must be the grid that the stage makes node by node.
    #[test]
    fn grid_matches_stage() {
        const SAMPLES: usize = 9;
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as u16
        };
        for grid in [2u8, 5] {
            let g = grid as usize;
            let lut = LutDataType {
                num_input_channels: 3,
                num_output_channels: 3,
                num_clut_grid_points: grid,
                matrix: Matrix3d::IDENTITY,
                num_input_table_entries: 7,
                num_output_table_entries: 5,
                // Input curves are not monotonic.
                input_table: LutStore::Store16((0..3 * 7).map(|_| rnd()).collect()),
                clut_table: LutStore::Store16((0..g * g * g * 3).map(|_| rnd()).collect()),
                output_table: LutStore::Store16((0..3 * 5).map(|_| rnd()).collect()),
                lut_type: LutType::Lut16,
            };
            for interpolation_method in crate::conversions::grid_resampler::all_methods() {
                let options = TransformOptions {
                    interpolation_method,
                    ..Default::default()
                };
                let samples = create_lut3_samples_norm::<SAMPLES>();
                let expected = create_lut3x3(&lut, &samples, options, DataColorSpace::Rgb, false);
                let grid = create_lut3x3_grid::<SAMPLES>(&lut, options, DataColorSpace::Rgb, false);
                let (grid, expected) = (grid.unwrap(), expected.unwrap());
                assert_eq!(grid.len(), expected.len());
                for (i, (a, b)) in grid.iter().zip(expected.iter()).enumerate() {
                    assert!(
                        (a - b).abs() < 1e-4,
                        "{interpolation_method:?}, node value {i}: {a} != {b}"
                    );
                }
            }
        }
    }
}
