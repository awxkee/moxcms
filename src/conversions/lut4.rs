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
use crate::conversions::katana::KatanaInitialStage;
use crate::err::try_vec;
use crate::profile::LutDataType;
use crate::safe_math::{SafeMul, SafePowi};
use crate::trc::{lut_interp_linear_float, lut_interp_linear_float_all};
use crate::{
    CmsError, Hypercube, InterpolationMethod, MalformedSize, PointeeSizeExpressible, Stage,
    TransformOptions, Vector3f,
};
use num_traits::AsPrimitive;
use std::marker::PhantomData;

#[allow(unused)]
#[derive(Default)]
struct Lut4x3 {
    linearization: [Vec<f32>; 4],
    clut: Vec<f32>,
    grid_size: u8,
    output: [Vec<f32>; 3],
    interpolation_method: InterpolationMethod,
}

#[allow(unused)]
#[derive(Default)]
struct KatanaLut4x3<T: Copy + PointeeSizeExpressible + AsPrimitive<f32>> {
    linearization: [Vec<f32>; 4],
    clut: Vec<f32>,
    grid_size: u8,
    output: [Vec<f32>; 3],
    interpolation_method: InterpolationMethod,
    _phantom: PhantomData<T>,
    bit_depth: usize,
}

#[allow(unused)]
impl Lut4x3 {
    fn transform_impl<Fetch: Fn(f32, f32, f32, f32) -> Vector3f>(
        &self,
        src: &[f32],
        dst: &mut [f32],
        fetch: Fetch,
    ) -> Result<(), CmsError> {
        let linearization_0 = &self.linearization[0];
        let linearization_1 = &self.linearization[1];
        let linearization_2 = &self.linearization[2];
        let linearization_3 = &self.linearization[3];
        for (dest, src) in dst
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<4>().0.iter())
        {
            debug_assert!(self.grid_size as i32 >= 1);
            let linear_x = lut_interp_linear_float(src[0], linearization_0);
            let linear_y = lut_interp_linear_float(src[1], linearization_1);
            let linear_z = lut_interp_linear_float(src[2], linearization_2);
            let linear_w = lut_interp_linear_float(src[3], linearization_3);

            let clut = fetch(linear_x, linear_y, linear_z, linear_w);

            let pcs_x = lut_interp_linear_float(clut.v[0], &self.output[0]);
            let pcs_y = lut_interp_linear_float(clut.v[1], &self.output[1]);
            let pcs_z = lut_interp_linear_float(clut.v[2], &self.output[2]);
            dest[0] = pcs_x;
            dest[1] = pcs_y;
            dest[2] = pcs_z;
        }
        Ok(())
    }
}

macro_rules! define_lut4_dispatch {
    ($dispatcher: ident) => {
        impl Stage for $dispatcher {
            fn transform(&self, src: &[f32], dst: &mut [f32]) -> Result<(), CmsError> {
                let l_tbl = Hypercube::new(&self.clut, self.grid_size as usize, 3)?;

                match self.interpolation_method {
                    #[cfg(feature = "options")]
                    InterpolationMethod::Tetrahedral => {
                        self.transform_impl(src, dst, |x, y, z, w| l_tbl.tetra_vec3(x, y, z, w))?;
                    }
                    #[cfg(feature = "options")]
                    InterpolationMethod::Pyramid => {
                        self.transform_impl(src, dst, |x, y, z, w| l_tbl.pyramid_vec3(x, y, z, w))?;
                    }
                    #[cfg(feature = "options")]
                    InterpolationMethod::Prism => {
                        self.transform_impl(src, dst, |x, y, z, w| l_tbl.prism_vec3(x, y, z, w))?
                    }
                    InterpolationMethod::Linear => {
                        self.transform_impl(src, dst, |x, y, z, w| {
                            l_tbl.quadlinear_vec3(x, y, z, w)
                        })?
                    }
                }
                Ok(())
            }
        }
    };
}

#[cfg(feature = "any_to_any")]
impl<T: Copy + PointeeSizeExpressible + AsPrimitive<f32>> KatanaLut4x3<T> {
    fn to_pcs_impl<Fetch: Fn(f32, f32, f32, f32) -> Vector3f>(
        &self,
        input: &[T],
        fetch: Fetch,
    ) -> Result<Vec<f32>, CmsError> {
        if !input.len().is_multiple_of(4) {
            return Err(CmsError::LaneMultipleOfChannels);
        }
        let norm_value = if T::FINITE {
            1.0 / ((1u32 << self.bit_depth) - 1) as f32
        } else {
            1.0
        };
        let mut dst = try_vec![0.; (input.len() / 4) * 3];
        let linearization_0 = &self.linearization[0];
        let linearization_1 = &self.linearization[1];
        let linearization_2 = &self.linearization[2];
        let linearization_3 = &self.linearization[3];
        for (dest, src) in dst
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(input.as_chunks::<4>().0.iter())
        {
            let linear_x = lut_interp_linear_float(src[0].as_() * norm_value, linearization_0);
            let linear_y = lut_interp_linear_float(src[1].as_() * norm_value, linearization_1);
            let linear_z = lut_interp_linear_float(src[2].as_() * norm_value, linearization_2);
            let linear_w = lut_interp_linear_float(src[3].as_() * norm_value, linearization_3);

            let clut = fetch(linear_x, linear_y, linear_z, linear_w);

            let pcs_x = lut_interp_linear_float(clut.v[0], &self.output[0]);
            let pcs_y = lut_interp_linear_float(clut.v[1], &self.output[1]);
            let pcs_z = lut_interp_linear_float(clut.v[2], &self.output[2]);
            dest[0] = pcs_x;
            dest[1] = pcs_y;
            dest[2] = pcs_z;
        }
        Ok(dst)
    }
}

#[cfg(feature = "any_to_any")]
impl<T: Copy + PointeeSizeExpressible + AsPrimitive<f32>> KatanaInitialStage<f32, T>
    for KatanaLut4x3<T>
{
    fn to_pcs(&self, input: &[T]) -> Result<Vec<f32>, CmsError> {
        if !input.len().is_multiple_of(4) {
            return Err(CmsError::LaneMultipleOfChannels);
        }
        let l_tbl = Hypercube::new(&self.clut, self.grid_size as usize, 3)?;

        match self.interpolation_method {
            #[cfg(feature = "options")]
            InterpolationMethod::Tetrahedral => {
                self.to_pcs_impl(input, |x, y, z, w| l_tbl.tetra_vec3(x, y, z, w))
            }
            #[cfg(feature = "options")]
            InterpolationMethod::Pyramid => {
                self.to_pcs_impl(input, |x, y, z, w| l_tbl.pyramid_vec3(x, y, z, w))
            }
            #[cfg(feature = "options")]
            InterpolationMethod::Prism => {
                self.to_pcs_impl(input, |x, y, z, w| l_tbl.prism_vec3(x, y, z, w))
            }
            InterpolationMethod::Linear => {
                self.to_pcs_impl(input, |x, y, z, w| l_tbl.quadlinear_vec3(x, y, z, w))
            }
        }
    }
}

define_lut4_dispatch!(Lut4x3);

fn make_lut_4x3(lut: &LutDataType, options: TransformOptions) -> Result<Lut4x3, CmsError> {
    // There is 4 possible cases:
    // - All curves are non-linear
    // - Linearization curves are non-linear, but gamma is linear
    // - Gamma curves are non-linear, but linearization is linear
    // - All curves linear
    let clut_length: usize = (lut.num_clut_grid_points as usize)
        .safe_powi(lut.num_input_channels as u32)?
        .safe_mul(lut.num_output_channels as usize)?;

    let clut_table = lut.clut_table.to_clut_f32();
    if clut_table.len() != clut_length {
        return Err(CmsError::MalformedClut(MalformedSize {
            size: clut_table.len(),
            expected: clut_length,
        }));
    }

    let linearization_table = lut.input_table.to_clut_f32();

    if linearization_table.len() < lut.num_input_table_entries as usize * 4 {
        return Err(CmsError::MalformedCurveLutTable(MalformedSize {
            size: linearization_table.len(),
            expected: lut.num_input_table_entries as usize * 4,
        }));
    }

    let lin_curve0 = linearization_table[..lut.num_input_table_entries as usize].to_vec();
    let lin_curve1 = linearization_table
        [lut.num_input_table_entries as usize..lut.num_input_table_entries as usize * 2]
        .to_vec();
    let lin_curve2 = linearization_table
        [lut.num_input_table_entries as usize * 2..lut.num_input_table_entries as usize * 3]
        .to_vec();
    let lin_curve3 = linearization_table
        [lut.num_input_table_entries as usize * 3..lut.num_input_table_entries as usize * 4]
        .to_vec();

    let gamma_table = lut.output_table.to_clut_f32();

    if gamma_table.len() < lut.num_output_table_entries as usize * 3 {
        return Err(CmsError::MalformedCurveLutTable(MalformedSize {
            size: gamma_table.len(),
            expected: lut.num_output_table_entries as usize * 3,
        }));
    }

    let gamma_curve0 = gamma_table[..lut.num_output_table_entries as usize].to_vec();
    let gamma_curve1 = gamma_table
        [lut.num_output_table_entries as usize..lut.num_output_table_entries as usize * 2]
        .to_vec();
    let gamma_curve2 = gamma_table
        [lut.num_output_table_entries as usize * 2..lut.num_output_table_entries as usize * 3]
        .to_vec();

    let transform = Lut4x3 {
        linearization: [lin_curve0, lin_curve1, lin_curve2, lin_curve3],
        interpolation_method: options.interpolation_method,
        clut: clut_table,
        grid_size: lut.num_clut_grid_points,
        output: [gamma_curve0, gamma_curve1, gamma_curve2],
    };
    Ok(transform)
}

/// [GridResampler] of a lut8/lut16 table with its curves.
pub(crate) struct Lut4x3GridSampler {
    clut: Vec<f32>,
    grid: GridResampler,
}

impl Lut4x3GridSampler {
    /// None if the grid can't be made by [GridResampler].
    pub(crate) fn new(
        lut: &LutDataType,
        options: TransformOptions,
        samples: usize,
    ) -> Result<Option<Self>, CmsError> {
        let lut = make_lut_4x3(lut, options)?;
        let curves = lut.linearization.iter().chain(lut.output.iter());
        if curves.clone().any(|curve| curve.is_empty()) {
            return Ok(None);
        }
        let size = [lut.grid_size as usize; 4];
        let curve = |axis: usize, values: &mut [f32]| {
            lut_interp_linear_float_all(values, &lut.linearization[axis])
        };
        let grid = GridResampler::new(&size, samples, true, lut.interpolation_method, curve)?;
        Ok(grid.map(|mut grid| {
            grid.set_output_curves(lut.output);
            Self {
                clut: lut.clut,
                grid,
            }
        }))
    }

    /// Fills the plane `k` of the last input, see [GridResampler::plane].
    pub(crate) fn plane(&mut self, k: usize, out: &mut [f32]) -> Result<(), CmsError> {
        self.grid.plane(&self.clut, k, out)
    }
}

pub(crate) fn stage_lut_4x3(
    lut: &LutDataType,
    options: TransformOptions,
) -> Result<Box<dyn Stage>, CmsError> {
    let lut = make_lut_4x3(lut, options)?;
    let transform = Lut4x3 {
        linearization: lut.linearization,
        interpolation_method: lut.interpolation_method,
        clut: lut.clut,
        grid_size: lut.grid_size,
        output: lut.output,
    };
    Ok(Box::new(transform))
}

#[cfg(feature = "any_to_any")]
pub(crate) fn katana_input_stage_lut_4x3<
    T: Copy + PointeeSizeExpressible + AsPrimitive<f32> + Send + Sync,
>(
    lut: &LutDataType,
    options: TransformOptions,
    bit_depth: usize,
) -> Result<Box<dyn KatanaInitialStage<f32, T> + Send + Sync>, CmsError> {
    // There is 4 possible cases:
    // - All curves are non-linear
    // - Linearization curves are non-linear, but gamma is linear
    // - Gamma curves are non-linear, but linearization is linear
    // - All curves linear
    let lut = make_lut_4x3(lut, options)?;

    let transform = KatanaLut4x3::<T> {
        linearization: lut.linearization,
        interpolation_method: lut.interpolation_method,
        clut: lut.clut,
        grid_size: lut.grid_size,
        output: lut.output,
        _phantom: PhantomData,
        bit_depth,
    };
    Ok(Box::new(transform))
}

pub(crate) fn create_lut4_norm_samples<const SAMPLES: usize>() -> Vec<f32> {
    let lut_size: u32 = (4 * SAMPLES * SAMPLES * SAMPLES * SAMPLES) as u32;

    let mut src = Vec::with_capacity(lut_size as usize);

    let recpeq = 1f32 / (SAMPLES - 1) as f32;
    for k in 0..SAMPLES {
        for c in 0..SAMPLES {
            for m in 0..SAMPLES {
                for y in 0..SAMPLES {
                    src.push(c as f32 * recpeq);
                    src.push(m as f32 * recpeq);
                    src.push(y as f32 * recpeq);
                    src.push(k as f32 * recpeq);
                }
            }
        }
    }
    src
}

pub(crate) fn create_lut4<const SAMPLES: usize>(
    lut: &LutDataType,
    options: TransformOptions,
) -> Result<Vec<f32>, CmsError> {
    if lut.num_input_channels != 4 {
        return Err(CmsError::UnsupportedProfileConnection);
    }
    let lut_size: u32 = (4 * SAMPLES * SAMPLES * SAMPLES * SAMPLES) as u32;
    let mut dest = try_vec![0.; (lut_size as usize) / 4 * 3];

    if let Some(mut sampler) = Lut4x3GridSampler::new(lut, options, SAMPLES)? {
        // Planes of the last input follow each other, as in the samples below.
        let planes = dest.chunks_exact_mut(SAMPLES * SAMPLES * SAMPLES * 3);
        for (k, plane) in planes.enumerate() {
            sampler.plane(k, plane)?;
        }
        return Ok(dest);
    }

    let src = create_lut4_norm_samples::<SAMPLES>();
    let lut_stage = stage_lut_4x3(lut, options)?;
    lut_stage.transform(&src, &mut dest)?;
    Ok(dest)
}
/*
impl LutDataType {
    pub(crate) fn eval_lut4_at(&self, src: [f32; 4]) -> Result<[f32; 3], CmsError> {
        if self.num_input_channels != 4 {
            return Err(CmsError::UnsupportedProfileConnection);
        }
        if self.num_output_channels != 3 {
            return Err(CmsError::UnsupportedProfileConnection);
        }
        let lut = self;
        let clut_length: usize = (lut.num_clut_grid_points as usize)
            .safe_powi(lut.num_input_channels as u32)?
            .safe_mul(lut.num_output_channels as usize)?;

        let clut_table = lut.clut_table.to_clut_f32();
        if clut_table.len() != clut_length {
            return Err(CmsError::MalformedClut(MalformedSize {
                size: clut_table.len(),
                expected: clut_length,
            }));
        }

        let linearization_table = lut.input_table.to_clut_f32();

        if linearization_table.len() < lut.num_input_table_entries as usize * 4 {
            return Err(CmsError::MalformedCurveLutTable(MalformedSize {
                size: linearization_table.len(),
                expected: lut.num_input_table_entries as usize * 4,
            }));
        }

        let lin_curve0 = linearization_table[..lut.num_input_table_entries as usize].to_vec();
        let lin_curve1 = linearization_table
            [lut.num_input_table_entries as usize..lut.num_input_table_entries as usize * 2]
            .to_vec();
        let lin_curve2 = linearization_table
            [lut.num_input_table_entries as usize * 2..lut.num_input_table_entries as usize * 3]
            .to_vec();
        let lin_curve3 = linearization_table
            [lut.num_input_table_entries as usize * 3..lut.num_input_table_entries as usize * 4]
            .to_vec();

        let gamma_table = lut.output_table.to_clut_f32();

        if gamma_table.len() < lut.num_output_table_entries as usize * 3 {
            return Err(CmsError::MalformedCurveLutTable(MalformedSize {
                size: gamma_table.len(),
                expected: lut.num_output_table_entries as usize * 3,
            }));
        }

        let gamma_curve0 = gamma_table[..lut.num_output_table_entries as usize].to_vec();
        let gamma_curve1 = gamma_table
            [lut.num_output_table_entries as usize..lut.num_output_table_entries as usize * 2]
            .to_vec();
        let gamma_curve2 = gamma_table
            [lut.num_output_table_entries as usize * 2..lut.num_output_table_entries as usize * 3]
            .to_vec();

        let l_tbl = Hypercube::new(&clut_table, lut.num_clut_grid_points as usize, 3)?;

        let linear_x = lut_interp_linear_float(src[0], &lin_curve0);
        let linear_y = lut_interp_linear_float(src[1], &lin_curve1);
        let linear_z = lut_interp_linear_float(src[2], &lin_curve2);
        let linear_w = lut_interp_linear_float(src[3], &lin_curve3);

        let clut = l_tbl.quadlinear_vec3(linear_x, linear_y, linear_z, linear_w);

        let pcs_x = lut_interp_linear_float(clut.v[0], &gamma_curve0);
        let pcs_y = lut_interp_linear_float(clut.v[1], &gamma_curve1);
        let pcs_z = lut_interp_linear_float(clut.v[2], &gamma_curve2);

        let pcs0 = pcs_x;
        let pcs1 = pcs_y;
        let pcs2 = pcs_z;

        Ok([pcs0, pcs1, pcs2])
    }
}
*/

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Matrix3d;
    use crate::conversions::grid_resampler::all_methods;
    use crate::profile::{LutStore, LutType};

    /// The grid sampler must give the same grid as the stage run on every node.
    #[test]
    fn grid_sampler_matches_stage() {
        const SAMPLES: usize = 9;
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as u16
        };
        for grid in [1u8, 2, 5, 9] {
            let g = grid as usize;
            // Input curves are not monotonic and reach both ends of the table.
            let input_table: Vec<u16> = (0..4 * 7).map(|_| rnd()).collect();
            let lut = LutDataType {
                num_input_channels: 4,
                num_output_channels: 3,
                num_clut_grid_points: grid,
                matrix: Matrix3d::IDENTITY,
                num_input_table_entries: 7,
                num_output_table_entries: 5,
                input_table: LutStore::Store16(input_table),
                clut_table: LutStore::Store16((0..g * g * g * g * 3).map(|_| rnd()).collect()),
                output_table: LutStore::Store16((0..3 * 5).map(|_| rnd()).collect()),
                lut_type: LutType::Lut16,
            };
            for interpolation_method in all_methods() {
                let options = TransformOptions {
                    interpolation_method,
                    ..Default::default()
                };
                let samples = create_lut4_norm_samples::<SAMPLES>();
                let mut expected = vec![0f32; samples.len() / 4 * 3];
                stage_lut_4x3(&lut, options)
                    .unwrap()
                    .transform(&samples, &mut expected)
                    .unwrap();
                assert!(
                    Lut4x3GridSampler::new(&lut, options, SAMPLES)
                        .unwrap()
                        .is_some()
                );
                let grid = create_lut4::<SAMPLES>(&lut, options).unwrap();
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
