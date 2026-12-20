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
#![cfg(feature = "lut")]
//! Sampling of a table of 3 or 4 inputs on a regular grid of inputs.
//!
//! A transform through a table starts from the table of the source profile
//! evaluated at every node of a regular grid. On such a grid the position of
//! a node along an axis depends on that axis only, so everything that belongs
//! to an axis is done once for the axis, not once for a node:
//!
//! - the input curve is evaluated at the samples of the axis ([Axis]);
//! - with linear interpolation the table is resampled an axis at a time
//!   ([resample_axes]), a node of 4 inputs costs about 4 interpolations, not 15;
//! - the other methods interpolate 3 inputs and are linear in the 4th one: the
//!   4th input is resampled first (`without_last_input`), then the method
//!   runs on a table of 3 inputs (`tetrahedral_grid`, `cube_grid`).
//!
//! The output curves of the table, if there are any, are applied to the nodes
//! at the end ([GridResampler::set_output_curves]).
//!
//! The kernels take a [Backend]: [GridResampler::run] picks the one that
//! the processor has.
//!
//! The file follows the same order: [GridResampler], then the linear path, then
//! the other methods.
use crate::backend::{Backend, Generic, Kernel, dispatch};
use crate::err::{MalformedSize, try_vec};
use crate::trc::lut_interp_linear_float_in;
use crate::{CmsError, InterpolationMethod};

/// Evaluates a table of any number of inputs and 3 outputs on a regular grid
/// of inputs.
pub(crate) struct GridResampler {
    /// Size of the table along every axis, the first input is the outermost one.
    grid: Vec<usize>,
    by_planes: bool,
    method: InterpolationMethod,
    /// Size of the table and of one plane of the grid, in values.
    table_len: usize,
    plane_len: usize,
    axes: Vec<Axis>,
    /// Tables that are resampled along some of the axes only.
    scratch: Vec<Vec<f32>>,
    /// Curves of the 3 outputs of the table.
    output_curves: Option<[Vec<f32>; 3]>,
}

impl GridResampler {
    /// `grid` is the size of the table along every axis, the first input is
    /// the outermost one. `samples` is the size of the grid to make. `curve` is
    /// the input curve: it maps the inputs of the given axis, in place, to
    /// the positions in the table, where 1 is the last node. Positions out of the table are
    /// its borders.
    ///
    /// With `by_planes` the grid is made a plane of the last input at a time,
    /// see [Self::plane] and [Self::planes], otherwise at once by [Self::whole].
    ///
    /// None if the grid can't be made here: the table is empty, or the method
    /// is not linear and the table is not one of 3 inputs made at once, or of
    /// 4 inputs made by planes. None as well if the table is so much finer than
    /// the grid that the nodes are faster to interpolate one by one.
    pub(crate) fn new(
        grid: &[usize],
        samples: usize,
        by_planes: bool,
        method: InterpolationMethod,
        curve: impl Fn(usize, &mut [f32]),
    ) -> Result<Option<Self>, CmsError> {
        let n = grid.len();
        if n == 0 || samples < 2 || grid.contains(&0) {
            return Ok(None);
        }
        let linear = matches!(method, InterpolationMethod::Linear);
        let three_inputs = (n == 3 && !by_planes) || (n == 4 && by_planes);
        if !linear && !(three_inputs && grid.iter().all(|&size| size <= u8::MAX as usize)) {
            return Ok(None);
        }

        let (Some(table_len), Some(plane_len)) =
            (len(grid.iter().copied()), len((1..n).map(|_| samples)))
        else {
            return Ok(None);
        };
        if plane_len.checked_mul(samples).is_none() {
            return Ok(None);
        }

        // Resampling an axis reads the table along all the axes before it,
        // whatever the grid to make is: for a table much finer than the grid
        // it is more interpolations than the nodes take one by one, and slower.
        let (mut resampling, mut made) = (0f64, 1f64);
        for i in (0..n).rev() {
            made *= samples as f64;
            resampling += made * grid[..i].iter().map(|&size| size as f64).product::<f64>();
        }
        let by_node = ((1u64 << n.min(32)) - 1) as f64 * made;
        if resampling > by_node {
            return Ok(None);
        }

        let step = 1f32 / (samples - 1) as f32;
        let axes = grid.iter().enumerate().map(|(axis, &size)| {
            let mut positions: Vec<f32> = (0..samples).map(|j| j as f32 * step).collect();
            curve(axis, &mut positions);
            // Not a number is the first node.
            for at in positions.iter_mut() {
                *at = at.max(0.).min(1.);
            }
            let nodes = positions.iter().map(|&at| Node::new(at, size)).collect();
            Axis { positions, nodes }
        });
        let axes: Vec<Axis> = axes.collect();

        // The axes are resampled from the last one: the result of the axis `i`
        // has the size of the table along the axes before it. The first axis
        // is resampled into the output. If the method is not linear, only
        // the 4th axis is resampled.
        let mut scratch = Vec::new();
        for i in if linear { 1..n } else { 3..n } {
            let size = len(grid.iter().enumerate().map(|(j, &size)| match j {
                j if j < i => size,
                j if j == n - 1 && by_planes => 1,
                _ => samples,
            }));
            let Some(size) = size else {
                return Ok(None);
            };
            scratch.push(try_vec![0f32; size]);
        }

        Ok(Some(Self {
            grid: grid.to_vec(),
            by_planes,
            method,
            table_len,
            plane_len,
            axes,
            scratch,
            output_curves: None,
        }))
    }

    /// Sets the curves that follow the table: every output of a node goes
    /// through its curve by linear interpolation. The curves must not be empty.
    pub(crate) fn set_output_curves(&mut self, curves: [Vec<f32>; 3]) {
        self.output_curves = Some(curves);
    }

    /// Fills the whole grid, as many nodes as there are in a grid of `samples` nodes an axis, of 3 values, the first input is
    /// the outermost one.
    pub(crate) fn whole(&mut self, clut: &[f32], out: &mut [f32]) -> Result<(), CmsError> {
        self.run(clut, None, out)
    }

    /// Fills the plane `k` of the last input, the first input is the outermost one.
    pub(crate) fn plane(
        &mut self,
        clut: &[f32],
        k: usize,
        out: &mut [f32],
    ) -> Result<(), CmsError> {
        self.run(clut, Some(k), out)
    }

    /// Fills the whole grid a plane after a plane: the last input is the outermost one.
    pub(crate) fn planes(&mut self, clut: &[f32], out: &mut [f32]) -> Result<(), CmsError> {
        if out.len() != self.plane_len * self.axes[self.axes.len() - 1].nodes.len() {
            return Err(CmsError::LaneSizeMismatch);
        }
        for (k, out) in out.chunks_exact_mut(self.plane_len).enumerate() {
            self.run(clut, Some(k), out)?;
        }
        Ok(())
    }

    /// Fills the plane `k` of the last input, or all of them if there is no `k`.
    fn run(&mut self, clut: &[f32], k: Option<usize>, out: &mut [f32]) -> Result<(), CmsError> {
        struct Run<'a>(
            &'a mut GridResampler,
            &'a [f32],
            Option<usize>,
            &'a mut [f32],
        );
        impl Kernel for Run<'_> {
            type Output = Result<(), CmsError>;
            #[inline(always)]
            fn run(self, backend: impl Backend) -> Self::Output {
                self.0.run_with(backend, self.1, self.2, self.3)
            }
        }
        dispatch(Run(self, clut, k, out))
    }

    #[inline(always)]
    fn run_with(
        &mut self,
        backend: impl Backend,
        clut: &[f32],
        k: Option<usize>,
        out: &mut [f32],
    ) -> Result<(), CmsError> {
        let Self {
            grid,
            axes,
            scratch,
            ..
        } = self;
        // Samples of the last axis to make.
        let last = match k {
            Some(k) if self.by_planes => axes[axes.len() - 1].nodes.get(k..=k),
            None if !self.by_planes => Some(&axes[axes.len() - 1].nodes[..]),
            _ => None,
        }
        .ok_or(CmsError::LaneSizeMismatch)?;
        if clut.len() != self.table_len {
            return Err(CmsError::MalformedClut(MalformedSize {
                size: clut.len(),
                expected: self.table_len,
            }));
        }
        if out.len() != self.plane_len * last.len() {
            return Err(CmsError::LaneSizeMismatch);
        }

        // Sizes and positions of the first 3 inputs, for the methods of the cube.
        #[cfg(feature = "options")]
        let (size, at) = (
            [0, 1, 2].map(|i| grid.get(i).map_or(0, |&size| size as u8)),
            [0, 1, 2].map(|i| axes.get(i).map_or(&[][..], |axis| &axis.positions[..])),
        );
        match self.method {
            InterpolationMethod::Linear => {
                resample_axes(backend, clut, grid, axes, last, scratch, out)
            }
            #[cfg(feature = "options")]
            InterpolationMethod::Tetrahedral => {
                let table = without_last_input(backend, clut, grid, last, scratch);
                tetrahedral_grid(backend, table, grid, axes, out);
            }
            #[cfg(feature = "options")]
            InterpolationMethod::Pyramid => {
                let table = without_last_input(backend, clut, grid, last, scratch);
                cube_grid(table, size, at, out, |cube, x, y, z| {
                    cube.pyramid_vec3(x, y, z)
                })?;
            }
            #[cfg(feature = "options")]
            InterpolationMethod::Prism => {
                let table = without_last_input(backend, clut, grid, last, scratch);
                cube_grid(table, size, at, out, |cube, x, y, z| {
                    cube.prism_vec3(x, y, z)
                })?;
            }
        }

        if let Some(curves) = &self.output_curves {
            for node in out.as_chunks_mut::<3>().0 {
                for (value, curve) in node.iter_mut().zip(curves) {
                    *value = lut_interp_linear_float_in(backend, *value, curve);
                }
            }
        }
        Ok(())
    }
}

/// Samples of the grid along one axis.
struct Axis {
    /// Values of the input curve at the samples: positions in the table, where
    /// 1 is the last node.
    #[cfg_attr(not(feature = "options"), allow(dead_code))]
    positions: Vec<f32>,
    /// The same positions between the nodes of the table.
    nodes: Vec<Node>,
}

/// Position of a sample between two nodes of the table along one axis.
#[derive(Clone, Copy)]
struct Node {
    lo: usize,
    hi: usize,
    /// Weight of `hi`.
    w: f32,
}

impl Node {
    /// `at` is the position in the table of `size` nodes, from 0 to 1, where 1
    /// is the last node.
    fn new(at: f32, size: usize) -> Self {
        let scale = (size - 1) as f32;
        let v = at * scale;
        let (lo, hi) = (Generic.floor(v).min(scale), Generic.ceil(v).min(scale));
        Self {
            lo: lo as usize,
            hi: hi as usize,
            w: if hi > lo { v - lo } else { 0. },
        }
    }
}

/// Number of values in a grid of the given sizes, 3 values a node.
fn len(sizes: impl Iterator<Item = usize>) -> Option<usize> {
    let mut sizes = sizes;
    sizes.try_fold(3usize, |len, size| len.checked_mul(size))
}

// Linear interpolation.

/// Resamples the table along every axis, from the last one to the first one.
/// `last` are the samples of the last axis to make.
#[inline(always)]
fn resample_axes(
    backend: impl Backend,
    clut: &[f32],
    grid: &[usize],
    axes: &[Axis],
    last: &[Node],
    scratch: &mut [Vec<f32>],
    out: &mut [f32],
) {
    // Values that follow one node of the axis: 3 outputs of every sample of
    // the axes after it.
    let mut inner = 3;
    let n = axes.len();
    for i in (0..n).rev() {
        let nodes = if i == n - 1 { last } else { &axes[i].nodes };
        let (resampled, next) = scratch.split_at_mut(i);
        let src = match next.first() {
            Some(src) => src.as_slice(),
            None => clut,
        };
        let dst = match resampled.last_mut() {
            Some(dst) => dst.as_mut_slice(),
            None => &mut *out,
        };
        resample_axis(backend, src, dst, grid[i], inner, nodes);
        inner *= nodes.len();
    }
}

/// Resamples one axis of a table at `nodes`: `src` is made of blocks of `n` elements,
/// `inner` values each, every block becomes `nodes.len()` elements in `dst`.
#[inline(always)]
fn resample_axis(
    backend: impl Backend,
    src: &[f32],
    dst: &mut [f32],
    n: usize,
    inner: usize,
    nodes: &[Node],
) {
    let blocks = src.chunks_exact(n * inner);
    for (src, dst) in blocks.zip(dst.chunks_exact_mut(nodes.len() * inner)) {
        for (dst, node) in dst.chunks_exact_mut(inner).zip(nodes) {
            let lo = &src[node.lo * inner..][..inner];
            let hi = &src[node.hi * inner..][..inner];
            for ((dst, &a), &b) in dst.iter_mut().zip(lo).zip(hi) {
                *dst = backend.mla(backend.neg_mla(a, a, node.w), b, node.w);
            }
        }
    }
}

// The other methods: they interpolate 3 inputs.

/// The table of the first 3 inputs. Every method is linear in the 4th input,
/// so a table of 4 inputs is resampled at the plane to make first: `last`.
#[cfg(feature = "options")]
#[inline(always)]
fn without_last_input<'a>(
    backend: impl Backend,
    clut: &'a [f32],
    grid: &[usize],
    last: &[Node],
    scratch: &'a mut [Vec<f32>],
) -> &'a [f32] {
    match scratch.first_mut() {
        Some(table) => {
            resample_axis(backend, clut, table, grid[grid.len() - 1], 3, last);
            table
        }
        None => clut,
    }
}

/// Tetrahedral interpolation of a table of 3 inputs at every node of the grid.
///
/// This is [crate::Cube::tetra_vec3] that takes the nodes of the table and
/// the weights from the axes.
#[cfg(feature = "options")]
#[inline(always)]
fn tetrahedral_grid(
    backend: impl Backend,
    table: &[f32],
    grid: &[usize],
    axes: &[Axis],
    out: &mut [f32],
) {
    use crate::Vector3f;
    let table = table.as_chunks::<3>().0;
    let at = |node: usize| Vector3f { v: table[node] };
    // `acc + c * w` of every output.
    let mla = |acc: Vector3f, c: Vector3f, w: f32| Vector3f {
        v: [0, 1, 2].map(|i| backend.mla(acc.v[i], c.v[i], w)),
    };
    // Steps of the first two axes, in nodes: the last axis is the innermost one.
    let (y_step, x_step) = (grid[2], grid[1] * grid[2]);
    let mut out = out.as_chunks_mut::<3>().0.iter_mut();
    for x in &axes[0].nodes {
        let (x, x_n, rx) = (x.lo * x_step, x.hi * x_step, x.w);
        for y in &axes[1].nodes {
            let (y, y_n, ry) = (y.lo * y_step, y.hi * y_step, y.w);
            for (z, out) in axes[2].nodes.iter().zip(&mut out) {
                let (z, z_n, rz) = (z.lo, z.hi, z.w);
                let c0 = at(x + y + z);
                let (c1, c2, c3);
                if rx >= ry {
                    if ry >= rz {
                        //rx >= ry && ry >= rz
                        c1 = at(x_n + y + z) - c0;
                        c2 = at(x_n + y_n + z) - at(x_n + y + z);
                        c3 = at(x_n + y_n + z_n) - at(x_n + y_n + z);
                    } else if rx >= rz {
                        //rx >= rz && rz >= ry
                        c1 = at(x_n + y + z) - c0;
                        c2 = at(x_n + y_n + z_n) - at(x_n + y + z_n);
                        c3 = at(x_n + y + z_n) - at(x_n + y + z);
                    } else {
                        //rz > rx && rx >= ry
                        c1 = at(x_n + y + z_n) - at(x + y + z_n);
                        c2 = at(x_n + y_n + z_n) - at(x_n + y + z_n);
                        c3 = at(x + y + z_n) - c0;
                    }
                } else if rx >= rz {
                    //ry > rx && rx >= rz
                    c1 = at(x_n + y_n + z) - at(x + y_n + z);
                    c2 = at(x + y_n + z) - c0;
                    c3 = at(x_n + y_n + z_n) - at(x_n + y_n + z);
                } else if ry >= rz {
                    //ry >= rz && rz > rx
                    c1 = at(x_n + y_n + z_n) - at(x + y_n + z_n);
                    c2 = at(x + y_n + z) - c0;
                    c3 = at(x + y_n + z_n) - at(x + y_n + z);
                } else {
                    //rz > ry && ry > rx
                    c1 = at(x_n + y_n + z_n) - at(x + y_n + z_n);
                    c2 = at(x + y_n + z_n) - at(x + y + z_n);
                    c3 = at(x + y + z_n) - c0;
                }
                *out = mla(mla(mla(c0, c1, rx), c2, ry), c3, rz).v;
            }
        }
    }
}

/// Interpolation of a table of 3 inputs at every node of the grid by a method
/// of [crate::Cube]: `fetch`. `at` are the positions of the samples of the 3 axes.
///
/// It is not inlined: the methods are large, and there is one copy of every
/// method for all the backends and numbers of inputs.
#[cfg(feature = "options")]
#[inline(never)]
fn cube_grid(
    table: &[f32],
    grid: [u8; 3],
    at: [&[f32]; 3],
    out: &mut [f32],
    fetch: impl Fn(&crate::Cube, f32, f32, f32) -> crate::Vector3f,
) -> Result<(), CmsError> {
    let cube = crate::Cube::new_cube(table, grid, 3)?;
    let mut out = out.as_chunks_mut::<3>().0.iter_mut();
    for &x in at[0] {
        for &y in at[1] {
            for (&z, out) in at[2].iter().zip(&mut out) {
                *out = fetch(&cube, x, y, z).v;
            }
        }
    }
    Ok(())
}

/// Every interpolation method of this build.
#[cfg(test)]
pub(crate) fn all_methods() -> Vec<InterpolationMethod> {
    vec![
        InterpolationMethod::Linear,
        #[cfg(feature = "options")]
        InterpolationMethod::Tetrahedral,
        #[cfg(feature = "options")]
        InterpolationMethod::Pyramid,
        #[cfg(feature = "options")]
        InterpolationMethod::Prism,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cube, Hypercube};
    use InterpolationMethod::Linear;

    /// The curve of an axis for [GridResampler::new].
    fn each(curve: impl Fn(usize, f32) -> f32) -> impl Fn(usize, &mut [f32]) {
        move |axis, values| values.iter_mut().for_each(|x| *x = curve(axis, *x))
    }

    fn table(len: usize) -> Vec<f32> {
        let mut seed = 0x9E3779B97F4A7C15u64;
        (0..len)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 40) as f32 / (1u64 << 24) as f32
            })
            .collect()
    }

    /// Not monotonic and out of range on purpose.
    fn curve(axis: usize, x: f32) -> f32 {
        (x * (2.5 + axis as f32)).sin() * 0.7 + 0.45
    }

    /// A table that takes more interpolations to resample than its nodes take
    /// one by one is not resampled.
    #[test]
    fn much_finer_tables_are_not_resampled() {
        let made = |grid: &[usize], samples, by_planes| {
            let resampler = GridResampler::new(grid, samples, by_planes, Linear, |_, _| {});
            resampler.unwrap().is_some()
        };
        assert!(made(&[17; 4], 17, true));
        assert!(made(&[33; 4], 17, true));
        assert!(!made(&[35; 4], 17, true));
        assert!(made(&[65; 3], 33, false));
        assert!(!made(&[255; 3], 33, false));
    }

    /// The grid of a table of 3 inputs is the table interpolated at every node.
    #[test]
    fn grid_of_3_inputs_matches_cube() {
        const S: usize = 7;
        let grid = [2usize, 5, 3];
        let clut = table(grid.iter().product::<usize>() * 3);
        let cube = Cube::new_cube(&clut, grid.map(|g| g as u8), 3).unwrap();
        for method in all_methods() {
            let mut out = vec![0f32; S * S * S * 3];
            let mut resampler = GridResampler::new(&grid, S, false, method, each(curve));
            let resampler = resampler.as_mut().unwrap().as_mut().unwrap();
            resampler.whole(&clut, &mut out).unwrap();
            for (i, node) in out.as_chunks::<3>().0.iter().enumerate() {
                // Positions out of the table are its borders.
                let at =
                    |j: usize, axis: usize| curve(axis, j as f32 / (S - 1) as f32).max(0.).min(1.);
                let (x, y, z) = (at(i / (S * S), 0), at(i / S % S, 1), at(i % S, 2));
                let v = match method {
                    Linear => cube.trilinear_vec3(x, y, z),
                    #[cfg(feature = "options")]
                    InterpolationMethod::Tetrahedral => cube.tetra_vec3(x, y, z),
                    #[cfg(feature = "options")]
                    InterpolationMethod::Pyramid => cube.pyramid_vec3(x, y, z),
                    #[cfg(feature = "options")]
                    InterpolationMethod::Prism => cube.prism_vec3(x, y, z),
                };
                for (a, b) in node.iter().zip(v.v) {
                    assert!((a - b).abs() < 1e-5, "{method:?}, node {i}: {a} != {b}");
                }
            }
        }
    }

    /// The same for 4 inputs, made by planes: the last input is the outermost one.
    #[test]
    fn grid_of_4_inputs_matches_hypercube() {
        const S: usize = 5;
        let grid = [3usize, 2, 4, 5];
        let clut = table(grid.iter().product::<usize>() * 3);
        let cube = Hypercube::new_hypercube(&clut, grid.map(|g| g as u8), 3).unwrap();
        for method in all_methods() {
            let mut out = vec![0f32; S * S * S * S * 3];
            let mut resampler = GridResampler::new(&grid, S, true, method, each(curve));
            let resampler = resampler.as_mut().unwrap().as_mut().unwrap();
            resampler.planes(&clut, &mut out).unwrap();
            for (i, node) in out.as_chunks::<3>().0.iter().enumerate() {
                // Positions out of the table are its borders.
                let at =
                    |j: usize, axis: usize| curve(axis, j as f32 / (S - 1) as f32).max(0.).min(1.);
                let (x, y) = (at(i / (S * S) % S, 0), at(i / S % S, 1));
                let (z, w) = (at(i % S, 2), at(i / (S * S * S), 3));
                let v = match method {
                    Linear => cube.quadlinear_vec3(x, y, z, w),
                    #[cfg(feature = "options")]
                    InterpolationMethod::Tetrahedral => cube.tetra_vec3(x, y, z, w),
                    #[cfg(feature = "options")]
                    InterpolationMethod::Pyramid => cube.pyramid_vec3(x, y, z, w),
                    #[cfg(feature = "options")]
                    InterpolationMethod::Prism => cube.prism_vec3(x, y, z, w),
                };
                for (a, b) in node.iter().zip(v.v) {
                    assert!((a - b).abs() < 1e-5, "{method:?}, node {i}: {a} != {b}");
                }
            }
        }
    }

    #[test]
    fn resampler_refuses_wrong_sizes() {
        let clut = table(2 * 2 * 2 * 3);
        let new = |grid: [usize; 3], samples, by_planes, method| {
            GridResampler::new(&grid, samples, by_planes, method, |_, _| {}).unwrap()
        };
        let mut whole = new([2; 3], 3, false, Linear).unwrap();
        assert!(whole.whole(&clut[3..], &mut [0.; 81]).is_err());
        assert!(whole.whole(&clut, &mut [0.; 78]).is_err());
        assert!(whole.plane(&clut, 0, &mut [0.; 27]).is_err());
        let mut planes = new([2; 3], 3, true, Linear).unwrap();
        assert!(planes.planes(&clut, &mut [0.; 54]).is_err());
        assert!(planes.plane(&clut, 3, &mut [0.; 27]).is_err());
        assert!(planes.planes(&clut, &mut [0.; 81]).is_ok());
        assert!(new([2, 0, 2], 3, false, Linear).is_none());
        assert!(new([2; 3], 1, false, Linear).is_none());
        // The other methods take 3 inputs at once, or 4 inputs by planes.
        for method in all_methods().into_iter().skip(1) {
            assert!(new([2; 3], 3, false, method).is_some());
            assert!(new([2; 3], 3, true, method).is_none());
            assert!(new([2, 256, 2], 3, false, method).is_none());
            let four = |by_planes| GridResampler::new(&[2; 4], 3, by_planes, method, |_, _| {});
            assert!(four(true).unwrap().is_some());
            assert!(four(false).unwrap().is_none());
        }
    }

    /// Curves that are not numbers stay inside the table.
    #[test]
    fn resampler_survives_broken_curves() {
        let clut = table(2 * 2 * 2 * 3);
        for method in all_methods() {
            let curve = |axis: usize, _| [f32::NAN, f32::INFINITY, -1.][axis];
            let mut broken = GridResampler::new(&[2; 3], 3, false, method, each(curve));
            let mut out = [0f32; 81];
            let broken = broken.as_mut().unwrap().as_mut().unwrap();
            broken.whole(&clut, &mut out).unwrap();
            assert!(out.iter().all(|v| v.is_finite()), "{method:?}");
        }
    }
}
