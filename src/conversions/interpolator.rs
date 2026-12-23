/*
 * // Copyright (c) Radzivon Bartoshyk 2/2025. All rights reserved.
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
#![allow(dead_code)]
use crate::conversions::lut_transforms::LUT_SAMPLING;
#[cfg(feature = "options")]
use crate::helpers::boxed_array;
use crate::math::{FusedMultiplyAdd, FusedMultiplyNegAdd};
use crate::mlaf::fmla;
use crate::{Vector3f, Vector4f};
use num_traits::AsPrimitive;
use std::ops::{Add, Mul, Sub};

pub(crate) struct Tetrahedral<const GRID_SIZE: usize> {}

#[cfg(feature = "options")]
pub(crate) struct Pyramidal<const GRID_SIZE: usize> {}

#[cfg(feature = "options")]
pub(crate) struct Prismatic<const GRID_SIZE: usize> {}

pub(crate) struct Trilinear<const GRID_SIZE: usize> {}

#[derive(Debug, Copy, Clone, Default)]
pub(crate) struct BarycentricWeight<V> {
    pub x: i32,
    pub x_n: i32,
    pub w: V,
}

/// Do the three barycentric-weight lookups + nine field extractions that open
/// every SIMD `interpolate` method. One call replaces thirteen lines of
/// per-method boilerplate, so the lookup pattern lives in exactly one place.
///
/// `U: AsPrimitive<usize>` widens the caller's narrow index type (`u8` for
/// `BINS = 256`, `u16` for larger tables) to `usize` at the array index.
/// With `lut: &[_; BINS]` compile-time-sized and the index clamped to
/// `BINS - 1` (free for 256 and 65536 entries), LLVM drops the bounds check
/// — no `assert_unchecked`, no `unsafe`.
/// `#[inline(always)]` flattens the call so there is no runtime cost over a
/// hand-written lookup.
///
/// Returned tuple layout: `(x, y, z, x_n, y_n, z_n, w_r, w_g, w_b)` — three
/// floor indices, three ceil indices, three weight fractions. Callers
/// destructure with a `let` pattern, naming the weight bindings however
/// their interpolator prefers (`rx/ry/rz` for Tetrahedral, `dr/dg/db` for
/// the others).
#[inline(always)]
pub(crate) fn load_bary_weights<V: Copy, U: AsPrimitive<usize>, const BINS: usize>(
    lut: &[BarycentricWeight<V>; BINS],
    in_r: U,
    in_g: U,
    in_b: U,
) -> (i32, i32, i32, i32, i32, i32, V, V, V) {
    let lut_r = lut[in_r.as_().min(BINS - 1)];
    let lut_g = lut[in_g.as_().min(BINS - 1)];
    let lut_b = lut[in_b.as_().min(BINS - 1)];
    (
        lut_r.x, lut_g.x, lut_b.x, lut_r.x_n, lut_g.x_n, lut_b.x_n, lut_r.w, lut_g.w, lut_b.w,
    )
}

/// Compact interpolation weight for SIMD LUT executors: the lower grid node and the fraction.
///
/// The upper node is always `x + 1`. At the grid edge, where there is no upper node,
/// the fraction is zero so whatever is read there never contributes to the result;
/// LUT carries [lut_edge_padding] entries to keep such reads in bounds.
#[allow(dead_code)]
pub(crate) trait PackedWeight: Copy + Default {
    type W: Copy;
    fn pack(weight: BarycentricWeight<Self::W>) -> Self;
    fn unpack(self) -> (u32, Self::W);
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
#[allow(dead_code)]
pub(crate) struct PackedWeightF32 {
    x: u32,
    w: f32,
}

/// `x << 16 | w`, single load per channel.
#[repr(transparent)]
#[derive(Copy, Clone, Default)]
#[allow(dead_code)]
pub(crate) struct PackedWeightQ0_15(u32);

impl PackedWeight for PackedWeightF32 {
    type W = f32;
    #[inline]
    fn pack(weight: BarycentricWeight<f32>) -> Self {
        Self {
            x: weight.x as u32,
            // Never negative, the negative zero included: [tetra_sort_f32]
            // may order weights by their bits.
            w: if weight.x_n != weight.x && weight.w > 0. {
                weight.w
            } else {
                0.
            },
        }
    }
    #[inline(always)]
    fn unpack(self) -> (u32, f32) {
        (self.x, self.w)
    }
}

impl PackedWeight for PackedWeightQ0_15 {
    type W = i16;
    #[inline]
    fn pack(weight: BarycentricWeight<i16>) -> Self {
        let w = if weight.x_n == weight.x { 0 } else { weight.w };
        Self(((weight.x as u32) << 16) | (w as u16 as u32))
    }
    #[inline(always)]
    fn unpack(self) -> (u32, i16) {
        (self.0 >> 16, self.0 as i16)
    }
}

/// Amount of entries that must follow the last LUT node: interpolators read
/// up to `(x + 1, y + 1, z + 1)` and its `z` neighbor without checking for the grid edge.
#[allow(dead_code)]
pub(crate) const fn lut_edge_padding<const GRID_SIZE: usize>() -> usize {
    GRID_SIZE * GRID_SIZE + GRID_SIZE + 2
}

/// Packs weights and ensures that interpolator never goes out of bounds.
///
/// `cubes` is count of 3D grids in the LUT.
#[allow(dead_code)]
pub(crate) fn pack_weights<P: PackedWeight, const GRID_SIZE: usize, const BINS: usize>(
    weights: &[BarycentricWeight<P::W>; BINS],
    lut_len: usize,
    cubes: usize,
) -> Box<[P; BINS]> {
    for weight in weights.iter() {
        assert!(weight.x >= 0 && (weight.x as usize) < GRID_SIZE && GRID_SIZE < 65536);
        assert!(weight.x_n == weight.x + 1 || weight.x_n == weight.x);
    }
    let cube_size = GRID_SIZE * GRID_SIZE * GRID_SIZE;
    assert!(cubes > 0 && lut_len >= cube_size * cubes + lut_edge_padding::<GRID_SIZE>());
    let packed = weights.iter().map(|&x| P::pack(x)).collect::<Box<[P]>>();
    match packed.try_into() {
        Ok(v) => v,
        Err(_) => unreachable!(),
    }
}

/// Number of entries a grid node takes in the K-inner layout of a 4D LUT,
/// see [collect_k_inner].
#[allow(dead_code)]
#[inline(always)]
pub(crate) const fn k_inner_stride<const GRID_SIZE: usize>() -> usize {
    GRID_SIZE + 1
}

/// Lays a 4D grid out with the last input (K) as the innermost axis.
///
/// Entry of the node `n = (x * G + y) * G + z` at the plane `k` is at `n * (G + 1) + k`,
/// so both K planes of any node are adjacent in memory and are read at once.
/// Each node carries a copy of its last plane, therefore `k + 1` is always readable,
/// and the grid is followed by [lut_edge_padding] zero nodes, so `x + 1`, `y + 1`, `z + 1`
/// are readable as well.
#[allow(dead_code)]
pub(crate) fn collect_k_inner<E: Copy + Default, const GRID_SIZE: usize>(
    lut: crate::conversions::lut_transforms::Grid4x3<'_>,
    map: impl Fn(&[f32; 3]) -> E,
) -> Result<Vec<E>, crate::CmsError> {
    use crate::conversions::lut_transforms::Grid4x3;
    let cube = GRID_SIZE * GRID_SIZE * GRID_SIZE;
    let stride = k_inner_stride::<GRID_SIZE>();
    let len = (cube + lut_edge_padding::<GRID_SIZE>()) * stride;
    let mut out: Vec<E> = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| crate::CmsError::OutOfMemory(len))?;
    out.resize(len, E::default());
    match lut {
        Grid4x3::Whole(lut) => {
            if lut.len() != cube * GRID_SIZE * 3 {
                return Err(crate::CmsError::LaneSizeMismatch);
            }
            for (k, plane) in lut.chunks_exact(cube * 3).enumerate() {
                for (dst, src) in out.chunks_exact_mut(stride).zip(plane.as_chunks::<3>().0) {
                    dst[k] = map(src);
                }
            }
        }
        Grid4x3::Planes {
            planes,
            plane,
            mut fill,
        } => {
            if planes != GRID_SIZE || plane != cube {
                return Err(crate::CmsError::LaneSizeMismatch);
            }
            let mut part: Vec<f32> = Vec::new();
            part.try_reserve_exact(cube * 3)
                .map_err(|_| crate::CmsError::OutOfMemory(cube * 3))?;
            part.resize(cube * 3, 0f32);
            for k in 0..GRID_SIZE {
                fill(k, &mut part)?;
                for (dst, src) in out.chunks_exact_mut(stride).zip(part.as_chunks::<3>().0) {
                    dst[k] = map(src);
                }
            }
        }
    }
    for node in out.chunks_exact_mut(stride).take(cube) {
        node[GRID_SIZE] = node[GRID_SIZE - 1];
    }
    Ok(out)
}

/// A node of 3 values that are rounded already, see
/// [crate::backend::scale_and_round], as 4 lanes of `i16`.
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn node_i16(node: &[f32; 3]) -> [i16; 4] {
    [node[0] as i16, node[1] as i16, node[2] as i16, 0]
}

/// Checks that LUT is as long as [collect_k_inner] makes it, the hot loops rely on it.
#[allow(dead_code)]
pub(crate) fn assert_k_inner_lut<const GRID_SIZE: usize>(lut_len: usize) {
    let cube = GRID_SIZE * GRID_SIZE * GRID_SIZE;
    // offsets in the hot loops are `u32`
    assert!(
        GRID_SIZE >= 2
            && lut_len < u32::MAX as usize
            && lut_len == (cube + lut_edge_padding::<GRID_SIZE>()) * k_inner_stride::<GRID_SIZE>()
    );
}

/// Packs float weights for the given interpolation method.
///
/// Pyramid picks its apex by strict comparison of the weights, so the rounding residue the
/// weight has at the last grid node must be preserved to keep the selection unchanged; its
/// kernels clamp the strides at the edge, therefore a non-zero weight there is harmless.
/// The other methods read `x + 1` unconditionally and need the weight to be exactly zero.
#[allow(dead_code)]
pub(crate) fn pack_weights_f32<const GRID_SIZE: usize, const BINS: usize>(
    weights: &[BarycentricWeight<f32>; BINS],
    lut_len: usize,
    cubes: usize,
    method: crate::transform::InterpolationMethod,
) -> Box<[PackedWeightF32; BINS]> {
    #[allow(unused_mut)]
    let mut packed = pack_weights::<PackedWeightF32, GRID_SIZE, BINS>(weights, lut_len, cubes);
    #[cfg(feature = "options")]
    if method == crate::transform::InterpolationMethod::Pyramid {
        for (dst, src) in packed.iter_mut().zip(weights.iter()) {
            dst.w = src.w;
        }
    }
    #[cfg(not(feature = "options"))]
    let _ = method;
    packed
}

/// Does the three weight lookups that open every SIMD `interpolate` method:
/// three floor indices, three ceil indices, three weight fractions.
#[inline(always)]
#[allow(clippy::type_complexity)]
#[allow(dead_code)]
pub(crate) fn load_packed_weights<P: PackedWeight, U: AsPrimitive<usize>, const BINS: usize>(
    lut: &[P; BINS],
    in_r: U,
    in_g: U,
    in_b: U,
) -> (i32, i32, i32, i32, i32, i32, P::W, P::W, P::W) {
    let (x, rx) = lut[in_r.as_().min(BINS - 1)].unpack();
    let (y, ry) = lut[in_g.as_().min(BINS - 1)].unpack();
    let (z, rz) = lut[in_b.as_().min(BINS - 1)].unpack();
    let (x, y, z) = (x as i32, y as i32, z as i32);
    (x, y, z, x + 1, y + 1, z + 1, rx, ry, rz)
}

/// Flat offset of the cell origin and per-axis strides to the next grid node.
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn tetra_offsets<const GRID_SIZE: usize>(
    x: i32,
    y: i32,
    z: i32,
) -> (u32, u32, u32, u32) {
    let g = GRID_SIZE as u32;
    let base = x as u32 * (g * g) + y as u32 * g + z as u32;
    (base, g * g, g, 1)
}

/// Scales node offsets to entry offsets of LUT where a node takes `stride` entries.
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn scale_offsets(stride: u32, offsets: (u32, u32, u32, u32)) -> (u32, u32, u32, u32) {
    let (base, ox, oy, oz) = offsets;
    (base * stride, ox * stride, oy * stride, oz * stride)
}

/// Sorts weights descending, returns `(max, mid, min, offset of max axis, offset of min axis)`.
///
/// Weights are never negative, see [PackedWeightF32]. On x86 they are ordered
/// by their bits, which is the same order: `max` and `min` of floats take
/// 3 instructions each there for the sake of NaN.
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn tetra_sort_f32(
    rx: f32,
    ry: f32,
    rz: f32,
    ox: u32,
    oy: u32,
    oz: u32,
) -> (f32, f32, f32, u32, u32) {
    if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
        let (w_max, w_mid, w_min, o_max, o_min) =
            tetra_sort(rx.to_bits(), ry.to_bits(), rz.to_bits(), ox, oy, oz);
        let weight = f32::from_bits;
        (weight(w_max), weight(w_mid), weight(w_min), o_max, o_min)
    } else {
        tetra_sort(rx, ry, rz, ox, oy, oz)
    }
}

/// A weight of the tetrahedral sort: a float, or the bits of one that is not negative.
pub(crate) trait TetraWeight: Copy + PartialOrd {
    fn max(self, other: Self) -> Self;
    fn min(self, other: Self) -> Self;
}

impl TetraWeight for f32 {
    #[inline(always)]
    fn max(self, other: Self) -> Self {
        f32::max(self, other)
    }
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        f32::min(self, other)
    }
}

impl TetraWeight for u32 {
    #[inline(always)]
    fn max(self, other: Self) -> Self {
        Ord::max(self, other)
    }
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        Ord::min(self, other)
    }
}

#[allow(dead_code)]
#[inline(always)]
fn tetra_sort<W: TetraWeight>(
    rx: W,
    ry: W,
    rz: W,
    ox: u32,
    oy: u32,
    oz: u32,
) -> (W, W, W, u32, u32) {
    let xy = rx >= ry;
    let hi_w = rx.max(ry);
    let lo_w = rx.min(ry);
    let hi_o = if xy { ox } else { oy };
    let lo_o = if xy { oy } else { ox };
    let o_max = if hi_w >= rz { hi_o } else { oz };
    let o_min = if lo_w >= rz { oz } else { lo_o };
    let w_max = hi_w.max(rz);
    let w_min = lo_w.min(rz);
    let w_mid = lo_w.max(hi_w.min(rz));
    (w_max, w_mid, w_min, o_max, o_min)
}

/// Sorts weights descending, returns `(max, mid, min, offset of max axis, offset of min axis)`.
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn tetra_sort_i16(
    rx: i16,
    ry: i16,
    rz: i16,
    ox: u32,
    oy: u32,
    oz: u32,
) -> (i16, i16, i16, u32, u32) {
    let xy = rx >= ry;
    let hi_w = rx.max(ry);
    let lo_w = rx.min(ry);
    let hi_o = if xy { ox } else { oy };
    let lo_o = if xy { oy } else { ox };
    let o_max = if hi_w >= rz { hi_o } else { oz };
    let o_min = if lo_w >= rz { oz } else { lo_o };
    let w_max = hi_w.max(rz);
    let w_min = lo_w.min(rz);
    let w_mid = lo_w.max(hi_w.min(rz));
    (w_max, w_mid, w_min, o_max, o_min)
}

/// Same as [tetra_offsets], but strides are zero where there is no next grid node.
///
/// Needed where a vertex beyond the grid edge might be taken with non-zero weight
/// of another axis, so it should fold to the node at the edge.
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn clamped_offsets<const GRID_SIZE: usize>(
    x: i32,
    y: i32,
    z: i32,
) -> (u32, u32, u32, u32) {
    let g = GRID_SIZE as u32;
    let last = g - 1;
    let base = x as u32 * (g * g) + y as u32 * g + z as u32;
    (
        base,
        if (x as u32) < last { g * g } else { 0 },
        if (y as u32) < last { g } else { 0 },
        if (z as u32) < last { 1 } else { 0 },
    )
}

/// Picks the pyramid for the cell: returns weights and strides of the axis along which
/// the pyramid apex is approached, followed by those of the two axes of its base
/// `(w_m, w_p, w_q, o_p, o_q)`; apex is the far corner of the cell so its stride is not needed.
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn pyramid_select<W: Copy + PartialOrd>(
    dr: W,
    dg: W,
    db: W,
    ox: u32,
    oy: u32,
    oz: u32,
) -> (W, W, W, u32, u32) {
    let apex_b = (dr > db) & (dg > db);
    let apex_r = !apex_b & (db > dr) & (dg > dr);
    // otherwise apex is on the green axis
    let w_m = if apex_b {
        db
    } else if apex_r {
        dr
    } else {
        dg
    };
    let w_p = if apex_r { db } else { dr };
    let o_p = if apex_r { oz } else { ox };
    let w_q = if apex_b | apex_r { dg } else { db };
    let o_q = if apex_b | apex_r { oy } else { oz };
    (w_m, w_p, w_q, o_p, o_q)
}

/// Picks the prism for the cell: of red and blue returns the greater weight, then the lower one,
/// and the stride of the greater `(w_hi, w_lo, o_hi)`.
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn prism_select<W: Copy + PartialOrd>(dr: W, db: W, ox: u32, oz: u32) -> (W, W, u32) {
    let blue = db > dr;
    (
        if blue { db } else { dr },
        if blue { dr } else { db },
        if blue { oz } else { ox },
    )
}

impl BarycentricWeight<f32> {
    pub(crate) fn create_ranged_256<const GRID_SIZE: usize>() -> Box<[BarycentricWeight<f32>; 256]>
    {
        let mut weights = crate::helpers::boxed_array::<_, 256>(BarycentricWeight::default());
        for (index, weight) in weights.iter_mut().enumerate() {
            const SCALE: f32 = 1.0 / LUT_SAMPLING as f32;
            let x: i32 = index as i32 * (GRID_SIZE as i32 - 1) / LUT_SAMPLING as i32;

            let x_n: i32 = (x + 1).min(GRID_SIZE as i32 - 1);

            let scale = (GRID_SIZE as i32 - 1) as f32 * SCALE;

            let dr = fmla(index as f32, scale, -x as f32);
            *weight = BarycentricWeight { x, x_n, w: dr };
        }
        weights
    }

    #[cfg(feature = "options")]
    pub(crate) fn create_binned<const GRID_SIZE: usize, const BINS: usize>()
    -> Box<[BarycentricWeight<f32>; BINS]> {
        let mut weights = boxed_array::<_, BINS>(BarycentricWeight::<f32>::default());
        let b_scale: f32 = 1.0 / (BINS - 1) as f32;
        for (index, weight) in weights.iter_mut().enumerate() {
            let x: i32 = (index as f32 * (GRID_SIZE as i32 - 1) as f32 * b_scale).floor() as i32;

            let x_n: i32 = (x + 1).min(GRID_SIZE as i32 - 1);

            let scale = (GRID_SIZE as i32 - 1) as f32 * b_scale;

            let dr = fmla(index as f32, scale, -x as f32);
            *weight = BarycentricWeight { x, x_n, w: dr };
        }
        weights
    }
}

#[allow(dead_code)]
impl BarycentricWeight<i16> {
    pub(crate) fn create_ranged_256<const GRID_SIZE: usize>() -> Box<[BarycentricWeight<i16>; 256]>
    {
        let mut weights = crate::helpers::boxed_array::<_, 256>(BarycentricWeight::default());
        for (index, weight) in weights.iter_mut().enumerate() {
            const SCALE: f32 = 1.0 / LUT_SAMPLING as f32;
            let x: i32 = index as i32 * (GRID_SIZE as i32 - 1) / LUT_SAMPLING as i32;

            let x_n: i32 = (x + 1).min(GRID_SIZE as i32 - 1);

            let scale = (GRID_SIZE as i32 - 1) as f32 * SCALE;

            const Q: f32 = ((1i32 << 15) - 1) as f32;

            let dr = (fmla(index as f32, scale, -x as f32) * Q)
                .round()
                .min(i16::MAX as f32)
                .max(-i16::MAX as f32) as i16;
            *weight = BarycentricWeight { x, x_n, w: dr };
        }
        weights
    }

    #[cfg(feature = "options")]
    pub(crate) fn create_binned<const GRID_SIZE: usize, const BINS: usize>()
    -> Box<[BarycentricWeight<i16>; BINS]> {
        let mut weights = boxed_array::<_, BINS>(BarycentricWeight::<i16>::default());
        let b_scale: f32 = 1.0 / (BINS - 1) as f32;
        for (index, weight) in weights.iter_mut().enumerate() {
            let x: i32 = (index as f32 * (GRID_SIZE as i32 - 1) as f32 * b_scale).floor() as i32;

            let x_n: i32 = (x + 1).min(GRID_SIZE as i32 - 1);

            let scale = (GRID_SIZE as i32 - 1) as f32 * b_scale;

            const Q: f32 = ((1i32 << 15) - 1) as f32;

            let dr = (fmla(index as f32, scale, -x as f32) * Q)
                .round()
                .min(i16::MAX as f32)
                .max(-i16::MAX as f32) as i16;
            *weight = BarycentricWeight { x, x_n, w: dr };
        }
        weights
    }
}

trait Fetcher<T> {
    fn fetch(&self, x: i32, y: i32, z: i32) -> T;
}

struct TetrahedralFetchVector3f<'a, const GRID_SIZE: usize> {
    cube: &'a [f32],
}

pub(crate) trait MultidimensionalInterpolation {
    fn inter3(
        &self,
        cube: &[f32],
        lut_r: &BarycentricWeight<f32>,
        lut_g: &BarycentricWeight<f32>,
        lut_b: &BarycentricWeight<f32>,
    ) -> Vector3f;
    fn inter4(
        &self,
        cube: &[f32],
        lut_r: &BarycentricWeight<f32>,
        lut_g: &BarycentricWeight<f32>,
        lut_b: &BarycentricWeight<f32>,
    ) -> Vector4f;
}

impl<const GRID_SIZE: usize> Fetcher<Vector3f> for TetrahedralFetchVector3f<'_, GRID_SIZE> {
    #[inline(always)]
    fn fetch(&self, x: i32, y: i32, z: i32) -> Vector3f {
        let offset = (x as u32 * (GRID_SIZE as u32 * GRID_SIZE as u32)
            + y as u32 * GRID_SIZE as u32
            + z as u32) as usize
            * 3;
        let jx = &self.cube[offset..offset + 3];
        Vector3f {
            v: [jx[0], jx[1], jx[2]],
        }
    }
}

struct TetrahedralFetchVector4f<'a, const GRID_SIZE: usize> {
    cube: &'a [f32],
}

impl<const GRID_SIZE: usize> Fetcher<Vector4f> for TetrahedralFetchVector4f<'_, GRID_SIZE> {
    #[inline(always)]
    fn fetch(&self, x: i32, y: i32, z: i32) -> Vector4f {
        let offset = (x as u32 * (GRID_SIZE as u32 * GRID_SIZE as u32)
            + y as u32 * GRID_SIZE as u32
            + z as u32) as usize
            * 4;
        let jx = &self.cube[offset..offset + 4];
        Vector4f {
            v: [jx[0], jx[1], jx[2], jx[3]],
        }
    }
}

impl<const GRID_SIZE: usize> Tetrahedral<GRID_SIZE> {
    #[inline]
    fn interpolate<
        T: Copy
            + Sub<T, Output = T>
            + Mul<T, Output = T>
            + Mul<f32, Output = T>
            + Add<T, Output = T>
            + From<f32>
            + FusedMultiplyAdd<T>,
    >(
        &self,
        lut_r: &BarycentricWeight<f32>,
        lut_g: &BarycentricWeight<f32>,
        lut_b: &BarycentricWeight<f32>,
        r: impl Fetcher<T>,
    ) -> T {
        let x: i32 = lut_r.x;
        let y: i32 = lut_g.x;
        let z: i32 = lut_b.x;

        let x_n: i32 = lut_r.x_n;
        let y_n: i32 = lut_g.x_n;
        let z_n: i32 = lut_b.x_n;

        let rx = lut_r.w;
        let ry = lut_g.w;
        let rz = lut_b.w;

        let c0 = r.fetch(x, y, z);
        let c2;
        let c1;
        let c3;
        if rx >= ry {
            if ry >= rz {
                //rx >= ry && ry >= rz
                c1 = r.fetch(x_n, y, z) - c0;
                c2 = r.fetch(x_n, y_n, z) - r.fetch(x_n, y, z);
                c3 = r.fetch(x_n, y_n, z_n) - r.fetch(x_n, y_n, z);
            } else if rx >= rz {
                //rx >= rz && rz >= ry
                c1 = r.fetch(x_n, y, z) - c0;
                c2 = r.fetch(x_n, y_n, z_n) - r.fetch(x_n, y, z_n);
                c3 = r.fetch(x_n, y, z_n) - r.fetch(x_n, y, z);
            } else {
                //rz > rx && rx >= ry
                c1 = r.fetch(x_n, y, z_n) - r.fetch(x, y, z_n);
                c2 = r.fetch(x_n, y_n, z_n) - r.fetch(x_n, y, z_n);
                c3 = r.fetch(x, y, z_n) - c0;
            }
        } else if rx >= rz {
            //ry > rx && rx >= rz
            c1 = r.fetch(x_n, y_n, z) - r.fetch(x, y_n, z);
            c2 = r.fetch(x, y_n, z) - c0;
            c3 = r.fetch(x_n, y_n, z_n) - r.fetch(x_n, y_n, z);
        } else if ry >= rz {
            //ry >= rz && rz > rx
            c1 = r.fetch(x_n, y_n, z_n) - r.fetch(x, y_n, z_n);
            c2 = r.fetch(x, y_n, z) - c0;
            c3 = r.fetch(x, y_n, z_n) - r.fetch(x, y_n, z);
        } else {
            //rz > ry && ry > rx
            c1 = r.fetch(x_n, y_n, z_n) - r.fetch(x, y_n, z_n);
            c2 = r.fetch(x, y_n, z_n) - r.fetch(x, y, z_n);
            c3 = r.fetch(x, y, z_n) - c0;
        }
        let s0 = c0.mla(c1, T::from(rx));
        let s1 = s0.mla(c2, T::from(ry));
        s1.mla(c3, T::from(rz))
    }
}

macro_rules! define_md_inter {
    ($interpolator: ident) => {
        impl<const GRID_SIZE: usize> MultidimensionalInterpolation for $interpolator<GRID_SIZE> {
            fn inter3(
                &self,
                cube: &[f32],
                lut_r: &BarycentricWeight<f32>,
                lut_g: &BarycentricWeight<f32>,
                lut_b: &BarycentricWeight<f32>,
            ) -> Vector3f {
                self.interpolate::<Vector3f>(
                    lut_r,
                    lut_g,
                    lut_b,
                    TetrahedralFetchVector3f::<GRID_SIZE> { cube },
                )
            }

            fn inter4(
                &self,
                cube: &[f32],
                lut_r: &BarycentricWeight<f32>,
                lut_g: &BarycentricWeight<f32>,
                lut_b: &BarycentricWeight<f32>,
            ) -> Vector4f {
                self.interpolate::<Vector4f>(
                    lut_r,
                    lut_g,
                    lut_b,
                    TetrahedralFetchVector4f::<GRID_SIZE> { cube },
                )
            }
        }
    };
}

define_md_inter!(Tetrahedral);
#[cfg(feature = "options")]
define_md_inter!(Pyramidal);
#[cfg(feature = "options")]
define_md_inter!(Prismatic);
define_md_inter!(Trilinear);

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> Pyramidal<GRID_SIZE> {
    #[inline]
    fn interpolate<
        T: Copy
            + Sub<T, Output = T>
            + Mul<T, Output = T>
            + Mul<f32, Output = T>
            + Add<T, Output = T>
            + From<f32>
            + FusedMultiplyAdd<T>,
    >(
        &self,
        lut_r: &BarycentricWeight<f32>,
        lut_g: &BarycentricWeight<f32>,
        lut_b: &BarycentricWeight<f32>,
        r: impl Fetcher<T>,
    ) -> T {
        let x: i32 = lut_r.x;
        let y: i32 = lut_g.x;
        let z: i32 = lut_b.x;

        let x_n: i32 = lut_r.x_n;
        let y_n: i32 = lut_g.x_n;
        let z_n: i32 = lut_b.x_n;

        let dr = lut_r.w;
        let dg = lut_g.w;
        let db = lut_b.w;

        let c0 = r.fetch(x, y, z);

        if dr > db && dg > db {
            let x0 = r.fetch(x_n, y_n, z_n);
            let x1 = r.fetch(x_n, y_n, z);
            let x2 = r.fetch(x_n, y, z);
            let x3 = r.fetch(x, y_n, z);

            let c1 = x0 - x1;
            let c2 = x2 - c0;
            let c3 = x3 - c0;
            let c4 = c0 - x3 - x2 + x1;

            let s0 = c0.mla(c1, T::from(db));
            let s1 = s0.mla(c2, T::from(dr));
            let s2 = s1.mla(c3, T::from(dg));
            s2.mla(c4, T::from(dr * dg))
        } else if db > dr && dg > dr {
            let x0 = r.fetch(x, y, z_n);
            let x1 = r.fetch(x_n, y_n, z_n);
            let x2 = r.fetch(x, y_n, z_n);
            let x3 = r.fetch(x, y_n, z);

            let c1 = x0 - c0;
            let c2 = x1 - x2;
            let c3 = x3 - c0;
            let c4 = c0 - x3 - x0 + x2;

            let s0 = c0.mla(c1, T::from(db));
            let s1 = s0.mla(c2, T::from(dr));
            let s2 = s1.mla(c3, T::from(dg));
            s2.mla(c4, T::from(dg * db))
        } else {
            let x0 = r.fetch(x, y, z_n);
            let x1 = r.fetch(x_n, y, z);
            let x2 = r.fetch(x_n, y, z_n);
            let x3 = r.fetch(x_n, y_n, z_n);

            let c1 = x0 - c0;
            let c2 = x1 - c0;
            let c3 = x3 - x2;
            let c4 = c0 - x1 - x0 + x2;

            let s0 = c0.mla(c1, T::from(db));
            let s1 = s0.mla(c2, T::from(dr));
            let s2 = s1.mla(c3, T::from(dg));
            s2.mla(c4, T::from(db * dr))
        }
    }
}

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> Prismatic<GRID_SIZE> {
    #[inline(always)]
    fn interpolate<
        T: Copy
            + Sub<T, Output = T>
            + Mul<T, Output = T>
            + Mul<f32, Output = T>
            + Add<T, Output = T>
            + From<f32>
            + FusedMultiplyAdd<T>,
    >(
        &self,
        lut_r: &BarycentricWeight<f32>,
        lut_g: &BarycentricWeight<f32>,
        lut_b: &BarycentricWeight<f32>,
        r: impl Fetcher<T>,
    ) -> T {
        let x: i32 = lut_r.x;
        let y: i32 = lut_g.x;
        let z: i32 = lut_b.x;

        let x_n: i32 = lut_r.x_n;
        let y_n: i32 = lut_g.x_n;
        let z_n: i32 = lut_b.x_n;

        let dr = lut_r.w;
        let dg = lut_g.w;
        let db = lut_b.w;

        let c0 = r.fetch(x, y, z);

        if db >= dr {
            let x0 = r.fetch(x, y, z_n);
            let x1 = r.fetch(x_n, y, z_n);
            let x2 = r.fetch(x, y_n, z);
            let x3 = r.fetch(x, y_n, z_n);
            let x4 = r.fetch(x_n, y_n, z_n);

            let c1 = x0 - c0;
            let c2 = x1 - x0;
            let c3 = x2 - c0;
            let c4 = c0 - x2 - x0 + x3;
            let c5 = x0 - x3 - x1 + x4;

            let s0 = c0.mla(c1, T::from(db));
            let s1 = s0.mla(c2, T::from(dr));
            let s2 = s1.mla(c3, T::from(dg));
            let s3 = s2.mla(c4, T::from(dg * db));
            s3.mla(c5, T::from(dr * dg))
        } else {
            let x0 = r.fetch(x_n, y, z);
            let x1 = r.fetch(x_n, y, z_n);
            let x2 = r.fetch(x, y_n, z);
            let x3 = r.fetch(x_n, y_n, z);
            let x4 = r.fetch(x_n, y_n, z_n);

            let c1 = x1 - x0;
            let c2 = x0 - c0;
            let c3 = x2 - c0;
            let c4 = x0 - x3 - x1 + x4;
            let c5 = c0 - x2 - x0 + x3;

            let s0 = c0.mla(c1, T::from(db));
            let s1 = s0.mla(c2, T::from(dr));
            let s2 = s1.mla(c3, T::from(dg));
            let s3 = s2.mla(c4, T::from(dg * db));
            s3.mla(c5, T::from(dr * dg))
        }
    }
}

impl<const GRID_SIZE: usize> Trilinear<GRID_SIZE> {
    #[inline(always)]
    fn interpolate<
        T: Copy
            + Sub<T, Output = T>
            + Mul<T, Output = T>
            + Mul<f32, Output = T>
            + Add<T, Output = T>
            + From<f32>
            + FusedMultiplyAdd<T>
            + FusedMultiplyNegAdd<T>,
    >(
        &self,
        lut_r: &BarycentricWeight<f32>,
        lut_g: &BarycentricWeight<f32>,
        lut_b: &BarycentricWeight<f32>,
        r: impl Fetcher<T>,
    ) -> T {
        let x: i32 = lut_r.x;
        let y: i32 = lut_g.x;
        let z: i32 = lut_b.x;

        let x_n: i32 = lut_r.x_n;
        let y_n: i32 = lut_g.x_n;
        let z_n: i32 = lut_b.x_n;

        let dr = lut_r.w;
        let dg = lut_g.w;
        let db = lut_b.w;

        let w0 = T::from(dr);
        let w1 = T::from(dg);
        let w2 = T::from(db);

        let c000 = r.fetch(x, y, z);
        let c100 = r.fetch(x_n, y, z);
        let c010 = r.fetch(x, y_n, z);
        let c110 = r.fetch(x_n, y_n, z);
        let c001 = r.fetch(x, y, z_n);
        let c101 = r.fetch(x_n, y, z_n);
        let c011 = r.fetch(x, y_n, z_n);
        let c111 = r.fetch(x_n, y_n, z_n);

        let dx = T::from(dr);

        let c00 = c000.neg_mla(c000, dx).mla(c100, w0);
        let c10 = c010.neg_mla(c010, dx).mla(c110, w0);
        let c01 = c001.neg_mla(c001, dx).mla(c101, w0);
        let c11 = c011.neg_mla(c011, dx).mla(c111, w0);

        let dy = T::from(dg);

        let c0 = c00.neg_mla(c00, dy).mla(c10, w1);
        let c1 = c01.neg_mla(c01, dy).mla(c11, w1);

        let dz = T::from(db);

        c0.neg_mla(c0, dz).mla(c1, w2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Weights that are not negative sort by their bits as they do by value.
    #[test]
    fn tetra_sort_by_bits_is_the_sort_by_value() {
        let weights = [
            0f32,
            f32::MIN_POSITIVE,
            1e-7,
            0.25,
            0.5,
            0.5000001,
            0.999,
            1.,
        ];
        for &rx in &weights {
            for &ry in &weights {
                for &rz in &weights {
                    let by_value = tetra_sort(rx, ry, rz, 100, 10, 1);
                    let (a, b, c, o_max, o_min) =
                        tetra_sort(rx.to_bits(), ry.to_bits(), rz.to_bits(), 100, 10, 1);
                    let by_bits = (
                        f32::from_bits(a),
                        f32::from_bits(b),
                        f32::from_bits(c),
                        o_max,
                        o_min,
                    );
                    assert_eq!(by_value, by_bits, "{rx} {ry} {rz}");
                }
            }
        }
    }
}
