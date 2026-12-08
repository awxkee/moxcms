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
#![allow(dead_code)]
#![cfg(feature = "neon_luts")]
use crate::conversions::interpolator::{
    PackedWeightF32, clamped_offsets, k_inner_stride, load_packed_weights, prism_select,
    pyramid_select, scale_offsets, tetra_offsets, tetra_sort_f32,
};
use crate::conversions::neon::NeonAlignedF32;
use crate::conversions::simd::aarch64::vld1q_f32;
use crate::math::{FusedMultiplyAdd, FusedMultiplyNegAdd};
use num_traits::AsPrimitive;
use std::arch::aarch64::*;
use std::ops::{Add, Mul, Sub};

pub(crate) struct TetrahedralNeon<const GRID_SIZE: usize> {}

pub(crate) struct PyramidalNeon<const GRID_SIZE: usize> {}

pub(crate) struct TrilinearNeon<const GRID_SIZE: usize> {}

pub(crate) struct PyramidalNeonDouble<const GRID_SIZE: usize> {}

pub(crate) struct PrismaticNeonDouble<const GRID_SIZE: usize> {}

pub(crate) struct TrilinearNeonDouble<const GRID_SIZE: usize> {}

pub(crate) struct TetrahedralNeonDouble<const GRID_SIZE: usize> {}

pub(crate) struct PrismaticNeon<const GRID_SIZE: usize> {}

trait Fetcher<T> {
    fn fetch(&self, x: i32, y: i32, z: i32) -> T;
    /// Fetches by a flat offset that was already composed from in-range grid positions.
    fn fetch_at(&self, offset: u32) -> T;
    /// Number of LUT entries a grid node takes, `fetch_at` takes offsets in entries.
    #[inline(always)]
    fn stride(&self) -> u32 {
        1
    }
}

struct TetrahedralNeonFetchVector<'a, const GRID_SIZE: usize> {
    cube: &'a [NeonAlignedF32],
}

/// Reads a node of the K-inner 4D LUT with both of its K planes,
/// see [crate::conversions::interpolator::collect_k_inner].
struct TetrahedralNeonFetchVectorDouble<'a, const GRID_SIZE: usize> {
    cube: &'a [NeonAlignedF32],
}

#[derive(Copy, Clone)]
pub(crate) struct NeonVector {
    pub(crate) v: float32x4_t,
}

#[derive(Copy, Clone)]
pub(crate) struct NeonVectorDouble {
    pub(crate) v0: float32x4_t,
    pub(crate) v1: float32x4_t,
}

impl From<f32> for NeonVector {
    #[inline(always)]
    fn from(v: f32) -> Self {
        NeonVector {
            v: unsafe { vdupq_n_f32(v) },
        }
    }
}

impl From<f32> for NeonVectorDouble {
    #[inline(always)]
    fn from(v: f32) -> Self {
        NeonVectorDouble {
            v0: unsafe { vdupq_n_f32(v) },
            v1: unsafe { vdupq_n_f32(v) },
        }
    }
}

impl Sub<NeonVector> for NeonVector {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: NeonVector) -> Self::Output {
        NeonVector {
            v: unsafe { vsubq_f32(self.v, rhs.v) },
        }
    }
}

impl Mul<NeonVector> for NeonVector {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: NeonVector) -> Self::Output {
        NeonVector {
            v: unsafe { vmulq_f32(self.v, rhs.v) },
        }
    }
}

impl Sub<NeonVectorDouble> for NeonVectorDouble {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: NeonVectorDouble) -> Self::Output {
        NeonVectorDouble {
            v0: unsafe { vsubq_f32(self.v0, rhs.v0) },
            v1: unsafe { vsubq_f32(self.v1, rhs.v1) },
        }
    }
}

impl Mul<NeonVectorDouble> for NeonVectorDouble {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: NeonVectorDouble) -> Self::Output {
        NeonVectorDouble {
            v0: unsafe { vmulq_f32(self.v0, rhs.v0) },
            v1: unsafe { vmulq_f32(self.v1, rhs.v1) },
        }
    }
}

impl Add<NeonVector> for NeonVector {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: NeonVector) -> Self::Output {
        NeonVector {
            v: unsafe { vaddq_f32(self.v, rhs.v) },
        }
    }
}

impl Add<NeonVectorDouble> for NeonVectorDouble {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: NeonVectorDouble) -> Self::Output {
        NeonVectorDouble {
            v0: unsafe { vaddq_f32(self.v0, rhs.v0) },
            v1: unsafe { vaddq_f32(self.v1, rhs.v1) },
        }
    }
}

impl FusedMultiplyAdd<NeonVector> for NeonVector {
    #[inline(always)]
    fn mla(&self, b: NeonVector, c: NeonVector) -> NeonVector {
        NeonVector {
            v: unsafe { vfmaq_f32(self.v, b.v, c.v) },
        }
    }
}

impl FusedMultiplyNegAdd<NeonVector> for NeonVector {
    #[inline(always)]
    fn neg_mla(&self, b: NeonVector, c: NeonVector) -> NeonVector {
        NeonVector {
            v: unsafe { vfmsq_f32(self.v, b.v, c.v) },
        }
    }
}

impl NeonVectorDouble {
    #[inline(always)]
    fn neg_mla(&self, b: NeonVectorDouble, c: NeonVectorDouble) -> NeonVectorDouble {
        NeonVectorDouble {
            v0: unsafe { vfmsq_f32(self.v0, b.v0, c.v0) },
            v1: unsafe { vfmsq_f32(self.v1, b.v1, c.v1) },
        }
    }
}

impl NeonVectorDouble {
    #[inline(always)]
    fn mla(&self, b: NeonVectorDouble, c: NeonVector) -> NeonVectorDouble {
        NeonVectorDouble {
            v0: unsafe { vfmaq_f32(self.v0, b.v0, c.v) },
            v1: unsafe { vfmaq_f32(self.v1, b.v1, c.v) },
        }
    }

    #[inline(always)]
    pub(crate) fn split(self) -> (NeonVector, NeonVector) {
        (NeonVector { v: self.v0 }, NeonVector { v: self.v1 })
    }
}

/// LUT size here is always fixed size (GRID_SIZE^3) and its use
/// is hardened at [crate::conversions::interpolator::pack_weights].
impl<const GRID_SIZE: usize> Fetcher<NeonVector> for TetrahedralNeonFetchVector<'_, GRID_SIZE> {
    fn fetch(&self, x: i32, y: i32, z: i32) -> NeonVector {
        let offset = (x as u32 * (GRID_SIZE as u32 * GRID_SIZE as u32)
            + y as u32 * GRID_SIZE as u32
            + z as u32) as usize;
        self.fetch_at(offset as u32)
    }

    #[inline(always)]
    fn fetch_at(&self, offset: u32) -> NeonVector {
        let jx = unsafe { self.cube.get_unchecked(offset as usize) };
        NeonVector {
            v: unsafe { vld1q_f32(&jx.0) },
        }
    }
}

/// LUT size here is always fixed and its use is hardened at
/// [crate::conversions::interpolator::assert_k_inner_lut].
impl<const GRID_SIZE: usize> Fetcher<NeonVectorDouble>
    for TetrahedralNeonFetchVectorDouble<'_, GRID_SIZE>
{
    fn fetch(&self, x: i32, y: i32, z: i32) -> NeonVectorDouble {
        let offset = x as u32 * (GRID_SIZE as u32 * GRID_SIZE as u32)
            + y as u32 * GRID_SIZE as u32
            + z as u32;
        self.fetch_at(offset * self.stride())
    }

    /// Both K planes of a node are adjacent.
    #[inline(always)]
    fn fetch_at(&self, offset: u32) -> NeonVectorDouble {
        let jx = unsafe { self.cube.as_ptr().add(offset as usize) };
        NeonVectorDouble {
            v0: unsafe { vld1q_f32(&(*jx).0) },
            v1: unsafe { vld1q_f32(&(*jx.add(1)).0) },
        }
    }

    #[inline(always)]
    fn stride(&self) -> u32 {
        k_inner_stride::<GRID_SIZE>() as u32
    }
}

pub(crate) trait NeonMdInterpolation<const BINS: usize, U: AsPrimitive<usize>> {
    fn inter3_neon(
        &self,
        cube: &[NeonAlignedF32],
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
    ) -> NeonVector;
}

/// Interpolates both K planes of a 4D LUT at once.
///
/// `table` is LUT in the K-inner layout, see [crate::conversions::interpolator::collect_k_inner],
/// starting at the K node; returns results at `k` and `k + 1`.
pub(crate) trait NeonMdInterpolationDouble<const BINS: usize, U: AsPrimitive<usize>> {
    fn inter3_neon(
        &self,
        table: &[NeonAlignedF32],
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
    ) -> (NeonVector, NeonVector);
}

impl<const GRID_SIZE: usize> TetrahedralNeon<GRID_SIZE> {
    #[inline]
    fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
        r: impl Fetcher<NeonVector>,
    ) -> NeonVector {
        let (x, y, z, _, _, _, rx, ry, rz) = load_packed_weights(lut, in_r, in_g, in_b);

        let (base, ox, oy, oz) = scale_offsets(r.stride(), tetra_offsets::<GRID_SIZE>(x, y, z));
        let (w_max, w_mid, w_min, o_max, o_min) = tetra_sort_f32(rx, ry, rz, ox, oy, oz);

        // Walk the tetrahedron along axes ordered by descending weight;
        // the four vertices are picked with selects instead of branching.
        let c0 = r.fetch_at(base);
        let ca = r.fetch_at(base + o_max);
        let cb = r.fetch_at(base + (ox + oy + oz) - o_min);
        let c7 = r.fetch_at(base + (ox + oy + oz));

        let s0 = c0.mla(ca - c0, NeonVector::from(w_max));
        let s1 = s0.mla(cb - ca, NeonVector::from(w_mid));
        s1.mla(c7 - cb, NeonVector::from(w_min))
    }
}

impl<const GRID_SIZE: usize> TetrahedralNeonDouble<GRID_SIZE> {
    #[inline]
    fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
        r: impl Fetcher<NeonVectorDouble>,
    ) -> (NeonVector, NeonVector) {
        let (x, y, z, _, _, _, rx, ry, rz) = load_packed_weights(lut, in_r, in_g, in_b);

        let (base, ox, oy, oz) = scale_offsets(r.stride(), tetra_offsets::<GRID_SIZE>(x, y, z));
        let (w_max, w_mid, w_min, o_max, o_min) = tetra_sort_f32(rx, ry, rz, ox, oy, oz);

        // Walk the tetrahedron along axes ordered by descending weight;
        // the four vertices are picked with selects instead of branching.
        let c0 = r.fetch_at(base);
        let ca = r.fetch_at(base + o_max);
        let cb = r.fetch_at(base + (ox + oy + oz) - o_min);
        let c7 = r.fetch_at(base + (ox + oy + oz));

        let s0 = c0.mla(ca - c0, NeonVector::from(w_max));
        let s1 = s0.mla(cb - ca, NeonVector::from(w_mid));
        s1.mla(c7 - cb, NeonVector::from(w_min)).split()
    }
}

macro_rules! define_md_inter_neon {
    ($interpolator: ident) => {
        impl<const GRID_SIZE: usize, const BINS: usize, U: AsPrimitive<usize>>
            NeonMdInterpolation<BINS, U> for $interpolator<GRID_SIZE>
        {
            #[inline(always)]
            fn inter3_neon(
                &self,
                cube: &[NeonAlignedF32],
                in_r: U,
                in_g: U,
                in_b: U,
                lut: &[PackedWeightF32; BINS],
            ) -> NeonVector {
                self.interpolate(
                    in_r,
                    in_g,
                    in_b,
                    lut,
                    TetrahedralNeonFetchVector::<GRID_SIZE> { cube },
                )
            }
        }
    };
}

macro_rules! define_md_inter_neon_d {
    ($interpolator: ident) => {
        impl<const GRID_SIZE: usize, const BINS: usize, U: AsPrimitive<usize>>
            NeonMdInterpolationDouble<BINS, U> for $interpolator<GRID_SIZE>
        {
            #[inline(always)]
            fn inter3_neon(
                &self,
                table: &[NeonAlignedF32],
                in_r: U,
                in_g: U,
                in_b: U,
                lut: &[PackedWeightF32; BINS],
            ) -> (NeonVector, NeonVector) {
                self.interpolate(
                    in_r,
                    in_g,
                    in_b,
                    lut,
                    TetrahedralNeonFetchVectorDouble::<GRID_SIZE> { cube: table },
                )
            }
        }
    };
}

define_md_inter_neon!(TetrahedralNeon);
define_md_inter_neon!(PyramidalNeon);
define_md_inter_neon!(PrismaticNeon);
define_md_inter_neon!(TrilinearNeon);
define_md_inter_neon_d!(PrismaticNeonDouble);
define_md_inter_neon_d!(PyramidalNeonDouble);
define_md_inter_neon_d!(TetrahedralNeonDouble);
define_md_inter_neon_d!(TrilinearNeonDouble);

impl<const GRID_SIZE: usize> PyramidalNeon<GRID_SIZE> {
    #[inline]
    fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
        r: impl Fetcher<NeonVector>,
    ) -> NeonVector {
        let (x, y, z, _, _, _, dr, dg, db) = load_packed_weights(lut, in_r, in_g, in_b);

        let (base, ox, oy, oz) = scale_offsets(r.stride(), clamped_offsets::<GRID_SIZE>(x, y, z));
        let (w_m, w_p, w_q, o_p, o_q) = pyramid_select(dr, dg, db, ox, oy, oz);

        // The base of the pyramid is always the face of the two selected axes at the cell origin,
        // the apex is the far corner; vertices are picked with selects instead of branching.
        let c0 = r.fetch_at(base);
        let cp = r.fetch_at(base + o_p);
        let cq = r.fetch_at(base + o_q);
        let cpq = r.fetch_at(base + o_p + o_q);
        let c7 = r.fetch_at(base + (ox + oy + oz));

        let s0 = c0.mla(c7 - cpq, NeonVector::from(w_m));
        let s1 = s0.mla(cp - c0, NeonVector::from(w_p));
        let s2 = s1.mla(cq - c0, NeonVector::from(w_q));
        s2.mla(c0 - cq - cp + cpq, NeonVector::from(w_p * w_q))
    }
}

impl<const GRID_SIZE: usize> PyramidalNeonDouble<GRID_SIZE> {
    #[inline]
    fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
        r: impl Fetcher<NeonVectorDouble>,
    ) -> (NeonVector, NeonVector) {
        let (x, y, z, _, _, _, dr, dg, db) = load_packed_weights(lut, in_r, in_g, in_b);

        let (base, ox, oy, oz) = scale_offsets(r.stride(), clamped_offsets::<GRID_SIZE>(x, y, z));
        let (w_m, w_p, w_q, o_p, o_q) = pyramid_select(dr, dg, db, ox, oy, oz);

        // The base of the pyramid is always the face of the two selected axes at the cell origin,
        // the apex is the far corner; vertices are picked with selects instead of branching.
        let c0 = r.fetch_at(base);
        let cp = r.fetch_at(base + o_p);
        let cq = r.fetch_at(base + o_q);
        let cpq = r.fetch_at(base + o_p + o_q);
        let c7 = r.fetch_at(base + (ox + oy + oz));

        let s0 = c0.mla(c7 - cpq, NeonVector::from(w_m));
        let s1 = s0.mla(cp - c0, NeonVector::from(w_p));
        let s2 = s1.mla(cq - c0, NeonVector::from(w_q));
        s2.mla(c0 - cq - cp + cpq, NeonVector::from(w_p * w_q))
            .split()
    }
}

impl<const GRID_SIZE: usize> PrismaticNeon<GRID_SIZE> {
    #[inline]
    fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
        r: impl Fetcher<NeonVector>,
    ) -> NeonVector {
        let (x, y, z, _, _, _, dr, dg, db) = load_packed_weights(lut, in_r, in_g, in_b);

        let (base, ox, oy, oz) = scale_offsets(r.stride(), tetra_offsets::<GRID_SIZE>(x, y, z));
        let (w_hi, w_lo, o_hi) = prism_select(dr, db, ox, oz);

        // The prism is walked first along the greater of red and blue, then along the other;
        // vertices are picked with selects instead of branching.
        let c0 = r.fetch_at(base);
        let ch = r.fetch_at(base + o_hi);
        let c5 = r.fetch_at(base + (ox + oz));
        let cg = r.fetch_at(base + oy);
        let chg = r.fetch_at(base + o_hi + oy);
        let c7 = r.fetch_at(base + (ox + oy + oz));

        let s0 = c0.mla(ch - c0, NeonVector::from(w_hi));
        let s1 = s0.mla(c5 - ch, NeonVector::from(w_lo));
        let s2 = s1.mla(cg - c0, NeonVector::from(dg));
        let s3 = s2.mla(c0 - cg - ch + chg, NeonVector::from(dg * w_hi));
        s3.mla(ch - chg - c5 + c7, NeonVector::from(w_lo * dg))
    }
}

impl<const GRID_SIZE: usize> PrismaticNeonDouble<GRID_SIZE> {
    #[inline]
    fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
        rv: impl Fetcher<NeonVectorDouble>,
    ) -> (NeonVector, NeonVector) {
        let (x, y, z, _, _, _, dr, dg, db) = load_packed_weights(lut, in_r, in_g, in_b);

        let (base, ox, oy, oz) = scale_offsets(rv.stride(), tetra_offsets::<GRID_SIZE>(x, y, z));
        let (w_hi, w_lo, o_hi) = prism_select(dr, db, ox, oz);

        // The prism is walked first along the greater of red and blue, then along the other;
        // vertices are picked with selects instead of branching.
        let c0 = rv.fetch_at(base);
        let ch = rv.fetch_at(base + o_hi);
        let c5 = rv.fetch_at(base + (ox + oz));
        let cg = rv.fetch_at(base + oy);
        let chg = rv.fetch_at(base + o_hi + oy);
        let c7 = rv.fetch_at(base + (ox + oy + oz));

        let s0 = c0.mla(ch - c0, NeonVector::from(w_hi));
        let s1 = s0.mla(c5 - ch, NeonVector::from(w_lo));
        let s2 = s1.mla(cg - c0, NeonVector::from(dg));
        let s3 = s2.mla(c0 - cg - ch + chg, NeonVector::from(dg * w_hi));
        s3.mla(ch - chg - c5 + c7, NeonVector::from(w_lo * dg))
            .split()
    }
}

impl<const GRID_SIZE: usize> TrilinearNeonDouble<GRID_SIZE> {
    #[inline]
    fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
        r: impl Fetcher<NeonVectorDouble>,
    ) -> (NeonVector, NeonVector) {
        let (x, y, z, _, _, _, dr, dg, db) = load_packed_weights(lut, in_r, in_g, in_b);
        // the upper nodes are always the next ones, weights are zero at the grid edge
        let (n, ox, oy, oz) = scale_offsets(r.stride(), tetra_offsets::<GRID_SIZE>(x, y, z));

        let w0 = NeonVector::from(dr);
        let w1 = NeonVector::from(dg);
        let w2 = NeonVector::from(db);

        let c000 = r.fetch_at(n);
        let c100 = r.fetch_at(n + ox);
        let c010 = r.fetch_at(n + oy);
        let c110 = r.fetch_at(n + ox + oy);
        let c001 = r.fetch_at(n + oz);
        let c101 = r.fetch_at(n + ox + oz);
        let c011 = r.fetch_at(n + oy + oz);
        let c111 = r.fetch_at(n + ox + oy + oz);

        let dx = NeonVectorDouble::from(dr);

        let c00 = c000.neg_mla(c000, dx).mla(c100, w0);
        let c10 = c010.neg_mla(c010, dx).mla(c110, w0);
        let c01 = c001.neg_mla(c001, dx).mla(c101, w0);
        let c11 = c011.neg_mla(c011, dx).mla(c111, w0);

        let dy = NeonVectorDouble::from(dg);

        let c0 = c00.neg_mla(c00, dy).mla(c10, w1);
        let c1 = c01.neg_mla(c01, dy).mla(c11, w1);

        let dz = NeonVectorDouble::from(db);

        c0.neg_mla(c0, dz).mla(c1, w2).split()
    }
}

impl<const GRID_SIZE: usize> TrilinearNeon<GRID_SIZE> {
    #[inline]
    fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
        r: impl Fetcher<NeonVector>,
    ) -> NeonVector {
        let (x, y, z, x_n, y_n, z_n, dr, dg, db) = load_packed_weights(lut, in_r, in_g, in_b);

        let w0 = NeonVector::from(dr);
        let w1 = NeonVector::from(dg);
        let w2 = NeonVector::from(db);

        let c000 = r.fetch(x, y, z);
        let c100 = r.fetch(x_n, y, z);
        let c010 = r.fetch(x, y_n, z);
        let c110 = r.fetch(x_n, y_n, z);
        let c001 = r.fetch(x, y, z_n);
        let c101 = r.fetch(x_n, y, z_n);
        let c011 = r.fetch(x, y_n, z_n);
        let c111 = r.fetch(x_n, y_n, z_n);

        let dx = NeonVector::from(dr);

        let c00 = c000.neg_mla(c000, dx).mla(c100, w0);
        let c10 = c010.neg_mla(c010, dx).mla(c110, w0);
        let c01 = c001.neg_mla(c001, dx).mla(c101, w0);
        let c11 = c011.neg_mla(c011, dx).mla(c111, w0);

        let dy = NeonVector::from(dg);

        let c0 = c00.neg_mla(c00, dy).mla(c10, w1);
        let c1 = c01.neg_mla(c01, dy).mla(c11, w1);

        let dz = NeonVector::from(db);

        c0.neg_mla(c0, dz).mla(c1, w2)
    }
}
