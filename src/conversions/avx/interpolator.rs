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
#![cfg(feature = "avx_luts")]
use crate::conversions::interpolator::{
    PackedWeightF32, k_inner_stride, load_packed_weights, scale_offsets, tetra_offsets,
};
#[cfg(feature = "options")]
use crate::conversions::interpolator::{
    clamped_offsets, prism_select, pyramid_select, tetra_sort_f32,
};
use crate::math::{FusedMultiplyAdd, FusedMultiplyNegAdd};
use num_traits::AsPrimitive;
use std::arch::x86_64::*;
use std::ops::{Add, Mul, Sub};

#[repr(align(16), C)]
#[derive(Copy, Clone, Default)]
pub(crate) struct SseAlignedF32(pub(crate) [f32; 4]);

#[cfg(feature = "options")]
pub(crate) struct TetrahedralAvxFma<const GRID_SIZE: usize> {}

#[cfg(feature = "options")]
pub(crate) struct PyramidalAvxFma<const GRID_SIZE: usize> {}

#[cfg(feature = "options")]
pub(crate) struct PrismaticAvxFma<const GRID_SIZE: usize> {}

pub(crate) struct TrilinearAvxFma<const GRID_SIZE: usize> {}

#[cfg(feature = "options")]
pub(crate) struct PrismaticAvxFmaDouble<const GRID_SIZE: usize> {}

pub(crate) struct TrilinearAvxFmaDouble<const GRID_SIZE: usize> {}

#[cfg(feature = "options")]
pub(crate) struct PyramidAvxFmaDouble<const GRID_SIZE: usize> {}

#[cfg(feature = "options")]
pub(crate) struct TetrahedralAvxFmaDouble<const GRID_SIZE: usize> {}

/// Interpolates both K planes of a 4D LUT at once.
///
/// `table` is LUT in the K-inner layout, see [crate::conversions::interpolator::collect_k_inner],
/// starting at the K node; returns results at `k` and `k + 1`.
pub(crate) trait AvxMdInterpolationDouble<const BINS: usize, U: AsPrimitive<usize>> {
    fn inter3_sse(
        &self,
        table: &[SseAlignedF32],
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
    ) -> (AvxVectorSse, AvxVectorSse);
}

pub(crate) trait AvxMdInterpolation<const BINS: usize, U: AsPrimitive<usize>> {
    fn inter3_sse(
        &self,
        table: &[SseAlignedF32],
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
    ) -> AvxVectorSse;
}

trait Fetcher<T> {
    #[allow(dead_code)]
    fn fetch(&self, x: i32, y: i32, z: i32) -> T;
    /// Fetches by a flat offset that was already composed from in-range grid positions.
    #[allow(dead_code)]
    fn fetch_at(&self, offset: u32) -> T;
    /// Number of LUT entries a grid node takes, `fetch_at` takes offsets in entries.
    #[inline(always)]
    fn stride(&self) -> u32 {
        1
    }
}

#[derive(Copy, Clone)]
#[repr(transparent)]
pub(crate) struct AvxVectorSse {
    pub(crate) v: __m128,
}

#[derive(Copy, Clone)]
#[repr(transparent)]
pub(crate) struct AvxVector {
    pub(crate) v: __m256,
}

impl AvxVector {
    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn from_sse(lo: AvxVectorSse, hi: AvxVectorSse) -> AvxVector {
        unsafe {
            AvxVector {
                v: _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(lo.v), hi.v),
            }
        }
    }

    #[inline(always)]
    pub(crate) fn split(self) -> (AvxVectorSse, AvxVectorSse) {
        unsafe {
            (
                AvxVectorSse {
                    v: _mm256_castps256_ps128(self.v),
                },
                AvxVectorSse {
                    v: _mm256_extractf128_ps::<1>(self.v),
                },
            )
        }
    }
}

impl From<f32> for AvxVectorSse {
    #[inline(always)]
    fn from(v: f32) -> Self {
        AvxVectorSse {
            v: unsafe { _mm_set1_ps(v) },
        }
    }
}

impl From<f32> for AvxVector {
    #[inline(always)]
    fn from(v: f32) -> Self {
        AvxVector {
            v: unsafe { _mm256_set1_ps(v) },
        }
    }
}

impl Sub<AvxVectorSse> for AvxVectorSse {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: AvxVectorSse) -> Self::Output {
        AvxVectorSse {
            v: unsafe { _mm_sub_ps(self.v, rhs.v) },
        }
    }
}

impl Sub<AvxVector> for AvxVector {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: AvxVector) -> Self::Output {
        AvxVector {
            v: unsafe { _mm256_sub_ps(self.v, rhs.v) },
        }
    }
}

impl Add<AvxVectorSse> for AvxVectorSse {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: AvxVectorSse) -> Self::Output {
        AvxVectorSse {
            v: unsafe { _mm_add_ps(self.v, rhs.v) },
        }
    }
}

impl Mul<AvxVectorSse> for AvxVectorSse {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: AvxVectorSse) -> Self::Output {
        AvxVectorSse {
            v: unsafe { _mm_mul_ps(self.v, rhs.v) },
        }
    }
}

impl AvxVector {
    #[inline(always)]
    pub(crate) fn neg_mla(self, b: AvxVector, c: AvxVector) -> Self {
        Self {
            v: unsafe { _mm256_fnmadd_ps(b.v, c.v, self.v) },
        }
    }
}

impl FusedMultiplyNegAdd<AvxVectorSse> for AvxVectorSse {
    #[inline(always)]
    fn neg_mla(&self, b: AvxVectorSse, c: AvxVectorSse) -> Self {
        Self {
            v: unsafe { _mm_fnmadd_ps(b.v, c.v, self.v) },
        }
    }
}

impl Add<AvxVector> for AvxVector {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: AvxVector) -> Self::Output {
        AvxVector {
            v: unsafe { _mm256_add_ps(self.v, rhs.v) },
        }
    }
}

impl Mul<AvxVector> for AvxVector {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: AvxVector) -> Self::Output {
        AvxVector {
            v: unsafe { _mm256_mul_ps(self.v, rhs.v) },
        }
    }
}

impl FusedMultiplyAdd<AvxVectorSse> for AvxVectorSse {
    #[inline(always)]
    fn mla(&self, b: AvxVectorSse, c: AvxVectorSse) -> AvxVectorSse {
        AvxVectorSse {
            v: unsafe { _mm_fmadd_ps(b.v, c.v, self.v) },
        }
    }
}

impl FusedMultiplyAdd<AvxVector> for AvxVector {
    #[inline(always)]
    fn mla(&self, b: AvxVector, c: AvxVector) -> AvxVector {
        AvxVector {
            v: unsafe { _mm256_fmadd_ps(b.v, c.v, self.v) },
        }
    }
}

struct TetrahedralAvxSseFetchVector<'a, const GRID_SIZE: usize> {
    cube: &'a [SseAlignedF32],
}

/// Reads a node of the K-inner 4D LUT with both of its K planes,
/// see [crate::conversions::interpolator::collect_k_inner].
struct TetrahedralAvxFetchVector<'a, const GRID_SIZE: usize> {
    cube: &'a [SseAlignedF32],
}

/// LUT size here is always fixed and its use is hardened at
/// [crate::conversions::interpolator::assert_k_inner_lut].
impl<const GRID_SIZE: usize> Fetcher<AvxVector> for TetrahedralAvxFetchVector<'_, GRID_SIZE> {
    #[inline(always)]
    fn fetch(&self, x: i32, y: i32, z: i32) -> AvxVector {
        let offset = x as u32 * (GRID_SIZE as u32 * GRID_SIZE as u32)
            + y as u32 * GRID_SIZE as u32
            + z as u32;
        self.fetch_at(offset * self.stride())
    }

    /// Both K planes of a node are adjacent, `[at k | at k + 1]`.
    #[inline(always)]
    fn fetch_at(&self, offset: u32) -> AvxVector {
        AvxVector {
            v: unsafe { _mm256_loadu_ps(self.cube.as_ptr().add(offset as usize).cast()) },
        }
    }

    #[inline(always)]
    fn stride(&self) -> u32 {
        k_inner_stride::<GRID_SIZE>() as u32
    }
}

impl<const GRID_SIZE: usize> Fetcher<AvxVectorSse> for TetrahedralAvxSseFetchVector<'_, GRID_SIZE> {
    #[inline(always)]
    fn fetch(&self, x: i32, y: i32, z: i32) -> AvxVectorSse {
        let offset = (x as u32 * (GRID_SIZE as u32 * GRID_SIZE as u32)
            + y as u32 * GRID_SIZE as u32
            + z as u32) as usize;
        self.fetch_at(offset as u32)
    }

    #[inline(always)]
    fn fetch_at(&self, offset: u32) -> AvxVectorSse {
        let offset = offset as usize;
        let jx = unsafe { self.cube.get_unchecked(offset..) };
        AvxVectorSse {
            v: unsafe { _mm_load_ps(jx.as_ptr() as *const f32) },
        }
    }
}

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> TetrahedralAvxFma<GRID_SIZE> {
    #[target_feature(enable = "avx2,fma")]
    unsafe fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
        r: impl Fetcher<AvxVectorSse>,
    ) -> AvxVectorSse {
        let (x, y, z, _, _, _, rx, ry, rz) = load_packed_weights(lut, in_r, in_g, in_b);

        let (base, ox, oy, oz) = scale_offsets(r.stride(), tetra_offsets::<GRID_SIZE>(x, y, z));
        let (w_max, w_mid, w_min, o_max, o_min) = tetra_sort_f32(rx, ry, rz, ox, oy, oz);

        // Walk the tetrahedron along axes ordered by descending weight;
        // the four vertices are picked with selects instead of branching.
        let c0 = r.fetch_at(base);
        let ca = r.fetch_at(base + o_max);
        let cb = r.fetch_at(base + (ox + oy + oz) - o_min);
        let c7 = r.fetch_at(base + (ox + oy + oz));

        let s0 = c0.mla(ca - c0, AvxVectorSse::from(w_max));
        let s1 = s0.mla(cb - ca, AvxVectorSse::from(w_mid));
        s1.mla(c7 - cb, AvxVectorSse::from(w_min))
    }
}

macro_rules! define_interp_avx {
    ($interpolator: ident) => {
        impl<const GRID_SIZE: usize, const BINS: usize, U: AsPrimitive<usize>>
            AvxMdInterpolation<BINS, U> for $interpolator<GRID_SIZE>
        {
            #[inline(always)]
            fn inter3_sse(
                &self,
                table: &[SseAlignedF32],
                in_r: U,
                in_g: U,
                in_b: U,
                lut: &[PackedWeightF32; BINS],
            ) -> AvxVectorSse {
                unsafe {
                    self.interpolate(
                        in_r,
                        in_g,
                        in_b,
                        lut,
                        TetrahedralAvxSseFetchVector::<GRID_SIZE> { cube: table },
                    )
                }
            }
        }
    };
}

#[cfg(feature = "options")]
macro_rules! define_interp_avx_d {
    ($interpolator: ident) => {
        impl<const GRID_SIZE: usize, const BINS: usize, U: AsPrimitive<usize>>
            AvxMdInterpolationDouble<BINS, U> for $interpolator<GRID_SIZE>
        {
            #[inline(always)]
            fn inter3_sse(
                &self,
                table: &[SseAlignedF32],
                in_r: U,
                in_g: U,
                in_b: U,
                lut: &[PackedWeightF32; BINS],
            ) -> (AvxVectorSse, AvxVectorSse) {
                unsafe {
                    self.interpolate(
                        in_r,
                        in_g,
                        in_b,
                        lut,
                        TetrahedralAvxFetchVector::<GRID_SIZE> { cube: table },
                    )
                }
            }
        }
    };
}

#[cfg(feature = "options")]
define_interp_avx!(TetrahedralAvxFma);
#[cfg(feature = "options")]
define_interp_avx!(PyramidalAvxFma);
#[cfg(feature = "options")]
define_interp_avx!(PrismaticAvxFma);
define_interp_avx!(TrilinearAvxFma);
#[cfg(feature = "options")]
define_interp_avx_d!(PrismaticAvxFmaDouble);
#[cfg(feature = "options")]
define_interp_avx_d!(PyramidAvxFmaDouble);

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize, const BINS: usize, U: AsPrimitive<usize>>
    AvxMdInterpolationDouble<BINS, U> for TetrahedralAvxFmaDouble<GRID_SIZE>
{
    #[inline(always)]
    fn inter3_sse(
        &self,
        table: &[SseAlignedF32],
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
    ) -> (AvxVectorSse, AvxVectorSse) {
        unsafe {
            self.interpolate(
                in_r,
                in_g,
                in_b,
                lut,
                TetrahedralAvxFetchVector::<GRID_SIZE> { cube: table },
            )
        }
    }
}

impl<const GRID_SIZE: usize, const BINS: usize, U: AsPrimitive<usize>>
    AvxMdInterpolationDouble<BINS, U> for TrilinearAvxFmaDouble<GRID_SIZE>
{
    #[inline(always)]
    fn inter3_sse(
        &self,
        table: &[SseAlignedF32],
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
    ) -> (AvxVectorSse, AvxVectorSse) {
        unsafe {
            self.interpolate(
                in_r,
                in_g,
                in_b,
                lut,
                TetrahedralAvxFetchVector::<GRID_SIZE> { cube: table },
            )
        }
    }
}

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> PyramidalAvxFma<GRID_SIZE> {
    #[target_feature(enable = "avx2,fma")]
    unsafe fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
        r: impl Fetcher<AvxVectorSse>,
    ) -> AvxVectorSse {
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

        let s0 = c0.mla(c7 - cpq, AvxVectorSse::from(w_m));
        let s1 = s0.mla(cp - c0, AvxVectorSse::from(w_p));
        let s2 = s1.mla(cq - c0, AvxVectorSse::from(w_q));
        s2.mla(c0 - cq - cp + cpq, AvxVectorSse::from(w_p * w_q))
    }
}

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> PrismaticAvxFma<GRID_SIZE> {
    #[target_feature(enable = "avx2,fma")]
    unsafe fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
        r: impl Fetcher<AvxVectorSse>,
    ) -> AvxVectorSse {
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

        let s0 = c0.mla(ch - c0, AvxVectorSse::from(w_hi));
        let s1 = s0.mla(c5 - ch, AvxVectorSse::from(w_lo));
        let s2 = s1.mla(cg - c0, AvxVectorSse::from(dg));
        let s3 = s2.mla(c0 - cg - ch + chg, AvxVectorSse::from(dg * w_hi));
        s3.mla(ch - chg - c5 + c7, AvxVectorSse::from(w_lo * dg))
    }
}

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> PrismaticAvxFmaDouble<GRID_SIZE> {
    #[target_feature(enable = "avx2,fma")]
    unsafe fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
        rv: impl Fetcher<AvxVector>,
    ) -> (AvxVectorSse, AvxVectorSse) {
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

        let s0 = c0.mla(ch - c0, AvxVector::from(w_hi));
        let s1 = s0.mla(c5 - ch, AvxVector::from(w_lo));
        let s2 = s1.mla(cg - c0, AvxVector::from(dg));
        let s3 = s2.mla(c0 - cg - ch + chg, AvxVector::from(dg * w_hi));
        s3.mla(ch - chg - c5 + c7, AvxVector::from(w_lo * dg))
            .split()
    }
}

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> PyramidAvxFmaDouble<GRID_SIZE> {
    #[target_feature(enable = "avx2,fma")]
    unsafe fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
        rv: impl Fetcher<AvxVector>,
    ) -> (AvxVectorSse, AvxVectorSse) {
        let (x, y, z, _, _, _, dr, dg, db) = load_packed_weights(lut, in_r, in_g, in_b);

        let (base, ox, oy, oz) = scale_offsets(rv.stride(), clamped_offsets::<GRID_SIZE>(x, y, z));
        let (w_m, w_p, w_q, o_p, o_q) = pyramid_select(dr, dg, db, ox, oy, oz);

        // The base of the pyramid is always the face of the two selected axes at the cell origin,
        // the apex is the far corner; vertices are picked with selects instead of branching.
        let c0 = rv.fetch_at(base);
        let cp = rv.fetch_at(base + o_p);
        let cq = rv.fetch_at(base + o_q);
        let cpq = rv.fetch_at(base + o_p + o_q);
        let c7 = rv.fetch_at(base + (ox + oy + oz));

        let s0 = c0.mla(c7 - cpq, AvxVector::from(w_m));
        let s1 = s0.mla(cp - c0, AvxVector::from(w_p));
        let s2 = s1.mla(cq - c0, AvxVector::from(w_q));
        s2.mla(c0 - cq - cp + cpq, AvxVector::from(w_p * w_q))
            .split()
    }
}

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> TetrahedralAvxFmaDouble<GRID_SIZE> {
    #[target_feature(enable = "avx2,fma")]
    unsafe fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
        rv: impl Fetcher<AvxVector>,
    ) -> (AvxVectorSse, AvxVectorSse) {
        let (x, y, z, _, _, _, rx, ry, rz) = load_packed_weights(lut, in_r, in_g, in_b);

        let (base, ox, oy, oz) = scale_offsets(rv.stride(), tetra_offsets::<GRID_SIZE>(x, y, z));
        let (w_max, w_mid, w_min, o_max, o_min) = tetra_sort_f32(rx, ry, rz, ox, oy, oz);

        // Walk the tetrahedron along axes ordered by descending weight;
        // the four vertices are picked with selects instead of branching.
        let c0 = rv.fetch_at(base);
        let ca = rv.fetch_at(base + o_max);
        let cb = rv.fetch_at(base + (ox + oy + oz) - o_min);
        let c7 = rv.fetch_at(base + (ox + oy + oz));

        let s0 = c0.mla(ca - c0, AvxVector::from(w_max));
        let s1 = s0.mla(cb - ca, AvxVector::from(w_mid));
        s1.mla(c7 - cb, AvxVector::from(w_min)).split()
    }
}

impl<const GRID_SIZE: usize> TetrahedralAvxSseFetchVector<'_, GRID_SIZE> {
    /// Loads grid node at `offset` together with its `z + 1` neighbour, which is adjacent in memory.
    ///
    /// LUT carries padding entries so it is in bounds for the last node,
    /// see [crate::conversions::interpolator::lut_edge_padding].
    #[inline(always)]
    fn fetch_z_pair(&self, offset: u32) -> AvxVector {
        AvxVector {
            v: unsafe { _mm256_loadu_ps(self.cube.as_ptr().add(offset as usize).cast()) },
        }
    }

    /// Bilinear over x, y for nodes at `z` and `z + 1` at once, returns `[at z | at z + 1]`.
    #[inline(always)]
    fn bilinear_z_pair(&self, x: i32, y: i32, z: i32, w0: AvxVector, w1: AvxVector) -> AvxVector {
        let g = GRID_SIZE as u32;
        let bx = x as u32 * (g * g);
        let bx_n = bx + g * g;
        let by = y as u32 * g + z as u32;
        let by_n = by + g;

        let x000 = self.fetch_z_pair(bx + by);
        let x010 = self.fetch_z_pair(bx + by_n);
        let x011 = self.fetch_z_pair(bx_n + by);
        let x111 = self.fetch_z_pair(bx_n + by_n);

        let c00 = x000.neg_mla(x000, w0).mla(x011, w0);
        let c10 = x010.neg_mla(x010, w0).mla(x111, w0);

        c00.neg_mla(c00, w1).mla(c10, w1)
    }
}

impl<const GRID_SIZE: usize> TrilinearAvxFmaDouble<GRID_SIZE> {
    #[target_feature(enable = "avx2,fma")]
    unsafe fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
        rv: TetrahedralAvxFetchVector<'_, GRID_SIZE>,
    ) -> (AvxVectorSse, AvxVectorSse) {
        let (x, y, z, _, _, _, rx, ry, rz) = load_packed_weights(lut, in_r, in_g, in_b);
        let (n, ox, oy, oz) = scale_offsets(rv.stride(), tetra_offsets::<GRID_SIZE>(x, y, z));

        let w0 = AvxVector::from(rx);
        let w1 = AvxVector::from(ry);
        let w2 = AvxVector::from(rz);

        // every load carries both K planes of a node
        let c000 = rv.fetch_at(n);
        let c100 = rv.fetch_at(n + ox);
        let c010 = rv.fetch_at(n + oy);
        let c110 = rv.fetch_at(n + ox + oy);
        let c001 = rv.fetch_at(n + oz);
        let c101 = rv.fetch_at(n + ox + oz);
        let c011 = rv.fetch_at(n + oy + oz);
        let c111 = rv.fetch_at(n + ox + oy + oz);

        let c00 = c000.neg_mla(c000, w0).mla(c100, w0);
        let c10 = c010.neg_mla(c010, w0).mla(c110, w0);
        let c01 = c001.neg_mla(c001, w0).mla(c101, w0);
        let c11 = c011.neg_mla(c011, w0).mla(c111, w0);

        let c0 = c00.neg_mla(c00, w1).mla(c10, w1);
        let c1 = c01.neg_mla(c01, w1).mla(c11, w1);

        c0.neg_mla(c0, w2).mla(c1, w2).split()
    }
}

impl<const GRID_SIZE: usize> TrilinearAvxFma<GRID_SIZE> {
    #[target_feature(enable = "avx2,fma")]
    unsafe fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
        r: TetrahedralAvxSseFetchVector<'_, GRID_SIZE>,
    ) -> AvxVectorSse {
        let (x, y, z, _, _, _, dr, dg, db) = load_packed_weights(lut, in_r, in_g, in_b);

        let w0 = AvxVector::from(dr);
        let w1 = AvxVector::from(dg);
        let w2 = AvxVectorSse::from(db);

        let z0 = r.bilinear_z_pair(x, y, z, w0, w1);

        let (c0, c1) = z0.split();

        c0.neg_mla(c0, w2).mla(c1, w2)
    }
}

#[cfg(all(test, feature = "options"))]
mod tests {
    use super::*;
    use crate::conversions::interpolator::{BarycentricWeight, PackedWeight};

    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn sse_lanes(v: AvxVectorSse) -> [f32; 4] {
        let mut out = [0f32; 4];
        unsafe {
            _mm_storeu_ps(out.as_mut_ptr(), v.v);
        }
        out
    }

    fn make_table(base: f32) -> Vec<SseAlignedF32> {
        (0..8)
            .map(|offset| {
                let value = base + offset as f32 * 10.0;
                SseAlignedF32([value, value + 1.0, value + 2.0, value + 3.0])
            })
            .collect()
    }

    #[test]
    fn prismatic_double_halves_match_independent_table_interpolation() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }

        let table0 = make_table(10.0);
        let table1 = make_table(1000.0);
        // K-inner layout of the two planes: a node is `[plane 0, plane 1, copy of plane 1]`
        let k_inner = table0
            .iter()
            .zip(table1.iter())
            .flat_map(|(&a, &b)| [a, b, b])
            .collect::<Vec<_>>();
        let weights = [
            PackedWeightF32::pack(BarycentricWeight {
                x: 0,
                x_n: 1,
                w: 0.25,
            }),
            PackedWeightF32::pack(BarycentricWeight {
                x: 0,
                x_n: 1,
                w: 0.5,
            }),
            PackedWeightF32::pack(BarycentricWeight {
                x: 0,
                x_n: 1,
                w: 0.75,
            }),
        ];

        let interpolator = PrismaticAvxFmaDouble::<2> {};
        let single = PrismaticAvxFma::<2> {};
        let (low, high) = interpolator.inter3_sse(&k_inner, 0usize, 1usize, 2usize, &weights);
        let expected_low = single.inter3_sse(&table0, 0usize, 1usize, 2usize, &weights);
        let expected_high = single.inter3_sse(&table1, 0usize, 1usize, 2usize, &weights);

        let low = unsafe { sse_lanes(low) };
        let expected_low = unsafe { sse_lanes(expected_low) };
        assert_eq!(low, expected_low);

        let high = unsafe { sse_lanes(high) };
        let expected_high = unsafe { sse_lanes(expected_high) };
        assert_eq!(high, expected_high);
    }
}
