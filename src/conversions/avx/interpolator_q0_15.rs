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
    PackedWeightQ0_15, k_inner_stride, load_packed_weights, scale_offsets, tetra_offsets,
};
#[cfg(feature = "options")]
use crate::conversions::interpolator::{
    clamped_offsets, prism_select, pyramid_select, tetra_sort_i16,
};
use crate::math::FusedMultiplyAdd;
use num_traits::AsPrimitive;
use std::arch::x86_64::*;
use std::ops::{Add, Mul, Sub};

#[repr(align(8), C)]
#[derive(Copy, Clone, Default)]
pub(crate) struct AvxAlignedI16(pub(crate) [i16; 4]);

#[cfg(feature = "options")]
pub(crate) struct TetrahedralAvxQ0_15<const GRID_SIZE: usize> {}

#[cfg(feature = "options")]
pub(crate) struct PyramidalAvxQ0_15<const GRID_SIZE: usize> {}

#[cfg(feature = "options")]
pub(crate) struct PrismaticAvxQ0_15<const GRID_SIZE: usize> {}

pub(crate) struct TrilinearAvxQ0_15<const GRID_SIZE: usize> {}

#[cfg(feature = "options")]
pub(crate) struct PrismaticAvxQ0_15Double<const GRID_SIZE: usize> {}

pub(crate) struct TrilinearAvxQ0_15Double<const GRID_SIZE: usize> {}

#[cfg(feature = "options")]
pub(crate) struct PyramidAvxFmaQ0_15Double<const GRID_SIZE: usize> {}

#[cfg(feature = "options")]
pub(crate) struct TetrahedralAvxQ0_15Double<const GRID_SIZE: usize> {}

/// Interpolates both K planes of a 4D LUT at once.
///
/// `table` is LUT in the K-inner layout, see [crate::conversions::interpolator::collect_k_inner],
/// starting at the K node; the result is `[at k | at k + 1]`.
pub(crate) trait AvxMdInterpolationQ0_15Double<const BINS: usize, U: AsPrimitive<usize>> {
    fn inter3_sse(
        &self,
        table: &[AvxAlignedI16],
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
    ) -> AvxVectorQ0_15Sse;
}

pub(crate) trait AvxMdInterpolationQ0_15<const BINS: usize, U: AsPrimitive<usize>> {
    fn inter3_sse(
        &self,
        table: &[AvxAlignedI16],
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
    ) -> AvxVectorQ0_15Sse;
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
pub(crate) struct AvxVectorQ0_15Sse {
    pub(crate) v: __m128i,
}

#[derive(Copy, Clone)]
#[repr(transparent)]
pub(crate) struct AvxVectorQ0_15 {
    pub(crate) v: __m256i,
}

impl AvxVectorQ0_15 {
    #[inline(always)]
    pub(crate) fn from_sse(lo: AvxVectorQ0_15Sse, hi: AvxVectorQ0_15Sse) -> AvxVectorQ0_15 {
        unsafe {
            AvxVectorQ0_15 {
                v: _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo.v), hi.v),
            }
        }
    }

    #[inline(always)]
    pub(crate) fn split(self) -> (AvxVectorQ0_15Sse, AvxVectorQ0_15Sse) {
        unsafe {
            (
                AvxVectorQ0_15Sse {
                    v: _mm256_castsi256_si128(self.v),
                },
                AvxVectorQ0_15Sse {
                    v: _mm256_extracti128_si256::<1>(self.v),
                },
            )
        }
    }
}

impl From<i16> for AvxVectorQ0_15Sse {
    #[inline(always)]
    fn from(v: i16) -> Self {
        AvxVectorQ0_15Sse {
            v: unsafe { _mm_set1_epi16(v) },
        }
    }
}

impl From<i16> for AvxVectorQ0_15 {
    #[inline(always)]
    fn from(v: i16) -> Self {
        AvxVectorQ0_15 {
            v: unsafe { _mm256_set1_epi16(v) },
        }
    }
}

impl Sub<AvxVectorQ0_15Sse> for AvxVectorQ0_15Sse {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: AvxVectorQ0_15Sse) -> Self::Output {
        AvxVectorQ0_15Sse {
            v: unsafe { _mm_sub_epi16(self.v, rhs.v) },
        }
    }
}

impl Sub<AvxVectorQ0_15> for AvxVectorQ0_15 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: AvxVectorQ0_15) -> Self::Output {
        AvxVectorQ0_15 {
            v: unsafe { _mm256_sub_epi16(self.v, rhs.v) },
        }
    }
}

impl Add<AvxVectorQ0_15Sse> for AvxVectorQ0_15Sse {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: AvxVectorQ0_15Sse) -> Self::Output {
        AvxVectorQ0_15Sse {
            v: unsafe { _mm_add_epi16(self.v, rhs.v) },
        }
    }
}

impl Mul<AvxVectorQ0_15Sse> for AvxVectorQ0_15Sse {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: AvxVectorQ0_15Sse) -> Self::Output {
        AvxVectorQ0_15Sse {
            v: unsafe { _mm_mulhrs_epi16(self.v, rhs.v) },
        }
    }
}

impl Add<AvxVectorQ0_15> for AvxVectorQ0_15 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: AvxVectorQ0_15) -> Self::Output {
        AvxVectorQ0_15 {
            v: unsafe { _mm256_add_epi16(self.v, rhs.v) },
        }
    }
}

impl Mul<AvxVectorQ0_15> for AvxVectorQ0_15 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: AvxVectorQ0_15) -> Self::Output {
        AvxVectorQ0_15 {
            v: unsafe { _mm256_mulhrs_epi16(self.v, rhs.v) },
        }
    }
}

impl FusedMultiplyAdd<AvxVectorQ0_15Sse> for AvxVectorQ0_15Sse {
    #[inline(always)]
    fn mla(&self, b: AvxVectorQ0_15Sse, c: AvxVectorQ0_15Sse) -> AvxVectorQ0_15Sse {
        AvxVectorQ0_15Sse {
            v: unsafe { _mm_add_epi16(_mm_mulhrs_epi16(b.v, c.v), self.v) },
        }
    }
}

impl FusedMultiplyAdd<AvxVectorQ0_15> for AvxVectorQ0_15 {
    #[inline(always)]
    fn mla(&self, b: AvxVectorQ0_15, c: AvxVectorQ0_15) -> AvxVectorQ0_15 {
        AvxVectorQ0_15 {
            v: unsafe { _mm256_add_epi16(_mm256_mulhrs_epi16(b.v, c.v), self.v) },
        }
    }
}

struct TetrahedralAvxSseFetchVector<'a, const GRID_SIZE: usize> {
    cube: &'a [AvxAlignedI16],
}

/// Reads a node of the K-inner 4D LUT with both of its K planes.
struct KInnerAvxFetchVector<'a, const GRID_SIZE: usize> {
    cube: &'a [AvxAlignedI16],
}

/// LUT size here is always fixed and its use is hardened at
/// [crate::conversions::interpolator::assert_k_inner_lut].
impl<const GRID_SIZE: usize> Fetcher<AvxVectorQ0_15Sse> for KInnerAvxFetchVector<'_, GRID_SIZE> {
    #[inline(always)]
    fn fetch(&self, x: i32, y: i32, z: i32) -> AvxVectorQ0_15Sse {
        let offset = x as u32 * (GRID_SIZE as u32 * GRID_SIZE as u32)
            + y as u32 * GRID_SIZE as u32
            + z as u32;
        self.fetch_at(offset * self.stride())
    }

    #[inline(always)]
    fn fetch_at(&self, offset: u32) -> AvxVectorQ0_15Sse {
        AvxVectorQ0_15Sse {
            v: unsafe { _mm_loadu_si128(self.cube.as_ptr().add(offset as usize).cast()) },
        }
    }

    #[inline(always)]
    fn stride(&self) -> u32 {
        k_inner_stride::<GRID_SIZE>() as u32
    }
}

impl<const GRID_SIZE: usize> Fetcher<AvxVectorQ0_15Sse>
    for TetrahedralAvxSseFetchVector<'_, GRID_SIZE>
{
    #[inline(always)]
    fn fetch(&self, x: i32, y: i32, z: i32) -> AvxVectorQ0_15Sse {
        let offset = (x as u32 * (GRID_SIZE as u32 * GRID_SIZE as u32)
            + y as u32 * GRID_SIZE as u32
            + z as u32) as usize;
        self.fetch_at(offset as u32)
    }

    #[inline(always)]
    fn fetch_at(&self, offset: u32) -> AvxVectorQ0_15Sse {
        let offset = offset as usize;
        let jx = unsafe { self.cube.get_unchecked(offset..) };
        AvxVectorQ0_15Sse {
            v: unsafe { _mm_loadu_si64(jx.as_ptr() as *const _) },
        }
    }
}

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> TetrahedralAvxQ0_15<GRID_SIZE> {
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
        r: impl Fetcher<AvxVectorQ0_15Sse>,
    ) -> AvxVectorQ0_15Sse {
        let (x, y, z, _, _, _, rx, ry, rz) = load_packed_weights(lut, in_r, in_g, in_b);

        let (base, ox, oy, oz) = scale_offsets(r.stride(), tetra_offsets::<GRID_SIZE>(x, y, z));
        let (w_max, w_mid, w_min, o_max, o_min) = tetra_sort_i16(rx, ry, rz, ox, oy, oz);

        // Walk the tetrahedron along axes ordered by descending weight;
        // the four vertices are picked with selects instead of branching.
        let c0 = r.fetch_at(base);
        let ca = r.fetch_at(base + o_max);
        let cb = r.fetch_at(base + (ox + oy + oz) - o_min);
        let c7 = r.fetch_at(base + (ox + oy + oz));

        let s0 = c0.mla(ca - c0, AvxVectorQ0_15Sse::from(w_max));
        let s1 = s0.mla(cb - ca, AvxVectorQ0_15Sse::from(w_mid));
        s1.mla(c7 - cb, AvxVectorQ0_15Sse::from(w_min))
    }
}

macro_rules! define_interp_avx {
    ($interpolator: ident) => {
        impl<const GRID_SIZE: usize, const BINS: usize, U: AsPrimitive<usize>>
            AvxMdInterpolationQ0_15<BINS, U> for $interpolator<GRID_SIZE>
        {
            #[inline(always)]
            fn inter3_sse(
                &self,
                table: &[AvxAlignedI16],
                in_r: U,
                in_g: U,
                in_b: U,
                lut: &[PackedWeightQ0_15; BINS],
            ) -> AvxVectorQ0_15Sse {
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
    ($interpolator: ident, $single: ident) => {
        impl<const GRID_SIZE: usize, const BINS: usize, U: AsPrimitive<usize>>
            AvxMdInterpolationQ0_15Double<BINS, U> for $interpolator<GRID_SIZE>
        {
            #[inline(always)]
            fn inter3_sse(
                &self,
                table: &[AvxAlignedI16],
                in_r: U,
                in_g: U,
                in_b: U,
                lut: &[PackedWeightQ0_15; BINS],
            ) -> AvxVectorQ0_15Sse {
                // lanes of both K planes go through the same arithmetic in one register
                unsafe {
                    $single::<GRID_SIZE> {}.interpolate(
                        in_r,
                        in_g,
                        in_b,
                        lut,
                        KInnerAvxFetchVector::<GRID_SIZE> { cube: table },
                    )
                }
            }
        }
    };
}

#[cfg(feature = "options")]
define_interp_avx!(TetrahedralAvxQ0_15);
#[cfg(feature = "options")]
define_interp_avx!(PyramidalAvxQ0_15);
#[cfg(feature = "options")]
define_interp_avx!(PrismaticAvxQ0_15);
define_interp_avx!(TrilinearAvxQ0_15);
#[cfg(feature = "options")]
define_interp_avx_d!(PrismaticAvxQ0_15Double, PrismaticAvxQ0_15);
#[cfg(feature = "options")]
define_interp_avx_d!(PyramidAvxFmaQ0_15Double, PyramidalAvxQ0_15);
#[cfg(feature = "options")]
define_interp_avx_d!(TetrahedralAvxQ0_15Double, TetrahedralAvxQ0_15);

impl<const GRID_SIZE: usize, const BINS: usize, U: AsPrimitive<usize>>
    AvxMdInterpolationQ0_15Double<BINS, U> for TrilinearAvxQ0_15Double<GRID_SIZE>
{
    fn inter3_sse(
        &self,
        table: &[AvxAlignedI16],
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
    ) -> AvxVectorQ0_15Sse {
        unsafe {
            self.interpolate(
                in_r,
                in_g,
                in_b,
                lut,
                KInnerAvxFetchVector::<GRID_SIZE> { cube: table },
            )
        }
    }
}

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> PyramidalAvxQ0_15<GRID_SIZE> {
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
        r: impl Fetcher<AvxVectorQ0_15Sse>,
    ) -> AvxVectorQ0_15Sse {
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

        let s0 = c0.mla(c7 - cpq, AvxVectorQ0_15Sse::from(w_m));
        let s1 = s0.mla(cp - c0, AvxVectorQ0_15Sse::from(w_p));
        let s2 = s1.mla(cq - c0, AvxVectorQ0_15Sse::from(w_q));
        s2.mla(
            c0 - cq - cp + cpq,
            AvxVectorQ0_15Sse::from(w_p) * AvxVectorQ0_15Sse::from(w_q),
        )
    }
}

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> PrismaticAvxQ0_15<GRID_SIZE> {
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
        r: impl Fetcher<AvxVectorQ0_15Sse>,
    ) -> AvxVectorQ0_15Sse {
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

        let s0 = c0.mla(ch - c0, AvxVectorQ0_15Sse::from(w_hi));
        let s1 = s0.mla(c5 - ch, AvxVectorQ0_15Sse::from(w_lo));
        let s2 = s1.mla(cg - c0, AvxVectorQ0_15Sse::from(dg));
        let s3 = s2.mla(
            c0 - cg - ch + chg,
            AvxVectorQ0_15Sse::from(dg) * AvxVectorQ0_15Sse::from(w_hi),
        );
        s3.mla(
            ch - chg - c5 + c7,
            AvxVectorQ0_15Sse::from(w_lo) * AvxVectorQ0_15Sse::from(dg),
        )
    }
}

impl<const GRID_SIZE: usize> TetrahedralAvxSseFetchVector<'_, GRID_SIZE> {
    /// Loads grid node at `offset` together with its `z + 1` neighbour, which is adjacent in memory.
    ///
    /// LUT carries padding entries so it is in bounds for the last node,
    /// see [crate::conversions::interpolator::lut_edge_padding].
    #[inline(always)]
    fn fetch_z_pair(&self, offset: u32) -> AvxVectorQ0_15Sse {
        AvxVectorQ0_15Sse {
            v: unsafe { _mm_loadu_si128(self.cube.as_ptr().add(offset as usize).cast()) },
        }
    }
}

/// `a + (b - a) * t` in Q0.15
#[inline]
#[target_feature(enable = "avx2")]
fn lerp_q0_15(a: __m256i, b: __m256i, t: __m256i) -> __m256i {
    _mm256_add_epi16(a, _mm256_mulhrs_epi16(_mm256_subs_epi16(b, a), t))
}

/// `a + (b - a) * t` in Q0.15
#[inline]
#[target_feature(enable = "avx2")]
fn lerp_q0_15_sse(a: __m128i, b: __m128i, t: __m128i) -> __m128i {
    _mm_add_epi16(a, _mm_mulhrs_epi16(_mm_subs_epi16(b, a), t))
}

impl<const GRID_SIZE: usize> TrilinearAvxQ0_15Double<GRID_SIZE> {
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
        r: KInnerAvxFetchVector<'_, GRID_SIZE>,
    ) -> AvxVectorQ0_15Sse {
        let (x, y, z, _, _, _, rx, ry, rz) = load_packed_weights(lut, in_r, in_g, in_b);

        let w0 = _mm256_set1_epi16(rx);
        let w1 = _mm256_set1_epi16(ry);
        let w2 = _mm_set1_epi16(rz);

        let (n, ox, oy, oz) = scale_offsets(r.stride(), tetra_offsets::<GRID_SIZE>(x, y, z));

        // every load is `[at k | at k + 1]`, halves of a vector are `z` and `z + 1`
        let pair = |n: u32| AvxVectorQ0_15::from_sse(r.fetch_at(n), r.fetch_at(n + oz)).v;

        let c00 = pair(n);
        let c10 = pair(n + ox);
        let c01 = pair(n + oy);
        let c11 = pair(n + ox + oy);

        let c0 = lerp_q0_15(c00, c10, w0);
        let c1 = lerp_q0_15(c01, c11, w0);

        let (c0, c1) = AvxVectorQ0_15 {
            v: lerp_q0_15(c0, c1, w1),
        }
        .split();

        AvxVectorQ0_15Sse {
            v: lerp_q0_15_sse(c0.v, c1.v, w2),
        }
    }
}

impl<const GRID_SIZE: usize> TrilinearAvxQ0_15<GRID_SIZE> {
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
        r: TetrahedralAvxSseFetchVector<'_, GRID_SIZE>,
    ) -> AvxVectorQ0_15Sse {
        let (x, y, z, _, _, _, dr, dg, db) = load_packed_weights(lut, in_r, in_g, in_b);

        let w0 = _mm256_set1_epi16(dr);
        let w1 = _mm_set1_epi16(dg);
        let w2 = _mm_set1_epi16(db);

        let g = GRID_SIZE as u32;
        let bx = x as u32 * (g * g);
        let bx_n = bx + g * g;
        let by = y as u32 * g + z as u32;
        let by_n = by + g;

        // [c000 c001 | c010 c011], [c100 c101 | c110 c111]
        let x0 = AvxVectorQ0_15::from_sse(r.fetch_z_pair(bx + by), r.fetch_z_pair(bx + by_n));
        let x1 = AvxVectorQ0_15::from_sse(r.fetch_z_pair(bx_n + by), r.fetch_z_pair(bx_n + by_n));

        let (c0, c1) = AvxVectorQ0_15 {
            v: lerp_q0_15(x0.v, x1.v, w0),
        }
        .split();

        let c = lerp_q0_15_sse(c0.v, c1.v, w1);

        // only lower half is meaningful afterwards
        AvxVectorQ0_15Sse {
            v: lerp_q0_15_sse(c, _mm_srli_si128::<8>(c), w2),
        }
    }
}

#[cfg(all(test, feature = "options"))]
mod tests {
    use super::*;
    use crate::conversions::interpolator::{BarycentricWeight, PackedWeight};

    #[target_feature(enable = "avx2")]
    unsafe fn sse_lanes(v: AvxVectorQ0_15Sse) -> [i16; 8] {
        let mut out = [0i16; 8];
        unsafe {
            _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, v.v);
        }
        out
    }

    fn make_table(base: i16) -> Vec<AvxAlignedI16> {
        (0..8)
            .map(|offset| {
                let value = base + offset * 10;
                AvxAlignedI16([value, value + 1, value + 2, value + 3])
            })
            .collect()
    }

    #[test]
    fn prismatic_double_halves_match_independent_table_interpolation() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }

        let table0 = make_table(10);
        let table1 = make_table(1000);
        // K-inner layout of the two planes: a node is `[plane 0, plane 1, copy of plane 1]`
        let k_inner = table0
            .iter()
            .zip(table1.iter())
            .flat_map(|(&a, &b)| [a, b, b])
            .collect::<Vec<_>>();
        let weights = [
            PackedWeightQ0_15::pack(BarycentricWeight {
                x: 0,
                x_n: 1,
                w: 8192,
            }),
            PackedWeightQ0_15::pack(BarycentricWeight {
                x: 0,
                x_n: 1,
                w: 16384,
            }),
            PackedWeightQ0_15::pack(BarycentricWeight {
                x: 0,
                x_n: 1,
                w: 24576,
            }),
        ];

        let interpolator = PrismaticAvxQ0_15Double::<2> {};
        let single = PrismaticAvxQ0_15::<2> {};
        let both = interpolator.inter3_sse(&k_inner, 0usize, 1usize, 2usize, &weights);
        let expected_low = single.inter3_sse(&table0, 0usize, 1usize, 2usize, &weights);
        let expected_high = single.inter3_sse(&table1, 0usize, 1usize, 2usize, &weights);

        let both = unsafe { sse_lanes(both) };
        let expected_low = unsafe { sse_lanes(expected_low) };
        let expected_high = unsafe { sse_lanes(expected_high) };
        assert_eq!(both[..4], expected_low[..4]);
        assert_eq!(both[4..], expected_high[..4]);
    }
}
