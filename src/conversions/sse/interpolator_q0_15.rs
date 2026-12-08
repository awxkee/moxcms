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
#![cfg(feature = "sse_luts")]
use crate::conversions::interpolator::{
    PackedWeightQ0_15, k_inner_stride, load_packed_weights, scale_offsets, tetra_offsets,
};
#[cfg(feature = "options")]
use crate::conversions::interpolator::{
    clamped_offsets, prism_select, pyramid_select, tetra_sort_i16,
};
use crate::math::FusedMultiplyAdd;
use num_traits::AsPrimitive;
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::ops::{Add, Mul, Sub};

#[repr(align(8), C)]
#[derive(Copy, Clone, Default)]
pub(crate) struct SseAlignedI16x4(pub(crate) [i16; 4]);

#[cfg(feature = "options")]
pub(crate) struct TetrahedralSseQ0_15<const GRID_SIZE: usize> {}

#[cfg(feature = "options")]
pub(crate) struct PyramidalSseQ0_15<const GRID_SIZE: usize> {}

#[cfg(feature = "options")]
pub(crate) struct PrismaticSseQ0_15<const GRID_SIZE: usize> {}

pub(crate) struct TrilinearSseQ0_15<const GRID_SIZE: usize> {}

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
pub(crate) struct SseVector {
    pub(crate) v: __m128i,
}

impl From<i16> for SseVector {
    #[inline(always)]
    fn from(v: i16) -> Self {
        SseVector {
            v: unsafe { _mm_set1_epi16(v) },
        }
    }
}

impl Sub<SseVector> for SseVector {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: SseVector) -> Self::Output {
        SseVector {
            v: unsafe { _mm_sub_epi16(self.v, rhs.v) },
        }
    }
}

impl Add<SseVector> for SseVector {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: SseVector) -> Self::Output {
        SseVector {
            v: unsafe { _mm_add_epi16(self.v, rhs.v) },
        }
    }
}

impl Mul<SseVector> for SseVector {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: SseVector) -> Self::Output {
        SseVector {
            v: unsafe { _mm_mulhrs_epi16(self.v, rhs.v) },
        }
    }
}

impl FusedMultiplyAdd<SseVector> for SseVector {
    #[inline(always)]
    fn mla(&self, b: SseVector, c: SseVector) -> SseVector {
        SseVector {
            v: unsafe { _mm_add_epi16(self.v, _mm_mulhrs_epi16(b.v, c.v)) },
        }
    }
}

struct TetrahedralSseQ0_15FetchVector<'a, const GRID_SIZE: usize> {
    cube: &'a [SseAlignedI16x4],
}

/// LUT size here is always fixed size (GRID_SIZE^3) and its use
/// is hardened at [crate::conversions::interpolator::pack_weights].
impl<const GRID_SIZE: usize> Fetcher<SseVector> for TetrahedralSseQ0_15FetchVector<'_, GRID_SIZE> {
    #[inline(always)]
    fn fetch(&self, x: i32, y: i32, z: i32) -> SseVector {
        let offset = (x as u32 * (GRID_SIZE as u32 * GRID_SIZE as u32)
            + y as u32 * GRID_SIZE as u32
            + z as u32) as usize;
        self.fetch_at(offset as u32)
    }

    #[inline(always)]
    fn fetch_at(&self, offset: u32) -> SseVector {
        let offset = offset as usize;
        let jx = unsafe { self.cube.get_unchecked(offset..) };
        SseVector {
            v: unsafe { _mm_loadu_si64(jx.as_ptr() as *const _) },
        }
    }
}

/// Reads a node of the K-inner 4D LUT with both of its K planes,
/// see [crate::conversions::interpolator::collect_k_inner].
struct KInnerSseQ0_15FetchVector<'a, const GRID_SIZE: usize> {
    cube: &'a [SseAlignedI16x4],
}

/// LUT size here is always fixed and its use is hardened at
/// [crate::conversions::interpolator::assert_k_inner_lut].
impl<const GRID_SIZE: usize> Fetcher<SseVector> for KInnerSseQ0_15FetchVector<'_, GRID_SIZE> {
    #[inline(always)]
    fn fetch(&self, x: i32, y: i32, z: i32) -> SseVector {
        let offset = x as u32 * (GRID_SIZE as u32 * GRID_SIZE as u32)
            + y as u32 * GRID_SIZE as u32
            + z as u32;
        self.fetch_at(offset * self.stride())
    }

    /// Both K planes of a node are adjacent, `[at k | at k + 1]`.
    #[inline(always)]
    fn fetch_at(&self, offset: u32) -> SseVector {
        SseVector {
            v: unsafe { _mm_loadu_si128(self.cube.as_ptr().add(offset as usize).cast()) },
        }
    }

    #[inline(always)]
    fn stride(&self) -> u32 {
        k_inner_stride::<GRID_SIZE>() as u32
    }
}

/// Interpolates both K planes of a 4D LUT at once.
///
/// `table` is LUT in the K-inner layout, see [crate::conversions::interpolator::collect_k_inner],
/// starting at the K node; the result is `[at k | at k + 1]`.
pub(crate) trait SseMdInterpolationQ0_15Double<const BINS: usize, U: AsPrimitive<usize>> {
    fn inter3_sse_k_pair(
        &self,
        table: &[SseAlignedI16x4],
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
    ) -> SseVector;
}

pub(crate) trait SseMdInterpolationQ0_15<const BINS: usize, U: AsPrimitive<usize>> {
    fn inter3_sse(
        &self,
        cube: &[SseAlignedI16x4],
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
    ) -> SseVector;
}

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> TetrahedralSseQ0_15<GRID_SIZE> {
    #[target_feature(enable = "sse4.1")]
    unsafe fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
        r: impl Fetcher<SseVector>,
    ) -> SseVector {
        let (x, y, z, _, _, _, rx, ry, rz) = load_packed_weights(lut, in_r, in_g, in_b);

        let (base, ox, oy, oz) = scale_offsets(r.stride(), tetra_offsets::<GRID_SIZE>(x, y, z));
        let (w_max, w_mid, w_min, o_max, o_min) = tetra_sort_i16(rx, ry, rz, ox, oy, oz);

        // Walk the tetrahedron along axes ordered by descending weight;
        // the four vertices are picked with selects instead of branching.
        let c0 = r.fetch_at(base);
        let ca = r.fetch_at(base + o_max);
        let cb = r.fetch_at(base + (ox + oy + oz) - o_min);
        let c7 = r.fetch_at(base + (ox + oy + oz));

        let s0 = c0.mla(ca - c0, SseVector::from(w_max));
        let s1 = s0.mla(cb - ca, SseVector::from(w_mid));
        s1.mla(c7 - cb, SseVector::from(w_min))
    }
}

macro_rules! define_inter_sse {
    ($interpolator: ident) => {
        impl<const GRID_SIZE: usize, const BINS: usize, U: AsPrimitive<usize>>
            SseMdInterpolationQ0_15<BINS, U> for $interpolator<GRID_SIZE>
        {
            fn inter3_sse(
                &self,
                table: &[SseAlignedI16x4],
                in_r: U,
                in_g: U,
                in_b: U,
                lut: &[PackedWeightQ0_15; BINS],
            ) -> SseVector {
                unsafe {
                    self.interpolate(
                        in_r,
                        in_g,
                        in_b,
                        lut,
                        TetrahedralSseQ0_15FetchVector::<GRID_SIZE> { cube: table },
                    )
                }
            }
        }
    };
}

#[cfg(feature = "options")]
define_inter_sse!(TetrahedralSseQ0_15);
#[cfg(feature = "options")]
define_inter_sse!(PyramidalSseQ0_15);
#[cfg(feature = "options")]
define_inter_sse!(PrismaticSseQ0_15);
define_inter_sse!(TrilinearSseQ0_15);

#[cfg(feature = "options")]
macro_rules! define_inter_sse_k_pair {
    ($interpolator: ident) => {
        impl<const GRID_SIZE: usize, const BINS: usize, U: AsPrimitive<usize>>
            SseMdInterpolationQ0_15Double<BINS, U> for $interpolator<GRID_SIZE>
        {
            fn inter3_sse_k_pair(
                &self,
                table: &[SseAlignedI16x4],
                in_r: U,
                in_g: U,
                in_b: U,
                lut: &[PackedWeightQ0_15; BINS],
            ) -> SseVector {
                // lanes of both K planes go through the same arithmetic in one register
                unsafe {
                    self.interpolate(
                        in_r,
                        in_g,
                        in_b,
                        lut,
                        KInnerSseQ0_15FetchVector::<GRID_SIZE> { cube: table },
                    )
                }
            }
        }
    };
}

#[cfg(feature = "options")]
define_inter_sse_k_pair!(TetrahedralSseQ0_15);
#[cfg(feature = "options")]
define_inter_sse_k_pair!(PyramidalSseQ0_15);
#[cfg(feature = "options")]
define_inter_sse_k_pair!(PrismaticSseQ0_15);

impl<const GRID_SIZE: usize, const BINS: usize, U: AsPrimitive<usize>>
    SseMdInterpolationQ0_15Double<BINS, U> for TrilinearSseQ0_15<GRID_SIZE>
{
    fn inter3_sse_k_pair(
        &self,
        table: &[SseAlignedI16x4],
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
    ) -> SseVector {
        unsafe {
            self.interpolate_k_pair(
                in_r,
                in_g,
                in_b,
                lut,
                KInnerSseQ0_15FetchVector::<GRID_SIZE> { cube: table },
            )
        }
    }
}

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> PyramidalSseQ0_15<GRID_SIZE> {
    #[target_feature(enable = "sse4.1")]
    unsafe fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
        r: impl Fetcher<SseVector>,
    ) -> SseVector {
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

        let s0 = c0.mla(c7 - cpq, SseVector::from(w_m));
        let s1 = s0.mla(cp - c0, SseVector::from(w_p));
        let s2 = s1.mla(cq - c0, SseVector::from(w_q));
        s2.mla(
            c0 - cq - cp + cpq,
            SseVector::from(w_p) * SseVector::from(w_q),
        )
    }
}

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> PrismaticSseQ0_15<GRID_SIZE> {
    #[target_feature(enable = "sse4.1")]
    unsafe fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
        r: impl Fetcher<SseVector>,
    ) -> SseVector {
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

        let s0 = c0.mla(ch - c0, SseVector::from(w_hi));
        let s1 = s0.mla(c5 - ch, SseVector::from(w_lo));
        let s2 = s1.mla(cg - c0, SseVector::from(dg));
        let s3 = s2.mla(
            c0 - cg - ch + chg,
            SseVector::from(dg) * SseVector::from(w_hi),
        );
        s3.mla(
            ch - chg - c5 + c7,
            SseVector::from(w_lo) * SseVector::from(dg),
        )
    }
}

impl<const GRID_SIZE: usize> TetrahedralSseQ0_15FetchVector<'_, GRID_SIZE> {
    /// Loads grid node at `offset` together with its `z + 1` neighbour, which is adjacent in memory.
    ///
    /// LUT carries padding entries so it is in bounds for the last node,
    /// see [crate::conversions::interpolator::lut_edge_padding].
    #[inline(always)]
    fn fetch_z_pair(&self, offset: u32) -> __m128i {
        unsafe { _mm_loadu_si128(self.cube.as_ptr().add(offset as usize).cast()) }
    }
}

/// `a + (b - a) * t` in Q0.15
#[inline]
#[target_feature(enable = "sse4.1")]
fn lerp_q0_15(a: __m128i, b: __m128i, t: __m128i) -> __m128i {
    _mm_add_epi16(a, _mm_mulhrs_epi16(_mm_subs_epi16(b, a), t))
}

impl<const GRID_SIZE: usize> TrilinearSseQ0_15<GRID_SIZE> {
    /// Trilinear for both K planes of a 4D LUT, returns `[at k | at k + 1]`.
    #[target_feature(enable = "sse4.1")]
    unsafe fn interpolate_k_pair<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
        r: KInnerSseQ0_15FetchVector<'_, GRID_SIZE>,
    ) -> SseVector {
        let (x, y, z, _, _, _, dr, dg, db) = load_packed_weights(lut, in_r, in_g, in_b);
        let (n, ox, oy, oz) = scale_offsets(r.stride(), tetra_offsets::<GRID_SIZE>(x, y, z));

        let w0 = _mm_set1_epi16(dr);
        let w1 = _mm_set1_epi16(dg);
        let w2 = _mm_set1_epi16(db);

        // every load carries both K planes of a node
        let c00 = lerp_q0_15(r.fetch_at(n).v, r.fetch_at(n + ox).v, w0);
        let c10 = lerp_q0_15(r.fetch_at(n + oy).v, r.fetch_at(n + ox + oy).v, w0);
        let c01 = lerp_q0_15(r.fetch_at(n + oz).v, r.fetch_at(n + ox + oz).v, w0);
        let c11 = lerp_q0_15(
            r.fetch_at(n + oy + oz).v,
            r.fetch_at(n + ox + oy + oz).v,
            w0,
        );

        let c0 = lerp_q0_15(c00, c10, w1);
        let c1 = lerp_q0_15(c01, c11, w1);

        SseVector {
            v: lerp_q0_15(c0, c1, w2),
        }
    }

    #[target_feature(enable = "sse4.1")]
    unsafe fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
        r: TetrahedralSseQ0_15FetchVector<'_, GRID_SIZE>,
    ) -> SseVector {
        let (x, y, z, _, _, _, dr, dg, db) = load_packed_weights(lut, in_r, in_g, in_b);

        let w0 = _mm_set1_epi16(dr);
        let w1 = _mm_set1_epi16(dg);
        let w2 = _mm_set1_epi16(db);

        let g = GRID_SIZE as u32;
        let bx = x as u32 * (g * g);
        let bx_n = bx + g * g;
        let by = y as u32 * g + z as u32;
        let by_n = by + g;

        // each vector is `[at z | at z + 1]`
        let c00 = r.fetch_z_pair(bx + by);
        let c10 = r.fetch_z_pair(bx_n + by);
        let c01 = r.fetch_z_pair(bx + by_n);
        let c11 = r.fetch_z_pair(bx_n + by_n);

        let c0 = lerp_q0_15(c00, c10, w0);
        let c1 = lerp_q0_15(c01, c11, w0);

        let c = lerp_q0_15(c0, c1, w1);

        // only lower half is meaningful afterwards
        SseVector {
            v: lerp_q0_15(c, _mm_srli_si128::<8>(c), w2),
        }
    }
}
