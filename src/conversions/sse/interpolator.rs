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
    PackedWeightF32, k_inner_stride, load_packed_weights, scale_offsets, tetra_offsets,
};
#[cfg(feature = "options")]
use crate::conversions::interpolator::{
    clamped_offsets, prism_select, pyramid_select, tetra_sort_f32,
};
use crate::math::FusedMultiplyAdd;
use num_traits::AsPrimitive;
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::ops::{Add, Mul, Sub};

#[repr(align(16), C)]
#[derive(Copy, Clone, Default)]
pub(crate) struct SseAlignedF32(pub(crate) [f32; 4]);

#[cfg(feature = "options")]
pub(crate) struct TetrahedralSse<const GRID_SIZE: usize> {}

#[cfg(feature = "options")]
pub(crate) struct PyramidalSse<const GRID_SIZE: usize> {}

#[cfg(feature = "options")]
pub(crate) struct PrismaticSse<const GRID_SIZE: usize> {}

pub(crate) struct TrilinearSse<const GRID_SIZE: usize> {}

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
    pub(crate) v: __m128,
}

impl From<f32> for SseVector {
    #[inline(always)]
    fn from(v: f32) -> Self {
        SseVector {
            v: unsafe { _mm_set1_ps(v) },
        }
    }
}

impl Sub<SseVector> for SseVector {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: SseVector) -> Self::Output {
        SseVector {
            v: unsafe { _mm_sub_ps(self.v, rhs.v) },
        }
    }
}

impl Add<SseVector> for SseVector {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: SseVector) -> Self::Output {
        SseVector {
            v: unsafe { _mm_add_ps(self.v, rhs.v) },
        }
    }
}

impl Mul<SseVector> for SseVector {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: SseVector) -> Self::Output {
        SseVector {
            v: unsafe { _mm_mul_ps(self.v, rhs.v) },
        }
    }
}

impl FusedMultiplyAdd<SseVector> for SseVector {
    #[inline(always)]
    fn mla(&self, b: SseVector, c: SseVector) -> SseVector {
        SseVector {
            v: unsafe { _mm_add_ps(self.v, _mm_mul_ps(b.v, c.v)) },
        }
    }
}

struct TetrahedralSseFetchVector<'a, const GRID_SIZE: usize> {
    cube: &'a [SseAlignedF32],
}

/// LUT size here is always fixed size (GRID_SIZE^3) and its use
/// is hardened at [crate::conversions::interpolator::pack_weights].
impl<const GRID_SIZE: usize> Fetcher<SseVector> for TetrahedralSseFetchVector<'_, GRID_SIZE> {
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
            v: unsafe { _mm_load_ps(jx.as_ptr() as *const _) },
        }
    }
}

/// Reads a plane of the K-inner 4D LUT,
/// see [crate::conversions::interpolator::collect_k_inner].
struct KInnerSseFetchVector<'a, const GRID_SIZE: usize> {
    cube: &'a [SseAlignedF32],
}

/// LUT size here is always fixed and its use is hardened at
/// [crate::conversions::interpolator::assert_k_inner_lut].
impl<const GRID_SIZE: usize> Fetcher<SseVector> for KInnerSseFetchVector<'_, GRID_SIZE> {
    #[inline(always)]
    fn fetch(&self, x: i32, y: i32, z: i32) -> SseVector {
        let offset = x as u32 * (GRID_SIZE as u32 * GRID_SIZE as u32)
            + y as u32 * GRID_SIZE as u32
            + z as u32;
        self.fetch_at(offset * self.stride())
    }

    #[inline(always)]
    fn fetch_at(&self, offset: u32) -> SseVector {
        SseVector {
            v: unsafe { _mm_load_ps(self.cube.as_ptr().add(offset as usize).cast()) },
        }
    }

    #[inline(always)]
    fn stride(&self) -> u32 {
        k_inner_stride::<GRID_SIZE>() as u32
    }
}

/// Interpolates a K plane of a 4D LUT.
///
/// `table` is LUT in the K-inner layout, see [crate::conversions::interpolator::collect_k_inner],
/// starting at the K node.
pub(crate) trait SseMdInterpolationKInner<const BINS: usize, U: AsPrimitive<usize>> {
    fn inter3_sse_k_inner(
        &self,
        table: &[SseAlignedF32],
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
    ) -> SseVector;
}

pub(crate) trait SseMdInterpolation<const BINS: usize, U: AsPrimitive<usize>> {
    fn inter3_sse(
        &self,
        table: &[SseAlignedF32],
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
    ) -> SseVector;
}

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> TetrahedralSse<GRID_SIZE> {
    #[target_feature(enable = "sse4.1")]
    unsafe fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
        r: impl Fetcher<SseVector>,
    ) -> SseVector {
        let (x, y, z, _, _, _, rx, ry, rz) = load_packed_weights(lut, in_r, in_g, in_b);

        let (base, ox, oy, oz) = scale_offsets(r.stride(), tetra_offsets::<GRID_SIZE>(x, y, z));
        let (w_max, w_mid, w_min, o_max, o_min) = tetra_sort_f32(rx, ry, rz, ox, oy, oz);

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
            SseMdInterpolation<BINS, U> for $interpolator<GRID_SIZE>
        {
            #[inline(always)]
            fn inter3_sse(
                &self,
                table: &[SseAlignedF32],
                in_r: U,
                in_g: U,
                in_b: U,
                lut: &[PackedWeightF32; BINS],
            ) -> SseVector {
                unsafe {
                    self.interpolate(
                        in_r,
                        in_g,
                        in_b,
                        lut,
                        TetrahedralSseFetchVector::<GRID_SIZE> { cube: table },
                    )
                }
            }
        }

        impl<const GRID_SIZE: usize, const BINS: usize, U: AsPrimitive<usize>>
            SseMdInterpolationKInner<BINS, U> for $interpolator<GRID_SIZE>
        {
            #[inline(always)]
            fn inter3_sse_k_inner(
                &self,
                table: &[SseAlignedF32],
                in_r: U,
                in_g: U,
                in_b: U,
                lut: &[PackedWeightF32; BINS],
            ) -> SseVector {
                unsafe {
                    self.interpolate(
                        in_r,
                        in_g,
                        in_b,
                        lut,
                        KInnerSseFetchVector::<GRID_SIZE> { cube: table },
                    )
                }
            }
        }
    };
}

#[cfg(feature = "options")]
define_inter_sse!(TetrahedralSse);
#[cfg(feature = "options")]
define_inter_sse!(PyramidalSse);
#[cfg(feature = "options")]
define_inter_sse!(PrismaticSse);
define_inter_sse!(TrilinearSse);

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> PyramidalSse<GRID_SIZE> {
    #[target_feature(enable = "sse4.1")]
    unsafe fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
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
        s2.mla(c0 - cq - cp + cpq, SseVector::from(w_p * w_q))
    }
}

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> PrismaticSse<GRID_SIZE> {
    #[target_feature(enable = "sse4.1")]
    unsafe fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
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
        let s3 = s2.mla(c0 - cg - ch + chg, SseVector::from(dg * w_hi));
        s3.mla(ch - chg - c5 + c7, SseVector::from(w_lo * dg))
    }
}

impl<const GRID_SIZE: usize> TrilinearSse<GRID_SIZE> {
    #[target_feature(enable = "sse4.1")]
    unsafe fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        &self,
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightF32; BINS],
        r: impl Fetcher<SseVector>,
    ) -> SseVector {
        let (x, y, z, _, _, _, dr, dg, db) = load_packed_weights(lut, in_r, in_g, in_b);
        // the upper nodes are always the next ones, weights are zero at the grid edge
        let (n, ox, oy, oz) = scale_offsets(r.stride(), tetra_offsets::<GRID_SIZE>(x, y, z));

        let w0 = SseVector::from(dr);
        let w1 = SseVector::from(dg);
        let w2 = SseVector::from(db);

        let c000 = r.fetch_at(n);
        let c100 = r.fetch_at(n + ox);
        let c010 = r.fetch_at(n + oy);
        let c110 = r.fetch_at(n + ox + oy);
        let c001 = r.fetch_at(n + oz);
        let c101 = r.fetch_at(n + ox + oz);
        let c011 = r.fetch_at(n + oy + oz);
        let c111 = r.fetch_at(n + ox + oy + oz);

        let dx = SseVector::from(1.0 - dr);

        let c00 = (c000 * dx).mla(c100, w0);
        let c10 = (c010 * dx).mla(c110, w0);
        let c01 = (c001 * dx).mla(c101, w0);
        let c11 = (c011 * dx).mla(c111, w0);

        let dy = SseVector::from(1.0 - dg);

        let c0 = (c00 * dy).mla(c10, w1);
        let c1 = (c01 * dy).mla(c11, w1);

        let dz = SseVector::from(1.0 - db);

        (c0 * dz).mla(c1, w2)
    }
}
