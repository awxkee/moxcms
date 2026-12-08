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
#![cfg(feature = "neon_luts")]
use crate::conversions::interpolator::{
    PackedWeightQ0_15, k_inner_stride, load_packed_weights, scale_offsets, tetra_offsets,
};
#[cfg(feature = "options")]
use crate::conversions::interpolator::{
    clamped_offsets, prism_select, pyramid_select, tetra_sort_i16,
};
use crate::conversions::simd::aarch64::vld1_s16;
use num_traits::AsPrimitive;
use std::arch::aarch64::*;
use std::ops::{Add, Mul, Sub};

#[repr(align(8), C)]
#[derive(Copy, Clone, Default)]
pub(crate) struct NeonAlignedI16x4(pub(crate) [i16; 4]);

#[cfg(feature = "options")]
pub(crate) struct TetrahedralNeonQ0_15<const GRID_SIZE: usize> {}

#[cfg(feature = "options")]
pub(crate) struct PyramidalNeonQ0_15<const GRID_SIZE: usize> {}

pub(crate) struct TrilinearNeonQ0_15<const GRID_SIZE: usize> {}

#[cfg(feature = "options")]
pub(crate) struct PrismaticNeonQ0_15<const GRID_SIZE: usize> {}

#[cfg(feature = "options")]
pub(crate) struct PyramidalNeonQ0_15Double<const GRID_SIZE: usize> {}

#[cfg(feature = "options")]
pub(crate) struct PrismaticNeonQ0_15Double<const GRID_SIZE: usize> {}

pub(crate) struct TrilinearNeonQ0_15Double<const GRID_SIZE: usize> {}

#[cfg(feature = "options")]
pub(crate) struct TetrahedralNeonQ0_15Double<const GRID_SIZE: usize> {}

#[cfg_attr(not(feature = "options"), allow(dead_code))]
trait Fetcher<T> {
    #[allow(dead_code)]
    fn fetch(&self, x: i32, y: i32, z: i32) -> T;
    /// Fetches by a flat offset that was already composed from in-range grid positions.
    fn fetch_at(&self, offset: u32) -> T;
    /// Number of LUT entries a grid node takes, `fetch_at` takes offsets in entries.
    #[inline(always)]
    fn stride(&self) -> u32 {
        1
    }
}

struct TetrahedralNeonQ0_15FetchVector<'a, const GRID_SIZE: usize> {
    cube: &'a [NeonAlignedI16x4],
}

/// Reads a node of the K-inner 4D LUT with both of its K planes,
/// see [crate::conversions::interpolator::collect_k_inner].
struct TetrahedralNeonQ0_15FetchVectorDouble<'a, const GRID_SIZE: usize> {
    cube: &'a [NeonAlignedI16x4],
}

#[derive(Copy, Clone)]
pub(crate) struct NeonVectorQ0_15 {
    pub(crate) v: int16x4_t,
}

#[derive(Copy, Clone)]
pub(crate) struct NeonVectorQ0_15Double {
    pub(crate) v: int16x8_t,
}

impl From<i16> for NeonVectorQ0_15 {
    #[inline(always)]
    fn from(v: i16) -> Self {
        NeonVectorQ0_15 {
            v: unsafe { vdup_n_s16(v) },
        }
    }
}

impl From<i16> for NeonVectorQ0_15Double {
    #[inline(always)]
    fn from(v: i16) -> Self {
        NeonVectorQ0_15Double {
            v: unsafe { vdupq_n_s16(v) },
        }
    }
}

impl Sub<NeonVectorQ0_15> for NeonVectorQ0_15 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: NeonVectorQ0_15) -> Self::Output {
        NeonVectorQ0_15 {
            v: unsafe { vsub_s16(self.v, rhs.v) },
        }
    }
}

impl Mul<NeonVectorQ0_15> for NeonVectorQ0_15 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: NeonVectorQ0_15) -> Self::Output {
        NeonVectorQ0_15 {
            v: unsafe { vqrdmulh_s16(self.v, rhs.v) },
        }
    }
}

impl Sub<NeonVectorQ0_15Double> for NeonVectorQ0_15Double {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: NeonVectorQ0_15Double) -> Self::Output {
        NeonVectorQ0_15Double {
            v: unsafe { vsubq_s16(self.v, rhs.v) },
        }
    }
}

impl Mul<NeonVectorQ0_15Double> for NeonVectorQ0_15Double {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: NeonVectorQ0_15Double) -> Self::Output {
        NeonVectorQ0_15Double {
            v: unsafe { vqrdmulhq_s16(self.v, rhs.v) },
        }
    }
}

impl Add<NeonVectorQ0_15> for NeonVectorQ0_15 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: NeonVectorQ0_15) -> Self::Output {
        NeonVectorQ0_15 {
            v: unsafe { vadd_s16(self.v, rhs.v) },
        }
    }
}

impl Add<NeonVectorQ0_15Double> for NeonVectorQ0_15Double {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: NeonVectorQ0_15Double) -> Self::Output {
        NeonVectorQ0_15Double {
            v: unsafe { vaddq_s16(self.v, rhs.v) },
        }
    }
}

impl NeonVectorQ0_15 {
    #[cfg_attr(not(feature = "options"), allow(dead_code))]
    #[inline]
    #[target_feature(enable = "rdm")]
    fn mla(&self, b: NeonVectorQ0_15, c: NeonVectorQ0_15) -> NeonVectorQ0_15 {
        NeonVectorQ0_15 {
            v: vqrdmlah_s16(self.v, b.v, c.v),
        }
    }
}

impl NeonVectorQ0_15Double {
    #[cfg_attr(not(feature = "options"), allow(dead_code))]
    #[inline]
    #[target_feature(enable = "rdm")]
    fn mla(&self, b: NeonVectorQ0_15Double, c: NeonVectorQ0_15) -> NeonVectorQ0_15Double {
        NeonVectorQ0_15Double {
            v: vqrdmlahq_s16(self.v, b.v, vcombine_s16(c.v, c.v)),
        }
    }

    #[inline(always)]
    pub(crate) fn split(self) -> (NeonVectorQ0_15, NeonVectorQ0_15) {
        unsafe {
            (
                NeonVectorQ0_15 {
                    v: vget_low_s16(self.v),
                },
                NeonVectorQ0_15 {
                    v: vget_high_s16(self.v),
                },
            )
        }
    }
}

/// LUT size here is always fixed size (GRID_SIZE^3) and its use
/// is hardened at [crate::conversions::interpolator::pack_weights].
impl<const GRID_SIZE: usize> Fetcher<NeonVectorQ0_15>
    for TetrahedralNeonQ0_15FetchVector<'_, GRID_SIZE>
{
    fn fetch(&self, x: i32, y: i32, z: i32) -> NeonVectorQ0_15 {
        let offset = (x as u32 * (GRID_SIZE as u32 * GRID_SIZE as u32)
            + y as u32 * GRID_SIZE as u32
            + z as u32) as usize;
        self.fetch_at(offset as u32)
    }

    #[inline(always)]
    fn fetch_at(&self, offset: u32) -> NeonVectorQ0_15 {
        let jx = unsafe { self.cube.get_unchecked(offset as usize) };
        NeonVectorQ0_15 {
            v: unsafe { vld1_s16(&jx.0) },
        }
    }
}

/// LUT size here is always fixed and its use is hardened at
/// [crate::conversions::interpolator::assert_k_inner_lut].
impl<const GRID_SIZE: usize> Fetcher<NeonVectorQ0_15Double>
    for TetrahedralNeonQ0_15FetchVectorDouble<'_, GRID_SIZE>
{
    fn fetch(&self, x: i32, y: i32, z: i32) -> NeonVectorQ0_15Double {
        let offset = x as u32 * (GRID_SIZE as u32 * GRID_SIZE as u32)
            + y as u32 * GRID_SIZE as u32
            + z as u32;
        self.fetch_at(offset * self.stride())
    }

    /// Both K planes of a node are adjacent, `[at k | at k + 1]`.
    #[inline(always)]
    fn fetch_at(&self, offset: u32) -> NeonVectorQ0_15Double {
        NeonVectorQ0_15Double {
            v: unsafe { vld1q_s16(self.cube.as_ptr().add(offset as usize).cast()) },
        }
    }

    #[inline(always)]
    fn stride(&self) -> u32 {
        k_inner_stride::<GRID_SIZE>() as u32
    }
}

pub(crate) trait NeonMdInterpolationQ0_15<const BINS: usize, U: AsPrimitive<usize>> {
    fn inter3_neon(
        cube: &[NeonAlignedI16x4],
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
    ) -> NeonVectorQ0_15;
}

/// Interpolates both K planes of a 4D LUT at once.
///
/// `table` is LUT in the K-inner layout, see [crate::conversions::interpolator::collect_k_inner],
/// starting at the K node; returns results at `k` and `k + 1`.
pub(crate) trait NeonMdInterpolationQ0_15Double<const BINS: usize, U: AsPrimitive<usize>> {
    fn inter3_neon(
        table: &[NeonAlignedI16x4],
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
    ) -> (NeonVectorQ0_15, NeonVectorQ0_15);
}

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> TetrahedralNeonQ0_15<GRID_SIZE> {
    #[inline]
    #[target_feature(enable = "rdm")]
    fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
        r: impl Fetcher<NeonVectorQ0_15>,
    ) -> NeonVectorQ0_15 {
        let (x, y, z, _, _, _, rx, ry, rz) = load_packed_weights(lut, in_r, in_g, in_b);

        let (base, ox, oy, oz) = scale_offsets(r.stride(), tetra_offsets::<GRID_SIZE>(x, y, z));
        let (w_max, w_mid, w_min, o_max, o_min) = tetra_sort_i16(rx, ry, rz, ox, oy, oz);

        // Walk the tetrahedron along axes ordered by descending weight;
        // the four vertices are picked with selects instead of branching.
        let c0 = r.fetch_at(base);
        let ca = r.fetch_at(base + o_max);
        let cb = r.fetch_at(base + (ox + oy + oz) - o_min);
        let c7 = r.fetch_at(base + (ox + oy + oz));

        let s0 = c0.mla(ca - c0, NeonVectorQ0_15::from(w_max));
        let s1 = s0.mla(cb - ca, NeonVectorQ0_15::from(w_mid));
        s1.mla(c7 - cb, NeonVectorQ0_15::from(w_min))
    }
}

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> TetrahedralNeonQ0_15Double<GRID_SIZE> {
    #[inline]
    #[target_feature(enable = "rdm")]
    fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
        r: impl Fetcher<NeonVectorQ0_15Double>,
    ) -> (NeonVectorQ0_15, NeonVectorQ0_15) {
        let (x, y, z, _, _, _, rx, ry, rz) = load_packed_weights(lut, in_r, in_g, in_b);

        let (base, ox, oy, oz) = scale_offsets(r.stride(), tetra_offsets::<GRID_SIZE>(x, y, z));
        let (w_max, w_mid, w_min, o_max, o_min) = tetra_sort_i16(rx, ry, rz, ox, oy, oz);

        // Walk the tetrahedron along axes ordered by descending weight;
        // the four vertices are picked with selects instead of branching.
        let c0 = r.fetch_at(base);
        let ca = r.fetch_at(base + o_max);
        let cb = r.fetch_at(base + (ox + oy + oz) - o_min);
        let c7 = r.fetch_at(base + (ox + oy + oz));

        let s0 = c0.mla(ca - c0, NeonVectorQ0_15::from(w_max));
        let s1 = s0.mla(cb - ca, NeonVectorQ0_15::from(w_mid));
        s1.mla(c7 - cb, NeonVectorQ0_15::from(w_min)).split()
    }
}

macro_rules! define_md_inter_neon {
    ($interpolator: ident) => {
        impl<const GRID_SIZE: usize, const BINS: usize, U: AsPrimitive<usize>>
            NeonMdInterpolationQ0_15<BINS, U> for $interpolator<GRID_SIZE>
        {
            #[inline(always)]
            fn inter3_neon(
                cube: &[NeonAlignedI16x4],
                in_r: U,
                in_g: U,
                in_b: U,
                lut: &[PackedWeightQ0_15; BINS],
            ) -> NeonVectorQ0_15 {
                unsafe {
                    Self::interpolate(
                        in_r,
                        in_g,
                        in_b,
                        lut,
                        TetrahedralNeonQ0_15FetchVector::<GRID_SIZE> { cube },
                    )
                }
            }
        }
    };
}

macro_rules! define_md_inter_neon_d {
    ($interpolator: ident) => {
        impl<const GRID_SIZE: usize, const BINS: usize, U: AsPrimitive<usize>>
            NeonMdInterpolationQ0_15Double<BINS, U> for $interpolator<GRID_SIZE>
        {
            #[inline(always)]
            fn inter3_neon(
                table: &[NeonAlignedI16x4],
                in_r: U,
                in_g: U,
                in_b: U,
                lut: &[PackedWeightQ0_15; BINS],
            ) -> (NeonVectorQ0_15, NeonVectorQ0_15) {
                unsafe {
                    Self::interpolate(
                        in_r,
                        in_g,
                        in_b,
                        lut,
                        TetrahedralNeonQ0_15FetchVectorDouble::<GRID_SIZE> { cube: table },
                    )
                }
            }
        }
    };
}

#[cfg(feature = "options")]
define_md_inter_neon!(TetrahedralNeonQ0_15);
#[cfg(feature = "options")]
define_md_inter_neon!(PyramidalNeonQ0_15);
#[cfg(feature = "options")]
define_md_inter_neon!(PrismaticNeonQ0_15);
define_md_inter_neon!(TrilinearNeonQ0_15);
#[cfg(feature = "options")]
define_md_inter_neon_d!(PrismaticNeonQ0_15Double);
#[cfg(feature = "options")]
define_md_inter_neon_d!(PyramidalNeonQ0_15Double);
#[cfg(feature = "options")]
define_md_inter_neon_d!(TetrahedralNeonQ0_15Double);
define_md_inter_neon_d!(TrilinearNeonQ0_15Double);

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> PyramidalNeonQ0_15<GRID_SIZE> {
    #[inline]
    #[target_feature(enable = "rdm")]
    fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
        r: impl Fetcher<NeonVectorQ0_15>,
    ) -> NeonVectorQ0_15 {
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

        let s0 = c0.mla(c7 - cpq, NeonVectorQ0_15::from(w_m));
        let s1 = s0.mla(cp - c0, NeonVectorQ0_15::from(w_p));
        let s2 = s1.mla(cq - c0, NeonVectorQ0_15::from(w_q));
        s2.mla(
            c0 - cq - cp + cpq,
            NeonVectorQ0_15::from(w_p) * NeonVectorQ0_15::from(w_q),
        )
    }
}

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> PyramidalNeonQ0_15Double<GRID_SIZE> {
    #[inline]
    #[target_feature(enable = "rdm")]
    fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
        r: impl Fetcher<NeonVectorQ0_15Double>,
    ) -> (NeonVectorQ0_15, NeonVectorQ0_15) {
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

        let s0 = c0.mla(c7 - cpq, NeonVectorQ0_15::from(w_m));
        let s1 = s0.mla(cp - c0, NeonVectorQ0_15::from(w_p));
        let s2 = s1.mla(cq - c0, NeonVectorQ0_15::from(w_q));
        s2.mla(
            c0 - cq - cp + cpq,
            NeonVectorQ0_15::from(w_p) * NeonVectorQ0_15::from(w_q),
        )
        .split()
    }
}

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> PrismaticNeonQ0_15<GRID_SIZE> {
    #[inline]
    #[target_feature(enable = "rdm")]
    fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
        r: impl Fetcher<NeonVectorQ0_15>,
    ) -> NeonVectorQ0_15 {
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

        let s0 = c0.mla(ch - c0, NeonVectorQ0_15::from(w_hi));
        let s1 = s0.mla(c5 - ch, NeonVectorQ0_15::from(w_lo));
        let s2 = s1.mla(cg - c0, NeonVectorQ0_15::from(dg));
        let s3 = s2.mla(
            c0 - cg - ch + chg,
            NeonVectorQ0_15::from(dg) * NeonVectorQ0_15::from(w_hi),
        );
        s3.mla(
            ch - chg - c5 + c7,
            NeonVectorQ0_15::from(w_lo) * NeonVectorQ0_15::from(dg),
        )
    }
}

#[cfg(feature = "options")]
impl<const GRID_SIZE: usize> PrismaticNeonQ0_15Double<GRID_SIZE> {
    #[inline]
    #[target_feature(enable = "rdm")]
    fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
        rv: impl Fetcher<NeonVectorQ0_15Double>,
    ) -> (NeonVectorQ0_15, NeonVectorQ0_15) {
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

        let s0 = c0.mla(ch - c0, NeonVectorQ0_15::from(w_hi));
        let s1 = s0.mla(c5 - ch, NeonVectorQ0_15::from(w_lo));
        let s2 = s1.mla(cg - c0, NeonVectorQ0_15::from(dg));
        let s3 = s2.mla(
            c0 - cg - ch + chg,
            NeonVectorQ0_15::from(dg) * NeonVectorQ0_15::from(w_hi),
        );
        s3.mla(
            ch - chg - c5 + c7,
            NeonVectorQ0_15::from(w_lo) * NeonVectorQ0_15::from(dg),
        )
        .split()
    }
}

impl<const GRID_SIZE: usize> TetrahedralNeonQ0_15FetchVector<'_, GRID_SIZE> {
    /// Loads grid node at `offset` together with its `z + 1` neighbour, which is adjacent in memory.
    ///
    /// LUT carries one padding entry so it is in bounds for the last node,
    /// see [crate::conversions::interpolator::lut_edge_padding].
    #[inline(always)]
    fn fetch_z_pair(&self, offset: u32) -> int16x8_t {
        unsafe { vld1q_s16(self.cube.as_ptr().add(offset as usize).cast()) }
    }
}

/// `a + (b - a) * t` in Q0.15
#[inline]
#[target_feature(enable = "rdm")]
fn lerp_q0_15(a: int16x8_t, b: int16x8_t, t: int16x8_t) -> int16x8_t {
    vqrdmlahq_s16(a, vqsubq_s16(b, a), t)
}

/// Bilinear over x, y for nodes at `z` and `z + 1` at once, returns `[at z | at z + 1]`.
#[inline]
#[target_feature(enable = "rdm")]
fn bilinear_z_pair<const GRID_SIZE: usize, const BINS: usize, U: AsPrimitive<usize>>(
    in_r: U,
    in_g: U,
    in_b: U,
    lut: &[PackedWeightQ0_15; BINS],
    r: [TetrahedralNeonQ0_15FetchVector<'_, GRID_SIZE>; 1],
) -> (int16x8_t, i16) {
    let (v, w) = bilinear_z_pairs::<GRID_SIZE, BINS, U, 1>(in_r, in_g, in_b, lut, r);
    (v[0], w)
}

#[inline]
#[target_feature(enable = "rdm")]
fn bilinear_z_pairs<
    const GRID_SIZE: usize,
    const BINS: usize,
    U: AsPrimitive<usize>,
    const N: usize,
>(
    in_r: U,
    in_g: U,
    in_b: U,
    lut: &[PackedWeightQ0_15; BINS],
    r: [TetrahedralNeonQ0_15FetchVector<'_, GRID_SIZE>; N],
) -> ([int16x8_t; N], i16) {
    let (x, y, z, _, _, _, dr, dg, db) = load_packed_weights(lut, in_r, in_g, in_b);
    let g = GRID_SIZE as u32;
    let bx = x as u32 * (g * g);
    let bx_n = bx + g * g;
    let by = y as u32 * g + z as u32;
    let by_n = by + g;

    let wx = vdupq_n_s16(dr);
    let wy = vdupq_n_s16(dg);

    let mut out = [vdupq_n_s16(0); N];
    for (dst, r) in out.iter_mut().zip(r.iter()) {
        let c00 = r.fetch_z_pair(bx + by);
        let c10 = r.fetch_z_pair(bx_n + by);
        let c01 = r.fetch_z_pair(bx + by_n);
        let c11 = r.fetch_z_pair(bx_n + by_n);

        let c0 = lerp_q0_15(c00, c10, wx);
        let c1 = lerp_q0_15(c01, c11, wx);
        *dst = lerp_q0_15(c0, c1, wy);
    }
    (out, db)
}

impl<const GRID_SIZE: usize> TrilinearNeonQ0_15Double<GRID_SIZE> {
    #[inline]
    #[target_feature(enable = "rdm")]
    fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
        r: TetrahedralNeonQ0_15FetchVectorDouble<'_, GRID_SIZE>,
    ) -> (NeonVectorQ0_15, NeonVectorQ0_15) {
        let (x, y, z, _, _, _, dr, dg, db) = load_packed_weights(lut, in_r, in_g, in_b);
        let (n, ox, oy, oz) = scale_offsets(r.stride(), tetra_offsets::<GRID_SIZE>(x, y, z));

        let wx = vdupq_n_s16(dr);
        let wy = vdupq_n_s16(dg);
        let wz = vdupq_n_s16(db);

        // every load carries both K planes of a node
        let c00 = lerp_q0_15(r.fetch_at(n).v, r.fetch_at(n + ox).v, wx);
        let c10 = lerp_q0_15(r.fetch_at(n + oy).v, r.fetch_at(n + ox + oy).v, wx);
        let c01 = lerp_q0_15(r.fetch_at(n + oz).v, r.fetch_at(n + ox + oz).v, wx);
        let c11 = lerp_q0_15(
            r.fetch_at(n + oy + oz).v,
            r.fetch_at(n + ox + oy + oz).v,
            wx,
        );

        let c0 = lerp_q0_15(c00, c10, wy);
        let c1 = lerp_q0_15(c01, c11, wy);

        NeonVectorQ0_15Double {
            v: lerp_q0_15(c0, c1, wz),
        }
        .split()
    }
}

impl<const GRID_SIZE: usize> TrilinearNeonQ0_15<GRID_SIZE> {
    #[inline]
    #[target_feature(enable = "rdm")]
    fn interpolate<U: AsPrimitive<usize>, const BINS: usize>(
        in_r: U,
        in_g: U,
        in_b: U,
        lut: &[PackedWeightQ0_15; BINS],
        r: TetrahedralNeonQ0_15FetchVector<'_, GRID_SIZE>,
    ) -> NeonVectorQ0_15 {
        let (v, db) = bilinear_z_pair::<GRID_SIZE, BINS, U>(in_r, in_g, in_b, lut, [r]);
        let lo = vget_low_s16(v);
        let hi = vget_high_s16(v);
        NeonVectorQ0_15 {
            v: vqrdmlah_s16(lo, vqsub_s16(hi, lo), vdup_n_s16(db)),
        }
    }
}
