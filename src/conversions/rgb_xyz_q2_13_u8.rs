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
#[cfg(feature = "in_place")]
use crate::InPlaceTransformExecutor;
use crate::conversions::rgb_xyz_u8::{MatrixShaperU8, Positions};
use crate::conversions::rgbxyz::TransformMatrixShaperOptimized;
use crate::helpers::boxed_array;
use crate::{CmsError, Layout, TransformExecutor};
use std::sync::Arc;

/// Fixed point matrix shaper for 8-bit storage.
///
/// A table entry holds the terms of all 3 output channels as lanes of one word,
/// so the matrix is the sum of 3 words, see [sum_positions]. A lane is [LANE]
/// bits: the position in the gamma table over [FRACTION] bits of its fraction.
/// The terms are summed with the fraction and the half that the first channel
/// carries, so the position is the sum rounded once, not a sum of rounded terms.
pub(crate) type MatrixShaperU8Q2_13 = MatrixShaperU8<u64>;

/// Bits of a lane, and those of them that are the fraction of a position.
const LANE: u32 = 21;
const FRACTION: u32 = 5;
/// The lanes end at the highest bit of the word: the last position is
/// one shift then.
const FIRST: u32 = 64 - 3 * LANE;

impl Positions for u64 {
    const SHIFTS: [u32; 3] = [
        FIRST + FRACTION,
        FIRST + LANE + FRACTION,
        FIRST + 2 * LANE + FRACTION,
    ];
}

/// Positions that the range `[0, 1]` takes in the gamma table.
const RESOLUTION: f32 = 16384.;

/// First stage of a pixel: lanes of the entries never carry into each other,
/// and what any lane holds over its fraction is a valid position in the gamma table.
#[inline(always)]
pub(crate) fn sum_positions(r: &u64, g: &u64, b: &u64) -> u64 {
    r.wrapping_add(*g).wrapping_add(*b)
}

impl MatrixShaperU8<u64> {
    pub(crate) fn new<const LINEAR_CAP: usize>(
        profile: TransformMatrixShaperOptimized<u8, LINEAR_CAP>,
        gamma_lut: usize,
    ) -> Self {
        let m = profile.adaptation_matrix;
        let (mut l_min, mut l_max) = (0f32, 0f32);
        for &l in profile.linear.iter().take(256) {
            l_min = l_min.min(l);
            l_max = l_max.max(l);
        }
        // Lowest and highest value of one matrix term, zero is always included.
        let low_of = |c: f32| (c * l_min).min(c * l_max).min(0.);
        let high_of = |c: f32| (c * l_min).max(c * l_max).max(0.);
        let (mut low, mut high) = (0f32, 0f32);
        for row in m.v.iter() {
            low = low.min(row.iter().map(|&c| low_of(c)).sum());
            high = high.max(row.iter().map(|&c| high_of(c)).sum());
        }
        // The whole range of the sums fits 16 bits, so lanes do not carry into
        // each other. The resolution is lowered for a matrix with too wide range.
        let limit = (65000. / (high - low)).min(RESOLUTION);
        // A step of the gamma table is an odd number of positions, if the
        // resolution allows: a position has no tie between two entries then,
        // and a value rounded to a position, then to an entry, lands on
        // the entry it rounds to itself.
        let last = gamma_lut.saturating_sub(1).min(65535);
        let steps = (limit / last as f32).floor();
        let steps = if steps % 2. == 0. { steps - 1. } else { steps };
        let scale = if steps >= 1. {
            steps * last as f32
        } else {
            limit
        };
        // Position of zero in the gamma table: room for the negative sums.
        let bias = (-low * scale).ceil() + 4.;

        let mut linear = [(); 3].map(|_| boxed_array::<u64, 256>(0));
        // A lane in units of the fraction.
        let unit = (1u32 << FRACTION) as f32;
        let lane = |v: f32| v.round().clamp(0., ((1u32 << LANE) - 1) as f32);
        let [t0, t1, t2] = &mut linear;
        for (j, row) in m.v.iter().enumerate() {
            // Every term is offset to be non-negative, the first channel
            // carries the rest of the bias.
            let o1 = (-low_of(row[1]) * scale).ceil();
            let o2 = (-low_of(row[2]) * scale).ceil();
            let row_sum = row[0] + row[1] + row[2];
            let entries = t0.iter_mut().zip(t1.iter_mut()).zip(t2.iter_mut());
            for (((d0, d1), d2), &l) in entries.zip(profile.linear.iter()) {
                let e1 = lane((l * row[1] * scale + o1) * unit);
                let e2 = lane((l * row[2] * scale + o2) * unit);
                // The first channel takes what is left of the rounded sum of the row:
                // rounding errors of the terms cancel out for equal channels, so
                // neutral colors stay neutral. Its half of a position makes
                // the sum without the fraction the nearest position.
                let sum = ((l * row_sum * scale + bias + 0.5) * unit).round();
                let e0 = lane(sum - e1 - e2);
                let shift = (FIRST + j as u32 * LANE) as usize;
                *d0 |= (e0 as u64) << shift;
                *d1 |= (e1 as u64) << shift;
                *d2 |= (e2 as u64) << shift;
            }
        }

        // The gamma table is spread over all 16-bit positions: whatever a lane
        // holds, it is a valid position, already clamped to the table ends.
        let mut gamma = profile.gamma;
        // For three positions per gamma entry the nearest rounding
        // boundary is 1/6 of an entry away. Over this range f32 error
        // is below 0.001. The bias is integral by construction.
        const SAMPLES: usize = 4096;
        let last_bias = gamma.len() - 3 * SAMPLES + 1;
        if gamma_lut == SAMPLES && steps == 3. && (1.0..=last_bias as f32).contains(&bias) {
            let start = bias as usize - 1;
            let (low, high) = (gamma[0], gamma[last]);
            // Expand backwards in the original allocation. The first write
            // for sample i is at start + 3*i, never before i.
            for i in (0..SAMPLES).rev() {
                let v = gamma[i];
                let j = start + 3 * i;
                gamma[j..j + 3].fill(v);
            }
            gamma[..start].fill(low);
            gamma[start + 3 * SAMPLES..].fill(high);
        } else {
            let src_gamma = gamma;
            gamma = boxed_array::<u8, 65536>(0);
            let to_lut = last as f32 / scale;
            for (i, dst) in gamma.iter_mut().enumerate() {
                let x = ((i as f32 - bias) * to_lut).round().max(0.) as usize;
                *dst = src_gamma[x.min(last)];
            }
        }
        Self {
            linear,
            gamma,
            gamma_lut,
        }
    }
}

/// When a matrix changes only the transfer curve, a single 256-byte
/// table can often represent the entire packed transform.
#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    feature = "neon_shaper_fixed_point_paths"
))]
mod direct {
    use super::*;
    use std::arch::aarch64::*;

    pub(super) struct Curve<const CHANNELS: usize>([u8; 256]);

    impl<const C: usize> Curve<C> {
        pub(super) fn new(profile: &MatrixShaperU8Q2_13) -> Option<Self> {
            if !std::arch::is_aarch64_feature_detected!("neon") {
                return None;
            }
            let mut curve = [0; 256];
            for j in 0..3 {
                let lane = |x: u64| (x >> (FIRST + j as u32 * LANE)) & ((1 << LANE) - 1);
                // Bound every contribution of the other two channels,
                // including the bias and the fractional bits.
                let (mut lo, mut hi) = (0, 0);
                for (c, table) in profile.linear.iter().enumerate() {
                    if c != j {
                        let values = table.iter().copied().map(lane);
                        lo += values.clone().min()?;
                        hi += values.max()?;
                    }
                }
                // Limit the proof to at most two gamma positions per sample.
                if hi - lo > 1 << FRACTION {
                    return None;
                }
                for (out, &x) in curve.iter_mut().zip(profile.linear[j].iter()) {
                    let x = lane(x);
                    // Reject any possible carry into the following lane.
                    if x + hi >= (1 << LANE) {
                        return None;
                    }
                    let start = ((x + lo) >> FRACTION) as usize;
                    let end = ((x + hi) >> FRACTION) as usize;
                    if j == 0 {
                        *out = profile.gamma[start];
                    }
                    if !profile.gamma[start..=end].iter().all(|v| v == out) {
                        return None;
                    }
                }
            }
            Some(Self(curve))
        }

        #[inline]
        #[target_feature(enable = "neon")]
        fn lookup(&self) -> impl Fn(&[u8; 16]) -> [u8; 16] {
            // SAFETY: four 64-byte loads cover the 256-byte array exactly.
            let [a, b, c, d] =
                std::array::from_fn(|i| unsafe { vld1q_u8_x4(self.0[i * 64..].as_ptr()) });
            // SAFETY: both buffers have exactly 16 bytes. Each TBL lookup
            // returns zero outside its quarter, so only one contributes.
            move |src| unsafe {
                let x = vld1q_u8(src.as_ptr());
                let y0 = vqtbl4q_u8(a, x);
                let y1 = vqtbl4q_u8(b, vsubq_u8(x, vdupq_n_u8(64)));
                let y2 = vqtbl4q_u8(c, vsubq_u8(x, vdupq_n_u8(128)));
                let y3 = vqtbl4q_u8(d, vsubq_u8(x, vdupq_n_u8(192)));
                let mut y = vorrq_u8(vorrq_u8(y0, y1), vorrq_u8(y2, y3));
                if C == 4 {
                    y = vbslq_u8(vreinterpretq_u8_u32(vdupq_n_u32(0xff000000)), x, y);
                }
                let mut out = [0; 16];
                vst1q_u8(out.as_mut_ptr(), y);
                out
            }
        }
    }
    impl<const C: usize> TransformExecutor<u8> for Curve<C> {
        fn transform(&self, src: &[u8], dst: &mut [u8]) -> Result<(), CmsError> {
            if src.len() / C != dst.len() / C {
                return Err(CmsError::LaneSizeMismatch);
            }
            if !src.len().is_multiple_of(C) || !dst.len().is_multiple_of(C) {
                return Err(CmsError::LaneMultipleOfChannels);
            }
            // SAFETY: construction checked NEON support.
            let lookup = unsafe { self.lookup() };
            let (blocks, tail) = src.as_chunks::<16>();
            let (out, rem) = dst.as_chunks_mut::<16>();
            for (s, d) in blocks.iter().zip(out) {
                *d = lookup(s);
            }
            for (i, (s, d)) in tail.iter().zip(rem).enumerate() {
                *d = if C == 4 && i % 4 == 3 {
                    *s
                } else {
                    self.0[*s as usize]
                };
            }
            Ok(())
        }
    }
    #[cfg(feature = "in_place")]
    impl<const C: usize> InPlaceTransformExecutor<u8> for Curve<C> {
        fn transform(&self, dst: &mut [u8]) -> Result<(), CmsError> {
            if !dst.len().is_multiple_of(C) {
                return Err(CmsError::LaneMultipleOfChannels);
            }
            // SAFETY: construction checked NEON support.
            let lookup = unsafe { self.lookup() };
            let (out, rem) = dst.as_chunks_mut::<16>();
            for d in out {
                *d = lookup(d);
            }
            for (i, d) in rem.iter_mut().enumerate() {
                if C != 4 || i % 4 != 3 {
                    *d = self.0[*d as usize];
                }
            }
            Ok(())
        }
    }

    #[test]
    fn direct_curve_respects_alpha_and_rejects_cross_terms() {
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        let mut p = MatrixShaperU8Q2_13 {
            linear: std::array::from_fn(|_| boxed_array::<u64, 256>(0)),
            gamma: boxed_array::<u8, 65536>(0),
            gamma_lut: 4096,
        };
        for i in 0..256 {
            for (c, table) in p.linear.iter_mut().enumerate() {
                table[i] = (i as u64) << u64::SHIFTS[c];
            }
            p.gamma[i] = 255 - i as u8;
        }
        let f = Curve::<4>::new(&p).unwrap();
        let src: Vec<u8> = (0..=255u8).chain([8, 9, 10, 17]).collect();
        let mut dst = vec![0; src.len()];
        TransformExecutor::transform(&f, &src, &mut dst).unwrap();
        for (i, (&s, &d)) in src.iter().zip(&dst).enumerate() {
            assert_eq!(d, if i % 4 == 3 { s } else { 255 - s });
        }
        #[cfg(feature = "in_place")]
        {
            let mut buf = src.clone();
            InPlaceTransformExecutor::transform(&f, &mut buf).unwrap();
            assert_eq!(buf, dst);
        }
        // A contribution from green can change red by one gamma position.
        p.linear[1][10] |= 1 << u64::SHIFTS[0];
        assert!(Curve::<4>::new(&p).is_none());
    }
}

macro_rules! create_rgb_xyz_q2_13_u8_executor {
    ($dep_name: ident, $dependant: ident) => {
        pub(crate) fn $dep_name<const LINEAR_CAP: usize>(
            src_layout: Layout,
            dst_layout: Layout,
            profile: TransformMatrixShaperOptimized<u8, LINEAR_CAP>,
            gamma_lut: usize,
        ) -> Result<Arc<dyn TransformExecutor<u8> + Send + Sync>, CmsError> {
            const RGB: u8 = Layout::Rgb as u8;
            const RGBA: u8 = Layout::Rgba as u8;
            let profile = MatrixShaperU8Q2_13::new(profile, gamma_lut);
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                feature = "neon_shaper_fixed_point_paths"
            ))]
            if src_layout == dst_layout {
                if src_layout == Layout::Rgb
                    && let Some(f) = direct::Curve::<3>::new(&profile)
                {
                    return Ok(Arc::new(f));
                }
                if src_layout == Layout::Rgba
                    && let Some(f) = direct::Curve::<4>::new(&profile)
                {
                    return Ok(Arc::new(f));
                }
            }
            Ok(match (src_layout, dst_layout) {
                (Layout::Rgba, Layout::Rgba) => Arc::new($dependant::<RGBA, RGBA> { profile }),
                (Layout::Rgb, Layout::Rgba) => Arc::new($dependant::<RGB, RGBA> { profile }),
                (Layout::Rgba, Layout::Rgb) => Arc::new($dependant::<RGBA, RGB> { profile }),
                (Layout::Rgb, Layout::Rgb) => Arc::new($dependant::<RGB, RGB> { profile }),
                _ => return Err(CmsError::UnsupportedProfileConnection),
            })
        }
    };
}

#[cfg(feature = "in_place")]
macro_rules! create_rgb_xyz_q2_13_u8_in_place_executor {
    ($dep_name: ident, $dependant: ident) => {
        pub(crate) fn $dep_name<const LINEAR_CAP: usize>(
            layout: Layout,
            profile: TransformMatrixShaperOptimized<u8, LINEAR_CAP>,
            gamma_lut: usize,
        ) -> Result<Arc<dyn InPlaceTransformExecutor<u8> + Send + Sync>, CmsError> {
            const RGB: u8 = Layout::Rgb as u8;
            const RGBA: u8 = Layout::Rgba as u8;
            let profile = MatrixShaperU8Q2_13::new(profile, gamma_lut);
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                feature = "neon_shaper_fixed_point_paths"
            ))]
            {
                if layout == Layout::Rgb
                    && let Some(f) = direct::Curve::<3>::new(&profile)
                {
                    return Ok(Arc::new(f));
                }
                if layout == Layout::Rgba
                    && let Some(f) = direct::Curve::<4>::new(&profile)
                {
                    return Ok(Arc::new(f));
                }
            }
            Ok(match layout {
                Layout::Rgba => Arc::new($dependant::<RGBA, RGBA> { profile }),
                Layout::Rgb => Arc::new($dependant::<RGB, RGB> { profile }),
                _ => return Err(CmsError::UnsupportedProfileConnection),
            })
        }
    };
}

/// Executor without any vector code: the first stage is plain additions of words,
/// and the shared gamma stage is the fastest one on aarch64.
#[cfg(all(target_arch = "aarch64", feature = "neon_shaper_fixed_point_paths"))]
pub(crate) struct TransformShaperQ2_13U8<const SRC_LAYOUT: u8, const DST_LAYOUT: u8> {
    pub(crate) profile: MatrixShaperU8Q2_13,
}

#[cfg(all(target_arch = "aarch64", feature = "neon_shaper_fixed_point_paths"))]
impl<const SRC_LAYOUT: u8, const DST_LAYOUT: u8> TransformExecutor<u8>
    for TransformShaperQ2_13U8<SRC_LAYOUT, DST_LAYOUT>
{
    fn transform(&self, src: &[u8], dst: &mut [u8]) -> Result<(), CmsError> {
        use crate::conversions::rgb_xyz_u8::{SHARED_GAMMA_RGBA, gamma_rgb_group};
        self.profile.transform::<SRC_LAYOUT, DST_LAYOUT>(
            src,
            dst,
            sum_positions,
            |gamma, x, dst| gamma_rgb_group(gamma, x, u64::SHIFTS, dst),
            SHARED_GAMMA_RGBA,
        )
    }
}

#[cfg(all(
    feature = "in_place",
    all(target_arch = "aarch64", feature = "neon_shaper_fixed_point_paths")
))]
impl<const SRC_LAYOUT: u8, const DST_LAYOUT: u8> InPlaceTransformExecutor<u8>
    for TransformShaperQ2_13U8<SRC_LAYOUT, DST_LAYOUT>
{
    fn transform(&self, in_out: &mut [u8]) -> Result<(), CmsError> {
        use crate::conversions::rgb_xyz_u8::{SHARED_GAMMA_RGBA, gamma_rgb_group};
        assert_eq!(
            SRC_LAYOUT, DST_LAYOUT,
            "This is in-place transform, layout must not diverge"
        );
        self.profile.transform_in_place::<SRC_LAYOUT>(
            in_out,
            sum_positions,
            |gamma, x, dst| gamma_rgb_group(gamma, x, u64::SHIFTS, dst),
            SHARED_GAMMA_RGBA,
        )
    }
}

#[cfg(all(target_arch = "aarch64", feature = "neon_shaper_fixed_point_paths"))]
create_rgb_xyz_q2_13_u8_executor!(make_rgb_xyz_q2_13_u8, TransformShaperQ2_13U8);

#[cfg(all(
    feature = "in_place",
    all(target_arch = "aarch64", feature = "neon_shaper_fixed_point_paths")
))]
create_rgb_xyz_q2_13_u8_in_place_executor!(make_rgb_xyz_q2_13_u8_in_place, TransformShaperQ2_13U8);

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    feature = "sse_shaper_fixed_point_paths"
))]
use crate::conversions::sse::TransformShaperQ2_13SseU8;

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    feature = "sse_shaper_fixed_point_paths"
))]
create_rgb_xyz_q2_13_u8_executor!(make_rgb_xyz_q2_13_u8_sse_41, TransformShaperQ2_13SseU8);

#[cfg(all(
    feature = "in_place",
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        feature = "sse_shaper_fixed_point_paths"
    )
))]
create_rgb_xyz_q2_13_u8_in_place_executor!(
    make_rgb_xyz_q2_13_u8_in_place_sse_41,
    TransformShaperQ2_13SseU8
);

#[cfg(all(target_arch = "x86_64", feature = "avx_shaper_fixed_point_paths"))]
use crate::conversions::avx::TransformShaperQ2_13AvxU8;

#[cfg(all(target_arch = "x86_64", feature = "avx_shaper_fixed_point_paths"))]
create_rgb_xyz_q2_13_u8_executor!(make_rgb_xyz_q2_13_u8_avx2, TransformShaperQ2_13AvxU8);

#[cfg(all(
    feature = "in_place",
    all(target_arch = "x86_64", feature = "avx_shaper_fixed_point_paths")
))]
create_rgb_xyz_q2_13_u8_in_place_executor!(
    make_rgb_xyz_q2_13_u8_in_place_avx2,
    TransformShaperQ2_13AvxU8
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Matrix3f;
    use crate::conversions::rgb_xyz_u8::position;

    /// Converts a grid of colors with the packed tables and returns the largest
    /// difference to the matrix evaluated directly.
    fn max_error(m: [[f32; 3]; 3]) -> i32 {
        const GAMMA_LUT: usize = 4096;
        let mut linear = boxed_array::<f32, 256>(0.);
        for (i, l) in linear.iter_mut().enumerate() {
            *l = i as f32 / 255.;
        }
        let mut gamma = boxed_array::<u8, 65536>(0);
        for (i, g) in gamma.iter_mut().take(GAMMA_LUT).enumerate() {
            *g = (i as f32 * 255. / (GAMMA_LUT - 1) as f32).round() as u8;
        }
        let shaper = MatrixShaperU8Q2_13::new(
            TransformMatrixShaperOptimized::<u8, 256> {
                linear,
                gamma,
                adaptation_matrix: Matrix3f { v: m },
            },
            GAMMA_LUT,
        );
        let mut worst = 0;
        for r in (0..256).step_by(15) {
            for g in (0..256).step_by(15) {
                for b in (0..256).step_by(15) {
                    let x = sum_positions(
                        &shaper.linear[0][r],
                        &shaper.linear[1][g],
                        &shaper.linear[2][b],
                    );
                    for (j, row) in m.iter().enumerate() {
                        let v = (row[0] * r as f32 + row[1] * g as f32 + row[2] * b as f32)
                            .round()
                            .clamp(0., 255.) as i32;
                        let got = shaper.gamma[position(x, u64::SHIFTS[j])] as i32;
                        worst = worst.max((got - v).abs());
                    }
                }
            }
        }
        worst
    }

    #[test]
    fn packed_tables_follow_matrix() {
        // BT.2020 to sRGB, negative terms in every row.
        let wide = [
            [1.6605, -0.5876, -0.0728],
            [-0.1246, 1.1329, -0.0083],
            [-0.0182, -0.1006, 1.1187],
        ];
        assert!(max_error(wide) <= 1);
        let identity = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        assert!(max_error(identity) <= 1);
    }

    #[test]
    fn packed_tables_keep_neutral_colors() {
        // Rows sum up to 1, so equal channels must stay equal.
        let m = [[1.25, -0.25, 0.], [-0.5, 1.5, 0.], [0.0625, -0.125, 1.0625]];
        let mut linear = boxed_array::<f32, 256>(0.);
        for (i, l) in linear.iter_mut().enumerate() {
            *l = (i as f32 / 255.).powf(2.2);
        }
        let shaper = MatrixShaperU8Q2_13::new(
            TransformMatrixShaperOptimized::<u8, 256> {
                linear,
                gamma: boxed_array::<u8, 65536>(0),
                adaptation_matrix: Matrix3f { v: m },
            },
            4096,
        );
        for v in 0..256 {
            let x = sum_positions(
                &shaper.linear[0][v],
                &shaper.linear[1][v],
                &shaper.linear[2][v],
            );
            let [r, g, b] = u64::SHIFTS.map(|shift| position(x, shift));
            assert_eq!((r, r), (g, b));
        }
    }

    /// A neutral color takes the entry of the gamma table that its value
    /// rounds to: deep shadows of a steep curve such as PQ depend on it.
    #[test]
    fn packed_tables_round_to_gamma_entry_once() {
        const GAMMA_LUT: usize = 4096;
        // Values an eighth of an entry apart, from the first entry.
        let mut linear = boxed_array::<f32, 256>(0.);
        for (i, l) in linear.iter_mut().enumerate() {
            *l = i as f32 / 8. / (GAMMA_LUT - 1) as f32;
        }
        // The entry is its own number.
        let mut gamma = boxed_array::<u8, 65536>(0);
        for (i, g) in gamma.iter_mut().take(GAMMA_LUT).enumerate() {
            *g = i.min(255) as u8;
        }
        let identity = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let shaper = MatrixShaperU8Q2_13::new(
            TransformMatrixShaperOptimized::<u8, 256> {
                linear,
                gamma,
                adaptation_matrix: Matrix3f { v: identity },
            },
            GAMMA_LUT,
        );
        for v in 0..256 {
            let x = sum_positions(
                &shaper.linear[0][v],
                &shaper.linear[1][v],
                &shaper.linear[2][v],
            );
            let expected = (v as f32 / 8.).round() as u8;
            assert_eq!(
                shaper.gamma[position(x, u64::SHIFTS[0])],
                expected,
                "value {v}"
            );
        }
    }

    #[test]
    fn gamma_triplets_match_rounded_positions() {
        let mut linear = boxed_array::<f32, 256>(0.);
        linear[255] = 1.;
        let mut gamma = boxed_array::<u8, 65536>(0);
        for (i, v) in gamma.iter_mut().enumerate().take(4096) {
            *v = i.wrapping_mul(17).wrapping_add(5) as u8;
        }
        for offset in [0., 0.25, 1.] {
            let shaper = MatrixShaperU8Q2_13::new(
                TransformMatrixShaperOptimized {
                    linear: linear.clone(),
                    gamma: gamma.clone(),
                    adaptation_matrix: Matrix3f {
                        v: [[1. + offset, -offset, 0.], [0., 1., 0.], [0., 0., 1.]],
                    },
                },
                4096,
            );
            let bias = (offset * 12285.0).ceil() + 4.;
            for (i, &entry) in shaper.gamma.iter().enumerate() {
                let x = ((i as f32 - bias) * (4095. / 12285.)).round() as usize;
                assert_eq!(entry, gamma[x.min(4095)], "position {i}, bias {bias}");
            }
        }
    }

    #[test]
    fn packed_tables_survive_broken_matrix() {
        // The range does not fit the regular resolution, it is lowered instead.
        let huge = [[40., -35., 3.], [-50., 50., -50.], [7., 7., -90.]];
        assert!(max_error(huge) <= 4);
        let _ = max_error([[f32::NAN, f32::INFINITY, -1.], [0.; 3], [-f32::INFINITY; 3]]);
    }
}
