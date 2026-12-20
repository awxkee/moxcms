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
#![allow(dead_code)]
use crate::{CmsError, Layout};

/// Pixels converted per iteration: lookups of the whole group are issued before
/// any store, so they overlap.
///
/// The positions of a group, the tables and the buffers are all live at once.
/// x86 has 15 general purpose registers: with 8 pixels some of that goes to
/// the stack, and the speed depends on what the compiler picks.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) const GROUP: usize = 4;
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
pub(crate) const GROUP: usize = 8;

/// Positions in the gamma table of the 3 output channels, in one word:
/// what the first stage of a pixel makes for the gamma stage.
pub(crate) trait Positions {
    /// Lowest bit of the position of every channel. A position is 16 bits.
    const SHIFTS: [u32; 3];
}

/// The position in the word `x` that starts at the bit `shift`.
#[inline(always)]
pub(crate) fn position(x: u64, shift: u32) -> usize {
    (x >> shift) as u16 as usize
}

/// The linearization table is merged with the adaptation matrix: each entry holds
/// the linear value already multiplied by its matrix column. Summing one entry
/// per channel yields the matrix product.
pub(crate) struct MatrixShaperU8<V> {
    pub(crate) linear: [Box<[V; 256]>; 3],
    pub(crate) gamma: Box<[u8; 65536]>,
    pub(crate) gamma_lut: usize,
}

impl<V: Positions> MatrixShaperU8<V> {
    /// First stage of a pixel: linearization and the matrix, done by `kernel`.
    /// Returns positions in the gamma table.
    #[inline(always)]
    fn positions<const SRC_LAYOUT: u8>(&self, px: u32, kernel: &impl Fn(&V, &V, &V) -> u64) -> u64 {
        let src_cn = Layout::from(SRC_LAYOUT);
        let [tr, tg, tb] = &self.linear;
        kernel(
            &tr[(px >> (src_cn.r_i() * 8)) as u8 as usize],
            &tg[(px >> (src_cn.g_i() * 8)) as u8 as usize],
            &tb[(px >> (src_cn.b_i() * 8)) as u8 as usize],
        )
    }

    /// Second stage of a pixel: gamma lookups for positions `x`, alpha is taken from
    /// the source pixel `px`.
    #[inline(always)]
    fn finish<const SRC_LAYOUT: u8, const DST_LAYOUT: u8>(&self, px: u32, x: u64) -> u32 {
        let src_cn = Layout::from(SRC_LAYOUT);
        let dst_cn = Layout::from(DST_LAYOUT);
        let [r, g, b] = V::SHIFTS;
        let mut v = ((self.gamma[position(x, r)] as u32) << (dst_cn.r_i() * 8))
            | ((self.gamma[position(x, g)] as u32) << (dst_cn.g_i() * 8))
            | ((self.gamma[position(x, b)] as u32) << (dst_cn.b_i() * 8));
        if dst_cn.channels() == 4 {
            let a = if src_cn.channels() == 4 {
                (px >> (src_cn.a_i() * 8)) as u8
            } else {
                u8::MAX
            };
            v |= (a as u32) << (dst_cn.a_i() * 8);
        }
        v
    }

    /// Converts one pixel. Source and destination pixels are little endian words,
    /// so each is loaded and stored at once.
    #[inline(always)]
    fn convert<const SRC_LAYOUT: u8, const DST_LAYOUT: u8>(
        &self,
        px: u32,
        kernel: &impl Fn(&V, &V, &V) -> u64,
    ) -> u32 {
        self.finish::<SRC_LAYOUT, DST_LAYOUT>(px, self.positions::<SRC_LAYOUT>(px, kernel))
    }

    /// Converts [GROUP] pixels and stores them: the matrix stage of the whole group
    /// goes first, then all the gamma lookups.
    #[inline(always)]
    fn convert_group<const SRC_LAYOUT: u8, const DST_LAYOUT: u8>(
        &self,
        px: [u32; GROUP],
        dst: &mut [u8],
        kernel: &impl Fn(&V, &V, &V) -> u64,
        gamma_rgb: &impl Fn(&[u8; 65536], &[u64; GROUP], &mut [u8; GROUP * 3]),
        gamma_rgba: &Option<impl Fn(&[u8; 65536], &[u64; GROUP], &[u32; GROUP], bool, &mut [u8])>,
    ) {
        let mut x = [0u64; GROUP];
        for (x, &px) in x.iter_mut().zip(px.iter()) {
            *x = self.positions::<SRC_LAYOUT>(px, kernel);
        }
        if DST_LAYOUT == Layout::Rgb as u8 {
            if let Some(dst) = dst.first_chunk_mut::<{ GROUP * 3 }>() {
                gamma_rgb(&self.gamma, &x, dst);
            }
        } else if let Some(gamma_rgba) = gamma_rgba {
            // Alpha is the highest byte of the word in source and destination.
            let opaque = Layout::from(SRC_LAYOUT).channels() != 4;
            gamma_rgba(&self.gamma, &x, &px, opaque, dst);
        } else {
            let mut group = [0u32; GROUP];
            for ((v, &px), &x) in group.iter_mut().zip(px.iter()).zip(x.iter()) {
                *v = self.finish::<SRC_LAYOUT, DST_LAYOUT>(px, x);
            }
            for (dst, v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(group) {
                *dst = v.to_le_bytes();
            }
        }
    }

    /// Runs the transform over `src`.
    ///
    /// `kernel` receives the table entries of one pixel and returns positions
    /// in the gamma table packed as [Positions] of `V` tells, already clamped.
    /// `gamma_rgb` and `gamma_rgba` are the gamma stage of a group with RGB and RGBA
    /// destination, see [gamma_rgb_group] and [GammaRgba].
    #[inline(always)]
    pub(crate) fn transform<const SRC_LAYOUT: u8, const DST_LAYOUT: u8>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        kernel: impl Fn(&V, &V, &V) -> u64,
        gamma_rgb: impl Fn(&[u8; 65536], &[u64; GROUP], &mut [u8; GROUP * 3]),
        gamma_rgba: Option<impl Fn(&[u8; 65536], &[u64; GROUP], &[u32; GROUP], bool, &mut [u8])>,
    ) -> Result<(), CmsError> {
        let src_cn = Layout::from(SRC_LAYOUT);
        let dst_cn = Layout::from(DST_LAYOUT);
        let src_channels = src_cn.channels();
        let dst_channels = dst_cn.channels();

        if src.len() / src_channels != dst.len() / dst_channels {
            return Err(CmsError::LaneSizeMismatch);
        }
        if !src.len().is_multiple_of(src_channels) {
            return Err(CmsError::LaneMultipleOfChannels);
        }
        if !dst.len().is_multiple_of(dst_channels) {
            return Err(CmsError::LaneMultipleOfChannels);
        }

        let convert = |px: u32| self.convert::<SRC_LAYOUT, DST_LAYOUT>(px, &kernel);

        let mut src_iter = src.chunks_exact(src_channels * GROUP);
        let mut dst_iter = dst.chunks_exact_mut(dst_channels * GROUP);

        for (src, dst) in (&mut src_iter).zip(&mut dst_iter) {
            self.convert_group::<SRC_LAYOUT, DST_LAYOUT>(
                load_group(src, src_channels),
                dst,
                &kernel,
                &gamma_rgb,
                &gamma_rgba,
            );
        }

        for (src, dst) in src_iter
            .remainder()
            .chunks_exact(src_channels)
            .zip(dst_iter.into_remainder().chunks_exact_mut(dst_channels))
        {
            let mut px = [0u8; 4];
            px[..src_channels].copy_from_slice(src);
            let v = convert(u32::from_le_bytes(px));
            dst.copy_from_slice(&v.to_le_bytes()[..dst_channels]);
        }

        Ok(())
    }

    /// Same as [Self::transform], the result replaces the source.
    #[cfg(feature = "in_place")]
    #[inline(always)]
    pub(crate) fn transform_in_place<const LAYOUT: u8>(
        &self,
        in_out: &mut [u8],
        kernel: impl Fn(&V, &V, &V) -> u64,
        gamma_rgb: impl Fn(&[u8; 65536], &[u64; GROUP], &mut [u8; GROUP * 3]),
        gamma_rgba: Option<impl Fn(&[u8; 65536], &[u64; GROUP], &[u32; GROUP], bool, &mut [u8])>,
    ) -> Result<(), CmsError> {
        let channels = Layout::from(LAYOUT).channels();

        if !in_out.len().is_multiple_of(channels) {
            return Err(CmsError::LaneMultipleOfChannels);
        }

        let convert = |px: u32| self.convert::<LAYOUT, LAYOUT>(px, &kernel);

        let mut iter = in_out.chunks_exact_mut(channels * GROUP);

        // The whole group is loaded before it is stored.
        for dst in &mut iter {
            let px = load_group(dst, channels);
            self.convert_group::<LAYOUT, LAYOUT>(px, dst, &kernel, &gamma_rgb, &gamma_rgba);
        }

        for dst in iter.into_remainder().chunks_exact_mut(channels) {
            let mut px = [0u8; 4];
            px[..channels].copy_from_slice(dst);
            let v = convert(u32::from_le_bytes(px));
            dst.copy_from_slice(&v.to_le_bytes()[..channels]);
        }

        Ok(())
    }
}

/// Loads [GROUP] pixels as little endian words.
///
/// Whole words are loaded for 3 channels as well: the spare byte belongs to
/// the next pixel of the group and is ignored.
#[inline(always)]
fn load_group(src: &[u8], channels: usize) -> [u32; GROUP] {
    let mut group = [0u32; GROUP];
    if channels == 4 {
        for (v, px) in group.iter_mut().zip(src.as_chunks::<4>().0) {
            *v = u32::from_le_bytes(*px);
        }
    } else {
        let (head, last) = group.split_at_mut(GROUP - 1);
        for (k, v) in head.iter_mut().enumerate() {
            if let Some(px) = src[k * 3..].first_chunk::<4>() {
                *v = u32::from_le_bytes(*px);
            }
        }
        let px = &src[(GROUP - 1) * 3..];
        last[0] = u32::from_le_bytes([px[0], px[1], px[2], 0]);
    }
    group
}

/// Gamma stage of [GROUP] pixels with RGBA destination: looks up positions,
/// packed as the kernel makes them, and stores the pixels. Alpha is the highest
/// byte of the source pixels, unless the flag tells that the pixels are opaque.
pub(crate) type GammaRgba = fn(&[u8; 65536], &[u64; GROUP], &[u32; GROUP], bool, &mut [u8]);

/// No dedicated gamma stage for RGBA destination: the shared one is used.
pub(crate) const SHARED_GAMMA_RGBA: Option<GammaRgba> = None;

/// Gamma stage of [GROUP] pixels with RGB destination: looks up positions `x`,
/// that start at the bits `shifts` of a word, and stores the pixels.
///
/// Whole words are stored: the spare byte is overwritten by the next pixel
/// of the group.
#[inline(always)]
pub(crate) fn gamma_rgb_group(
    gamma: &[u8; 65536],
    x: &[u64; GROUP],
    shifts: [u32; 3],
    dst: &mut [u8; GROUP * 3],
) {
    let px = |x: u64| {
        (gamma[position(x, shifts[0])] as u32)
            | ((gamma[position(x, shifts[1])] as u32) << 8)
            | ((gamma[position(x, shifts[2])] as u32) << 16)
    };
    let (head, last) = x.split_at(GROUP - 1);
    for (k, &x) in head.iter().enumerate() {
        dst[k * 3..k * 3 + 4].copy_from_slice(&px(x).to_le_bytes());
    }
    dst[(GROUP - 1) * 3..].copy_from_slice(&px(last[0]).to_le_bytes()[..3]);
}
