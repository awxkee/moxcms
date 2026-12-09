/*
 * // Copyright (c) Radzivon Bartoshyk 8/2025. All rights reserved.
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
use crate::conversions::katana::KatanaPostFinalizationStage;
use crate::{CmsError, DataColorSpace, Layout, PointeeSizeExpressible};
use num_traits::AsPrimitive;
use std::marker::PhantomData;

/// Returns the index of the alpha channel for the layout and colour space, if it has one.
///
/// A 4-channel layout carries alpha only for 3-channel colour spaces. For CMYK and
/// other 4-ink colour spaces `Layout::Rgba` is plain ink data, and its fourth channel
/// (e.g. K) must never be read or written as alpha.
pub(crate) fn alpha_channel_index(layout: Layout, color_space: DataColorSpace) -> Option<usize> {
    match layout {
        Layout::Rgba if color_space.is_three_channels() => Some(3),
        Layout::GrayAlpha if color_space == DataColorSpace::Gray => Some(1),
        _ => None,
    }
}

/// Writes an opaque alpha when the source has no alpha channel.
pub(crate) struct InjectAlphaStage<I> {
    pub(crate) dst_channels: usize,
    pub(crate) dst_alpha: usize,
    pub(crate) _phantom: PhantomData<I>,
    pub(crate) bit_depth: usize,
}

/// Copies alpha from the source into the destination.
pub(crate) struct CopyAlphaStage<I> {
    pub(crate) src_channels: usize,
    pub(crate) src_alpha: usize,
    pub(crate) dst_channels: usize,
    pub(crate) dst_alpha: usize,
    pub(crate) _phantom: PhantomData<I>,
}

impl<T: Copy + Default + AsPrimitive<f32> + PointeeSizeExpressible + Send + Sync>
    KatanaPostFinalizationStage<T> for InjectAlphaStage<T>
where
    f32: AsPrimitive<T>,
{
    fn finalize(&self, _: &[T], dst: &mut [T]) -> Result<(), CmsError> {
        let norm_value: T = (if T::FINITE {
            ((1u32 << self.bit_depth) - 1) as f32
        } else {
            1.0
        })
        .as_();
        for dst in dst.chunks_exact_mut(self.dst_channels) {
            dst[self.dst_alpha] = norm_value;
        }
        Ok(())
    }
}

impl<T: Copy + Default + AsPrimitive<f32> + PointeeSizeExpressible + Send + Sync>
    KatanaPostFinalizationStage<T> for CopyAlphaStage<T>
where
    f32: AsPrimitive<T>,
{
    fn finalize(&self, src: &[T], dst: &mut [T]) -> Result<(), CmsError> {
        for (src, dst) in src
            .chunks_exact(self.src_channels)
            .zip(dst.chunks_exact_mut(self.dst_channels))
        {
            dst[self.dst_alpha] = src[self.src_alpha];
        }
        Ok(())
    }
}
