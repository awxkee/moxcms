/*
 * // Copyright (c) Radzivon Bartoshyk 12/2025. All rights reserved.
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

use crate::err::try_vec;
use crate::{CmsError, Layout, TransformExecutor};
use std::sync::Arc;

/// Adds `Layout::Cmyka` support on top of an executor that knows only plain 4-ink data.
///
/// At least one of the layouts is `Layout::Cmyka`, for that side `executor` was created
/// with `Layout::Rgba`.
pub(crate) struct CmykaInterceptor<T> {
    pub(crate) executor: Arc<dyn TransformExecutor<T> + Send + Sync>,
    pub(crate) src_layout: Layout,
    pub(crate) dst_layout: Layout,
    /// Alpha position in the source pixel, if it has one.
    pub(crate) src_alpha: Option<usize>,
    /// Alpha position in the destination pixel, if it has one.
    pub(crate) dst_alpha: Option<usize>,
    /// Alpha value to write when the source has no alpha.
    pub(crate) opaque: T,
}

impl<T: Copy + Default> TransformExecutor<T> for CmykaInterceptor<T> {
    fn transform(&self, src: &[T], dst: &mut [T]) -> Result<(), CmsError> {
        let src_channels = self.src_layout.channels();
        let dst_channels = self.dst_layout.channels();
        if !src.len().is_multiple_of(src_channels) || !dst.len().is_multiple_of(dst_channels) {
            return Err(CmsError::LaneMultipleOfChannels);
        }
        let samples = src.len() / src_channels;
        if samples != dst.len() / dst_channels {
            return Err(CmsError::LaneSizeMismatch);
        }

        let src_inks = if self.src_layout == Layout::Cmyka {
            let mut inks = try_vec![T::default(); samples * 4];
            for (inks, src) in inks
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<5>().0.iter())
            {
                inks.copy_from_slice(&src[..4]);
            }
            Some(inks)
        } else {
            None
        };
        let core_src = src_inks.as_deref().unwrap_or(src);

        if self.dst_layout == Layout::Cmyka {
            let mut dst_inks = try_vec![T::default(); samples * 4];
            self.executor.transform(core_src, &mut dst_inks)?;
            for (dst, inks) in dst
                .as_chunks_mut::<5>()
                .0
                .iter_mut()
                .zip(dst_inks.as_chunks::<4>().0.iter())
            {
                dst[..4].copy_from_slice(inks);
            }
        } else {
            self.executor.transform(core_src, dst)?;
        }

        match (self.src_alpha, self.dst_alpha) {
            (Some(src_alpha), Some(dst_alpha)) => {
                for (dst, src) in dst
                    .chunks_exact_mut(dst_channels)
                    .zip(src.chunks_exact(src_channels))
                {
                    dst[dst_alpha] = src[src_alpha];
                }
            }
            (None, Some(dst_alpha)) => {
                for dst in dst.chunks_exact_mut(dst_channels) {
                    dst[dst_alpha] = self.opaque;
                }
            }
            (_, None) => {}
        }

        Ok(())
    }
}
