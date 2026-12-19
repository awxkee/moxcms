/*
 * // Copyright (c) Radzivon Bartoshyk 6/2025. All rights reserved.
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
use crate::conversions::LutBarycentricReduction;
use crate::conversions::katana::{
    CopyAlphaStage, InjectAlphaStage, Katana, KatanaInitialStage, KatanaIntermediateStage,
    KatanaPostFinalizationStage, KatanaStageLabToXyz, KatanaStageXyzToLab,
    katana_create_rgb_lin_lut, katana_input_make_lut_nx3, katana_multi_dimensional_3xn_to_device,
    katana_multi_dimensional_nx3_to_pcs, katana_output_make_lut_3xn, katana_pcs_lab_v2_to_v4,
    katana_pcs_lab_v4_to_v2, katana_prepare_inverse_lut_rgb_xyz,
};
use crate::conversions::lut3x3::katana_input_stage_lut_3x3;
use crate::transform::alpha_channel_index;
use crate::{
    CmsError, ColorProfile, DataColorSpace, GammaLutInterpolate, Layout, LutWarehouse,
    PointeeSizeExpressible, ProfileClass, TransformExecutor, TransformOptions,
};
use num_traits::AsPrimitive;
use std::sync::Arc;

pub(crate) fn do_any_to_any<
    T: Copy
        + Default
        + AsPrimitive<f32>
        + Send
        + Sync
        + AsPrimitive<usize>
        + PointeeSizeExpressible
        + GammaLutInterpolate,
    const BIT_DEPTH: usize,
    const LINEAR_CAP: usize,
    const GAMMA_LUT: usize,
>(
    src_layout: Layout,
    source: &ColorProfile,
    dst_layout: Layout,
    dest: &ColorProfile,
    options: TransformOptions,
) -> Result<Arc<dyn TransformExecutor<T> + Send + Sync>, CmsError>
where
    f32: AsPrimitive<T>,
    u32: AsPrimitive<T>,
    (): LutBarycentricReduction<T, u8>,
    (): LutBarycentricReduction<T, u16>,
{
    let mut stages: Vec<Box<dyn KatanaIntermediateStage<f32> + Send + Sync>> = Vec::new();

    let initial_stage: Box<dyn KatanaInitialStage<f32, T> + Send + Sync> = match source
        .is_matrix_shaper()
    {
        true => {
            let state =
                katana_create_rgb_lin_lut::<T, BIT_DEPTH, LINEAR_CAP>(src_layout, source, options)?;
            stages.extend(state.stages);
            state.initial_stage
        }
        false => match source.get_device_to_pcs(options.rendering_intent).ok_or(
            CmsError::UnsupportedLutRenderingIntent(source.rendering_intent),
        )? {
            LutWarehouse::Lut(lut)
                if source.profile_class == ProfileClass::Abstract
                    && source.color_space == DataColorSpace::Xyz =>
            {
                source.color_space.check_layout(src_layout)?;
                katana_input_stage_lut_3x3::<T>(
                    src_layout,
                    lut,
                    options,
                    source.color_space,
                    true,
                    BIT_DEPTH,
                )?
            }
            LutWarehouse::Lut(lut) => katana_input_make_lut_nx3::<T>(
                src_layout,
                // A 3-channel LUT reads 3 inks even from `Layout::Rgba` (alpha is skipped).
                if source.color_space.is_three_channels() {
                    3
                } else {
                    src_layout.channels()
                },
                lut,
                options,
                source.color_space,
                BIT_DEPTH,
            )?,
            LutWarehouse::Multidimensional(mab) => katana_multi_dimensional_nx3_to_pcs::<T>(
                src_layout,
                mab,
                options,
                source.color_space,
                BIT_DEPTH,
            )?,
        },
    };

    stages.push(katana_pcs_lab_v2_to_v4(source, options.rendering_intent));
    if source.pcs == DataColorSpace::Lab {
        stages.push(Box::new(KatanaStageLabToXyz::default()));
    }
    if dest.pcs == DataColorSpace::Lab {
        stages.push(Box::new(KatanaStageXyzToLab::default()));
    }
    stages.push(katana_pcs_lab_v4_to_v2(dest, options.rendering_intent));

    let final_stage = if dest.has_pcs_to_device_lut() {
        let pcs_to_device = dest
            .get_pcs_to_device(options.rendering_intent)
            .ok_or(CmsError::UnsupportedProfileConnection)?;
        match pcs_to_device {
            LutWarehouse::Lut(lut) => katana_output_make_lut_3xn::<T>(
                dst_layout,
                lut,
                options,
                dest.color_space,
                dest.pcs,
                true,
                BIT_DEPTH,
            )?,
            LutWarehouse::Multidimensional(mab) => katana_multi_dimensional_3xn_to_device::<T>(
                dst_layout,
                mab,
                options,
                dest.color_space,
                BIT_DEPTH,
            )?,
        }
    } else if dest.is_matrix_shaper() {
        let state = katana_prepare_inverse_lut_rgb_xyz::<T, BIT_DEPTH, GAMMA_LUT>(
            dest, dst_layout, options,
        )?;
        stages.extend(state.stages);
        state.final_stage
    } else {
        return Err(CmsError::UnsupportedProfileConnection);
    };

    let mut post_finalization: Vec<Box<dyn KatanaPostFinalizationStage<T> + Send + Sync>> =
        Vec::new();
    if let Some(stage) =
        prepare_alpha_finalizer::<T>(src_layout, source, dst_layout, dest, BIT_DEPTH)
    {
        post_finalization.push(stage);
    }

    Ok(Arc::new(Katana::<f32, T> {
        initial_stage,
        final_stage,
        stages,
        post_finalization,
    }))
}

pub(crate) fn prepare_alpha_finalizer<
    T: Copy
        + Default
        + AsPrimitive<f32>
        + Send
        + Sync
        + AsPrimitive<usize>
        + PointeeSizeExpressible
        + GammaLutInterpolate,
>(
    src_layout: Layout,
    source: &ColorProfile,
    dst_layout: Layout,
    dest: &ColorProfile,
    bit_depth: usize,
) -> Option<Box<dyn KatanaPostFinalizationStage<T> + Send + Sync>>
where
    f32: AsPrimitive<T>,
{
    let dst_alpha = alpha_channel_index(dst_layout, dest.color_space)?;
    // CMYK and other 4-ink sources use `Layout::Rgba` too; their 4th channel is ink, not alpha.
    Some(match alpha_channel_index(src_layout, source.color_space) {
        Some(src_alpha) => Box::new(CopyAlphaStage {
            src_channels: src_layout.channels(),
            src_alpha,
            dst_channels: dst_layout.channels(),
            dst_alpha,
            _phantom: Default::default(),
        }),
        None => Box::new(InjectAlphaStage {
            dst_channels: dst_layout.channels(),
            dst_alpha,
            _phantom: Default::default(),
            bit_depth,
        }),
    })
}
