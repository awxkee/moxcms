/*
 * // Copyright (c) Radzivon Bartoshyk 2/2025. All rights reserved.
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
use crate::conversions::*;
use crate::err::CmsError;
use crate::helpers::boxed_array;
use crate::interceptors::CmykaInterceptor;
use crate::trc::GammaLutInterpolate;
use crate::{ColorProfile, DataColorSpace, LutType, LutWarehouse, RenderingIntent, Vector3f, Xyzd};
use num_traits::AsPrimitive;
use std::sync::Arc;

/// Transformation executor itself
pub trait TransformExecutor<V: Copy + Default> {
    /// Count of samples always must match.
    /// If there is N samples of *Cmyk* source then N samples of *Rgb* is expected as an output.
    fn transform(&self, src: &[V], dst: &mut [V]) -> Result<(), CmsError>;
}

/// Helper for intermediate transformation stages
pub trait Stage {
    fn transform(&self, src: &[f32], dst: &mut [f32]) -> Result<(), CmsError>;
}

/// Helper for intermediate transformation stages
pub trait InPlaceStage {
    fn transform(&self, dst: &mut [f32]) -> Result<(), CmsError>;
}

pub trait InPlaceTransformExecutor<V: Copy + Default> {
    fn transform(&self, in_out: &mut [V]) -> Result<(), CmsError>;
}

/// Barycentric interpolation weights size.
///
/// Bigger weights increases precision.
#[derive(Debug, Copy, Clone, Ord, PartialOrd, Eq, PartialEq, Hash, Default)]
pub enum BarycentricWeightScale {
    #[default]
    /// Low scale weights is enough for common case.
    ///
    /// However, it might crush dark zones and gradients.
    /// Weights increasing costs 5% performance.
    Low,
    #[cfg(feature = "options")]
    High,
}

/// Declares additional transformation options
#[derive(Debug, Copy, Clone, Ord, PartialOrd, Eq, PartialEq, Hash)]
pub struct TransformOptions {
    pub rendering_intent: RenderingIntent,
    /// If set it will try to use Transfer Characteristics from CICP
    /// on transform. This might be more precise and faster.
    pub allow_use_cicp_transfer: bool,
    /// Prefers fixed point where implemented as default.
    /// Most of the applications actually do not need floating point.
    ///
    /// Do not change it if you're not sure that extreme precision is required,
    /// in most cases it is a simple way to spend energy to warming up environment
    /// a little.
    ///
    /// Q2.13 for RGB->XYZ->RGB is used.
    /// LUT interpolation use Q0.15.
    /// For LUT transforms, this preference applies only to integer samples.
    /// Floating-point samples always use floating-point grids to preserve their range.
    pub prefer_fixed_point: bool,
    /// Interpolation method for 3D LUT
    ///
    /// This parameter has no effect on LAB/XYZ interpolation and scene linear RGB.
    ///
    /// Technically, it should be assumed to perform cube dividing interpolation:
    /// - Source colorspace is gamma-encoded (discards scene linear RGB and XYZ).
    /// - Colorspace is uniform.
    /// - Colorspace has linear scaling (discards LAB).
    /// - Interpolation doesn't shift hues (discards LAB).
    ///
    /// For LAB, XYZ and scene linear RGB `trilinear/quadlinear` always in force.
    ///
    /// RGB to CMYK, scene linear RGB included, interpolates tetrahedrally by default, as it is
    /// noticeably more accurate there, especially for neutrals. [`InterpolationMethod::Linear`]
    /// means this default too. Other 4 ink destinations get the method that is set.
    pub interpolation_method: InterpolationMethod,
    /// Barycentric weights scale.
    ///
    /// This value controls LUT weights precision.
    pub barycentric_weight_scale: BarycentricWeightScale,
    /// For floating points transform, it will try to detect gamma function on *Matrix Shaper* profiles.
    /// If gamma function is found, then it will be used instead of LUT table.
    /// This allows to work with excellent precision with extended range,
    /// at a cost of execution time.
    #[cfg(feature = "extended_range")]
    pub allow_extended_range_rgb_xyz: bool,
    // pub black_point_compensation: bool,
}

#[derive(Debug, Copy, Clone, Ord, PartialOrd, Eq, PartialEq, Hash, Default)]
/// Defines the interpolation method.
///
/// All methods produce very close results that almost not possible to separate without
/// some automation tools.
///
/// This implementation chooses the fastest method as default.
pub enum InterpolationMethod {
    /// General Tetrahedron interpolation.
    /// This is used in lcms2 and others CMS.
    #[cfg(feature = "options")]
    Tetrahedral,
    /// Divides cube into a pyramids and interpolate then in the pyramid.
    #[cfg(feature = "options")]
    Pyramid,
    /// Interpolation by dividing cube into prisms.
    #[cfg(feature = "options")]
    Prism,
    /// Trilinear/Quadlinear interpolation, except for RGB to CMYK, which is tetrahedral.
    #[default]
    Linear,
}

impl Default for TransformOptions {
    fn default() -> Self {
        Self {
            rendering_intent: RenderingIntent::default(),
            allow_use_cicp_transfer: true,
            prefer_fixed_point: true,
            interpolation_method: InterpolationMethod::default(),
            barycentric_weight_scale: BarycentricWeightScale::default(),
            #[cfg(feature = "extended_range")]
            allow_extended_range_rgb_xyz: false,
            // black_point_compensation: false,
        }
    }
}

pub type Transform8BitExecutor = dyn TransformExecutor<u8> + Send + Sync;
pub type Transform16BitExecutor = dyn TransformExecutor<u16> + Send + Sync;
pub type TransformF32Executor = dyn TransformExecutor<f32> + Send + Sync;
pub type TransformF64Executor = dyn TransformExecutor<f64> + Send + Sync;

/// Layout declares a data layout.
/// For RGB it shows also the channel order.
/// To handle different data bit-depth appropriate executor must be used.
/// Cmyk8 uses the same layout as Rgba8.
#[derive(Debug, Copy, Clone, Ord, PartialOrd, Eq, PartialEq)]
pub enum Layout {
    Rgb = 0,
    Rgba = 1,
    /// CMYK, or any other 4-ink color space, followed by alpha.
    ///
    /// Alpha is copied as is when the other side has one, dropped when it doesn't,
    /// and opaque when the source doesn't have it. For CMYK without alpha use [`Layout::Rgba`].
    Cmyka = 16,
    Gray = 2,
    GrayAlpha = 3,
    Inks5 = 4,
    Inks6 = 5,
    Inks7 = 6,
    Inks8 = 7,
    Inks9 = 8,
    Inks10 = 9,
    Inks11 = 10,
    Inks12 = 11,
    Inks13 = 12,
    Inks14 = 13,
    Inks15 = 14,
}

impl Layout {
    /// Returns Red channel index
    #[inline(always)]
    pub const fn r_i(self) -> usize {
        match self {
            Layout::Rgb => 0,
            Layout::Rgba => 0,
            Layout::Gray => unimplemented!(),
            Layout::GrayAlpha => unimplemented!(),
            _ => unimplemented!(),
        }
    }

    /// Returns Green channel index
    #[inline(always)]
    pub const fn g_i(self) -> usize {
        match self {
            Layout::Rgb => 1,
            Layout::Rgba => 1,
            Layout::Gray => unimplemented!(),
            Layout::GrayAlpha => unimplemented!(),
            _ => unimplemented!(),
        }
    }

    /// Returns Blue channel index
    #[inline(always)]
    pub const fn b_i(self) -> usize {
        match self {
            Layout::Rgb => 2,
            Layout::Rgba => 2,
            Layout::Gray => unimplemented!(),
            Layout::GrayAlpha => unimplemented!(),
            _ => unimplemented!(),
        }
    }

    #[inline(always)]
    pub const fn a_i(self) -> usize {
        match self {
            Layout::Rgb => unimplemented!(),
            Layout::Rgba => 3,
            Layout::Gray => unimplemented!(),
            Layout::GrayAlpha => 1,
            Layout::Cmyka => 4,
            _ => unimplemented!(),
        }
    }

    #[inline(always)]
    pub const fn has_alpha(self) -> bool {
        match self {
            Layout::Rgb => false,
            Layout::Rgba => true,
            Layout::Gray => false,
            Layout::GrayAlpha => true,
            Layout::Cmyka => true,
            _ => false,
        }
    }

    #[inline]
    pub const fn channels(self) -> usize {
        match self {
            Layout::Rgb => 3,
            Layout::Rgba => 4,
            Layout::Gray => 1,
            Layout::GrayAlpha => 2,
            Layout::Cmyka => 5,
            Layout::Inks5 => 5,
            Layout::Inks6 => 6,
            Layout::Inks7 => 7,
            Layout::Inks8 => 8,
            Layout::Inks9 => 9,
            Layout::Inks10 => 10,
            Layout::Inks11 => 11,
            Layout::Inks12 => 12,
            Layout::Inks13 => 13,
            Layout::Inks14 => 14,
            Layout::Inks15 => 15,
        }
    }

    #[cfg(feature = "any_to_any")]
    pub(crate) fn from_inks(inks: usize) -> Self {
        match inks {
            1 => Layout::Gray,
            2 => Layout::GrayAlpha,
            3 => Layout::Rgb,
            4 => Layout::Rgba,
            5 => Layout::Inks5,
            6 => Layout::Inks6,
            7 => Layout::Inks7,
            8 => Layout::Inks8,
            9 => Layout::Inks9,
            10 => Layout::Inks10,
            11 => Layout::Inks11,
            12 => Layout::Inks12,
            13 => Layout::Inks13,
            14 => Layout::Inks14,
            15 => Layout::Inks15,
            _ => unreachable!("Impossible amount of inks"),
        }
    }
}

impl From<u8> for Layout {
    fn from(value: u8) -> Self {
        match value {
            0 => Layout::Rgb,
            1 => Layout::Rgba,
            2 => Layout::Gray,
            3 => Layout::GrayAlpha,
            _ => unimplemented!(),
        }
    }
}

impl Layout {
    #[inline(always)]
    pub const fn resolve(value: u8) -> Self {
        match value {
            0 => Layout::Rgb,
            1 => Layout::Rgba,
            2 => Layout::Gray,
            3 => Layout::GrayAlpha,
            4 => Layout::Inks5,
            5 => Layout::Inks6,
            6 => Layout::Inks7,
            7 => Layout::Inks8,
            8 => Layout::Inks9,
            9 => Layout::Inks10,
            10 => Layout::Inks11,
            11 => Layout::Inks12,
            12 => Layout::Inks13,
            13 => Layout::Inks14,
            14 => Layout::Inks15,
            _ => unimplemented!(),
        }
    }
}

/// Returns the index of the alpha channel for the layout and colour space, if it has one.
///
/// `Layout::Rgba` carries alpha only for 3-channel colour spaces. For CMYK and
/// other 4-ink colour spaces `Layout::Rgba` is plain ink data, and its fourth channel
/// (e.g. K) must never be read or written as alpha.
pub(crate) fn alpha_channel_index(layout: Layout, color_space: DataColorSpace) -> Option<usize> {
    match layout {
        Layout::Rgba if color_space.is_three_channels() => Some(3),
        Layout::GrayAlpha if color_space == DataColorSpace::Gray => Some(1),
        Layout::Cmyka => Some(4),
        _ => None,
    }
}

#[doc(hidden)]
pub trait PointeeSizeExpressible {
    fn _as_usize(self) -> usize;
    const FINITE: bool;
    const NOT_FINITE_GAMMA_TABLE_SIZE: usize;
    const NOT_FINITE_LINEAR_TABLE_SIZE: usize;
    const IS_U8: bool;
    const IS_U16: bool;
}

impl PointeeSizeExpressible for u8 {
    #[inline(always)]
    fn _as_usize(self) -> usize {
        self as usize
    }

    const FINITE: bool = true;
    const NOT_FINITE_GAMMA_TABLE_SIZE: usize = 1;
    const NOT_FINITE_LINEAR_TABLE_SIZE: usize = 1;
    const IS_U8: bool = true;
    const IS_U16: bool = false;
}

impl PointeeSizeExpressible for u16 {
    #[inline(always)]
    fn _as_usize(self) -> usize {
        self as usize
    }

    const FINITE: bool = true;

    const NOT_FINITE_GAMMA_TABLE_SIZE: usize = 1;
    const NOT_FINITE_LINEAR_TABLE_SIZE: usize = 1;

    const IS_U8: bool = false;
    const IS_U16: bool = true;
}

impl PointeeSizeExpressible for f32 {
    #[inline(always)]
    fn _as_usize(self) -> usize {
        const MAX_14_BIT: f32 = ((1 << 14u32) - 1) as f32;
        ((self * MAX_14_BIT).max(0f32).min(MAX_14_BIT) as u16) as usize
    }

    const FINITE: bool = false;

    const NOT_FINITE_GAMMA_TABLE_SIZE: usize = 32768;
    const NOT_FINITE_LINEAR_TABLE_SIZE: usize = 1 << 14u32;
    const IS_U8: bool = false;
    const IS_U16: bool = false;
}

impl PointeeSizeExpressible for f64 {
    #[inline(always)]
    fn _as_usize(self) -> usize {
        const MAX_16_BIT: f64 = ((1 << 16u32) - 1) as f64;
        ((self * MAX_16_BIT).max(0.).min(MAX_16_BIT) as u16) as usize
    }

    const FINITE: bool = false;

    const NOT_FINITE_GAMMA_TABLE_SIZE: usize = 65536;
    const NOT_FINITE_LINEAR_TABLE_SIZE: usize = 1 << 16;
    const IS_U8: bool = false;
    const IS_U16: bool = false;
}

impl ColorProfile {
    /// Checks if profile is valid *Matrix Shaper* profile
    pub fn is_matrix_shaper(&self) -> bool {
        self.color_space == DataColorSpace::Rgb
            && self.red_colorant != Xyzd::default()
            && self.green_colorant != Xyzd::default()
            && self.blue_colorant != Xyzd::default()
            && self.red_trc.is_some()
            && self.green_trc.is_some()
            && self.blue_trc.is_some()
    }

    /// Creates transform between source and destination profile
    /// Use for 16 bit-depth data bit-depth only.
    pub fn create_transform_16bit(
        &self,
        src_layout: Layout,
        dst_pr: &ColorProfile,
        dst_layout: Layout,
        options: TransformOptions,
    ) -> Result<Arc<Transform16BitExecutor>, CmsError> {
        self.create_transform_nbit::<u16, 16, 65536, 65536, 65536>(
            src_layout, dst_pr, dst_layout, options,
        )
    }

    /// Creates transform between source and destination profile
    /// Use for 16 bit-depth data bit-depth only.
    ///
    /// In place transform only the same amount of channels, and only RGBX -> RGBX, or GrayX -> GrayX.
    #[cfg(feature = "in_place")]
    pub fn create_in_place_transform_16bit(
        &self,
        layout: Layout,
        dst_pr: &ColorProfile,
        options: TransformOptions,
    ) -> Result<Arc<dyn InPlaceTransformExecutor<u16> + Send + Sync>, CmsError> {
        self.create_transform_in_place_nbit::<u16, 16, 65536, 65536>(layout, dst_pr, options)
    }

    /// Creates transform between source and destination profile
    /// Use for 12 bit-depth data bit-depth only.
    pub fn create_transform_12bit(
        &self,
        src_layout: Layout,
        dst_pr: &ColorProfile,
        dst_layout: Layout,
        options: TransformOptions,
    ) -> Result<Arc<Transform16BitExecutor>, CmsError> {
        self.create_transform_nbit::<u16, 12, 65536, 16384, 4096>(
            src_layout, dst_pr, dst_layout, options,
        )
    }

    /// Creates transform between source and destination profile
    /// Use for 12 bit-depth data bit-depth only.
    ///
    /// In place transform only the same amount of channels, and only RGBX -> RGBX, or GrayX -> GrayX.
    #[cfg(feature = "in_place")]
    pub fn create_in_place_transform_12bit(
        &self,
        layout: Layout,
        dst_pr: &ColorProfile,
        options: TransformOptions,
    ) -> Result<Arc<dyn InPlaceTransformExecutor<u16> + Send + Sync>, CmsError> {
        self.create_transform_in_place_nbit::<u16, 12, 65536, 16384>(layout, dst_pr, options)
    }

    /// Creates transform between source and destination profile
    /// Use for 10 bit-depth data bit-depth only.
    pub fn create_transform_10bit(
        &self,
        src_layout: Layout,
        dst_pr: &ColorProfile,
        dst_layout: Layout,
        options: TransformOptions,
    ) -> Result<Arc<Transform16BitExecutor>, CmsError> {
        self.create_transform_nbit::<u16, 10, 65536, 8192, 1024>(
            src_layout, dst_pr, dst_layout, options,
        )
    }

    /// Creates transform between source and destination profile
    /// Use for 10 bit-depth data bit-depth only.
    ///
    /// In place transform only the same amount of channels, and only RGBX -> RGBX, or GrayX -> GrayX.
    #[cfg(feature = "in_place")]
    pub fn create_in_place_transform_10bit(
        &self,
        layout: Layout,
        dst_pr: &ColorProfile,
        options: TransformOptions,
    ) -> Result<Arc<dyn InPlaceTransformExecutor<u16> + Send + Sync>, CmsError> {
        self.create_transform_in_place_nbit::<u16, 10, 65536, 8192>(layout, dst_pr, options)
    }

    /// Creates transform between source and destination profile
    /// Data has to be normalized into [0, 1] range.
    /// ICC profiles and LUT tables do not exist in infinite precision.
    /// Thus, this implementation considers `f32` as 14-bit values.
    /// Floating point transformer works in extended mode, that means returned data might be negative
    /// or more than 1.
    pub fn create_transform_f32(
        &self,
        src_layout: Layout,
        dst_pr: &ColorProfile,
        dst_layout: Layout,
        options: TransformOptions,
    ) -> Result<Arc<TransformF32Executor>, CmsError> {
        self.create_transform_nbit::<f32, 1, 65536, 32768, 65536>(
            src_layout, dst_pr, dst_layout, options,
        )
    }

    /// Creates transform between source and destination profile.
    /// Data has to be normalized into [0, 1] range.
    /// ICC profiles and LUT tables do not exist in infinite precision.
    /// Thus, this implementation considers `f32` as 14-bit values.
    /// Floating point transformer works in extended mode, that means returned data might be negative
    /// or more than 1.
    ///
    /// In place transform only the same amount of channels, and only RGBX -> RGBX, or GrayX -> GrayX.
    #[cfg(feature = "in_place")]
    pub fn create_in_place_transform_f32(
        &self,
        layout: Layout,
        dst_pr: &ColorProfile,
        options: TransformOptions,
    ) -> Result<Arc<dyn InPlaceTransformExecutor<f32> + Send + Sync>, CmsError> {
        self.create_transform_in_place_nbit::<f32, 1, 65536, 32768>(layout, dst_pr, options)
    }

    /// Creates transform between source and destination profile
    /// Data has to be normalized into [0, 1] range.
    /// ICC profiles and LUT tables do not exist in infinite precision.
    /// Thus, this implementation considers `f64` as 16-bit values.
    /// Floating point transformer works in extended mode, that means returned data might be negative
    /// or more than 1.
    pub fn create_transform_f64(
        &self,
        src_layout: Layout,
        dst_pr: &ColorProfile,
        dst_layout: Layout,
        options: TransformOptions,
    ) -> Result<Arc<TransformF64Executor>, CmsError> {
        self.create_transform_nbit::<f64, 1, 65536, 65536, 65536>(
            src_layout, dst_pr, dst_layout, options,
        )
    }

    /// Creates transform between source and destination profile
    /// Data has to be normalized into [0, 1] range.
    /// ICC profiles and LUT tables do not exist in infinite precision.
    /// Thus, this implementation considers `f64` as 16-bit values.
    /// Floating point transformer works in extended mode, that means returned data might be negative
    /// or more than 1.
    ///
    /// In place transform only the same amount of channels, and only RGBX -> RGBX, or GrayX -> GrayX.
    #[cfg(feature = "in_place")]
    pub fn create_in_place_transform_f64(
        &self,
        layout: Layout,
        dst_pr: &ColorProfile,
        options: TransformOptions,
    ) -> Result<Arc<dyn InPlaceTransformExecutor<f64> + Send + Sync>, CmsError> {
        self.create_transform_in_place_nbit::<f64, 1, 65536, 65536>(layout, dst_pr, options)
    }

    #[cfg(feature = "in_place")]
    fn create_transform_in_place_nbit<
        T: Copy
            + Default
            + AsPrimitive<usize>
            + PointeeSizeExpressible
            + Send
            + Sync
            + AsPrimitive<f32>
            + RgbXyzFactory<T>
            + RgbXyzFactoryOpt<T>
            + GammaLutInterpolate,
        const BIT_DEPTH: usize,
        const LINEAR_CAP: usize,
        const GAMMA_CAP: usize,
    >(
        &self,
        layout: Layout,
        dst_pr: &ColorProfile,
        options: TransformOptions,
    ) -> Result<Arc<dyn InPlaceTransformExecutor<T> + Send + Sync>, CmsError>
    where
        f32: AsPrimitive<T>,
        u32: AsPrimitive<T>,
    {
        // In-place transforms supports only matrix shaper transforms
        let is_rgb_transform = self.color_space == DataColorSpace::Rgb
            && dst_pr.pcs == DataColorSpace::Xyz
            && dst_pr.color_space == DataColorSpace::Rgb
            && self.pcs == DataColorSpace::Xyz
            && self.is_matrix_shaper()
            && dst_pr.is_matrix_shaper();
        let is_gray_transform = (self.color_space == DataColorSpace::Gray
            && self.gray_trc.is_some())
            && (dst_pr.color_space == DataColorSpace::Gray && dst_pr.gray_trc.is_some())
            && self.pcs == DataColorSpace::Xyz
            && dst_pr.pcs == DataColorSpace::Xyz;

        if is_rgb_transform {
            let transform = self.transform_matrix(dst_pr);

            if self.are_all_trc_the_same() && dst_pr.are_all_trc_the_same() {
                let linear = self.build_r_linearize_table::<T, LINEAR_CAP, BIT_DEPTH>(
                    options.allow_use_cicp_transfer,
                )?;

                let gamma = dst_pr.build_gamma_table::<T, 65536, GAMMA_CAP, BIT_DEPTH>(
                    &dst_pr.red_trc,
                    options.allow_use_cicp_transfer,
                )?;

                let profile_transform = TransformMatrixShaperOptimized {
                    linear,
                    gamma,
                    adaptation_matrix: transform.to_f32(),
                };

                return T::make_in_place_optimized_transform::<LINEAR_CAP, GAMMA_CAP, BIT_DEPTH>(
                    layout,
                    profile_transform,
                    options,
                );
            }

            let lin_r = self.build_r_linearize_table::<T, LINEAR_CAP, BIT_DEPTH>(
                options.allow_use_cicp_transfer,
            )?;
            let lin_g = self.build_g_linearize_table::<T, LINEAR_CAP, BIT_DEPTH>(
                options.allow_use_cicp_transfer,
            )?;
            let lin_b = self.build_b_linearize_table::<T, LINEAR_CAP, BIT_DEPTH>(
                options.allow_use_cicp_transfer,
            )?;

            let gamma_r = dst_pr.build_gamma_table::<T, 65536, GAMMA_CAP, BIT_DEPTH>(
                &dst_pr.red_trc,
                options.allow_use_cicp_transfer,
            )?;
            let gamma_g = dst_pr.build_gamma_table::<T, 65536, GAMMA_CAP, BIT_DEPTH>(
                &dst_pr.green_trc,
                options.allow_use_cicp_transfer,
            )?;
            let gamma_b = dst_pr.build_gamma_table::<T, 65536, GAMMA_CAP, BIT_DEPTH>(
                &dst_pr.blue_trc,
                options.allow_use_cicp_transfer,
            )?;

            let profile_transform = TransformMatrixShaper {
                r_linear: lin_r,
                g_linear: lin_g,
                b_linear: lin_b,
                r_gamma: gamma_r,
                g_gamma: gamma_g,
                b_gamma: gamma_b,
                adaptation_matrix: transform.to_f32(),
            };

            return T::make_in_place_transform::<LINEAR_CAP, GAMMA_CAP, BIT_DEPTH>(
                layout,
                profile_transform,
                options,
            );
        }

        if is_gray_transform {
            // Gray -> Gray case
            let gray_linear = self.build_gray_linearize_table::<T, LINEAR_CAP, BIT_DEPTH>()?;

            let gray_gamma = dst_pr.build_gamma_table::<T, 65536, GAMMA_CAP, BIT_DEPTH>(
                &dst_pr.gray_trc,
                options.allow_use_cicp_transfer,
            )?;

            use crate::conversions::make_gray_to_gray_in_place;
            return make_gray_to_gray_in_place::<T, LINEAR_CAP>(
                layout,
                &gray_linear,
                &gray_gamma,
                BIT_DEPTH,
                GAMMA_CAP,
            );
        }

        Err(CmsError::UnsupportedProfileConnection)
    }

    fn create_transform_nbit<
        T: Copy
            + Default
            + AsPrimitive<usize>
            + PointeeSizeExpressible
            + Send
            + Sync
            + AsPrimitive<f32>
            + RgbXyzFactory<T>
            + RgbXyzFactoryOpt<T>
            + GammaLutInterpolate,
        const BIT_DEPTH: usize,
        const LINEAR_CAP: usize,
        const GAMMA_CAP: usize,
        // BarycentricWeightScale::High weight table size: one bin per sample value above 8 bits.
        const BINS: usize,
    >(
        &self,
        src_layout: Layout,
        dst_pr: &ColorProfile,
        dst_layout: Layout,
        options: TransformOptions,
    ) -> Result<Arc<dyn TransformExecutor<T> + Send + Sync>, CmsError>
    where
        f32: AsPrimitive<T>,
        u32: AsPrimitive<T>,
        (): LutBarycentricReduction<T, u8>,
        (): LutBarycentricReduction<T, u16>,
    {
        // The executors know only plain 4-ink data, so alpha is handled around them.
        if src_layout == Layout::Cmyka || dst_layout == Layout::Cmyka {
            if src_layout == Layout::Cmyka {
                self.color_space.check_layout(src_layout)?;
            }
            if dst_layout == Layout::Cmyka {
                dst_pr.color_space.check_layout(dst_layout)?;
            }
            let without_alpha = |layout: Layout| match layout {
                Layout::Cmyka => Layout::Rgba,
                _ => layout,
            };
            let executor = self
                .create_transform_nbit::<T, BIT_DEPTH, LINEAR_CAP, GAMMA_CAP, BINS>(
                    without_alpha(src_layout),
                    dst_pr,
                    without_alpha(dst_layout),
                    options,
                )?;
            let opaque: T = if T::FINITE {
                ((1u32 << BIT_DEPTH) - 1).as_()
            } else {
                1f32.as_()
            };
            return Ok(Arc::new(CmykaInterceptor {
                executor,
                src_layout,
                dst_layout,
                src_alpha: alpha_channel_index(src_layout, self.color_space),
                dst_alpha: alpha_channel_index(dst_layout, dst_pr.color_space),
                opaque,
            }));
        }

        if self.color_space == DataColorSpace::Rgb
            && dst_pr.pcs == DataColorSpace::Xyz
            && dst_pr.color_space == DataColorSpace::Rgb
            && self.pcs == DataColorSpace::Xyz
            && self.is_matrix_shaper()
            && dst_pr.is_matrix_shaper()
        {
            if src_layout == Layout::Gray || src_layout == Layout::GrayAlpha {
                return Err(CmsError::InvalidLayout);
            }
            if dst_layout == Layout::Gray || dst_layout == Layout::GrayAlpha {
                return Err(CmsError::InvalidLayout);
            }

            #[cfg(feature = "lut")]
            if self.has_device_to_pcs_lut() || dst_pr.has_pcs_to_device_lut() {
                return make_lut_transform::<T, BIT_DEPTH, LINEAR_CAP, GAMMA_CAP, BINS>(
                    src_layout, self, dst_layout, dst_pr, options,
                );
            }

            let transform = self.transform_matrix(dst_pr);

            #[cfg(feature = "extended_range")]
            if !T::FINITE
                && options.allow_extended_range_rgb_xyz
                && let Some(gamma_evaluator) = dst_pr.try_extended_gamma_evaluator()
            {
                if let Some(linear_evaluator) = self.try_extended_linearizing_evaluator() {
                    use crate::conversions::{
                        TransformShaperFloatInOut, make_rgb_xyz_rgb_transform_float_in_out,
                    };
                    use std::marker::PhantomData;
                    let p = TransformShaperFloatInOut {
                        linear_evaluator,
                        gamma_evaluator,
                        adaptation_matrix: transform.to_f32(),
                        phantom_data: PhantomData,
                    };
                    return make_rgb_xyz_rgb_transform_float_in_out::<T>(
                        src_layout, dst_layout, p, BIT_DEPTH,
                    );
                }

                let lin_r = self.build_r_linearize_table::<T, LINEAR_CAP, BIT_DEPTH>(
                    options.allow_use_cicp_transfer,
                )?;
                let lin_g = self.build_g_linearize_table::<T, LINEAR_CAP, BIT_DEPTH>(
                    options.allow_use_cicp_transfer,
                )?;
                let lin_b = self.build_b_linearize_table::<T, LINEAR_CAP, BIT_DEPTH>(
                    options.allow_use_cicp_transfer,
                )?;

                use crate::conversions::{
                    TransformShaperRgbFloat, make_rgb_xyz_rgb_transform_float,
                };
                use std::marker::PhantomData;
                let p = TransformShaperRgbFloat {
                    r_linear: lin_r,
                    g_linear: lin_g,
                    b_linear: lin_b,
                    gamma_evaluator,
                    adaptation_matrix: transform.to_f32(),
                    phantom_data: PhantomData,
                };
                return make_rgb_xyz_rgb_transform_float::<T, LINEAR_CAP>(
                    src_layout, dst_layout, p, BIT_DEPTH,
                );
            }

            if self.are_all_trc_the_same() && dst_pr.are_all_trc_the_same() {
                let linear = self.build_r_linearize_table::<T, LINEAR_CAP, BIT_DEPTH>(
                    options.allow_use_cicp_transfer,
                )?;

                let gamma = dst_pr.build_gamma_table::<T, 65536, GAMMA_CAP, BIT_DEPTH>(
                    &dst_pr.red_trc,
                    options.allow_use_cicp_transfer,
                )?;

                let profile_transform = TransformMatrixShaperOptimized {
                    linear,
                    gamma,
                    adaptation_matrix: transform.to_f32(),
                };

                return T::make_optimized_transform::<LINEAR_CAP, GAMMA_CAP, BIT_DEPTH>(
                    src_layout,
                    dst_layout,
                    profile_transform,
                    options,
                );
            }

            let lin_r = self.build_r_linearize_table::<T, LINEAR_CAP, BIT_DEPTH>(
                options.allow_use_cicp_transfer,
            )?;
            let lin_g = self.build_g_linearize_table::<T, LINEAR_CAP, BIT_DEPTH>(
                options.allow_use_cicp_transfer,
            )?;
            let lin_b = self.build_b_linearize_table::<T, LINEAR_CAP, BIT_DEPTH>(
                options.allow_use_cicp_transfer,
            )?;

            let gamma_r = dst_pr.build_gamma_table::<T, 65536, GAMMA_CAP, BIT_DEPTH>(
                &dst_pr.red_trc,
                options.allow_use_cicp_transfer,
            )?;
            let gamma_g = dst_pr.build_gamma_table::<T, 65536, GAMMA_CAP, BIT_DEPTH>(
                &dst_pr.green_trc,
                options.allow_use_cicp_transfer,
            )?;
            let gamma_b = dst_pr.build_gamma_table::<T, 65536, GAMMA_CAP, BIT_DEPTH>(
                &dst_pr.blue_trc,
                options.allow_use_cicp_transfer,
            )?;

            let profile_transform = TransformMatrixShaper {
                r_linear: lin_r,
                g_linear: lin_g,
                b_linear: lin_b,
                r_gamma: gamma_r,
                g_gamma: gamma_g,
                b_gamma: gamma_b,
                adaptation_matrix: transform.to_f32(),
            };

            T::make_transform::<LINEAR_CAP, GAMMA_CAP, BIT_DEPTH>(
                src_layout,
                dst_layout,
                profile_transform,
                options,
            )
        } else if (self.color_space == DataColorSpace::Gray && self.gray_trc.is_some())
            && (dst_pr.color_space == DataColorSpace::Rgb
                || (dst_pr.color_space == DataColorSpace::Gray && dst_pr.gray_trc.is_some()))
            && self.pcs == DataColorSpace::Xyz
            && dst_pr.pcs == DataColorSpace::Xyz
        {
            if src_layout != Layout::GrayAlpha && src_layout != Layout::Gray {
                return Err(CmsError::InvalidLayout);
            }

            #[cfg(feature = "lut")]
            if self.has_device_to_pcs_lut() || dst_pr.has_pcs_to_device_lut() {
                return make_lut_transform::<T, BIT_DEPTH, LINEAR_CAP, GAMMA_CAP, BINS>(
                    src_layout, self, dst_layout, dst_pr, options,
                );
            }

            let gray_linear = self.build_gray_linearize_table::<T, LINEAR_CAP, BIT_DEPTH>()?;

            if dst_pr.color_space == DataColorSpace::Gray {
                #[cfg(feature = "extended_range")]
                if !T::FINITE
                    && options.allow_extended_range_rgb_xyz
                    && let Some(gamma_evaluator) = dst_pr.try_extended_gamma_evaluator()
                    && let Some(linear_evaluator) = self.try_extended_linearizing_evaluator()
                {
                    // Gray -> Gray case extended range
                    use crate::conversions::make_gray_to_one_trc_extended;
                    return make_gray_to_one_trc_extended::<T>(
                        src_layout,
                        dst_layout,
                        linear_evaluator,
                        gamma_evaluator,
                        BIT_DEPTH,
                    );
                }

                // Gray -> Gray case
                let gray_gamma = dst_pr.build_gamma_table::<T, 65536, GAMMA_CAP, BIT_DEPTH>(
                    &dst_pr.gray_trc,
                    options.allow_use_cicp_transfer,
                )?;

                make_gray_to_x::<T, LINEAR_CAP>(
                    src_layout,
                    dst_layout,
                    &gray_linear,
                    &gray_gamma,
                    BIT_DEPTH,
                    GAMMA_CAP,
                )
            } else {
                #[allow(clippy::collapsible_if)]
                if dst_pr.are_all_trc_the_same() {
                    #[cfg(feature = "extended_range")]
                    if !T::FINITE && options.allow_extended_range_rgb_xyz {
                        if let Some(gamma_evaluator) = dst_pr.try_extended_gamma_evaluator() {
                            if let Some(linear_evaluator) =
                                self.try_extended_linearizing_evaluator()
                            {
                                // Gray -> RGB where all TRC is the same with extended range
                                use crate::conversions::make_gray_to_one_trc_extended;
                                return make_gray_to_one_trc_extended::<T>(
                                    src_layout,
                                    dst_layout,
                                    linear_evaluator,
                                    gamma_evaluator,
                                    BIT_DEPTH,
                                );
                            }
                        }
                    }

                    // Gray -> RGB where all TRC is the same
                    let rgb_gamma = dst_pr.build_gamma_table::<T, 65536, GAMMA_CAP, BIT_DEPTH>(
                        &dst_pr.red_trc,
                        options.allow_use_cicp_transfer,
                    )?;

                    make_gray_to_x::<T, LINEAR_CAP>(
                        src_layout,
                        dst_layout,
                        &gray_linear,
                        &rgb_gamma,
                        BIT_DEPTH,
                        GAMMA_CAP,
                    )
                } else {
                    // Gray -> RGB where all TRC is NOT the same
                    #[cfg(feature = "extended_range")]
                    if !T::FINITE && options.allow_extended_range_rgb_xyz {
                        if let Some(gamma_evaluator) = dst_pr.try_extended_gamma_evaluator() {
                            if let Some(linear_evaluator) =
                                self.try_extended_linearizing_evaluator()
                            {
                                // Gray -> RGB where all TRC is NOT the same with extended range

                                use crate::conversions::make_gray_to_rgb_extended;
                                return make_gray_to_rgb_extended::<T>(
                                    src_layout,
                                    dst_layout,
                                    linear_evaluator,
                                    gamma_evaluator,
                                    BIT_DEPTH,
                                );
                            }
                        }
                    }

                    let red_gamma = dst_pr.build_gamma_table::<T, 65536, GAMMA_CAP, BIT_DEPTH>(
                        &dst_pr.red_trc,
                        options.allow_use_cicp_transfer,
                    )?;
                    let green_gamma = dst_pr.build_gamma_table::<T, 65536, GAMMA_CAP, BIT_DEPTH>(
                        &dst_pr.green_trc,
                        options.allow_use_cicp_transfer,
                    )?;
                    let blue_gamma = dst_pr.build_gamma_table::<T, 65536, GAMMA_CAP, BIT_DEPTH>(
                        &dst_pr.blue_trc,
                        options.allow_use_cicp_transfer,
                    )?;

                    let mut gray_linear2 = boxed_array::<f32, 65536>(0.);
                    for (dst, src) in gray_linear2.iter_mut().zip(gray_linear.iter()) {
                        *dst = *src;
                    }

                    make_gray_to_unfused::<T, LINEAR_CAP>(
                        src_layout,
                        dst_layout,
                        gray_linear2,
                        red_gamma,
                        green_gamma,
                        blue_gamma,
                        BIT_DEPTH,
                        GAMMA_CAP,
                    )
                }
            }
        } else if self.color_space == DataColorSpace::Rgb
            && (dst_pr.color_space == DataColorSpace::Gray && dst_pr.gray_trc.is_some())
            && dst_pr.pcs == DataColorSpace::Xyz
            && self.pcs == DataColorSpace::Xyz
        {
            if src_layout == Layout::Gray || src_layout == Layout::GrayAlpha {
                return Err(CmsError::InvalidLayout);
            }
            if dst_layout != Layout::Gray && dst_layout != Layout::GrayAlpha {
                return Err(CmsError::InvalidLayout);
            }

            #[cfg(feature = "lut")]
            if self.has_device_to_pcs_lut() || dst_pr.has_pcs_to_device_lut() {
                return make_lut_transform::<T, BIT_DEPTH, LINEAR_CAP, GAMMA_CAP, BINS>(
                    src_layout, self, dst_layout, dst_pr, options,
                );
            }

            let transform = self.transform_matrix(dst_pr).to_f32();

            let vector = Vector3f {
                v: [transform.v[1][0], transform.v[1][1], transform.v[1][2]],
            };

            #[cfg(feature = "extended_range")]
            if !T::FINITE
                && options.allow_extended_range_rgb_xyz
                && let Some(gamma_evaluator) = dst_pr.try_extended_gamma_evaluator()
                && let Some(linear_evaluator) = self.try_extended_linearizing_evaluator()
            {
                use crate::conversions::make_rgb_to_gray_extended;
                return make_rgb_to_gray_extended::<T>(
                    src_layout,
                    dst_layout,
                    linear_evaluator,
                    gamma_evaluator,
                    vector,
                    BIT_DEPTH,
                );
            }

            let lin_r = self.build_r_linearize_table::<T, LINEAR_CAP, BIT_DEPTH>(
                options.allow_use_cicp_transfer,
            )?;
            let lin_g = self.build_g_linearize_table::<T, LINEAR_CAP, BIT_DEPTH>(
                options.allow_use_cicp_transfer,
            )?;
            let lin_b = self.build_b_linearize_table::<T, LINEAR_CAP, BIT_DEPTH>(
                options.allow_use_cicp_transfer,
            )?;
            let gray_linear = dst_pr.build_gamma_table::<T, 65536, GAMMA_CAP, BIT_DEPTH>(
                &dst_pr.gray_trc,
                options.allow_use_cicp_transfer,
            )?;

            let trc_box = ToneReproductionRgbToGray::<T, LINEAR_CAP> {
                r_linear: lin_r,
                g_linear: lin_g,
                b_linear: lin_b,
                gray_gamma: gray_linear,
            };

            make_rgb_to_gray::<T, LINEAR_CAP>(
                src_layout, dst_layout, trc_box, vector, GAMMA_CAP, BIT_DEPTH,
            )
        } else if (self.color_space.is_three_channels()
            || self.color_space == DataColorSpace::Cmyk
            || self.color_space == DataColorSpace::Color4)
            && (dst_pr.color_space.is_three_channels()
                || dst_pr.color_space == DataColorSpace::Cmyk
                || dst_pr.color_space == DataColorSpace::Color4)
            && (dst_pr.pcs == DataColorSpace::Xyz || dst_pr.pcs == DataColorSpace::Lab)
            && (self.pcs == DataColorSpace::Xyz || self.pcs == DataColorSpace::Lab)
        {
            #[cfg(feature = "lut")]
            {
                if src_layout == Layout::Gray || src_layout == Layout::GrayAlpha {
                    return Err(CmsError::InvalidLayout);
                }
                if dst_layout == Layout::Gray || dst_layout == Layout::GrayAlpha {
                    return Err(CmsError::InvalidLayout);
                }
                make_lut_transform::<T, BIT_DEPTH, LINEAR_CAP, GAMMA_CAP, BINS>(
                    src_layout, self, dst_layout, dst_pr, options,
                )
            }
            #[cfg(not(feature = "lut"))]
            {
                Err(CmsError::UnsupportedProfileConnection)
            }
        } else {
            #[cfg(feature = "lut")]
            {
                make_lut_transform::<T, BIT_DEPTH, LINEAR_CAP, GAMMA_CAP, BINS>(
                    src_layout, self, dst_layout, dst_pr, options,
                )
            }
            #[cfg(not(feature = "lut"))]
            {
                Err(CmsError::UnsupportedProfileConnection)
            }
        }
    }

    /// Creates transform between source and destination profile
    /// Only 8 bit is supported.
    pub fn create_transform_8bit(
        &self,
        src_layout: Layout,
        dst_pr: &ColorProfile,
        dst_layout: Layout,
        options: TransformOptions,
    ) -> Result<Arc<Transform8BitExecutor>, CmsError> {
        // Low's 256-entry table already has one weight bin per 8-bit sample value.
        let options = TransformOptions {
            barycentric_weight_scale: BarycentricWeightScale::Low,
            ..options
        };
        self.create_transform_nbit::<u8, 8, 256, 4096, 65536>(
            src_layout, dst_pr, dst_layout, options,
        )
    }

    /// Creates transform between source and destination profile
    ///
    /// In place transform only the same amount of channels, and only RGBX -> RGBX, or GrayX -> GrayX.
    #[cfg(feature = "in_place")]
    pub fn create_in_place_transform_8bit(
        &self,
        layout: Layout,
        dst_pr: &ColorProfile,
        options: TransformOptions,
    ) -> Result<Arc<dyn InPlaceTransformExecutor<u8> + Send + Sync>, CmsError> {
        self.create_transform_in_place_nbit::<u8, 8, 256, 4096>(layout, dst_pr, options)
    }

    #[allow(unused)]
    pub(crate) fn get_device_to_pcs(&self, intent: RenderingIntent) -> Option<&LutWarehouse> {
        let lut = match intent {
            RenderingIntent::AbsoluteColorimetric => self.lut_a_to_b_colorimetric.as_ref(),
            RenderingIntent::Saturation => self.lut_a_to_b_saturation.as_ref(),
            RenderingIntent::RelativeColorimetric => self.lut_a_to_b_colorimetric.as_ref(),
            RenderingIntent::Perceptual => self.lut_a_to_b_perceptual.as_ref(),
        };
        // ICC.1:2022 8.10.2 c): use AToB0 when the intent has no tag of its own
        lut.or(self.lut_a_to_b_perceptual.as_ref())
    }

    #[allow(unused)]
    pub(crate) fn get_pcs_to_device(&self, intent: RenderingIntent) -> Option<&LutWarehouse> {
        let lut = match intent {
            RenderingIntent::AbsoluteColorimetric => self.lut_b_to_a_colorimetric.as_ref(),
            RenderingIntent::Saturation => self.lut_b_to_a_saturation.as_ref(),
            RenderingIntent::RelativeColorimetric => self.lut_b_to_a_colorimetric.as_ref(),
            RenderingIntent::Perceptual => self.lut_b_to_a_perceptual.as_ref(),
        };
        // ICC.1:2022 8.10.2 c): use BToA0 when the intent has no tag of its own
        lut.or(self.lut_b_to_a_perceptual.as_ref())
    }

    /// Only a lut16Type table encodes Lab the legacy v2 way, in v2 and v4 profiles alike; lut8Type
    /// and lutAtoBType/lutBtoAType encode it as v4 does (ICC.1 §10.8).
    #[allow(unused)]
    pub(crate) fn device_to_pcs_is_lut16(&self, intent: RenderingIntent) -> bool {
        matches!(
            self.get_device_to_pcs(intent),
            Some(LutWarehouse::Lut(lut)) if lut.lut_type == LutType::Lut16
        )
    }

    #[allow(unused)]
    pub(crate) fn pcs_to_device_is_lut16(&self, intent: RenderingIntent) -> bool {
        matches!(
            self.get_pcs_to_device(intent),
            Some(LutWarehouse::Lut(lut)) if lut.lut_type == LutType::Lut16
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::*;
    use rand::RngExt;
    #[cfg(feature = "lut")]
    use std::sync::Arc;

    #[test]
    fn matrix_shaper_f32_preserves_gray_ramp() {
        // The bit depth parameter for f32 is 1, but the linear table is indexed
        // by a 14-bit normalized sample. Masking the index to one bit loses white.
        let transform = ColorProfile::new_display_p3()
            .create_transform_f32(
                Layout::Rgb,
                &ColorProfile::new_srgb(),
                Layout::Rgb,
                TransformOptions::default(),
            )
            .unwrap();
        let src = [0., 0.25, 0.5, 0.75, 1.].map(|v| [v; 3]);
        let mut dst = [0.; 15];
        transform.transform(src.as_flattened(), &mut dst).unwrap();
        for (&v, out) in src.as_flattened().iter().zip(dst) {
            assert!((out - v).abs() < 0.001, "{v} became {out}");
        }
    }

    #[test]
    fn test_transform_rgb8() {
        let mut srgb_profile = ColorProfile::new_srgb();
        let bt2020_profile = ColorProfile::new_bt2020();
        let random_point_x = rand::rng().random_range(0..255);
        let transform = bt2020_profile
            .create_transform_8bit(
                Layout::Rgb,
                &srgb_profile,
                Layout::Rgb,
                TransformOptions::default(),
            )
            .unwrap();
        let src = vec![random_point_x; 256 * 256 * 3];
        let mut dst = vec![random_point_x; 256 * 256 * 3];
        transform.transform(&src, &mut dst).unwrap();

        let transform = bt2020_profile
            .create_transform_8bit(
                Layout::Rgb,
                &srgb_profile,
                Layout::Rgb,
                TransformOptions {
                    ..TransformOptions::default()
                },
            )
            .unwrap();
        transform.transform(&src, &mut dst).unwrap();
        srgb_profile.rendering_intent = RenderingIntent::RelativeColorimetric;
        let transform = bt2020_profile
            .create_transform_8bit(
                Layout::Rgb,
                &srgb_profile,
                Layout::Rgb,
                TransformOptions {
                    ..TransformOptions::default()
                },
            )
            .unwrap();
        transform.transform(&src, &mut dst).unwrap();
        srgb_profile.rendering_intent = RenderingIntent::Saturation;
        let transform = bt2020_profile
            .create_transform_8bit(
                Layout::Rgb,
                &srgb_profile,
                Layout::Rgb,
                TransformOptions {
                    ..TransformOptions::default()
                },
            )
            .unwrap();
        transform.transform(&src, &mut dst).unwrap();
    }

    #[cfg(feature = "lut")]
    #[test]
    fn test_colorimetric_intent_falls_back_to_perceptual_lut() {
        // Without A2B1/B2A1, relative colorimetric uses A2B0/B2A0 as if they were also
        // listed as A2B1/B2A1, without the black point compensation of perceptual intent.
        let icc = std::fs::read("./assets/srgb_perceptual.icc").unwrap();
        let mut perceptual_only = ColorProfile::new_from_slice(&icc).unwrap();
        perceptual_only.lut_a_to_b_colorimetric = None;
        perceptual_only.lut_b_to_a_colorimetric = None;
        let mut aliased = perceptual_only.clone();
        aliased.lut_a_to_b_colorimetric = aliased.lut_a_to_b_perceptual.clone();
        aliased.lut_b_to_a_colorimetric = aliased.lut_b_to_a_perceptual.clone();

        let srgb = ColorProfile::new_srgb();
        let options = TransformOptions {
            rendering_intent: RenderingIntent::RelativeColorimetric,
            ..Default::default()
        };
        let src: Vec<u8> = (0..=255u8).flat_map(|v| [v, v / 2, 255 - v]).collect();
        let run = |from: &ColorProfile, to: &ColorProfile| {
            let transform = from
                .create_transform_8bit(Layout::Rgb, to, Layout::Rgb, options)
                .unwrap();
            let mut dst = vec![0u8; src.len()];
            transform.transform(&src, &mut dst).unwrap();
            dst
        };
        assert_eq!(run(&perceptual_only, &srgb), run(&aliased, &srgb));
        assert_eq!(run(&srgb, &perceptual_only), run(&srgb, &aliased));
    }

    #[cfg(feature = "options")]
    #[test]
    fn test_device_to_pcs_lut_follows_interpolation_method() {
        // A Lab lut8Type CLUT that is white at RGB (1, 1, 1) and black at its other corners.
        // Tetrahedral interpolation goes straight along the neutral axis, so gray 128 is
        // L* 50.2, sRGB 119.4; trilinear interpolation would weight white by t^3 (L* 12.6, 33).
        let mut clut = [0u8, 128, 128].repeat(8);
        clut[21..].copy_from_slice(&[255, 128, 128]);
        let identity: Vec<u8> = (0..=255).collect();
        let lut = LutDataType {
            num_input_channels: 3,
            num_output_channels: 3,
            num_clut_grid_points: 2,
            matrix: Matrix3d::IDENTITY,
            num_input_table_entries: 256,
            num_output_table_entries: 256,
            input_table: LutStore::Store8(identity.repeat(3)),
            clut_table: LutStore::Store8(clut),
            output_table: LutStore::Store8(identity.repeat(3)),
            lut_type: LutType::Lut8,
        };
        let profile = ColorProfile {
            color_space: DataColorSpace::Rgb,
            pcs: DataColorSpace::Lab,
            lut_a_to_b_colorimetric: Some(LutWarehouse::Lut(lut)),
            ..Default::default()
        };
        let options = TransformOptions {
            rendering_intent: RenderingIntent::RelativeColorimetric,
            interpolation_method: InterpolationMethod::Tetrahedral,
            ..Default::default()
        };
        let transform = profile
            .create_transform_8bit(Layout::Rgb, &ColorProfile::new_srgb(), Layout::Rgb, options)
            .unwrap();
        let mut dst = [0u8; 3];
        transform.transform(&[128; 3], &mut dst).unwrap();
        assert!(dst.iter().all(|&v| v.abs_diff(119) <= 1), "{dst:?}");
    }

    #[cfg(feature = "options")]
    #[test]
    fn test_device_to_pcs_4ch_follows_interpolation_method() {
        // 2x2x2x2 Lab CLUT: white at (C=1, M=1, Y=1, K=0) [index 14], black elsewhere.
        // At (0.5, 0.5, 0.5, 0.0): tetrahedral gives L* ~50.2 (sRGB ~119), quadlinear gives L* ~12.6 (sRGB 33).
        let mut clut = [0u8, 128, 128].repeat(16);
        clut[14 * 3..14 * 3 + 3].copy_from_slice(&[255, 128, 128]);
        let identity: Vec<u8> = (0..=255).collect();

        let lut8 = LutDataType {
            num_input_channels: 4,
            num_output_channels: 3,
            num_clut_grid_points: 2,
            matrix: Matrix3d::IDENTITY,
            num_input_table_entries: 256,
            num_output_table_entries: 256,
            input_table: LutStore::Store8(identity.repeat(4)),
            clut_table: LutStore::Store8(clut.clone()),
            output_table: LutStore::Store8(identity.repeat(3)),
            lut_type: LutType::Lut8,
        };
        let mab_linear = LutMultidimensionalType {
            num_input_channels: 4,
            num_output_channels: 3,
            grid_points: [2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            clut: Some(LutStore::Store8(clut.clone())),
            a_curves: vec![ToneReprCurve::Lut(Vec::new()); 4],
            b_curves: vec![ToneReprCurve::Lut(Vec::new()); 3],
            m_curves: vec![],
            matrix: Matrix3d::IDENTITY,
            bias: Vector3d::default(),
        };
        let mut non_linear_curve: Vec<u16> = (0..=256)
            .map(|i| ((i * 65535 + 128) / 256) as u16)
            .collect();
        non_linear_curve[255] = 65500;
        let mab_curved = LutMultidimensionalType {
            a_curves: vec![ToneReprCurve::Lut(non_linear_curve); 4],
            ..mab_linear.clone()
        };

        let srgb = ColorProfile::new_srgb();
        let options = TransformOptions {
            rendering_intent: RenderingIntent::RelativeColorimetric,
            interpolation_method: InterpolationMethod::Tetrahedral,
            ..Default::default()
        };

        for (label, warehouse) in [
            ("lut8", LutWarehouse::Lut(lut8)),
            ("mab_linear_a", LutWarehouse::Multidimensional(mab_linear)),
            ("mab_curved_a", LutWarehouse::Multidimensional(mab_curved)),
        ] {
            let profile = ColorProfile {
                color_space: DataColorSpace::Cmyk,
                pcs: DataColorSpace::Lab,
                lut_a_to_b_colorimetric: Some(warehouse),
                ..Default::default()
            };
            let transform = profile
                .create_transform_8bit(Layout::Rgba, &srgb, Layout::Rgb, options)
                .unwrap();
            let mut dst = [0u8; 3];
            transform.transform(&[128, 128, 128, 0], &mut dst).unwrap();
            assert!(
                dst.iter().all(|&v| v.abs_diff(119) <= 1),
                "{label}: {dst:?}"
            );
        }
    }

    #[cfg(all(feature = "options", feature = "any_to_any"))]
    #[test]
    fn test_katana_device_to_pcs_follows_interpolation_method() {
        let mut clut4 = [0u8, 128, 128].repeat(16);
        clut4[14 * 3..14 * 3 + 3].copy_from_slice(&[255, 128, 128]);
        let mut clut3 = [0u8, 128, 128].repeat(8);
        clut3[21..].copy_from_slice(&[255, 128, 128]);

        // Non-monotonic outside 128 (both in 0..4 and upper tail) to guarantee Katana dispatch.
        let mut curve8: Vec<u8> = (0..=255).collect();
        curve8[1] = 3;
        curve8[2] = 1;
        for (offset, slot) in curve8[220..].iter_mut().enumerate() {
            *slot = (255 - offset) as u8;
        }
        let mut curve16: Vec<u16> = (0..=256)
            .map(|i| ((i * 65535 + 128) / 256) as u16)
            .collect();
        for (offset, slot) in curve16[220..].iter_mut().enumerate() {
            *slot = ((256 - offset) * 255) as u16;
        }

        let srgb = ColorProfile::new_srgb();
        let options = TransformOptions {
            rendering_intent: RenderingIntent::RelativeColorimetric,
            interpolation_method: InterpolationMethod::Tetrahedral,
            ..Default::default()
        };

        let cmyk_lut8 = ColorProfile {
            color_space: DataColorSpace::Cmyk,
            pcs: DataColorSpace::Lab,
            lut_a_to_b_colorimetric: Some(LutWarehouse::Lut(LutDataType {
                num_input_channels: 4,
                num_output_channels: 3,
                num_clut_grid_points: 2,
                matrix: Matrix3d::IDENTITY,
                num_input_table_entries: 256,
                num_output_table_entries: 256,
                input_table: LutStore::Store8(curve8.repeat(4)),
                clut_table: LutStore::Store8(clut4.clone()),
                output_table: LutStore::Store8((0..=255u8).collect::<Vec<_>>().repeat(3)),
                lut_type: LutType::Lut8,
            })),
            ..Default::default()
        };
        let cmyk_mab = ColorProfile {
            color_space: DataColorSpace::Cmyk,
            pcs: DataColorSpace::Lab,
            lut_a_to_b_colorimetric: Some(LutWarehouse::Multidimensional(
                LutMultidimensionalType {
                    num_input_channels: 4,
                    num_output_channels: 3,
                    grid_points: [2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    clut: Some(LutStore::Store8(clut4)),
                    a_curves: vec![ToneReprCurve::Lut(curve16.clone()); 4],
                    b_curves: vec![ToneReprCurve::Lut(Vec::new()); 3],
                    m_curves: vec![],
                    matrix: Matrix3d::IDENTITY,
                    bias: Vector3d::default(),
                },
            )),
            ..Default::default()
        };
        let rgb_mab = ColorProfile {
            color_space: DataColorSpace::Rgb,
            pcs: DataColorSpace::Lab,
            lut_a_to_b_colorimetric: Some(LutWarehouse::Multidimensional(
                LutMultidimensionalType {
                    num_input_channels: 3,
                    num_output_channels: 3,
                    grid_points: [2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    clut: Some(LutStore::Store8(clut3)),
                    a_curves: vec![ToneReprCurve::Lut(curve16); 3],
                    b_curves: vec![ToneReprCurve::Lut(Vec::new()); 3],
                    m_curves: vec![],
                    matrix: Matrix3d::IDENTITY,
                    bias: Vector3d::default(),
                },
            )),
            ..Default::default()
        };

        for (label, prof) in [("katana_lut4x3", cmyk_lut8), ("katana_md4x3", cmyk_mab)] {
            let transform = prof
                .create_transform_8bit(Layout::Rgba, &srgb, Layout::Rgb, options)
                .unwrap();
            let mut dst = [0u8; 3];
            transform.transform(&[128, 128, 128, 0], &mut dst).unwrap();
            assert!(
                dst.iter().all(|&v| v.abs_diff(119) <= 1),
                "{label}: {dst:?}"
            );
        }

        let transform = rgb_mab
            .create_transform_8bit(Layout::Rgb, &srgb, Layout::Rgb, options)
            .unwrap();
        let mut dst = [0u8; 3];
        transform.transform(&[128, 128, 128], &mut dst).unwrap();
        assert!(
            dst.iter().all(|&v| v.abs_diff(119) <= 1),
            "katana_md3x3: {dst:?}"
        );
    }

    #[cfg(feature = "options")]
    #[test]
    fn test_high_weights_lut_u16_matches_f32() {
        // High weights give every 10-, 12- and 16-bit sample value its own bin, so these transforms
        // follow the f32 one up to their gamma tables and rounding (Low's 8-bit cut is off by 0.008).
        // A LUT-based source profile (Lab PCS, A2B0 as lutAtoBType), so the 3D LUT executors run.
        let Ok(icc) = std::fs::read("./assets/srgb_perceptual.icc") else {
            return;
        };
        let src_profile = ColorProfile::new_from_slice(&icc).unwrap();
        let dst_profile = ColorProfile::new_srgb();
        for prefer_fixed_point in [false, true] {
            let options = TransformOptions {
                barycentric_weight_scale: BarycentricWeightScale::High,
                prefer_fixed_point,
                ..TransformOptions::default()
            };
            let reference = src_profile
                .create_transform_f32(Layout::Rgb, &dst_profile, Layout::Rgb, options)
                .unwrap();
            for (bit_depth, create) in [
                (
                    10,
                    ColorProfile::create_transform_10bit as fn(_, _, _, _, _) -> _,
                ),
                (12, ColorProfile::create_transform_12bit),
                (16, ColorProfile::create_transform_16bit),
            ] {
                let transform = create(
                    &src_profile,
                    Layout::Rgb,
                    &dst_profile,
                    Layout::Rgb,
                    options,
                )
                .unwrap();
                let max = ((1u32 << bit_depth) - 1) as f32;
                // A neutral ramp and a warm ramp through every 12-bit code.
                let src: Vec<u16> = (0..4096u32)
                    .flat_map(|i| {
                        let v = i as f32 / 4095.;
                        [v, v, v, v, v * 0.95, v * 0.9]
                    })
                    .map(|v| (v * max).round() as u16)
                    .collect();
                let src_f: Vec<f32> = src.iter().map(|&v| v as f32 / max).collect();
                let mut dst = vec![0u16; src.len()];
                let mut dst_f = vec![0f32; src.len()];
                transform.transform(&src, &mut dst).unwrap();
                reference.transform(&src_f, &mut dst_f).unwrap();
                for (i, (&v, &r)) in dst.iter().zip(dst_f.iter()).enumerate() {
                    let diff = (v as f32 / max - r.clamp(0., 1.)).abs();
                    assert!(
                        diff < 0.004,
                        "{bit_depth}-bit, fixed point {prefer_fixed_point}: sample {i} is {} vs {r}",
                        v as f32 / max
                    );
                }
            }
        }
    }

    #[test]
    fn test_transform_rgba8() {
        let srgb_profile = ColorProfile::new_srgb();
        let bt2020_profile = ColorProfile::new_bt2020();
        let random_point_x = rand::rng().random_range(0..255);
        let transform = bt2020_profile
            .create_transform_8bit(
                Layout::Rgba,
                &srgb_profile,
                Layout::Rgba,
                TransformOptions::default(),
            )
            .unwrap();
        let src = vec![random_point_x; 256 * 256 * 4];
        let mut dst = vec![random_point_x; 256 * 256 * 4];
        transform.transform(&src, &mut dst).unwrap();
    }

    #[test]
    fn test_transform_gray_to_rgb8() {
        let gray_profile = ColorProfile::new_gray_with_gamma(2.2f32);
        let bt2020_profile = ColorProfile::new_bt2020();
        let random_point_x = rand::rng().random_range(0..255);
        let transform = gray_profile
            .create_transform_8bit(
                Layout::Gray,
                &bt2020_profile,
                Layout::Rgb,
                TransformOptions::default(),
            )
            .unwrap();
        let src = vec![random_point_x; 256 * 256];
        let mut dst = vec![random_point_x; 256 * 256 * 3];
        transform.transform(&src, &mut dst).unwrap();
    }

    #[test]
    fn test_transform_gray_to_rgba8() {
        let srgb_profile = ColorProfile::new_gray_with_gamma(2.2f32);
        let bt2020_profile = ColorProfile::new_bt2020();
        let random_point_x = rand::rng().random_range(0..255);
        let transform = srgb_profile
            .create_transform_8bit(
                Layout::Gray,
                &bt2020_profile,
                Layout::Rgba,
                TransformOptions::default(),
            )
            .unwrap();
        let src = vec![random_point_x; 256 * 256];
        let mut dst = vec![random_point_x; 256 * 256 * 4];
        transform.transform(&src, &mut dst).unwrap();
    }

    #[test]
    fn test_transform_gray_to_gray_alpha8() {
        let srgb_profile = ColorProfile::new_gray_with_gamma(2.2f32);
        let bt2020_profile = ColorProfile::new_bt2020();
        let random_point_x = rand::rng().random_range(0..255);
        let transform = srgb_profile
            .create_transform_8bit(
                Layout::Gray,
                &bt2020_profile,
                Layout::GrayAlpha,
                TransformOptions::default(),
            )
            .unwrap();
        let src = vec![random_point_x; 256 * 256];
        let mut dst = vec![random_point_x; 256 * 256 * 2];
        transform.transform(&src, &mut dst).unwrap();
    }

    #[test]
    fn test_transform_rgb10() {
        let srgb_profile = ColorProfile::new_srgb();
        let bt2020_profile = ColorProfile::new_bt2020();
        let random_point_x = rand::rng().random_range(0..((1 << 10) - 1));
        let transform = bt2020_profile
            .create_transform_10bit(
                Layout::Rgb,
                &srgb_profile,
                Layout::Rgb,
                TransformOptions::default(),
            )
            .unwrap();
        let src = vec![random_point_x; 256 * 256 * 3];
        let mut dst = vec![random_point_x; 256 * 256 * 3];
        transform.transform(&src, &mut dst).unwrap();
    }

    #[test]
    fn test_transform_rgb12() {
        let srgb_profile = ColorProfile::new_srgb();
        let bt2020_profile = ColorProfile::new_bt2020();
        let random_point_x = rand::rng().random_range(0..((1 << 12) - 1));
        let transform = bt2020_profile
            .create_transform_12bit(
                Layout::Rgb,
                &srgb_profile,
                Layout::Rgb,
                TransformOptions::default(),
            )
            .unwrap();
        let src = vec![random_point_x; 256 * 256 * 3];
        let mut dst = vec![random_point_x; 256 * 256 * 3];
        transform.transform(&src, &mut dst).unwrap();
    }

    #[test]
    fn test_transform_rgb16() {
        let srgb_profile = ColorProfile::new_srgb();
        let bt2020_profile = ColorProfile::new_bt2020();
        let random_point_x = rand::rng().random_range(0..((1u32 << 16u32) - 1u32)) as u16;
        let transform = bt2020_profile
            .create_transform_16bit(
                Layout::Rgb,
                &srgb_profile,
                Layout::Rgb,
                TransformOptions::default(),
            )
            .unwrap();
        let src = vec![random_point_x; 256 * 256 * 3];
        let mut dst = vec![random_point_x; 256 * 256 * 3];
        transform.transform(&src, &mut dst).unwrap();
    }

    #[test]
    fn test_transform_round_trip_rgb8() {
        let srgb_profile = ColorProfile::new_srgb();
        let bt2020_profile = ColorProfile::new_bt2020();
        let transform = srgb_profile
            .create_transform_8bit(
                Layout::Rgb,
                &bt2020_profile,
                Layout::Rgb,
                TransformOptions::default(),
            )
            .unwrap();
        let mut src = vec![0u8; 256 * 256 * 3];
        for dst in src.as_chunks_mut::<3>().0 {
            dst[0] = 175;
            dst[1] = 75;
            dst[2] = 13;
        }
        let mut dst = vec![0u8; 256 * 256 * 3];
        transform.transform(&src, &mut dst).unwrap();

        let transform_inverse = bt2020_profile
            .create_transform_8bit(
                Layout::Rgb,
                &srgb_profile,
                Layout::Rgb,
                TransformOptions::default(),
            )
            .unwrap();

        transform_inverse.transform(&dst, &mut src).unwrap();

        for src in src.as_chunks_mut::<3>().0 {
            let diff0 = (src[0] as i32 - 175).abs();
            let diff1 = (src[1] as i32 - 75).abs();
            let diff2 = (src[2] as i32 - 13).abs();
            assert!(
                diff0 < 3,
                "On channel 0 difference should be less than 3, but it was {diff0}"
            );
            assert!(
                diff1 < 3,
                "On channel 1 difference should be less than 3, but it was {diff1}"
            );
            assert!(
                diff2 < 3,
                "On channel 2 difference should be less than 3, but it was {diff2}"
            );
        }
    }

    #[test]
    fn test_transform_round_trip_rgb10() {
        let srgb_profile = ColorProfile::new_srgb();
        let bt2020_profile = ColorProfile::new_bt2020();
        let transform = srgb_profile
            .create_transform_10bit(
                Layout::Rgb,
                &bt2020_profile,
                Layout::Rgb,
                TransformOptions::default(),
            )
            .unwrap();
        let mut src = vec![0u16; 256 * 256 * 3];
        for dst in src.as_chunks_mut::<3>().0 {
            dst[0] = 175;
            dst[1] = 256;
            dst[2] = 512;
        }
        let mut dst = vec![0u16; 256 * 256 * 3];
        transform.transform(&src, &mut dst).unwrap();

        let transform_inverse = bt2020_profile
            .create_transform_10bit(
                Layout::Rgb,
                &srgb_profile,
                Layout::Rgb,
                TransformOptions::default(),
            )
            .unwrap();

        transform_inverse.transform(&dst, &mut src).unwrap();

        for src in src.as_chunks_mut::<3>().0 {
            let diff0 = (src[0] as i32 - 175).abs();
            let diff1 = (src[1] as i32 - 256).abs();
            let diff2 = (src[2] as i32 - 512).abs();
            assert!(
                diff0 < 15,
                "On channel 0 difference should be less than 15, but it was {diff0}"
            );
            assert!(
                diff1 < 15,
                "On channel 1 difference should be less than 15, but it was {diff1}"
            );
            assert!(
                diff2 < 15,
                "On channel 2 difference should be less than 15, but it was {diff2}"
            );
        }
    }

    #[test]
    fn test_transform_round_trip_rgb12() {
        let srgb_profile = ColorProfile::new_srgb();
        let bt2020_profile = ColorProfile::new_bt2020();
        let transform = srgb_profile
            .create_transform_12bit(
                Layout::Rgb,
                &bt2020_profile,
                Layout::Rgb,
                TransformOptions::default(),
            )
            .unwrap();
        let mut src = vec![0u16; 256 * 256 * 3];
        for dst in src.as_chunks_mut::<3>().0 {
            dst[0] = 1750;
            dst[1] = 2560;
            dst[2] = 3143;
        }
        let mut dst = vec![0u16; 256 * 256 * 3];
        transform.transform(&src, &mut dst).unwrap();

        let transform_inverse = bt2020_profile
            .create_transform_12bit(
                Layout::Rgb,
                &srgb_profile,
                Layout::Rgb,
                TransformOptions::default(),
            )
            .unwrap();

        transform_inverse.transform(&dst, &mut src).unwrap();

        for src in src.as_chunks_mut::<3>().0 {
            let diff0 = (src[0] as i32 - 1750).abs();
            let diff1 = (src[1] as i32 - 2560).abs();
            let diff2 = (src[2] as i32 - 3143).abs();
            assert!(
                diff0 < 25,
                "On channel 0 difference should be less than 25, but it was {diff0}"
            );
            assert!(
                diff1 < 25,
                "On channel 1 difference should be less than 25, but it was {diff1}"
            );
            assert!(
                diff2 < 25,
                "On channel 2 difference should be less than 25, but it was {diff2}"
            );
        }
    }

    #[test]
    fn test_transform_round_trip_rgb16() {
        let srgb_profile = ColorProfile::new_srgb();
        let bt2020_profile = ColorProfile::new_bt2020();
        let transform = srgb_profile
            .create_transform_16bit(
                Layout::Rgb,
                &bt2020_profile,
                Layout::Rgb,
                TransformOptions::default(),
            )
            .unwrap();
        let mut src = vec![0u16; 256 * 256 * 3];
        for dst in src.as_chunks_mut::<3>().0 {
            dst[0] = 1760;
            dst[1] = 2560;
            dst[2] = 5120;
        }
        let mut dst = vec![0u16; 256 * 256 * 3];
        transform.transform(&src, &mut dst).unwrap();

        let transform_inverse = bt2020_profile
            .create_transform_16bit(
                Layout::Rgb,
                &srgb_profile,
                Layout::Rgb,
                TransformOptions::default(),
            )
            .unwrap();

        transform_inverse.transform(&dst, &mut src).unwrap();

        for src in src.as_chunks_mut::<3>().0 {
            let diff0 = (src[0] as i32 - 1760).abs();
            let diff1 = (src[1] as i32 - 2560).abs();
            let diff2 = (src[2] as i32 - 5120).abs();
            assert!(
                diff0 < 35,
                "On channel 0 difference should be less than 35, but it was {diff0}"
            );
            assert!(
                diff1 < 35,
                "On channel 1 difference should be less than 35, but it was {diff1}"
            );
            assert!(
                diff2 < 35,
                "On channel 2 difference should be less than 35, but it was {diff2}"
            );
        }
    }

    #[test]
    fn test_transform_pro_photo_gray_f32() {
        let pro_photo_profile = ColorProfile::new_pro_photo_rgb();
        let srgb_profile = ColorProfile::new_srgb();
        let transform = pro_photo_profile
            .create_transform_f32(
                Layout::Rgb,
                &srgb_profile,
                Layout::Rgb,
                TransformOptions::default(),
            )
            .unwrap();
        let src = vec![0.64f32; 256 * 3];
        let mut dst = vec![0f32; 256 * 3];
        transform.transform(&src, &mut dst).unwrap();
        for dst in dst.as_chunks::<3>().0 {
            let diff0 = (dst[0] - dst[1]).abs();
            let diff2 = (dst[2] - dst[1]).abs();
            assert!(
                diff0 < 1e-3 && diff2 < 1e-3,
                "Gray should stay gray, but it was {dst:?}"
            );
        }
    }

    #[test]
    fn test_transform_pro_photo_gray_f64() {
        let pro_photo_profile = ColorProfile::new_pro_photo_rgb();
        let srgb_profile = ColorProfile::new_srgb();
        let transform = pro_photo_profile
            .create_transform_f64(
                Layout::Rgb,
                &srgb_profile,
                Layout::Rgb,
                TransformOptions::default(),
            )
            .unwrap();
        let src = vec![0.64f64; 256 * 3];
        let mut dst = vec![0f64; 256 * 3];
        transform.transform(&src, &mut dst).unwrap();
        for dst in dst.as_chunks::<3>().0 {
            let diff0 = (dst[0] - dst[1]).abs();
            let diff2 = (dst[2] - dst[1]).abs();
            assert!(
                diff0 < 1e-3 && diff2 < 1e-3,
                "Gray should stay gray, but it was {dst:?}"
            );
        }
    }

    #[test]
    fn test_transform_pro_photo_gray_rgb16() {
        let pro_photo_profile = ColorProfile::new_pro_photo_rgb();
        let srgb_profile = ColorProfile::new_srgb();
        let transform = pro_photo_profile
            .create_transform_16bit(
                Layout::Rgb,
                &srgb_profile,
                Layout::Rgb,
                TransformOptions::default(),
            )
            .unwrap();
        let src = vec![41943u16; 256 * 3];
        let mut dst = vec![0u16; 256 * 3];
        transform.transform(&src, &mut dst).unwrap();
        for dst in dst.as_chunks::<3>().0 {
            let diff0 = (dst[0] as i32 - dst[1] as i32).abs();
            let diff2 = (dst[2] as i32 - dst[1] as i32).abs();
            assert!(
                diff0 < 35 && diff2 < 35,
                "Gray should stay gray, but it was {dst:?}"
            );
        }
    }

    #[test]
    #[cfg(feature = "extended_range")]
    fn test_transform_rgb_to_gray_extended() {
        let srgb = ColorProfile::new_srgb();
        let mut gray_profile = ColorProfile::new_gray_with_gamma(1.0);
        gray_profile.color_space = DataColorSpace::Gray;
        gray_profile.gray_trc = srgb.red_trc.clone();
        let mut test_profile = vec![0.; 4];
        test_profile[2] = 1.;
        let mut dst = vec![0.; 1];

        let mut inverse = vec![0.; 4];

        let cvt0 = srgb
            .create_transform_f32(
                Layout::Rgba,
                &gray_profile,
                Layout::Gray,
                TransformOptions {
                    allow_extended_range_rgb_xyz: true,
                    ..Default::default()
                },
            )
            .unwrap();
        cvt0.transform(&test_profile, &mut dst).unwrap();
        assert!((dst[0] - 0.273046) < 1e-4);

        let cvt_inverse = gray_profile
            .create_transform_f32(
                Layout::Gray,
                &srgb,
                Layout::Rgba,
                TransformOptions {
                    allow_extended_range_rgb_xyz: false,
                    ..Default::default()
                },
            )
            .unwrap();
        cvt_inverse.transform(&dst, &mut inverse).unwrap();
        assert!((inverse[0] - 0.273002833) < 1e-4);

        let cvt1 = srgb
            .create_transform_f32(
                Layout::Rgba,
                &gray_profile,
                Layout::Gray,
                TransformOptions {
                    allow_extended_range_rgb_xyz: false,
                    ..Default::default()
                },
            )
            .unwrap();
        cvt1.transform(&test_profile, &mut dst).unwrap();
        assert!((dst[0] - 0.27307168) < 1e-5);

        inverse.fill(0.);

        let cvt_inverse = gray_profile
            .create_transform_f32(
                Layout::Gray,
                &srgb,
                Layout::Rgba,
                TransformOptions {
                    allow_extended_range_rgb_xyz: true,
                    ..Default::default()
                },
            )
            .unwrap();
        cvt_inverse.transform(&dst, &mut inverse).unwrap();
        assert!((inverse[0] - 0.273002833) < 1e-4);
    }

    /// Test that multi-pixel RGB transforms produce consistent results for each pixel.
    /// This catches bugs where SIMD implementations incorrectly share data between pixels.
    /// Specifically tests the case where even/odd pixels should have independent blue channels.
    #[test]
    fn test_transform_rgb8_pixel_independence() {
        let srgb_profile = ColorProfile::new_srgb();
        let bt2020_profile = ColorProfile::new_bt2020();

        let transform = bt2020_profile
            .create_transform_8bit(
                Layout::Rgb,
                &srgb_profile,
                Layout::Rgb,
                TransformOptions {
                    prefer_fixed_point: true,
                    ..Default::default()
                },
            )
            .unwrap();

        // Create 4 pixels with distinct colors - specifically testing that
        // even/odd pixels don't share blue channel values
        // Pixel 0: Red (255, 0, 0)
        // Pixel 1: Green (0, 255, 0)
        // Pixel 2: Blue (0, 0, 255)
        // Pixel 3: Yellow (255, 255, 0)
        let src: Vec<u8> = vec![
            255, 0, 0, // Pixel 0: Red
            0, 255, 0, // Pixel 1: Green
            0, 0, 255, // Pixel 2: Blue
            255, 255, 0, // Pixel 3: Yellow
        ];
        let mut dst = vec![0u8; 12];
        transform.transform(&src, &mut dst).unwrap();

        // Process same pixels individually for comparison
        let mut single_pixel_results = Vec::new();
        for pixel in src.chunks(3) {
            let mut single_dst = vec![0u8; 3];
            transform.transform(pixel, &mut single_dst).unwrap();
            single_pixel_results.extend(single_dst);
        }

        // Each pixel in batch processing should match single-pixel processing
        // This catches the vr0/vr1 bug where pixel 1's blue channel would get pixel 0's value
        for (i, (batch, single)) in dst.iter().zip(single_pixel_results.iter()).enumerate() {
            assert_eq!(
                batch,
                single,
                "Mismatch at byte {} (pixel {}, channel {}): batch={}, single={}",
                i,
                i / 3,
                i % 3,
                batch,
                single
            );
        }
    }

    #[cfg(feature = "lut")]
    fn swop() -> ColorProfile {
        let icc =
            std::fs::read("./assets/us_swop_coated.icc").expect("us_swop_coated.icc test asset");
        ColorProfile::new_from_slice(&icc).unwrap()
    }

    #[cfg(feature = "lut")]
    #[test]
    fn lut16_lab_tables_use_the_v2_encoding_in_v4_profiles_too() {
        let v2 = swop();
        let mut v4 = v2.clone();
        v4.version_internal = ProfileVersion::V4_3;
        let srgb = ColorProfile::new_srgb();
        let src: Vec<u8> = (0..4096u32)
            .flat_map(|i| i.wrapping_mul(2654435761).to_le_bytes())
            .collect();
        for intent in [
            RenderingIntent::Perceptual,
            RenderingIntent::RelativeColorimetric,
        ] {
            let options = TransformOptions {
                rendering_intent: intent,
                ..TransformOptions::default()
            };
            let mut want = vec![0u8; src.len() / 4 * 3];
            let mut got = vec![0u8; src.len() / 4 * 3];
            v2.create_transform_8bit(Layout::Rgba, &srgb, Layout::Rgb, options)
                .unwrap()
                .transform(&src, &mut want)
                .unwrap();
            v4.create_transform_8bit(Layout::Rgba, &srgb, Layout::Rgb, options)
                .unwrap()
                .transform(&src, &mut got)
                .unwrap();
            assert_eq!(want, got, "{intent:?}");
        }
    }

    /// Checks one pair of layouts with `Layout::Cmyka` on at least one side: colours must be
    /// the ones of the same transform without alpha, and alpha must be copied, or opaque when
    /// the source doesn't have it.
    #[cfg(feature = "lut")]
    fn check_cmyka<T: Copy + Default + PartialEq + std::fmt::Debug>(
        create: impl Fn(Layout, Layout) -> Result<Arc<dyn TransformExecutor<T> + Send + Sync>, CmsError>,
        (src_layout, src_colors): (Layout, usize),
        (dst_layout, dst_colors): (Layout, usize),
        sample: impl Fn(usize) -> T,
        opaque: T,
    ) {
        let plain_layout = |colors: usize| {
            if colors == 4 {
                Layout::Rgba
            } else {
                Layout::Rgb
            }
        };
        // Odd count, so that SIMD paths have a tail to handle.
        const PIXELS: usize = 259;
        let (src_cn, dst_cn) = (src_layout.channels(), dst_layout.channels());
        let src: Vec<T> = (0..PIXELS * src_cn).map(sample).collect();
        let src_plain: Vec<T> = src
            .chunks_exact(src_cn)
            .flat_map(|px| px[..src_colors].to_vec())
            .collect();

        let mut want = vec![T::default(); PIXELS * dst_colors];
        create(plain_layout(src_colors), plain_layout(dst_colors))
            .unwrap()
            .transform(&src_plain, &mut want)
            .unwrap();
        assert!(
            want.chunks_exact(dst_colors)
                .any(|px| px != &want[..dst_colors])
        );

        let mut got = vec![T::default(); PIXELS * dst_cn];
        create(src_layout, dst_layout)
            .unwrap()
            .transform(&src, &mut got)
            .unwrap();
        for (i, (got, want)) in got
            .chunks_exact(dst_cn)
            .zip(want.chunks_exact(dst_colors))
            .enumerate()
        {
            let case = format!("{src_layout:?} -> {dst_layout:?}, pixel {i}");
            assert_eq!(&got[..dst_colors], want, "{case}: colours");
            if dst_cn > dst_colors {
                let alpha = if src_cn > src_colors {
                    src[i * src_cn + src_colors]
                } else {
                    opaque
                };
                assert_eq!(got[dst_colors], alpha, "{case}: alpha");
            }
        }
    }

    /// Runs `check_cmyka` for all bit-depths.
    #[cfg(feature = "lut")]
    fn check_cmyka_all_depths(
        src_pr: &ColorProfile,
        src: (Layout, usize),
        dst_pr: &ColorProfile,
        dst: (Layout, usize),
    ) {
        let o = TransformOptions::default();
        let noise = |i: usize| (i as u32).wrapping_mul(2654435761) >> 16;
        check_cmyka::<u8>(
            |s, d| src_pr.create_transform_8bit(s, dst_pr, d, o),
            src,
            dst,
            |i| (noise(i) >> 8) as u8,
            255,
        );
        check_cmyka::<u16>(
            |s, d| src_pr.create_transform_10bit(s, dst_pr, d, o),
            src,
            dst,
            |i| (noise(i) >> 6) as u16,
            1023,
        );
        check_cmyka::<u16>(
            |s, d| src_pr.create_transform_12bit(s, dst_pr, d, o),
            src,
            dst,
            |i| (noise(i) >> 4) as u16,
            4095,
        );
        check_cmyka::<u16>(
            |s, d| src_pr.create_transform_16bit(s, dst_pr, d, o),
            src,
            dst,
            |i| noise(i) as u16,
            65535,
        );
        check_cmyka::<f32>(
            |s, d| src_pr.create_transform_f32(s, dst_pr, d, o),
            src,
            dst,
            |i| noise(i) as f32 / 65535.,
            1.,
        );
        check_cmyka::<f64>(
            |s, d| src_pr.create_transform_f64(s, dst_pr, d, o),
            src,
            dst,
            |i| noise(i) as f64 / 65535.,
            1.,
        );
    }

    #[cfg(feature = "lut")]
    #[test]
    fn cmyka_to_and_from_rgb_matches_cmyk_and_keeps_alpha() {
        let (cmyk, srgb) = (swop(), ColorProfile::new_srgb());
        for rgb in [Layout::Rgb, Layout::Rgba] {
            check_cmyka_all_depths(&cmyk, (Layout::Cmyka, 4), &srgb, (rgb, 3));
            check_cmyka_all_depths(&srgb, (rgb, 3), &cmyk, (Layout::Cmyka, 4));
        }
    }

    /// `Layout::Rgba` of a CMYK profile has no alpha: K must not be taken for it.
    #[cfg(feature = "any_to_any")]
    #[test]
    fn cmyka_to_and_from_cmyk_matches_cmyk_and_keeps_alpha() {
        let cmyk = swop();
        for (src, dst) in [
            (Layout::Cmyka, Layout::Cmyka),
            (Layout::Cmyka, Layout::Rgba),
            (Layout::Rgba, Layout::Cmyka),
        ] {
            check_cmyka_all_depths(&cmyk, (src, 4), &cmyk, (dst, 4));
        }
    }

    #[cfg(feature = "lut")]
    #[test]
    fn cmyka_rejects_wrong_profiles_and_lengths() {
        let (cmyk, srgb) = (swop(), ColorProfile::new_srgb());
        let o = TransformOptions::default();
        // Cmyka of an RGB profile makes no sense on any side.
        for (src, src_layout, dst, dst_layout) in [
            (&srgb, Layout::Cmyka, &srgb, Layout::Rgba),
            (&srgb, Layout::Rgba, &srgb, Layout::Cmyka),
            (&srgb, Layout::Cmyka, &cmyk, Layout::Cmyka),
            (&cmyk, Layout::Cmyka, &srgb, Layout::Cmyka),
        ] {
            let made = src.create_transform_8bit(src_layout, dst, dst_layout, o);
            assert!(matches!(made, Err(CmsError::InvalidLayout)));
        }

        let transform = cmyk
            .create_transform_8bit(Layout::Cmyka, &srgb, Layout::Rgb, o)
            .unwrap();
        assert!(matches!(
            transform.transform(&[0; 9], &mut [0; 6]),
            Err(CmsError::LaneMultipleOfChannels)
        ));
        assert!(matches!(
            transform.transform(&[0; 10], &mut [0; 5]),
            Err(CmsError::LaneMultipleOfChannels)
        ));
        assert!(matches!(
            transform.transform(&[0; 10], &mut [0; 9]),
            Err(CmsError::LaneSizeMismatch)
        ));
    }

    /// The CMYK table is indexed by the source: an RGB one must be interpolated tetrahedrally
    /// by default, and a Lab one always trilinearly.
    #[cfg(feature = "lut")]
    #[test]
    fn interpolation_to_cmyk_follows_the_source_color_space() {
        let cmyk = swop();
        let options = TransformOptions {
            rendering_intent: RenderingIntent::RelativeColorimetric,
            ..TransformOptions::default()
        };
        const GRID: usize = 33;
        // For each cell its eight nodes, and then a point inside of it.
        let inside = [0.75f32, 0.5, 0.25];
        let cells: Vec<[usize; 3]> = (4..28)
            .flat_map(|i| [[i, i, i], [i, 31 - i, 16], [16, i, 31 - i]])
            .collect();
        let src: Vec<f32> = cells
            .iter()
            .flat_map(|cell| {
                (0..8usize)
                    .map(|c| std::array::from_fn(|i| (c >> i & 1) as f32))
                    .chain([inside])
                    .flat_map(move |t: [f32; 3]| {
                        (0..3).map(move |i| (cell[i] as f32 + t[i]) / (GRID - 1) as f32)
                    })
            })
            .collect();

        for (source, tetrahedral) in [
            (ColorProfile::new_srgb(), true),
            (ColorProfile::new_lab(), false),
        ] {
            let mut dst = vec![0f32; src.len() / 3 * 4];
            source
                .create_transform_f32(Layout::Rgb, &cmyk, Layout::Rgba, options)
                .unwrap()
                .transform(&src, &mut dst)
                .unwrap();

            // Weights are quantized, so check which of the methods the result follows.
            let (mut trilinear_error, mut tetrahedral_error) = (0f32, 0f32);
            for cell in dst.as_chunks::<4>().0.as_chunks::<9>().0 {
                let [x, y, z] = inside;
                for ink in 0..4 {
                    let node = |c: usize| cell[c][ink];
                    let trilinear: f32 = (0..8usize)
                        .map(|c| {
                            let weight: f32 = (0..3)
                                .map(|i| {
                                    if c >> i & 1 == 1 {
                                        inside[i]
                                    } else {
                                        1. - inside[i]
                                    }
                                })
                                .product();
                            weight * node(c)
                        })
                        .sum();
                    // The tetrahedron for x >= y >= z
                    let tetra =
                        (1. - x) * node(0) + (x - y) * node(1) + (y - z) * node(3) + z * node(7);
                    trilinear_error += (cell[8][ink] - trilinear).abs();
                    tetrahedral_error += (cell[8][ink] - tetra).abs();
                }
            }
            let (expected, other) = if tetrahedral {
                (tetrahedral_error, trilinear_error)
            } else {
                (trilinear_error, tetrahedral_error)
            };
            assert!(
                expected < other,
                "{:?}: error to the expected method {expected}, to the other one {other}",
                source.color_space
            );
        }
    }

    #[cfg(feature = "lut")]
    #[test]
    fn cmyk_to_a_lab_pcs_destination_of_four_outputs_is_refused() {
        let cmyk = swop();
        // SWOP's B2A tables are Lab to 4 inks, which no 3-channel destination can use.
        let mut dest = cmyk.clone();
        dest.color_space = DataColorSpace::Rgb;
        let made = cmyk.create_transform_8bit(
            Layout::Rgba,
            &dest,
            Layout::Rgb,
            TransformOptions::default(),
        );
        assert!(matches!(made, Err(CmsError::UnsupportedProfileConnection)));
    }

    /// Transforms must build on small thread stacks, such as the 256 KiB of a 32-bit IIS
    /// worker thread: a stack overflow aborts the whole process.
    #[test]
    fn transforms_build_on_a_256_kib_thread_stack() {
        let srgb = ColorProfile::new_srgb();
        let p3 = ColorProfile::new_display_p3();
        let gray = ColorProfile::new_gray_with_gamma(2.2);
        #[cfg(feature = "lut")]
        let cmyk = swop();
        std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(move || {
                let scales = [
                    BarycentricWeightScale::Low,
                    #[cfg(feature = "options")]
                    BarycentricWeightScale::High,
                ];
                for barycentric_weight_scale in scales {
                    let options = TransformOptions {
                        barycentric_weight_scale,
                        ..TransformOptions::default()
                    };
                    let rgba = Layout::Rgba;
                    p3.create_transform_8bit(rgba, &srgb, rgba, options)
                        .unwrap();
                    p3.create_transform_10bit(rgba, &srgb, rgba, options)
                        .unwrap();
                    p3.create_transform_12bit(rgba, &srgb, rgba, options)
                        .unwrap();
                    p3.create_transform_16bit(rgba, &srgb, rgba, options)
                        .unwrap();
                    p3.create_transform_f32(rgba, &srgb, rgba, options).unwrap();
                    p3.create_transform_f64(rgba, &srgb, rgba, options).unwrap();
                    gray.create_transform_8bit(Layout::Gray, &srgb, rgba, options)
                        .unwrap();
                    gray.create_transform_16bit(Layout::Gray, &srgb, rgba, options)
                        .unwrap();
                    #[cfg(feature = "lut")]
                    {
                        cmyk.create_transform_8bit(rgba, &srgb, rgba, options)
                            .unwrap();
                        cmyk.create_transform_16bit(rgba, &srgb, rgba, options)
                            .unwrap();
                    }
                }
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[cfg(feature = "lut")]
    fn abstract_xyz_test_profiles(
        input_curve: &[u16],
        pcs: DataColorSpace,
    ) -> (ColorProfile, ColorProfile) {
        let mut clut = Vec::new();
        for x in 0..2 {
            for y in 0..2 {
                for z in 0..2 {
                    clut.extend([x * 65535, y * 65535, z * 65535]);
                }
            }
        }
        let lut = LutDataType {
            num_input_channels: 3,
            num_output_channels: 3,
            num_clut_grid_points: 2,
            matrix: Matrix3d {
                v: [[1.0, 0.5, 0.0], [0.0, 2.0, 0.0], [0.0, -0.5, 1.0]],
            },
            num_input_table_entries: input_curve.len() as u16,
            num_output_table_entries: 3,
            input_table: LutStore::Store16(input_curve.repeat(3)),
            clut_table: LutStore::Store16(clut),
            output_table: LutStore::Store16(vec![0, 32768, 65535].repeat(3)),
            lut_type: LutType::Lut16,
        };
        let source = ColorProfile {
            profile_class: ProfileClass::Abstract,
            color_space: DataColorSpace::Xyz,
            pcs,
            lut_a_to_b_perceptual: Some(LutWarehouse::Lut(lut.clone())),
            ..ColorProfile::default()
        };
        let dest = ColorProfile {
            color_space: DataColorSpace::Rgb,
            pcs,
            lut_b_to_a_perceptual: Some(LutWarehouse::Lut(LutDataType {
                matrix: Matrix3d::IDENTITY,
                num_input_table_entries: 3,
                input_table: LutStore::Store16(vec![0, 32768, 65535].repeat(3)),
                ..lut
            })),
            ..ColorProfile::default()
        };
        (
            ColorProfile::new_from_slice(&source.encode().unwrap()).unwrap(),
            ColorProfile::new_from_slice(&dest.encode().unwrap()).unwrap(),
        )
    }

    #[cfg(feature = "lut")]
    #[test]
    fn abstract_xyz_matrix_precedes_input_curves() {
        for pcs in [DataColorSpace::Xyz, DataColorSpace::Lab] {
            let (source, dest) = abstract_xyz_test_profiles(&[0, 16384, 65535], pcs);
            #[cfg(feature = "any_to_any")]
            assert!(
                !source
                    .lut_a_to_b_perceptual
                    .as_ref()
                    .unwrap()
                    .is_katana_required()
            );
            let transform = source
                .create_transform_f32(Layout::Rgb, &dest, Layout::Rgb, TransformOptions::default())
                .unwrap();
            let input = [0.125, 0.25, 0.375, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
            let mut output = [0.0; 9];
            transform.transform(&input, &mut output).unwrap();
            // The first matrix result is [0.25, 0.5, 0.25]. The other samples require clamping.
            let expected = [0.125, 0.25, 0.125, 0.25, 1.0, 0.0, 1.0, 1.0, 0.0];
            for (actual, expected) in output.into_iter().zip(expected) {
                assert!((actual - expected).abs() < 0.005, "{pcs:?}: {output:?}");
            }
        }

        for (class, color_space) in [
            (ProfileClass::DisplayDevice, DataColorSpace::Rgb),
            (ProfileClass::InputDevice, DataColorSpace::Xyz),
            (ProfileClass::Abstract, DataColorSpace::Lab),
        ] {
            let (mut source, dest) =
                abstract_xyz_test_profiles(&[0, 16384, 65535], DataColorSpace::Xyz);
            source.profile_class = class;
            source.color_space = color_space;
            let transform = source
                .create_transform_f32(Layout::Rgb, &dest, Layout::Rgb, TransformOptions::default())
                .unwrap();
            let mut output = [0.0; 3];
            transform
                .transform(&[0.125, 0.25, 0.375], &mut output)
                .unwrap();
            for (actual, expected) in output.into_iter().zip([0.0625, 0.125, 0.1875]) {
                assert!(
                    (actual - expected).abs() < 0.005,
                    "{class:?}, {color_space:?}: {output:?}"
                );
            }
        }
    }

    #[cfg(feature = "any_to_any")]
    #[test]
    fn abstract_xyz_matrix_in_katana_fallback() {
        for pcs in [DataColorSpace::Xyz, DataColorSpace::Lab] {
            let (source, dest) = abstract_xyz_test_profiles(&[0, 65535, 0], pcs);
            assert!(
                source
                    .lut_a_to_b_perceptual
                    .as_ref()
                    .unwrap()
                    .is_katana_required()
            );
            let transform = source
                .create_transform_f32(Layout::Rgb, &dest, Layout::Rgb, TransformOptions::default())
                .unwrap();
            let mut output = [0.0; 3];
            transform
                .transform(&[0.125, 0.25, 0.375], &mut output)
                .unwrap();
            for (actual, expected) in output.into_iter().zip([0.5, 1.0, 0.5]) {
                assert!((actual - expected).abs() < 1e-4, "{pcs:?}: {output:?}");
            }
            let transform = source
                .create_transform_16bit(
                    Layout::Rgb,
                    &dest,
                    Layout::Rgb,
                    TransformOptions::default(),
                )
                .unwrap();
            let mut output = [0u16; 3];
            transform
                .transform(&[8192, 16384, 24576], &mut output)
                .unwrap();
            for (actual, expected) in output.into_iter().zip([32768, 65535, 32768]) {
                assert!((actual as i32 - expected).abs() <= 4, "{pcs:?}: {output:?}");
            }
        }
    }

    #[cfg(feature = "any_to_any")]
    #[test]
    fn abstract_xyz_matrix_in_generic_pipeline() {
        let (source, mut dest) =
            abstract_xyz_test_profiles(&[0, 16384, 65535], DataColorSpace::Xyz);
        let Some(LutWarehouse::Lut(lut)) = &mut dest.lut_b_to_a_perceptual else {
            unreachable!();
        };
        let LutStore::Store16(clut) = &lut.clut_table else {
            unreachable!();
        };
        lut.clut_table = LutStore::Store16(
            clut.chunks_exact(3)
                .flat_map(|point| [point[0], point[1], point[2], 0])
                .collect(),
        );
        lut.num_output_channels = 4;
        lut.output_table = LutStore::Store16(vec![0, 32768, 65535].repeat(4));
        dest.color_space = DataColorSpace::Cmyk;
        let dest = ColorProfile::new_from_slice(&dest.encode().unwrap()).unwrap();
        let transform = source
            .create_transform_f32(
                Layout::Rgb,
                &dest,
                Layout::Rgba,
                TransformOptions::default(),
            )
            .unwrap();
        let mut output = [0.0; 4];
        transform
            .transform(&[0.125, 0.25, 0.375], &mut output)
            .unwrap();
        for (actual, expected) in output.into_iter().zip([0.125, 0.25, 0.125, 0.0]) {
            assert!((actual - expected).abs() < 1e-4, "{output:?}");
        }
    }

    #[cfg(feature = "lut")]
    #[test]
    fn test_xyz_lut_mft2_matrix_end_to_end() {
        use crate::profile::{LutDataType, LutStore, LutType};

        let matrix = Matrix3d {
            v: [[1.2, -0.2, 0.1], [-0.1, 1.1, 0.2], [0.05, -0.15, 1.05]],
        };
        let input_table = LutStore::Store16(vec![0, 65535, 0, 65535, 0, 65535]);
        let output_table = LutStore::Store16(vec![0, 65535, 0, 65535, 0, 65535]);
        let mut clut = Vec::new();
        for r in 0..2 {
            for g in 0..2 {
                for b in 0..2 {
                    clut.push(if r == 1 { 65535 } else { 0 });
                    clut.push(if g == 1 { 65535 } else { 0 });
                    clut.push(if b == 1 { 65535 } else { 0 });
                }
            }
        }
        let lut_data = LutDataType {
            num_input_channels: 3,
            num_output_channels: 3,
            num_clut_grid_points: 2,
            matrix,
            num_input_table_entries: 2,
            num_output_table_entries: 2,
            input_table,
            clut_table: LutStore::Store16(clut),
            output_table,
            lut_type: LutType::Lut16,
        };

        let mut dest_profile = ColorProfile::new_srgb();
        dest_profile.pcs = DataColorSpace::Xyz;
        dest_profile.lut_b_to_a_perceptual = Some(LutWarehouse::Lut(lut_data));
        dest_profile.red_colorant = Xyzd::default();
        dest_profile.green_colorant = Xyzd::default();
        dest_profile.blue_colorant = Xyzd::default();
        dest_profile.red_trc = None;
        dest_profile.green_trc = None;
        dest_profile.blue_trc = None;

        let encoded = dest_profile.encode().unwrap();
        let decoded = ColorProfile::new_from_slice(&encoded).unwrap();
        assert!(decoded.has_pcs_to_device_lut());

        let srgb = ColorProfile::new_srgb();
        let transform = srgb
            .create_transform_f32(
                Layout::Rgb,
                &decoded,
                Layout::Rgb,
                TransformOptions::default(),
            )
            .unwrap();

        let src = [
            0.5f32, 0.5f32, 0.5f32, // mid gray
            0.0f32, 0.0f32, 0.0f32, // black
            1.0f32, 1.0f32, 1.0f32, // white
        ];
        let mut dst = [0.0f32; 9];
        transform.transform(&src, &mut dst).unwrap();

        // Black [0, 0, 0] maps near 0
        assert!((dst[3] - 0.0).abs() < 0.005, "Black R: {}", dst[3]);
        assert!((dst[4] - 0.0).abs() < 0.005, "Black G: {}", dst[4]);
        assert!((dst[5] - 0.0).abs() < 0.005, "Black B: {}", dst[5]);

        // Mid-gray [0.5, 0.5, 0.5] should produce finite in-gamut values
        assert!(dst[0] > 0.0 && dst[0] < 1.0, "Gray R: {}", dst[0]);
        assert!(dst[1] > 0.0 && dst[1] < 1.0, "Gray G: {}", dst[1]);
        assert!(dst[2] > 0.0 && dst[2] < 1.0, "Gray B: {}", dst[2]);

        // Hand-calculated expected values for sRGB White [1, 1, 1]:
        // sRGB D65 White adapted to D50 XYZ is [0.9642, 1.0000, 0.8249].
        // Moxcms normalizes PCSXYZ by (32768/65535): [0.4821, 0.5000, 0.4125].
        // Applying test matrix M:
        // X' = 1.2*0.4821 - 0.2*0.5000 + 0.1*0.4125 = 0.5198
        // Y' = -0.1*0.4821 + 1.1*0.5000 + 0.2*0.4125 = 0.5843
        // Z' = 0.05*0.4821 - 0.15*0.5000 + 1.05*0.4125 = 0.3822
        assert!((dst[6] - 0.5198).abs() < 0.005, "White R: {}", dst[6]);
        assert!((dst[7] - 0.5843).abs() < 0.005, "White G: {}", dst[7]);
        assert!((dst[8] - 0.3822).abs() < 0.005, "White B: {}", dst[8]);

        // Also test user's real calibrated DisplayCAL profile from disk if present
        let test_profile_path = std::path::Path::new(
            "HDR_QHD_#1_2026-11-06_22-17_100cdm2_0.3127x 0.329y_2.2_M-S_XYZLUT+MTX.icm",
        );
        if test_profile_path.exists() {
            let bytes = std::fs::read(test_profile_path).unwrap();
            let cal_profile = ColorProfile::new_from_slice(&bytes).unwrap();
            assert!(cal_profile.has_pcs_to_device_lut());
            let cal_transform = srgb
                .create_transform_f32(
                    Layout::Rgb,
                    &cal_profile,
                    Layout::Rgb,
                    TransformOptions::default(),
                )
                .unwrap();
            let mut cal_dst = [0.0f32; 9];
            cal_transform.transform(&src, &mut cal_dst).unwrap();
            for (i, val) in cal_dst.iter().enumerate() {
                assert!(
                    val.is_finite(),
                    "Color component {} was not finite: {}",
                    i,
                    val
                );
                assert!(
                    *val >= 0.0 && *val <= 1.05,
                    "Color component {} out of range: {}",
                    i,
                    val
                );
            }
        }
    }

    #[cfg(feature = "any_to_any")]
    #[test]
    fn test_matrix_shaper_source_uses_katana_for_degenerated_lab_dest() {
        let mut clut = vec![0u8; 8 * 3];
        for l in 0..2 {
            for a in 0..2 {
                for b in 0..2 {
                    let idx = ((l * 2 + a) * 2 + b) * 3;
                    let val = if l == 1 { 255u8 } else { 0u8 };
                    clut[idx] = val;
                    clut[idx + 1] = val;
                    clut[idx + 2] = val;
                }
            }
        }
        // Step curve (128 leading zeros -> degenerated): output must be strictly 0 or 255.
        let step: Vec<u16> = (0..256).map(|i| if i < 128 { 0 } else { 65535 }).collect();
        let dest = ColorProfile {
            color_space: DataColorSpace::Rgb,
            pcs: DataColorSpace::Lab,
            lut_b_to_a_colorimetric: Some(LutWarehouse::Multidimensional(
                LutMultidimensionalType {
                    num_input_channels: 3,
                    num_output_channels: 3,
                    grid_points: [2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    clut: Some(LutStore::Store8(clut)),
                    a_curves: vec![ToneReprCurve::Lut(step); 3],
                    b_curves: vec![ToneReprCurve::Lut(Vec::new()); 3],
                    m_curves: vec![],
                    matrix: Matrix3d::IDENTITY,
                    bias: Vector3d::default(),
                },
            )),
            ..Default::default()
        };

        let transform = ColorProfile::new_srgb()
            .create_transform_8bit(
                Layout::Rgb,
                &dest,
                Layout::Rgb,
                TransformOptions {
                    rendering_intent: RenderingIntent::RelativeColorimetric,
                    ..Default::default()
                },
            )
            .unwrap();

        for v in (100u8..=140).step_by(2) {
            let mut dst = [0u8; 3];
            transform.transform(&[v, v, v], &mut dst).unwrap();
            assert!(
                dst.iter().all(|&c| c == 0 || c == 255),
                "step curve smeared at input {v}: {dst:?}"
            );
        }
    }

    /// Bit `i` of `corner`, as 0 or 1.
    #[cfg(feature = "any_to_any")]
    fn corner_bit(corner: usize, i: usize) -> i32 {
        ((corner >> i) & 1) as i32
    }

    /// Device -> Lab mAB LUT with 3 or 4 inputs. Leading zeros in the A curves make them
    /// degenerate, which forces the Katana pipeline. Every grid corner has a distinct Lab value
    /// so each input channel affects the output, which exposes any channel-stride error.
    #[cfg(feature = "any_to_any")]
    fn katana_device_to_lab_mab(inputs: usize) -> LutMultidimensionalType {
        let mut a_curve: Vec<u16> = (0..=256)
            .map(|i| ((i * 65535 + 128) / 256) as u16)
            .collect();
        a_curve[..40].fill(0);
        let mut grid_points = [0u8; 16];
        grid_points[..inputs].fill(2);
        let clut: Vec<u8> = (0..1usize << inputs)
            .flat_map(|corner| {
                let b = |i: usize| if i < inputs { corner_bit(corner, i) } else { 0 };
                [
                    (200 - 40 * b(0) - 30 * b(1) - 20 * b(2) - 50 * b(3)) as u8,
                    (128 + 40 * b(0) - 40 * b(1)) as u8,
                    (128 + 30 * b(1) - 30 * b(2)) as u8,
                ]
            })
            .collect();
        LutMultidimensionalType {
            num_input_channels: inputs as u8,
            num_output_channels: 3,
            grid_points,
            clut: Some(LutStore::Store8(clut)),
            a_curves: vec![ToneReprCurve::Lut(a_curve); inputs],
            b_curves: vec![ToneReprCurve::Lut(Vec::new()); 3],
            m_curves: vec![],
            matrix: Matrix3d::IDENTITY,
            bias: Vector3d::default(),
        }
    }

    /// Lab -> RGB mBA LUT with a distinct RGB value per grid corner.
    #[cfg(feature = "any_to_any")]
    fn lab_to_rgb_mba() -> LutMultidimensionalType {
        let clut: Vec<u8> = (0..8usize)
            .flat_map(|corner| {
                let b = |i: usize| corner_bit(corner, i);
                [
                    (30 + 150 * b(0) + 40 * b(1)) as u8,
                    (60 + 120 * b(1) - 30 * b(2)) as u8,
                    (90 + 100 * b(2) - 50 * b(0)) as u8,
                ]
            })
            .collect();
        LutMultidimensionalType {
            num_input_channels: 3,
            num_output_channels: 3,
            grid_points: [2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            clut: Some(LutStore::Store8(clut)),
            a_curves: vec![ToneReprCurve::Lut(Vec::new()); 3],
            b_curves: vec![ToneReprCurve::Lut(Vec::new()); 3],
            m_curves: vec![],
            matrix: Matrix3d::IDENTITY,
            bias: Vector3d::default(),
        }
    }

    #[cfg(feature = "any_to_any")]
    fn lut_profile(
        color_space: DataColorSpace,
        a_to_b: Option<LutWarehouse>,
        b_to_a: Option<LutWarehouse>,
    ) -> ColorProfile {
        ColorProfile {
            color_space,
            pcs: DataColorSpace::Lab,
            lut_a_to_b_colorimetric: a_to_b,
            lut_b_to_a_colorimetric: b_to_a,
            ..Default::default()
        }
    }

    #[cfg(feature = "any_to_any")]
    fn relative_colorimetric() -> TransformOptions {
        TransformOptions {
            rendering_intent: RenderingIntent::RelativeColorimetric,
            ..Default::default()
        }
    }

    /// Adds an alpha channel to packed 3-channel pixels.
    #[cfg(feature = "any_to_any")]
    fn with_alpha(rgb: &[u8], alpha: &[u8]) -> Vec<u8> {
        rgb.as_chunks::<3>()
            .0
            .iter()
            .zip(alpha)
            .flat_map(|(px, &a)| [px[0], px[1], px[2], a])
            .collect()
    }

    /// Drops the alpha channel from packed 4-channel pixels.
    #[cfg(feature = "any_to_any")]
    fn without_alpha(rgba: &[u8]) -> Vec<u8> {
        rgba.as_chunks::<4>()
            .0
            .iter()
            .flat_map(|px| [px[0], px[1], px[2]])
            .collect()
    }

    #[cfg(feature = "any_to_any")]
    #[test]
    fn test_katana_cmyk_to_rgba_does_not_treat_k_as_alpha() {
        let cmyk = lut_profile(
            DataColorSpace::Cmyk,
            Some(LutWarehouse::Multidimensional(katana_device_to_lab_mab(4))),
            None,
        );
        let srgb = ColorProfile::new_srgb();

        let t8 = cmyk
            .create_transform_8bit(Layout::Rgba, &srgb, Layout::Rgba, relative_colorimetric())
            .unwrap();
        let mut dst = [0u8; 12];
        t8.transform(&[0, 0, 0, 0, 0, 0, 0, 42, 90, 60, 30, 200], &mut dst)
            .unwrap();
        assert_eq!(
            [dst[3], dst[7], dst[11]],
            [255; 3],
            "K leaked into alpha: {dst:?}"
        );

        let t16 = cmyk
            .create_transform_16bit(Layout::Rgba, &srgb, Layout::Rgba, relative_colorimetric())
            .unwrap();
        let mut dst = [0u16; 8];
        t16.transform(&[0, 0, 0, 0, 0, 0, 0, 4242], &mut dst)
            .unwrap();
        assert_eq!([dst[3], dst[7]], [65535; 2], "K leaked into alpha: {dst:?}");

        let tf = cmyk
            .create_transform_f32(Layout::Rgba, &srgb, Layout::Rgba, relative_colorimetric())
            .unwrap();
        let mut dst = [0f32; 8];
        tf.transform(&[0., 0., 0., 0., 0., 0., 0., 0.25], &mut dst)
            .unwrap();
        assert_eq!([dst[3], dst[7]], [1.0; 2], "K leaked into alpha: {dst:?}");
    }

    /// 3-channel LUT sources (RGB and Lab) through Katana must accept `Layout::Rgba`, produce the
    /// same colour as `Layout::Rgb`, and carry alpha through.
    #[cfg(feature = "any_to_any")]
    #[test]
    fn test_katana_three_channel_lut_with_alpha_layouts() {
        let rgb_dest_lut = lut_profile(
            DataColorSpace::Rgb,
            None,
            Some(LutWarehouse::Multidimensional(lab_to_rgb_mba())),
        );
        let srgb = ColorProfile::new_srgb();
        let sources = [
            (
                "rgb",
                lut_profile(
                    DataColorSpace::Rgb,
                    Some(LutWarehouse::Multidimensional(katana_device_to_lab_mab(3))),
                    None,
                ),
            ),
            (
                "lab",
                lut_profile(
                    DataColorSpace::Lab,
                    Some(LutWarehouse::Multidimensional(katana_device_to_lab_mab(3))),
                    None,
                ),
            ),
        ];
        let src_rgb: [u8; 12] = [0, 0, 0, 255, 255, 255, 200, 40, 90, 70, 180, 230];
        let alpha: [u8; 4] = [0, 77, 128, 255];
        let src_rgba = with_alpha(&src_rgb, &alpha);

        for (name, source) in sources.iter() {
            for (dest_name, dest) in [("srgb", &srgb), ("rgb lut", &rgb_dest_lut)] {
                let make = |src_layout, dst_layout| {
                    source
                        .create_transform_8bit(
                            src_layout,
                            dest,
                            dst_layout,
                            relative_colorimetric(),
                        )
                        .unwrap()
                };
                let mut rgb = [0u8; 12];
                make(Layout::Rgb, Layout::Rgb)
                    .transform(&src_rgb, &mut rgb)
                    .unwrap();
                assert!(
                    rgb.as_chunks::<3>().0.iter().any(|px| px != &rgb[..3]),
                    "{name} -> {dest_name}: test data must give distinct colours: {rgb:?}"
                );

                let mut rgba = [0u8; 16];
                make(Layout::Rgba, Layout::Rgba)
                    .transform(&src_rgba, &mut rgba)
                    .unwrap();
                assert_eq!(
                    without_alpha(&rgba),
                    rgb,
                    "{name} -> {dest_name}: Rgba -> Rgba"
                );
                let out_alpha: Vec<u8> = rgba.as_chunks::<4>().0.iter().map(|px| px[3]).collect();
                assert_eq!(out_alpha, alpha, "{name} -> {dest_name}: alpha not copied");

                let mut rgba = [0u8; 16];
                make(Layout::Rgb, Layout::Rgba)
                    .transform(&src_rgb, &mut rgba)
                    .unwrap();
                assert_eq!(
                    without_alpha(&rgba),
                    rgb,
                    "{name} -> {dest_name}: Rgb -> Rgba"
                );
                assert!(
                    rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 255),
                    "{name} -> {dest_name}: alpha must be opaque: {rgba:?}"
                );

                let mut rgb_out = [0u8; 12];
                make(Layout::Rgba, Layout::Rgb)
                    .transform(&src_rgba, &mut rgb_out)
                    .unwrap();
                assert_eq!(rgb_out, rgb, "{name} -> {dest_name}: Rgba -> Rgb");
            }
        }
    }

    /// CMYK through Katana into a LUT-based RGB profile with `Layout::Rgba` output.
    #[cfg(feature = "any_to_any")]
    #[test]
    fn test_katana_cmyk_to_rgb_lut_rgba_destination() {
        let cmyk = lut_profile(
            DataColorSpace::Cmyk,
            Some(LutWarehouse::Multidimensional(katana_device_to_lab_mab(4))),
            None,
        );
        let rgb_dest_lut = lut_profile(
            DataColorSpace::Rgb,
            None,
            Some(LutWarehouse::Multidimensional(lab_to_rgb_mba())),
        );
        let src: [u8; 12] = [0, 0, 0, 0, 255, 0, 0, 30, 60, 200, 90, 255];
        let mut rgb = [0u8; 9];
        cmyk.create_transform_8bit(
            Layout::Rgba,
            &rgb_dest_lut,
            Layout::Rgb,
            relative_colorimetric(),
        )
        .unwrap()
        .transform(&src, &mut rgb)
        .unwrap();
        assert!(
            rgb.as_chunks::<3>().0.iter().any(|px| px != &rgb[..3]),
            "{rgb:?}"
        );

        let mut rgba = [0u8; 12];
        cmyk.create_transform_8bit(
            Layout::Rgba,
            &rgb_dest_lut,
            Layout::Rgba,
            relative_colorimetric(),
        )
        .unwrap()
        .transform(&src, &mut rgba)
        .unwrap();
        assert_eq!(without_alpha(&rgba), rgb);
        assert!(
            rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 255),
            "{rgba:?}"
        );
    }

    /// Any-to-any between a 5-ink profile and LUT-based RGB profiles, in both directions,
    /// with `Layout::Rgb` and `Layout::Rgba`.
    #[cfg(feature = "any_to_any")]
    #[test]
    fn test_any_to_any_inks5_with_lut_rgb() {
        let identity: Vec<u8> = (0..=255).collect();
        let lut8 = |inputs: usize, outputs: usize, clut: Vec<u8>| {
            LutWarehouse::Lut(LutDataType {
                num_input_channels: inputs as u8,
                num_output_channels: outputs as u8,
                num_clut_grid_points: 2,
                matrix: Matrix3d::IDENTITY,
                num_input_table_entries: 256,
                num_output_table_entries: 256,
                input_table: LutStore::Store8(identity.repeat(inputs)),
                clut_table: LutStore::Store8(clut),
                output_table: LutStore::Store8(identity.repeat(outputs)),
                lut_type: LutType::Lut8,
            })
        };
        // Distinct values per grid corner, so every input channel affects the output.
        let corner_clut = |inputs: usize, outputs: usize| -> Vec<u8> {
            (0..1usize << inputs)
                .flat_map(|corner| {
                    (0..outputs).map(move |o| {
                        let mut v = 60 + 20 * o as i32;
                        for i in 0..inputs {
                            v += corner_bit(corner, i) * (((i + o) % 4) as i32 * 12 - 18);
                        }
                        v.clamp(0, 255) as u8
                    })
                })
                .collect()
        };
        let inks5 = lut_profile(
            DataColorSpace::Color5,
            Some(lut8(5, 3, corner_clut(5, 3))),
            Some(lut8(3, 5, corner_clut(3, 5))),
        );
        let rgb_lut8 = lut_profile(
            DataColorSpace::Rgb,
            Some(lut8(3, 3, corner_clut(3, 3))),
            Some(lut8(3, 3, corner_clut(3, 3))),
        );
        let rgb_mab = lut_profile(
            DataColorSpace::Rgb,
            Some(LutWarehouse::Multidimensional(katana_device_to_lab_mab(3))),
            Some(LutWarehouse::Multidimensional(lab_to_rgb_mba())),
        );

        let src_inks: [u8; 15] = [0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 10, 200, 40, 160, 90];
        let src_rgb: [u8; 9] = [0, 0, 0, 255, 255, 255, 200, 40, 90];
        let src_rgba = with_alpha(&src_rgb, &[0, 128, 255]);

        for (name, rgb_profile) in [("lut8", &rgb_lut8), ("mAB/mBA", &rgb_mab)] {
            // 5-ink -> RGB / RGBA
            let mut rgb = [0u8; 9];
            inks5
                .create_transform_8bit(
                    Layout::Inks5,
                    rgb_profile,
                    Layout::Rgb,
                    relative_colorimetric(),
                )
                .unwrap()
                .transform(&src_inks, &mut rgb)
                .unwrap();
            assert!(
                rgb.as_chunks::<3>().0.iter().any(|px| px != &rgb[..3]),
                "{name}: {rgb:?}"
            );
            let mut rgba = [0u8; 12];
            inks5
                .create_transform_8bit(
                    Layout::Inks5,
                    rgb_profile,
                    Layout::Rgba,
                    relative_colorimetric(),
                )
                .unwrap()
                .transform(&src_inks, &mut rgba)
                .unwrap();
            assert_eq!(without_alpha(&rgba), rgb, "{name}: 5-ink -> Rgba");
            assert!(
                rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 255),
                "{name}: {rgba:?}"
            );

            // RGB / RGBA -> 5-ink
            let mut from_rgb = [0u8; 15];
            rgb_profile
                .create_transform_8bit(Layout::Rgb, &inks5, Layout::Inks5, relative_colorimetric())
                .unwrap()
                .transform(&src_rgb, &mut from_rgb)
                .unwrap();
            assert!(
                from_rgb
                    .as_chunks::<5>()
                    .0
                    .iter()
                    .any(|px| px != &from_rgb[..5]),
                "{name}: {from_rgb:?}"
            );
            let mut from_rgba = [0u8; 15];
            rgb_profile
                .create_transform_8bit(Layout::Rgba, &inks5, Layout::Inks5, relative_colorimetric())
                .unwrap()
                .transform(&src_rgba, &mut from_rgba)
                .unwrap();
            assert_eq!(from_rgba, from_rgb, "{name}: Rgba -> 5-ink");
        }
    }

    /// The fixed point kernels of 10 and 12 bits sum the matrix terms with
    /// fraction bits and round once: they follow the float path closely,
    /// neutral colors included, and in place gives the same.
    #[cfg(any(
        all(target_arch = "aarch64", feature = "neon_shaper_fixed_point_paths"),
        all(
            target_arch = "x86_64",
            any(
                feature = "avx_shaper_fixed_point_paths",
                feature = "sse_shaper_fixed_point_paths"
            )
        )
    ))]
    #[test]
    fn test_fixed_point_high_bit_depth_follows_float() {
        let (src, dst) = (ColorProfile::new_display_p3(), ColorProfile::new_srgb());
        for bits in [10usize, 12] {
            let max = (1u16 << bits) - 1;
            let mut colors: Vec<u16> = (0..=max).flat_map(|v| [v, v, v]).collect();
            let neutrals = colors.len();
            let steps = (0..=max).step_by(53);
            for r in steps.clone() {
                for g in steps.clone() {
                    colors.extend(steps.clone().flat_map(|b| [r, g, b]));
                }
            }
            let convert = |prefer_fixed_point: bool| {
                let options = TransformOptions {
                    prefer_fixed_point,
                    ..Default::default()
                };
                let (from, to) = (Layout::Rgb, Layout::Rgb);
                let transform = if bits == 10 {
                    src.create_transform_10bit(from, &dst, to, options)
                } else {
                    src.create_transform_12bit(from, &dst, to, options)
                };
                let mut out = vec![0u16; colors.len()];
                transform.unwrap().transform(&colors, &mut out).unwrap();
                out
            };
            let (fixed, float) = (convert(true), convert(false));
            #[cfg(feature = "in_place")]
            {
                let options = TransformOptions {
                    prefer_fixed_point: true,
                    ..Default::default()
                };
                let transform = if bits == 10 {
                    src.create_in_place_transform_10bit(Layout::Rgb, &dst, options)
                } else {
                    src.create_in_place_transform_12bit(Layout::Rgb, &dst, options)
                };
                let mut in_place = colors.clone();
                transform.unwrap().transform(&mut in_place).unwrap();
                assert!(in_place == fixed, "{bits} bits: in place differs");
            }
            let mut off = 0usize;
            for (i, (a, b)) in fixed.iter().zip(float.iter()).enumerate() {
                let diff = a.abs_diff(*b);
                assert!(diff <= 4, "{bits} bits, value {i}: {a} against {b}");
                off += (diff != 0) as usize;
            }
            // Every 50th value at most: a kernel that rounds the terms one
            // by one is off for every 5th.
            assert!(off * 50 < fixed.len(), "{bits} bits: {off} values are off");
            // Neutral colors stay neutral, but for a rare one that a rounding
            // of a single term moves: one of 100 at most.
            let moved = fixed[..neutrals]
                .as_chunks::<3>()
                .0
                .iter()
                .zip(float.as_chunks::<3>().0)
                .filter(|(a, b)| b[0] == b[1] && b[1] == b[2] && (a[0] != a[1] || a[1] != a[2]))
                .count();
            assert!(
                moved * 300 < neutrals,
                "{bits} bits: {moved} neutral colors moved"
            );
        }
    }
}
