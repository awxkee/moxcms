use moxcms::{
    BarycentricWeightScale, CmsError, ColorProfile, InterpolationMethod, Layout, RenderingIntent,
    TransformExecutor, TransformOptions, Xyzd,
};
use std::ffi::{CString, c_char, c_void};
use std::mem::MaybeUninit;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::{ptr, slice};

#[repr(u32)]
pub enum MoxcmsErrorCode {
    /// A bug in moxcms, with the reason on stderr.
    Panic = 1,
    LaneSizeMismatch = 2,
    LaneMultipleOfChannels = 3,
    InvalidProfile = 4,
    InvalidTrcCurve = 5,
    InvalidCicp = 6,
    CurveLutIsTooLarge = 7,
    ParametricCurveZeroDivision = 8,
    InvalidRenderingIntent = 9,
    DivisionByZero = 10,
    UnsupportedColorPrimaries = 11,
    UnsupportedTrc = 12,
    InvalidLayout = 13,
    UnsupportedProfileConnection = 14,
    BuildTransferFunction = 15,
    UnsupportedChannelConfiguration = 16,
    UnknownTag = 17,
    UnknownTagTypeDefinition = 18,
    UnsupportedLutRenderingIntent = 19,
    InvalidAToBLut = 20,
    OverflowingError = 21,
    LutTablesInvalidKind = 22,
    MalformedClut = 23,
    MalformedCurveLutTable = 24,
    InvalidInksCountForProfile = 25,
    MalformedTrcCurve = 26,
    OutOfMemory = 27,
    IncorrectlyFormedLut = 28,
}

#[repr(C)]
pub struct MoxcmsError {
    pub code: MoxcmsErrorCode,
    pub message: *const c_char,
}

impl From<&CmsError> for MoxcmsErrorCode {
    fn from(error: &CmsError) -> Self {
        match error {
            CmsError::LaneSizeMismatch => Self::LaneSizeMismatch,
            CmsError::LaneMultipleOfChannels => Self::LaneMultipleOfChannels,
            CmsError::InvalidProfile => Self::InvalidProfile,
            CmsError::InvalidTrcCurve => Self::InvalidTrcCurve,
            CmsError::InvalidCicp => Self::InvalidCicp,
            CmsError::CurveLutIsTooLarge => Self::CurveLutIsTooLarge,
            CmsError::ParametricCurveZeroDivision => Self::ParametricCurveZeroDivision,
            CmsError::InvalidRenderingIntent => Self::InvalidRenderingIntent,
            CmsError::DivisionByZero => Self::DivisionByZero,
            CmsError::UnsupportedColorPrimaries(_) => Self::UnsupportedColorPrimaries,
            CmsError::UnsupportedTrc(_) => Self::UnsupportedTrc,
            CmsError::InvalidLayout => Self::InvalidLayout,
            CmsError::UnsupportedProfileConnection => Self::UnsupportedProfileConnection,
            CmsError::BuildTransferFunction => Self::BuildTransferFunction,
            CmsError::UnsupportedChannelConfiguration => Self::UnsupportedChannelConfiguration,
            CmsError::UnknownTag(_) => Self::UnknownTag,
            CmsError::UnknownTagTypeDefinition(_) => Self::UnknownTagTypeDefinition,
            CmsError::UnsupportedLutRenderingIntent(_) => Self::UnsupportedLutRenderingIntent,
            CmsError::InvalidAtoBLut => Self::InvalidAToBLut,
            CmsError::OverflowingError => Self::OverflowingError,
            CmsError::LUTTablesInvalidKind => Self::LutTablesInvalidKind,
            CmsError::MalformedClut(_) => Self::MalformedClut,
            CmsError::MalformedCurveLutTable(_) => Self::MalformedCurveLutTable,
            CmsError::InvalidInksCountForProfile => Self::InvalidInksCountForProfile,
            CmsError::MalformedTrcCurve(_) => Self::MalformedTrcCurve,
            CmsError::OutOfMemory(_) => Self::OutOfMemory,
            CmsError::IncorrectlyFormedLut(_) => Self::IncorrectlyFormedLut,
        }
    }
}

/// CMYK without alpha is RGBA.
#[repr(transparent)]
#[derive(PartialEq, Eq)]
pub struct MoxcmsLayout(pub u32);

pub const MOXCMS_LAYOUT_RGB: MoxcmsLayout = MoxcmsLayout(0);
pub const MOXCMS_LAYOUT_RGBA: MoxcmsLayout = MoxcmsLayout(1);
pub const MOXCMS_LAYOUT_GRAY: MoxcmsLayout = MoxcmsLayout(2);
pub const MOXCMS_LAYOUT_GRAY_ALPHA: MoxcmsLayout = MoxcmsLayout(3);
pub const MOXCMS_LAYOUT_INKS5: MoxcmsLayout = MoxcmsLayout(4);
pub const MOXCMS_LAYOUT_INKS6: MoxcmsLayout = MoxcmsLayout(5);
pub const MOXCMS_LAYOUT_INKS7: MoxcmsLayout = MoxcmsLayout(6);
pub const MOXCMS_LAYOUT_INKS8: MoxcmsLayout = MoxcmsLayout(7);
pub const MOXCMS_LAYOUT_INKS9: MoxcmsLayout = MoxcmsLayout(8);
pub const MOXCMS_LAYOUT_INKS10: MoxcmsLayout = MoxcmsLayout(9);
pub const MOXCMS_LAYOUT_INKS11: MoxcmsLayout = MoxcmsLayout(10);
pub const MOXCMS_LAYOUT_INKS12: MoxcmsLayout = MoxcmsLayout(11);
pub const MOXCMS_LAYOUT_INKS13: MoxcmsLayout = MoxcmsLayout(12);
pub const MOXCMS_LAYOUT_INKS14: MoxcmsLayout = MoxcmsLayout(13);
pub const MOXCMS_LAYOUT_INKS15: MoxcmsLayout = MoxcmsLayout(14);
pub const MOXCMS_LAYOUT_CMYKA: MoxcmsLayout = MoxcmsLayout(15);

impl MoxcmsLayout {
    fn get(self) -> Result<Layout, CmsError> {
        Ok(match self {
            MOXCMS_LAYOUT_RGB => Layout::Rgb,
            MOXCMS_LAYOUT_RGBA => Layout::Rgba,
            MOXCMS_LAYOUT_GRAY => Layout::Gray,
            MOXCMS_LAYOUT_GRAY_ALPHA => Layout::GrayAlpha,
            MOXCMS_LAYOUT_INKS5 => Layout::Inks5,
            MOXCMS_LAYOUT_INKS6 => Layout::Inks6,
            MOXCMS_LAYOUT_INKS7 => Layout::Inks7,
            MOXCMS_LAYOUT_INKS8 => Layout::Inks8,
            MOXCMS_LAYOUT_INKS9 => Layout::Inks9,
            MOXCMS_LAYOUT_INKS10 => Layout::Inks10,
            MOXCMS_LAYOUT_INKS11 => Layout::Inks11,
            MOXCMS_LAYOUT_INKS12 => Layout::Inks12,
            MOXCMS_LAYOUT_INKS13 => Layout::Inks13,
            MOXCMS_LAYOUT_INKS14 => Layout::Inks14,
            MOXCMS_LAYOUT_INKS15 => Layout::Inks15,
            MOXCMS_LAYOUT_CMYKA => Layout::Cmyka,
            _ => return Err(CmsError::InvalidLayout),
        })
    }
}

/// U10 and U12 samples are uint16_t, and floats are normalized to 0 to 1.
#[repr(transparent)]
#[derive(PartialEq, Eq)]
pub struct MoxcmsFormat(pub u32);

pub const MOXCMS_FORMAT_U8: MoxcmsFormat = MoxcmsFormat(0);
pub const MOXCMS_FORMAT_U10: MoxcmsFormat = MoxcmsFormat(1);
pub const MOXCMS_FORMAT_U12: MoxcmsFormat = MoxcmsFormat(2);
pub const MOXCMS_FORMAT_U16: MoxcmsFormat = MoxcmsFormat(3);
pub const MOXCMS_FORMAT_F32: MoxcmsFormat = MoxcmsFormat(4);
pub const MOXCMS_FORMAT_F64: MoxcmsFormat = MoxcmsFormat(5);

#[repr(transparent)]
#[derive(PartialEq, Eq)]
pub struct MoxcmsInterpolation(u32);

pub const MOXCMS_INTERPOLATION_LINEAR: MoxcmsInterpolation = MoxcmsInterpolation(0);
pub const MOXCMS_INTERPOLATION_TETRAHEDRAL: MoxcmsInterpolation = MoxcmsInterpolation(1);
pub const MOXCMS_INTERPOLATION_PYRAMID: MoxcmsInterpolation = MoxcmsInterpolation(2);
pub const MOXCMS_INTERPOLATION_PRISM: MoxcmsInterpolation = MoxcmsInterpolation(3);

#[repr(transparent)]
#[derive(PartialEq, Eq)]
pub struct MoxcmsWeightScale(u32);

pub const MOXCMS_WEIGHT_SCALE_LOW: MoxcmsWeightScale = MoxcmsWeightScale(0);
pub const MOXCMS_WEIGHT_SCALE_HIGH: MoxcmsWeightScale = MoxcmsWeightScale(1);

/// Set on failure if not NULL. Free it with moxcms_error_free.
type MoxcmsErrorOut<'a> = Option<&'a mut MaybeUninit<Box<MoxcmsError>>>;

type Transform =
    Box<dyn Fn(*const c_void, *mut c_void, usize, MoxcmsErrorOut) -> bool + Send + Sync>;

/// A malformed profile must not take the process down.
fn guard<T>(error: MoxcmsErrorOut, f: impl FnOnce() -> Result<T, CmsError>) -> Option<T> {
    let (code, message) = match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(value)) => return Some(value),
        Ok(Err(error)) => ((&error).into(), error.to_string()),
        Err(_) => (MoxcmsErrorCode::Panic, "Panic, see stderr".into()),
    };
    if let Some(error) = error {
        let message = CString::new(message).unwrap_or_default().into_raw();
        error.write(Box::new(MoxcmsError { code, message }));
    }
    None
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_error_free(error: Option<Box<MoxcmsError>>) {
    error.map(|error| unsafe { CString::from_raw(error.message.cast_mut()) });
}

/// Returns NULL on failure and does not keep the data.
#[unsafe(no_mangle)]
pub extern "C" fn moxcms_profile_new(
    data: *const c_void,
    size: usize,
    error: MoxcmsErrorOut,
) -> Option<Box<ColorProfile>> {
    guard(error, || {
        let data = unsafe { ptr::slice_from_raw_parts(data.cast(), size).as_ref() };
        let data = data.ok_or(CmsError::InvalidProfile)?;
        ColorProfile::new_from_slice(data).map(Box::new)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_profile_free(_: Option<Box<ColorProfile>>) {}

/// An ICC signature, such as 0x52474220 for RGB.
#[unsafe(no_mangle)]
pub extern "C" fn moxcms_profile_color_space(profile: Option<&ColorProfile>) -> u32 {
    profile.unwrap().color_space.into()
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_profile_intent(profile: Option<&ColorProfile>) -> RenderingIntent {
    profile.unwrap().rendering_intent
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_profile_media_white_point(
    profile: Option<&ColorProfile>,
    xyz: Option<&mut MaybeUninit<Xyzd>>,
) -> bool {
    let xyz = xyz.unwrap();
    let white = profile.unwrap().media_white_point;
    white.map(|white| xyz.write(white)).is_some()
}

/// Zeros where the profile has none.
#[unsafe(no_mangle)]
pub extern "C" fn moxcms_profile_colorants(
    profile: Option<&ColorProfile>,
    xyz: Option<&mut MaybeUninit<[Xyzd; 3]>>,
) {
    let profile = profile.unwrap();
    xyz.unwrap().write([
        profile.red_colorant,
        profile.green_colorant,
        profile.blue_colorant,
    ]);
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_transform_options_new() -> Box<TransformOptions> {
    Box::default()
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_transform_options_set_intent(
    options: Option<&mut TransformOptions>,
    intent: u32,
) {
    options.unwrap().rendering_intent = intent.try_into().unwrap_or_default();
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_transform_options_set_cicp_transfer(
    options: Option<&mut TransformOptions>,
    allow: bool,
) {
    options.unwrap().allow_use_cicp_transfer = allow;
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_transform_options_set_fixed_point(
    options: Option<&mut TransformOptions>,
    prefer: bool,
) {
    options.unwrap().prefer_fixed_point = prefer;
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_transform_options_set_interpolation(
    options: Option<&mut TransformOptions>,
    interpolation: MoxcmsInterpolation,
) -> bool {
    options.unwrap().interpolation_method = match interpolation {
        MOXCMS_INTERPOLATION_LINEAR => InterpolationMethod::Linear,
        MOXCMS_INTERPOLATION_TETRAHEDRAL => InterpolationMethod::Tetrahedral,
        MOXCMS_INTERPOLATION_PYRAMID => InterpolationMethod::Pyramid,
        MOXCMS_INTERPOLATION_PRISM => InterpolationMethod::Prism,
        _ => return false,
    };
    true
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_transform_options_set_weight_scale(
    options: Option<&mut TransformOptions>,
    scale: MoxcmsWeightScale,
) -> bool {
    options.unwrap().barycentric_weight_scale = match scale {
        MOXCMS_WEIGHT_SCALE_LOW => BarycentricWeightScale::Low,
        MOXCMS_WEIGHT_SCALE_HIGH => BarycentricWeightScale::High,
        _ => return false,
    };
    true
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_transform_options_free(_: Option<Box<TransformOptions>>) {}

/// Returns NULL on failure. NULL options, like new ones, are the defaults of moxcms.
#[unsafe(no_mangle)]
pub extern "C" fn moxcms_transform_new(
    src: Option<&ColorProfile>,
    src_layout: MoxcmsLayout,
    dst: Option<&ColorProfile>,
    dst_layout: MoxcmsLayout,
    format: MoxcmsFormat,
    options: Option<&TransformOptions>,
    error: MoxcmsErrorOut,
) -> Option<Box<Transform>> {
    let (src, dst) = (src.unwrap(), dst.unwrap());
    let opts = options.copied().unwrap_or_default();
    guard(error, || {
        let from = src_layout.get()?;
        let to = dst_layout.get()?;
        Ok(Box::new(match format {
            MOXCMS_FORMAT_U8 => erase(src.create_transform_8bit(from, dst, to, opts)?, from, to),
            MOXCMS_FORMAT_U10 => erase(src.create_transform_10bit(from, dst, to, opts)?, from, to),
            MOXCMS_FORMAT_U12 => erase(src.create_transform_12bit(from, dst, to, opts)?, from, to),
            MOXCMS_FORMAT_U16 => erase(src.create_transform_16bit(from, dst, to, opts)?, from, to),
            MOXCMS_FORMAT_F32 => erase(src.create_transform_f32(from, dst, to, opts)?, from, to),
            MOXCMS_FORMAT_F64 => erase(src.create_transform_f64(from, dst, to, opts)?, from, to),
            _ => return Err(CmsError::UnsupportedProfileConnection),
        }))
    })
}

fn erase<T: Copy + Default + 'static>(
    executor: Arc<dyn TransformExecutor<T> + Send + Sync>,
    from: Layout,
    to: Layout,
) -> Transform {
    Box::new(move |src, dst, n_pixels, error| {
        let (src, dst) = (src.cast::<T>(), dst.cast::<T>());
        assert!(!src.is_null() && src.is_aligned());
        assert!(!dst.is_null() && dst.is_aligned());
        let src = unsafe { slice::from_raw_parts(src, n_pixels * from.channels()) };
        let dst = unsafe { slice::from_raw_parts_mut(dst, n_pixels * to.channels()) };
        guard(error, || executor.transform(src, dst)).is_some()
    })
}

/// Thread-safe. Aborts if src or dst is NULL or not aligned for the format. They must not overlap.
#[unsafe(no_mangle)]
pub extern "C" fn moxcms_transform_run(
    transform: Option<&Transform>,
    src: *const c_void,
    dst: *mut c_void,
    n_pixels: usize,
    error: MoxcmsErrorOut,
) -> bool {
    transform.unwrap()(src, dst, n_pixels, error)
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_transform_free(_: Option<Box<Transform>>) {}
