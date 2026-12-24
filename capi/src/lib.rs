use moxcms::{
    BarycentricWeightScale, CmsError, ColorProfile, InterpolationMethod, Layout, RenderingIntent,
    TransformExecutor, TransformOptions, Xyzd,
};
use std::any::type_name;
use std::ffi::{CString, c_char, c_void};
use std::mem::{MaybeUninit, transmute_copy};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::{ptr, slice};

#[repr(C)]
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
#[repr(C)]
pub enum MoxcmsLayout {
    Rgb,
    Rgba,
    Gray,
    GrayAlpha,
    Inks5,
    Inks6,
    Inks7,
    Inks8,
    Inks9,
    Inks10,
    Inks11,
    Inks12,
    Inks13,
    Inks14,
    Inks15,
    Cmyka,
}

fn layout(layout: MaybeUninit<MoxcmsLayout>) -> Layout {
    match check(layout, MoxcmsLayout::Cmyka) {
        MoxcmsLayout::Rgb => Layout::Rgb,
        MoxcmsLayout::Rgba => Layout::Rgba,
        MoxcmsLayout::Gray => Layout::Gray,
        MoxcmsLayout::GrayAlpha => Layout::GrayAlpha,
        MoxcmsLayout::Inks5 => Layout::Inks5,
        MoxcmsLayout::Inks6 => Layout::Inks6,
        MoxcmsLayout::Inks7 => Layout::Inks7,
        MoxcmsLayout::Inks8 => Layout::Inks8,
        MoxcmsLayout::Inks9 => Layout::Inks9,
        MoxcmsLayout::Inks10 => Layout::Inks10,
        MoxcmsLayout::Inks11 => Layout::Inks11,
        MoxcmsLayout::Inks12 => Layout::Inks12,
        MoxcmsLayout::Inks13 => Layout::Inks13,
        MoxcmsLayout::Inks14 => Layout::Inks14,
        MoxcmsLayout::Inks15 => Layout::Inks15,
        MoxcmsLayout::Cmyka => Layout::Cmyka,
    }
}

/// U10 and U12 samples are uint16_t, and floats are normalized to 0 to 1.
#[repr(C)]
pub enum MoxcmsFormat {
    U8,
    U10,
    U12,
    U16,
    F32,
    F64,
}

#[repr(C)]
pub enum MoxcmsInterpolation {
    Linear,
    Tetrahedral,
    Pyramid,
    Prism,
}

#[repr(C)]
pub enum MoxcmsWeightScale {
    Low,
    High,
}

/// C can pass numbers that are not in the enum, which must count from 0 to last.
fn check<T>(value: MaybeUninit<T>, last: T) -> T {
    const { assert!(size_of::<T>() == size_of::<u32>()) };
    let known = unsafe { transmute_copy::<_, u32>(&value) <= transmute_copy(&last) };
    assert!(known, "unknown {}", type_name::<T>());
    unsafe { value.assume_init() }
}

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
    let data = ptr::slice_from_raw_parts(data.cast(), size);
    let data = unsafe { data.as_ref().unwrap() };
    guard(error, || ColorProfile::new_from_slice(data).map(Box::new))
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
    intent: MaybeUninit<RenderingIntent>,
) {
    options.unwrap().rendering_intent = check(intent, RenderingIntent::AbsoluteColorimetric);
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

/// Lets floats go past 0 to 1 in transforms between matrix profiles.
#[unsafe(no_mangle)]
pub extern "C" fn moxcms_transform_options_set_extended_range(
    options: Option<&mut TransformOptions>,
    allow: bool,
) {
    options.unwrap().allow_extended_range_rgb_xyz = allow;
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_transform_options_set_interpolation(
    options: Option<&mut TransformOptions>,
    interpolation: MaybeUninit<MoxcmsInterpolation>,
) {
    options.unwrap().interpolation_method = match check(interpolation, MoxcmsInterpolation::Prism) {
        MoxcmsInterpolation::Linear => InterpolationMethod::Linear,
        MoxcmsInterpolation::Tetrahedral => InterpolationMethod::Tetrahedral,
        MoxcmsInterpolation::Pyramid => InterpolationMethod::Pyramid,
        MoxcmsInterpolation::Prism => InterpolationMethod::Prism,
    };
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_transform_options_set_weight_scale(
    options: Option<&mut TransformOptions>,
    scale: MaybeUninit<MoxcmsWeightScale>,
) {
    options.unwrap().barycentric_weight_scale = match check(scale, MoxcmsWeightScale::High) {
        MoxcmsWeightScale::Low => BarycentricWeightScale::Low,
        MoxcmsWeightScale::High => BarycentricWeightScale::High,
    };
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_transform_options_free(_: Option<Box<TransformOptions>>) {}

/// Returns NULL on failure. NULL options, like new ones, are the defaults of moxcms.
#[unsafe(no_mangle)]
pub extern "C" fn moxcms_transform_new(
    src: Option<&ColorProfile>,
    src_layout: MaybeUninit<MoxcmsLayout>,
    dst: Option<&ColorProfile>,
    dst_layout: MaybeUninit<MoxcmsLayout>,
    format: MaybeUninit<MoxcmsFormat>,
    options: Option<&TransformOptions>,
    error: MoxcmsErrorOut,
) -> Option<Box<Transform>> {
    let (src, dst) = (src.unwrap(), dst.unwrap());
    let (from, to) = (layout(src_layout), layout(dst_layout));
    let format = check(format, MoxcmsFormat::F64);
    let opts = options.copied().unwrap_or_default();
    guard(error, || {
        Ok(Box::new(match format {
            MoxcmsFormat::U8 => erase(src.create_transform_8bit(from, dst, to, opts)?, from, to),
            MoxcmsFormat::U10 => erase(src.create_transform_10bit(from, dst, to, opts)?, from, to),
            MoxcmsFormat::U12 => erase(src.create_transform_12bit(from, dst, to, opts)?, from, to),
            MoxcmsFormat::U16 => erase(src.create_transform_16bit(from, dst, to, opts)?, from, to),
            MoxcmsFormat::F32 => erase(src.create_transform_f32(from, dst, to, opts)?, from, to),
            MoxcmsFormat::F64 => erase(src.create_transform_f64(from, dst, to, opts)?, from, to),
        }))
    })
}

fn erase<T: Copy + Default + 'static>(
    executor: Arc<dyn TransformExecutor<T> + Send + Sync>,
    from: Layout,
    to: Layout,
) -> Transform {
    let max_pixels = isize::MAX as usize / (from.channels().max(to.channels()) * size_of::<T>());
    Box::new(move |src, dst, n_pixels, error| {
        let (src, dst) = (src.cast::<T>(), dst.cast::<T>());
        assert!(!src.is_null() && src.is_aligned());
        assert!(!dst.is_null() && dst.is_aligned());
        assert!(n_pixels <= max_pixels);
        let src = unsafe { slice::from_raw_parts(src, n_pixels * from.channels()) };
        let dst = unsafe { slice::from_raw_parts_mut(dst, n_pixels * to.channels()) };
        guard(error, || executor.transform(src, dst)).is_some()
    })
}

/// Thread-safe. Aborts if src or dst is NULL or not aligned for the format. Both must be initialized,
/// and they must not overlap.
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
