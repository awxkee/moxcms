use moxcms::{
    BarycentricWeightScale, CmsError, ColorProfile, InterpolationMethod, Layout, RenderingIntent,
    TransformExecutor, TransformOptions, Xyzd,
};
use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::{ptr, slice};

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
    fn get(self) -> Option<Layout> {
        Some(match self {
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
            _ => return None,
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

type Transform =
    Box<dyn Fn(*const c_void, *mut c_void, usize) -> Result<(), CmsError> + Send + Sync>;

/// A malformed profile must not take the process down.
fn guard<T>(f: impl FnOnce() -> Result<T, CmsError>) -> Option<T> {
    catch_unwind(AssertUnwindSafe(f)).ok()?.ok()
}

/// Returns NULL on failure and does not keep the data.
#[unsafe(no_mangle)]
pub extern "C" fn moxcms_profile_new(
    data: *const c_void,
    size: usize,
) -> Option<Box<ColorProfile>> {
    let data = unsafe { ptr::slice_from_raw_parts(data.cast(), size).as_ref()? };
    guard(|| ColorProfile::new_from_slice(data).map(Box::new))
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_profile_free(_: Option<Box<ColorProfile>>) {}

/// An ICC signature, such as 0x52474220 for RGB.
#[unsafe(no_mangle)]
pub extern "C" fn moxcms_profile_color_space(profile: &ColorProfile) -> u32 {
    profile.color_space.into()
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_profile_intent(profile: &ColorProfile) -> RenderingIntent {
    profile.rendering_intent
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_profile_media_white_point(
    profile: &ColorProfile,
    xyz: &mut MaybeUninit<Xyzd>,
) -> bool {
    let white = profile.media_white_point;
    white.map(|white| xyz.write(white)).is_some()
}

/// Zeros where the profile has none.
#[unsafe(no_mangle)]
pub extern "C" fn moxcms_profile_colorants(
    profile: &ColorProfile,
    xyz: &mut MaybeUninit<[Xyzd; 3]>,
) {
    xyz.write([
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
pub extern "C" fn moxcms_transform_options_set_intent(options: &mut TransformOptions, intent: u32) {
    options.rendering_intent = intent.try_into().unwrap_or_default();
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_transform_options_set_cicp_transfer(
    options: &mut TransformOptions,
    allow: bool,
) {
    options.allow_use_cicp_transfer = allow;
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_transform_options_set_fixed_point(
    options: &mut TransformOptions,
    prefer: bool,
) {
    options.prefer_fixed_point = prefer;
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_transform_options_set_interpolation(
    options: &mut TransformOptions,
    interpolation: MoxcmsInterpolation,
) -> bool {
    options.interpolation_method = match interpolation {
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
    options: &mut TransformOptions,
    scale: MoxcmsWeightScale,
) -> bool {
    options.barycentric_weight_scale = match scale {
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
    src: &ColorProfile,
    src_layout: MoxcmsLayout,
    dst: &ColorProfile,
    dst_layout: MoxcmsLayout,
    format: MoxcmsFormat,
    options: Option<&TransformOptions>,
) -> Option<Box<Transform>> {
    let from = src_layout.get()?;
    let to = dst_layout.get()?;
    let opts = options.copied().unwrap_or_default();
    guard(|| {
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
    Box::new(move |src, dst, n_pixels| {
        let src = unsafe { slice::from_raw_parts(src.cast(), n_pixels * from.channels()) };
        let dst = unsafe { slice::from_raw_parts_mut(dst.cast(), n_pixels * to.channels()) };
        executor.transform(src, dst)
    })
}

/// Thread-safe. src and dst must be aligned for the format and must not overlap.
#[unsafe(no_mangle)]
pub extern "C" fn moxcms_transform_run(
    transform: &Transform,
    src: *const c_void,
    dst: *mut c_void,
    n_pixels: usize,
) -> bool {
    guard(|| transform(src, dst, n_pixels)).is_some()
}

#[unsafe(no_mangle)]
pub extern "C" fn moxcms_transform_free(_: Option<Box<Transform>>) {}
