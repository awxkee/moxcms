#![no_main]

#[allow(dead_code)]
#[path = "../../capi/src/lib.rs"]
mod capi;

use capi::*;
use libfuzzer_sys::fuzz_target;
use std::mem::transmute;

const PROFILES: [&[u8]; 3] = [
    include_bytes!("../../assets/Display P3.icc"),
    include_bytes!("../../assets/Generic Gray Gamma 2.2 Profile.icc"),
    include_bytes!("../../assets/us_swop_coated.icc"),
];
const CHANNELS: [usize; 16] = [3, 4, 1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 5];
const SAMPLE_SIZES: [usize; 6] = [1, 2, 2, 2, 4, 8];

fuzz_target!(|data: (u8, u8, u8, u8, u8, u8, u8)| {
    let src_layout = data.2 as usize % CHANNELS.len();
    let dst_layout = data.3 as usize % CHANNELS.len();
    let format = data.4 as usize % SAMPLE_SIZES.len();
    let n_pixels = data.5 as usize + 1;

    let profile = |i: u8| {
        let data = PROFILES[i as usize % PROFILES.len()];
        moxcms_profile_new(data.as_ptr().cast(), data.len(), None).unwrap()
    };
    let transform = moxcms_transform_new(
        Some(&profile(data.0)),
        unsafe { transmute(src_layout as u32) },
        Some(&profile(data.1)),
        unsafe { transmute(dst_layout as u32) },
        unsafe { transmute(format as u32) },
        None,
        None,
    );
    if let Some(transform) = transform {
        let size = n_pixels * SAMPLE_SIZES[format];
        let src = vec![data.6; size * CHANNELS[src_layout]];
        let mut dst = vec![0u8; size * CHANNELS[dst_layout]];
        moxcms_transform_run(
            Some(&transform),
            src.as_ptr().cast(),
            dst.as_mut_ptr().cast(),
            n_pixels,
            None,
        );
    }
});
