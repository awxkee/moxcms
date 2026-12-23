#![no_main]

#[allow(dead_code)]
#[path = "../../capi/src/lib.rs"]
mod capi;

use capi::*;
use libfuzzer_sys::fuzz_target;
use std::mem::{MaybeUninit, transmute};

const PROFILES: [&[u8]; 3] = [
    include_bytes!("../../assets/Display P3.icc"),
    include_bytes!("../../assets/Generic Gray Gamma 2.2 Profile.icc"),
    include_bytes!("../../assets/us_swop_coated.icc"),
];
const CHANNELS: [usize; 16] = [3, 4, 1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 5];

type Data = (u8, u8, u8, u8, u8, u8, u8);

fuzz_target!(|data: Data| {
    let byte = data.6;
    match data.4 % 6 {
        0 => run(data, MoxcmsFormat::U8, byte),
        1 => run(data, MoxcmsFormat::U10, u16::from_ne_bytes([byte; 2])),
        2 => run(data, MoxcmsFormat::U12, u16::from_ne_bytes([byte; 2])),
        3 => run(data, MoxcmsFormat::U16, u16::from_ne_bytes([byte; 2])),
        4 => run(data, MoxcmsFormat::F32, f32::from_ne_bytes([byte; 4])),
        _ => run(data, MoxcmsFormat::F64, f64::from_ne_bytes([byte; 8])),
    }
});

fn run<T: Copy>(data: Data, format: MoxcmsFormat, sample: T) {
    let src_layout = data.2 as usize % CHANNELS.len();
    let dst_layout = data.3 as usize % CHANNELS.len();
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
        MaybeUninit::new(format),
        None,
        None,
    );
    if let Some(transform) = transform {
        let src = vec![sample; n_pixels * CHANNELS[src_layout]];
        let mut dst = vec![sample; n_pixels * CHANNELS[dst_layout]];
        moxcms_transform_run(
            Some(&transform),
            src.as_ptr().cast(),
            dst.as_mut_ptr().cast(),
            n_pixels,
            None,
        );
    }
}
