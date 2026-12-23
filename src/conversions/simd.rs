/*
 * // Copyright (c) 2026 safe_unaligned_simd Authors. All rights reserved.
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
/// Marker for values that can receive an unaligned 128-bit SIMD store.
///
/// # Safety
///
/// Implementors must be at least 16 bytes in size and valid to overwrite
/// through a raw pointer cast to the intrinsic's destination type.
pub(crate) unsafe trait Is128BitsUnaligned {}

unsafe impl Is128BitsUnaligned for [u16; 8] {}
unsafe impl Is128BitsUnaligned for [i16; 8] {}

unsafe impl Is128BitsUnaligned for [i32; 4] {}
unsafe impl Is128BitsUnaligned for [u32; 4] {}
unsafe impl Is128BitsUnaligned for [u8; 16] {}

/// Marker for values that can receive an unaligned 256-bit SIMD store.
///
/// # Safety
///
/// Implementors must be at least 32 bytes in size and valid to overwrite
/// through a raw pointer cast to the intrinsic's destination type.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) unsafe trait Is256BitsUnaligned {}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe impl Is256BitsUnaligned for [u16; 16] {}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) mod x86 {
    use core::ptr;

    use super::{Is128BitsUnaligned, Is256BitsUnaligned};

    #[cfg(target_arch = "x86")]
    use core::arch::x86::{self as arch, __m128, __m128i, __m256i};
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::{self as arch, __m128, __m128i, __m256i};

    #[inline]
    #[target_feature(enable = "sse")]
    pub(crate) fn _mm_load_ss(mem_addr: &f32) -> __m128 {
        unsafe { arch::_mm_load_ss(mem_addr) }
    }

    // This can use the std intrinsic directly once MSRV is >1.90.
    /// Gamma stage of 4 pixels with RGBA destination: looks up positions `x`, that
    /// start at the bits `shifts` of a word, and stores the pixels. Alpha is the highest byte of
    /// the source pixels `px`, unless the pixels are `opaque`.
    /// `dst` holds 4 pixels, anything shorter is left unwritten.
    #[inline]
    #[target_feature(enable = "sse4.1")]
    pub(crate) fn _mm_gamma_rgba_x4(
        gamma: &[u8; 65536],
        x: &[u64; 4],
        shifts: [u32; 3],
        px: &[u32; 4],
        opaque: bool,
        dst: &mut [u8],
    ) {
        let g = |p: usize, c: usize| gamma[(x[p] >> shifts[c]) as u16 as usize] as i32;
        // Alpha bytes stay zero.
        let v = arch::_mm_cvtsi32_si128(g(0, 0));
        let v = arch::_mm_insert_epi8::<1>(v, g(0, 1));
        let v = arch::_mm_insert_epi8::<2>(v, g(0, 2));
        let v = arch::_mm_insert_epi8::<4>(v, g(1, 0));
        let v = arch::_mm_insert_epi8::<5>(v, g(1, 1));
        let v = arch::_mm_insert_epi8::<6>(v, g(1, 2));
        let v = arch::_mm_insert_epi8::<8>(v, g(2, 0));
        let v = arch::_mm_insert_epi8::<9>(v, g(2, 1));
        let v = arch::_mm_insert_epi8::<10>(v, g(2, 2));
        let v = arch::_mm_insert_epi8::<12>(v, g(3, 0));
        let v = arch::_mm_insert_epi8::<13>(v, g(3, 1));
        let v = arch::_mm_insert_epi8::<14>(v, g(3, 2));
        let mask = arch::_mm_set1_epi32(0xff00_0000u32 as i32);
        let alpha = if opaque {
            mask
        } else {
            arch::_mm_and_si128(_mm_loadu_si128(px), mask)
        };
        if let Some(dst) = dst.first_chunk_mut::<16>() {
            _mm_storeu_si128(dst, arch::_mm_or_si128(v, alpha));
        }
    }

    /// Gamma stage of 4 pixels with RGB destination: looks up positions `x`, that
    /// start at the bits `shifts` of a word, and stores the pixels.
    ///
    /// Every table byte is inserted right at its place in the output, so the
    /// pixels are never assembled in general purpose registers.
    #[inline]
    #[target_feature(enable = "sse4.1")]
    pub(crate) fn _mm_gamma_rgb_x4(
        gamma: &[u8; 65536],
        x: &[u64; 4],
        shifts: [u32; 3],
        dst: &mut [u8; 12],
    ) {
        // Byte `i` of the output is channel `i % 3` of pixel `i / 3`.
        let g = |i: usize| gamma[(x[i / 3] >> shifts[i % 3]) as u16 as usize] as i32;
        let v = arch::_mm_cvtsi32_si128(g(0));
        let v = arch::_mm_insert_epi8::<1>(v, g(1));
        let v = arch::_mm_insert_epi8::<2>(v, g(2));
        let v = arch::_mm_insert_epi8::<3>(v, g(3));
        let v = arch::_mm_insert_epi8::<4>(v, g(4));
        let v = arch::_mm_insert_epi8::<5>(v, g(5));
        let v = arch::_mm_insert_epi8::<6>(v, g(6));
        let v = arch::_mm_insert_epi8::<7>(v, g(7));
        let w = arch::_mm_cvtsi32_si128(g(8));
        let w = arch::_mm_insert_epi8::<1>(w, g(9));
        let w = arch::_mm_insert_epi8::<2>(w, g(10));
        let w = arch::_mm_insert_epi8::<3>(w, g(11));
        let (low, high) = dst.split_at_mut(8);
        // Through a general purpose register: it is faster than the vector
        // store in the AVX kernels.
        #[cfg(target_arch = "x86_64")]
        low.copy_from_slice(&arch::_mm_cvtsi128_si64(v).to_le_bytes());
        // SAFETY: `low` holds 8 bytes.
        #[cfg(target_arch = "x86")]
        unsafe {
            arch::_mm_storel_epi64(low.as_mut_ptr().cast(), v)
        }
        high.copy_from_slice(&arch::_mm_cvtsi128_si32(w).to_le_bytes());
    }

    #[inline]
    #[target_feature(enable = "avx")]
    pub(crate) fn _mm_broadcast_ss(mem_addr: &f32) -> __m128 {
        #[allow(unused_unsafe)]
        unsafe {
            arch::_mm_broadcast_ss(mem_addr)
        }
    }

    #[inline]
    #[target_feature(enable = "sse")]
    pub(crate) fn _mm_loadu_ps(mem_addr: &[f32; 4]) -> __m128 {
        unsafe { arch::_mm_loadu_ps(mem_addr.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn _mm_loadu_si128<T: Is128BitsUnaligned>(mem_addr: &T) -> __m128i {
        unsafe { arch::_mm_loadu_si128(ptr::from_ref(mem_addr).cast()) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn _mm_storeu_si128<T: Is128BitsUnaligned>(mem_addr: &mut T, a: __m128i) {
        unsafe { arch::_mm_storeu_si128(ptr::from_mut(mem_addr).cast(), a) }
    }

    #[inline]
    #[target_feature(enable = "avx")]
    pub(crate) fn _mm256_storeu_si256<T: Is256BitsUnaligned>(mem_addr: &mut T, a: __m256i) {
        unsafe { arch::_mm256_storeu_si256(ptr::from_mut(mem_addr).cast(), a) }
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) mod aarch64 {
    use core::ptr;

    use super::Is128BitsUnaligned;
    use core::arch::aarch64::{self as arch, float32x4_t, int16x4_t, int32x4_t, uint32x4_t};

    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn vld1_s16(mem_addr: &[i16; 4]) -> int16x4_t {
        unsafe { arch::vld1_s16(mem_addr.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn vld1_dup_s16(mem_addr: &i16) -> int16x4_t {
        unsafe { arch::vld1_dup_s16(mem_addr) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn vld1q_f32(mem_addr: &[f32; 4]) -> float32x4_t {
        unsafe { arch::vld1q_f32(mem_addr.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn vld1q_dup_f32(mem_addr: &f32) -> float32x4_t {
        unsafe { arch::vld1q_dup_f32(mem_addr) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn vld1q_s32(mem_addr: &[i32; 4]) -> int32x4_t {
        unsafe { arch::vld1q_s32(mem_addr.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn vld1q_dup_s32(mem_addr: &i32) -> int32x4_t {
        unsafe { arch::vld1q_dup_s32(mem_addr) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn vst1q_u32<T: Is128BitsUnaligned>(mem_addr: &mut T, a: uint32x4_t) {
        unsafe { arch::vst1q_u32(ptr::from_mut(mem_addr).cast(), a) }
    }
}
