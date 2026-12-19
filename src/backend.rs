/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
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
//! Arithmetic that depends on the instruction set of the processor.
//!
//! A kernel that takes a [Backend] is written once and compiled for every
//! backend: it is `#[inline(always)]` and takes the backend by a generic
//! parameter, so every entry point gets its own copy with its own instructions.
//!
//! - [Generic] is what the build target has. `aarch64` rounds and fuses with
//!   single instructions. `x86` without SSE4.1 has no instruction to round,
//!   and the standard methods are calls there: rounding is done by a cast.
//! - [Avx2Fma] is picked at runtime by [dispatch].
//!
//! Rounding is the same number in every backend, for the values it is defined for. `mla` is fused or not: this
//! may differ in the last bit.
use crate::mlaf::{mlaf, neg_mlaf};
use crate::{CmsError, InPlaceStage};

pub(crate) trait Backend: Copy {
    /// `acc + a * b`
    fn mla(self, acc: f32, a: f32, b: f32) -> f32;
    /// `acc - a * b`
    fn neg_mla(self, acc: f32, a: f32, b: f32) -> f32;
    /// `x` is not negative. If it is 2³¹ or more, the result is not less than
    /// 2³¹, but may be not `x`: clamp it.
    fn floor(self, x: f32) -> f32;
    /// See [Self::floor].
    fn ceil(self, x: f32) -> f32;
    /// The nearest integer. On x86 without SSE4.1 it is a cast: it is the
    /// nearest for `x` from zero below 2²³, but for 0.49999997, which gets 1.
    fn round(self, x: f32) -> f32;
}

/// What the build target has.
#[derive(Clone, Copy)]
pub(crate) struct Generic;

/// Rounding is a call: x86 without SSE4.1.
macro_rules! cfg_no_rounding {
    ($($item:item)*) => {
        $(
            #[cfg(all(
                any(target_arch = "x86", target_arch = "x86_64"),
                not(target_feature = "sse4.1")
            ))]
            $item
        )*
    };
}

/// Rounding is an instruction, or it is what the target has always used.
macro_rules! cfg_rounding {
    ($($item:item)*) => {
        $(
            #[cfg(not(all(
                any(target_arch = "x86", target_arch = "x86_64"),
                not(target_feature = "sse4.1")
            )))]
            $item
        )*
    };
}

impl Backend for Generic {
    #[inline(always)]
    fn mla(self, acc: f32, a: f32, b: f32) -> f32 {
        mlaf(acc, a, b)
    }

    #[inline(always)]
    fn neg_mla(self, acc: f32, a: f32, b: f32) -> f32 {
        neg_mlaf(acc, a, b)
    }

    cfg_rounding! {
        #[inline(always)]
        fn floor(self, x: f32) -> f32 {
            x.floor()
        }

        #[inline(always)]
        fn ceil(self, x: f32) -> f32 {
            x.ceil()
        }

        #[inline(always)]
        fn round(self, x: f32) -> f32 {
            x.round()
        }
    }

    cfg_no_rounding! {
        // A cast of a number that is not negative is its floor, and it stops
        // at the largest integer of `i32`.
        #[inline(always)]
        fn floor(self, x: f32) -> f32 {
            x as i32 as f32
        }

        #[inline(always)]
        fn ceil(self, x: f32) -> f32 {
            let t = x as i32 as f32;
            if t < x { t + 1. } else { t }
        }

        #[inline(always)]
        fn round(self, x: f32) -> f32 {
            (x + 0.5) as i32 as f32
        }

    }
}

/// AVX2 and FMA, see [dispatch].
#[cfg(all(target_arch = "x86_64", feature = "avx"))]
#[derive(Clone, Copy)]
pub(crate) struct Avx2Fma;

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
impl Backend for Avx2Fma {
    #[inline(always)]
    fn mla(self, acc: f32, a: f32, b: f32) -> f32 {
        f32::mul_add(a, b, acc)
    }

    #[inline(always)]
    fn neg_mla(self, acc: f32, a: f32, b: f32) -> f32 {
        f32::mul_add(a, -b, acc)
    }

    #[inline(always)]
    fn floor(self, x: f32) -> f32 {
        x.floor()
    }

    #[inline(always)]
    fn ceil(self, x: f32) -> f32 {
        x.ceil()
    }

    #[inline(always)]
    fn round(self, x: f32) -> f32 {
        x.round()
    }
}

/// A kernel that [dispatch] runs: a closure that is generic over the backend.
#[cfg_attr(not(feature = "lut"), allow(dead_code))]
pub(crate) trait Kernel {
    type Output;
    /// Implementations are `#[inline(always)]`.
    fn run(self, backend: impl Backend) -> Self::Output;
}

/// Runs the kernel with the backend that the processor has.
///
/// With [Avx2Fma] the numbers are the ones of `aarch64`: what is done here
/// does not depend on which of the two it runs on.
#[cfg_attr(not(feature = "lut"), allow(dead_code))]
#[inline(always)]
pub(crate) fn dispatch<K: Kernel>(kernel: K) -> K::Output {
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        #[target_feature(enable = "avx2,fma")]
        fn run<K: Kernel>(kernel: K) -> K::Output {
            kernel.run(Avx2Fma)
        }
        // SAFETY: the processor has AVX2 and FMA.
        return unsafe { run(kernel) };
    }
    kernel.run(Generic)
}

/// Scales every value by `q` and rounds it to the nearest integer, in place,
/// with the backend that the processor has: the values are ready for a cast.
#[cfg_attr(not(feature = "lut"), allow(dead_code))]
#[inline(never)]
pub(crate) fn scale_and_round(values: &mut [f32], q: f32) {
    struct Round<'a>(&'a mut [f32], f32);
    impl Kernel for Round<'_> {
        type Output = ();
        #[inline(always)]
        fn run(self, backend: impl Backend) {
            for value in self.0 {
                *value = backend.round(*value * self.1);
            }
        }
    }
    dispatch(Round(values, q))
}

/// A stage that takes a [Backend]. It is an [InPlaceStage] that runs with
/// the backend that the processor has.
#[cfg_attr(not(feature = "lut"), allow(dead_code))]
pub(crate) trait BackendStage {
    /// Implementations are `#[inline(always)]`.
    fn transform_in(&self, backend: impl Backend, dst: &mut [f32]) -> Result<(), CmsError>;
}

impl<S: BackendStage> InPlaceStage for S {
    // One copy of the stage for a backend, not one for every caller.
    #[inline(never)]
    fn transform(&self, dst: &mut [f32]) -> Result<(), CmsError> {
        struct Run<'a, S>(&'a S, &'a mut [f32]);
        impl<S: BackendStage> Kernel for Run<'_, S> {
            type Output = Result<(), CmsError>;
            #[inline(always)]
            fn run(self, backend: impl Backend) -> Self::Output {
                self.0.transform_in(backend, self.1)
            }
        }
        dispatch(Run(self, dst))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(backend: impl Backend) {
        let positive = [
            0.,
            0.25,
            0.5,
            0.75,
            1.,
            1.5,
            2.5,
            8191.4999,
            8191.5,
            65534.5,
            0.49999997,
            8388607.5,
            8388608.,
            2147483520.,
        ];
        for x in positive {
            assert_eq!(backend.floor(x), x.floor(), "floor {x}");
            assert_eq!(backend.ceil(x), x.ceil(), "ceil {x}");
            if x != 0.49999997 {
                assert_eq!(backend.round(x), x.round(), "round {x}");
            }
        }
        for x in [2147483648., 3e9, 1e30, f32::INFINITY] {
            assert!(backend.floor(x) >= 2147483648., "floor {x}");
            assert!(backend.ceil(x) >= 2147483648., "ceil {x}");
        }
        assert_eq!(backend.mla(1., 2., 3.), 7.);
        assert_eq!(backend.neg_mla(7., 2., 3.), 1.);
    }

    #[test]
    fn generic_rounds_as_std() {
        check(Generic);
    }

    #[test]
    fn dispatched_rounds_as_std() {
        struct Check;
        impl Kernel for Check {
            type Output = ();
            #[inline(always)]
            fn run(self, backend: impl Backend) {
                check(backend)
            }
        }
        dispatch(Check)
    }
}
