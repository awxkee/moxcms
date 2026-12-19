/*
 * // Copyright (c) Radzivon Bartoshyk 3/2025. All rights reserved.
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
use crate::CmsError;
use crate::writer::write_u16_be;
use std::time::Duration;
// Bare wasm (`wasm*-unknown-unknown`) has no system clock: `SystemTime::now()` panics there.
// Other wasm targets (WASI, Emscripten) do have one.
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
use std::time::{SystemTime, UNIX_EPOCH};

/// Seconds from the Unix epoch to 9999-12-31T23:59:59Z, the latest date stored here.
const MAX_SECS_SINCE_EPOCH: u64 = 253_402_300_799;

#[repr(C)]
#[derive(Debug, Clone, Copy, Ord, PartialOrd, Eq, PartialEq)]
pub struct ColorDateTime {
    pub year: u16,
    pub month: u16,
    pub day_of_the_month: u16,
    pub hours: u16,
    pub minutes: u16,
    pub seconds: u16,
}

/// Converts days since 1970-01-01 into a proleptic Gregorian `(year, month, day)`.
///
/// Constant time; Howard Hinnant's `civil_from_days` for non-negative day counts.
fn civil_from_days(days: u64) -> (u64, u64, u64) {
    let z = days + 719_468; // shift epoch to 0000-03-01
    let era = z / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365], March-based
    let mp = (5 * doy + 2) / 153; // [0, 11], March = 0
    let day = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let month = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = yoe + era * 400 + u64::from(month <= 2);
    (year, month, day)
}

impl Default for ColorDateTime {
    fn default() -> Self {
        Self::now()
    }
}

impl ColorDateTime {
    /// Parses slice for date time
    pub fn new_from_slice(slice: &[u8]) -> Result<ColorDateTime, CmsError> {
        if slice.len() != 12 {
            return Err(CmsError::InvalidProfile);
        }
        let year = u16::from_be_bytes([slice[0], slice[1]]);
        let month = u16::from_be_bytes([slice[2], slice[3]]);
        let day_of_the_month = u16::from_be_bytes([slice[4], slice[5]]);
        let hours = u16::from_be_bytes([slice[6], slice[7]]);
        let minutes = u16::from_be_bytes([slice[8], slice[9]]);
        let seconds = u16::from_be_bytes([slice[10], slice[11]]);
        Ok(ColorDateTime {
            year,
            month,
            day_of_the_month,
            hours,
            minutes,
            seconds,
        })
    }

    /// Creates a new `ColorDateTime` from the current system time (UTC).
    ///
    /// Fallbacks when the real time can't be represented:
    /// - a system clock set before 1970 gives 1970-01-01T00:00:00;
    /// - a clock past the year 9999 gives 9999-12-31T23:59:59;
    /// - targets with no system clock (`wasm*-unknown-unknown`) get a fixed
    ///   date, 1999-12-25T00:00:00.
    pub fn now() -> Self {
        #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
        let now = SystemTime::now().duration_since(UNIX_EPOCH).ok();
        #[cfg(all(target_family = "wasm", target_os = "unknown"))]
        let now = Some(Duration::new(365 * 60 * 60 * 24 * 30, 0));
        Self::from_duration_since_epoch(now)
    }

    /// Converts a duration since the Unix epoch into a UTC date.
    ///
    /// `None` (system clock before 1970) falls back to 1970-01-01T00:00:00,
    /// and durations past 9999-12-31T23:59:59 are clamped to it.
    /// This must not call `Self::default()`, which calls `Self::now()`.
    fn from_duration_since_epoch(since_epoch: Option<Duration>) -> Self {
        let secs = since_epoch
            .unwrap_or(Duration::ZERO)
            .as_secs()
            .min(MAX_SECS_SINCE_EPOCH);
        let (year, month, day) = civil_from_days(secs / 86_400);
        let secs_of_day = secs % 86_400;

        // All values are in range after the clamp above: year <= 9999.
        Self {
            year: year as u16,
            month: month as u16,
            day_of_the_month: day as u16,
            hours: (secs_of_day / 3_600) as u16,
            minutes: (secs_of_day % 3_600 / 60) as u16,
            seconds: (secs_of_day % 60) as u16,
        }
    }

    #[inline]
    pub(crate) fn encode(&self, into: &mut Vec<u8>) {
        let year = self.year;
        let month = self.month;
        let day_of_the_month = self.day_of_the_month;
        let hours = self.hours;
        let minutes = self.minutes;
        let seconds = self.seconds;
        write_u16_be(into, year);
        write_u16_be(into, month);
        write_u16_be(into, day_of_the_month);
        write_u16_be(into, hours);
        write_u16_be(into, minutes);
        write_u16_be(into, seconds);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn date(secs: u64) -> ColorDateTime {
        ColorDateTime::from_duration_since_epoch(Some(Duration::from_secs(secs)))
    }

    // A clock one second before 1970 makes `duration_since` fail.
    // Not on bare wasm, where `UNIX_EPOCH - 1s` itself panics.
    #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
    #[test]
    fn clock_before_epoch_gives_none() {
        let before_epoch = (UNIX_EPOCH - Duration::from_secs(1))
            .duration_since(UNIX_EPOCH)
            .ok();
        assert!(before_epoch.is_none());
    }

    #[test]
    fn clock_before_epoch_falls_back_to_epoch() {
        let date = ColorDateTime::from_duration_since_epoch(None);
        assert_eq!(
            date,
            ColorDateTime {
                year: 1970,
                month: 1,
                day_of_the_month: 1,
                hours: 0,
                minutes: 0,
                seconds: 0,
            }
        );
    }

    #[test]
    fn duration_since_epoch_to_date() {
        // 2000-02-29T12:34:56Z
        assert_eq!(
            date(951_827_696),
            ColorDateTime {
                year: 2000,
                month: 2,
                day_of_the_month: 29,
                hours: 12,
                minutes: 34,
                seconds: 56,
            }
        );
    }

    #[test]
    fn far_future_clock_is_clamped_to_year_9999() {
        let last = ColorDateTime {
            year: 9999,
            month: 12,
            day_of_the_month: 31,
            hours: 23,
            minutes: 59,
            seconds: 59,
        };
        assert_eq!(date(MAX_SECS_SINCE_EPOCH), last);
        assert_eq!(date(MAX_SECS_SINCE_EPOCH + 1), last);
        // Must neither hang nor wrap the year.
        assert_eq!(date(u64::MAX), last);
    }

    #[test]
    fn civil_from_days_matches_day_by_day_count() {
        fn is_leap(y: u64) -> bool {
            (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
        }
        fn days_in_month(y: u64, m: u64) -> u64 {
            match m {
                2 if is_leap(y) => 29,
                2 => 28,
                4 | 6 | 9 | 11 => 30,
                _ => 31,
            }
        }
        // Walk every day through 9999-12-31, covering all century and 400-year rules.
        let (mut y, mut m, mut d) = (1970, 1, 1);
        for days in 0..=(MAX_SECS_SINCE_EPOCH / 86_400) {
            assert_eq!(civil_from_days(days), (y, m, d), "day {days}");
            d += 1;
            if d > days_in_month(y, m) {
                d = 1;
                m += 1;
                if m > 12 {
                    m = 1;
                    y += 1;
                }
            }
        }
        assert_eq!((y, m, d), (10000, 1, 1));
    }

    #[test]
    fn now_and_default_return() {
        let now = ColorDateTime::now();
        assert!(now.year >= 1970);
        let default = ColorDateTime::default();
        assert!(default.year >= 1970);
    }
}
