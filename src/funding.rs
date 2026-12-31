//! When the money arrives.
//!
//! A backtest that starts with one lump of cash can only answer one question. The same purchase
//! rule scored 22.65% against a monthly salary and 12.76% against an upfront lump in our earlier
//! analysis — both correct, and the difference is entirely the contribution schedule. Modelling it
//! explicitly is what makes those two runs comparable instead of confusable.
//!
//! A schedule is *materialized* against a panel's calendar before the run: every flow is snapped to
//! a real bar, so the engine never has to ask "was there a bar on payday?" mid-loop.

use anyhow::{Context, Result, bail};
use jiff::Timestamp;
use jiff::tz::TimeZone;

/// A movement of investor cash into (`+`) or out of (`-`) the account.
///
/// The sign is from the *account's* point of view: a deposit is positive here even though it is an
/// outflow for the investor. [`crate::metrics::xirr`] flips it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CashFlow {
    pub time: u32,
    pub amount: f64,
}

/// How often a recurring contribution lands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Period {
    Week,
    Month,
    Quarter,
    Year,
}

impl Period {
    pub fn parse(token: &str) -> Option<Self> {
        Some(match token {
            "weekly" | "week" => Self::Week,
            "monthly" | "month" => Self::Month,
            "quarterly" | "quarter" => Self::Quarter,
            "yearly" | "year" | "annual" | "annually" => Self::Year,
            _ => return None,
        })
    }

    /// A key that changes exactly when a new period begins, so a boundary is detected by comparing
    /// consecutive bars rather than by generating calendar dates and hunting for the nearest bar.
    fn key(self, date: jiff::civil::Date) -> (i16, i8) {
        match self {
            // ISO weeks, so a week is Monday-based and does not split across a year boundary in a
            // way that would fire two deposits in seven days.
            Self::Week => {
                let iso = date.iso_week_date();
                (iso.year(), iso.week())
            }
            Self::Month => (date.year(), date.month()),
            Self::Quarter => (date.year(), (date.month() - 1) / 3),
            Self::Year => (date.year(), 0),
        }
    }

    /// The period a bar timestamp falls in, for callers outside this module.
    ///
    /// A rebalance cadence is the same calendar question as a contribution schedule, so it asks it
    /// through the same code — otherwise "monthly" could quietly mean two different things
    /// depending on whether money or shares were moving.
    pub fn boundary_key(self, time: u32, zone: &TimeZone) -> Result<(i16, i8)> {
        let date = Timestamp::from_second(i64::from(time))
            .with_context(|| format!("bar timestamp {time} is out of range"))?
            .to_zoned_datetime(zone.clone())
            .date();
        Ok(self.key(date))
    }
}

/// Where an account's cash comes from over the run.
#[derive(Debug, Clone)]
pub enum FundingSchedule {
    /// Everything on the first bar.
    Lump { amount: f64 },
    /// A fixed contribution on the first bar of every period.
    Periodic {
        amount: f64,
        period: Period,
        /// Timezone the period boundaries are evaluated in — a "month" is a local calendar fact.
        tz: String,
        /// Skip periods that begin before this epoch.
        start: Option<u32>,
    },
    /// Flows given outright; each is snapped forward to the first bar at or after its time.
    Explicit { flows: Vec<CashFlow> },
}

impl Default for FundingSchedule {
    fn default() -> Self {
        Self::Lump { amount: 0.0 }
    }
}

impl FundingSchedule {
    /// Resolves the schedule against a panel's calendar.
    ///
    /// Every returned flow's `time` is one of `times`, and the result is ascending. Zero-amount
    /// flows are dropped so they cannot dilute a per-flow average or appear as phantom activity.
    pub fn materialize(&self, times: &[u32]) -> Result<Vec<CashFlow>> {
        if times.is_empty() {
            return Ok(Vec::new());
        }
        let mut flows = match self {
            Self::Lump { amount } => vec![CashFlow {
                time: times[0],
                amount: *amount,
            }],

            Self::Periodic {
                amount,
                period,
                tz,
                start,
            } => {
                let zone = TimeZone::get(tz).with_context(|| format!("unknown timezone {tz:?}"))?;
                let mut out = Vec::new();
                let mut last: Option<(i16, i8)> = None;
                for &time in times {
                    if start.is_some_and(|s| time < s) {
                        continue;
                    }
                    let date = Timestamp::from_second(i64::from(time))
                        .with_context(|| format!("bar timestamp {time} is out of range"))?
                        .to_zoned_datetime(zone.clone())
                        .date();
                    let key = period.key(date);
                    // The first eligible bar always opens a period, so a schedule starting
                    // mid-month still funds the account on day one rather than waiting.
                    if last != Some(key) {
                        out.push(CashFlow {
                            time,
                            amount: *amount,
                        });
                        last = Some(key);
                    }
                }
                out
            }

            Self::Explicit { flows } => {
                let mut out = Vec::with_capacity(flows.len());
                for flow in flows {
                    let at = times.partition_point(|&t| t < flow.time);
                    if at == times.len() {
                        // Silently dropping money would quietly change the answer, so refuse.
                        bail!(
                            "cash flow of {:.2} at {} falls after the last bar ({})",
                            flow.amount,
                            flow.time,
                            times[times.len() - 1]
                        );
                    }
                    out.push(CashFlow {
                        time: times[at],
                        amount: flow.amount,
                    });
                }
                out
            }
        };

        flows.retain(|flow| flow.amount != 0.0);
        flows.sort_by_key(|flow| flow.time);
        Ok(flows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Epoch seconds for local midnight in New York, which is where a daily bar starts.
    fn day(y: i16, m: i8, d: i8) -> u32 {
        jiff::civil::date(y, m, d)
            .in_tz("America/New_York")
            .unwrap()
            .timestamp()
            .as_second() as u32
    }

    fn monthly(amount: f64) -> FundingSchedule {
        FundingSchedule::Periodic {
            amount,
            period: Period::Month,
            tz: "America/New_York".into(),
            start: None,
        }
    }

    #[test]
    fn a_lump_lands_entirely_on_the_first_bar() {
        let times = [day(2024, 1, 2), day(2024, 1, 3)];
        let flows = FundingSchedule::Lump { amount: 100.0 }
            .materialize(&times)
            .unwrap();
        assert_eq!(
            flows,
            vec![CashFlow {
                time: times[0],
                amount: 100.0
            }]
        );
    }

    /// The 1st of a month is often a weekend or a holiday, so the deposit must land on the first
    /// bar that exists rather than being skipped.
    #[test]
    fn a_monthly_deposit_lands_on_the_first_trading_day_of_each_month() {
        // 2024-06-01 is a Saturday, so June's first bar is Monday the 3rd.
        let times = [
            day(2024, 4, 30),
            day(2024, 5, 1),
            day(2024, 5, 2),
            day(2024, 5, 31),
            day(2024, 6, 3),
            day(2024, 6, 4),
        ];
        let flows = monthly(1_000.0).materialize(&times).unwrap();
        let at: Vec<u32> = flows.iter().map(|f| f.time).collect();
        assert_eq!(at, vec![day(2024, 4, 30), day(2024, 5, 1), day(2024, 6, 3)]);
        assert!(flows.iter().all(|f| f.amount == 1_000.0));
    }

    /// A month with no bars gets no deposit: there is nowhere for the cash to land, and rolling it
    /// onto the next month's bar would credit it with compounding it never had. Only reachable on a
    /// truncated or gap-ridden series, but it should be a decision rather than an accident.
    #[test]
    fn a_month_absent_from_the_calendar_is_not_funded() {
        let times = [day(2024, 3, 4), day(2024, 5, 31), day(2024, 6, 3)];
        let at: Vec<u32> = monthly(1_000.0)
            .materialize(&times)
            .unwrap()
            .iter()
            .map(|f| f.time)
            .collect();
        assert_eq!(
            at,
            vec![day(2024, 3, 4), day(2024, 5, 31), day(2024, 6, 3)],
            "April is skipped entirely; May funds on its only bar"
        );
    }

    #[test]
    fn intraday_bars_still_fund_a_month_only_once() {
        let base = day(2024, 3, 4);
        // Six hourly bars across two days inside one month.
        let times: Vec<u32> = (0..6).map(|i| base + i * 3_600).collect();
        assert_eq!(monthly(500.0).materialize(&times).unwrap().len(), 1);
    }

    #[test]
    fn a_start_epoch_suppresses_earlier_periods() {
        let times = [day(2024, 1, 2), day(2024, 2, 1), day(2024, 3, 1)];
        let schedule = FundingSchedule::Periodic {
            amount: 10.0,
            period: Period::Month,
            tz: "America/New_York".into(),
            start: Some(day(2024, 2, 1)),
        };
        let at: Vec<u32> = schedule
            .materialize(&times)
            .unwrap()
            .iter()
            .map(|f| f.time)
            .collect();
        assert_eq!(at, vec![day(2024, 2, 1), day(2024, 3, 1)]);
    }

    #[test]
    fn weekly_periods_are_iso_weeks() {
        // Mon 2024-01-01 .. Mon 2024-01-08: two ISO weeks, so two deposits.
        let times = [
            day(2024, 1, 1),
            day(2024, 1, 5),
            day(2024, 1, 8),
            day(2024, 1, 9),
        ];
        let schedule = FundingSchedule::Periodic {
            amount: 1.0,
            period: Period::Week,
            tz: "America/New_York".into(),
            start: None,
        };
        let at: Vec<u32> = schedule
            .materialize(&times)
            .unwrap()
            .iter()
            .map(|f| f.time)
            .collect();
        assert_eq!(at, vec![day(2024, 1, 1), day(2024, 1, 8)]);
    }

    #[test]
    fn quarterly_and_yearly_boundaries() {
        let times = [
            day(2024, 1, 2),
            day(2024, 3, 29),
            day(2024, 4, 1),
            day(2025, 1, 2),
        ];
        let of = |period| FundingSchedule::Periodic {
            amount: 1.0,
            period,
            tz: "America/New_York".into(),
            start: None,
        };
        assert_eq!(of(Period::Quarter).materialize(&times).unwrap().len(), 3);
        assert_eq!(of(Period::Year).materialize(&times).unwrap().len(), 2);
    }

    #[test]
    fn an_explicit_flow_snaps_forward_to_a_real_bar() {
        let times = [day(2024, 1, 2), day(2024, 1, 5)];
        let flows = FundingSchedule::Explicit {
            flows: vec![CashFlow {
                time: day(2024, 1, 3),
                amount: 50.0,
            }],
        }
        .materialize(&times)
        .unwrap();
        assert_eq!(flows[0].time, day(2024, 1, 5), "next bar, never a past one");
    }

    #[test]
    fn a_flow_past_the_last_bar_is_an_error_not_a_silent_loss() {
        let times = [day(2024, 1, 2)];
        let out = FundingSchedule::Explicit {
            flows: vec![CashFlow {
                time: day(2025, 1, 2),
                amount: 50.0,
            }],
        }
        .materialize(&times);
        assert!(out.is_err());
    }

    #[test]
    fn zero_amounts_are_dropped_and_output_is_ascending() {
        let times = [day(2024, 1, 2), day(2024, 1, 3), day(2024, 1, 4)];
        let flows = FundingSchedule::Explicit {
            flows: vec![
                CashFlow {
                    time: times[2],
                    amount: 5.0,
                },
                CashFlow {
                    time: times[0],
                    amount: 0.0,
                },
                CashFlow {
                    time: times[1],
                    amount: -3.0,
                },
            ],
        }
        .materialize(&times)
        .unwrap();
        assert_eq!(flows.len(), 2);
        assert!(flows.windows(2).all(|w| w[0].time <= w[1].time));
    }

    #[test]
    fn an_empty_calendar_funds_nothing() {
        assert!(
            FundingSchedule::Lump { amount: 1.0 }
                .materialize(&[])
                .unwrap()
                .is_empty()
        );
    }
}
