//! Indicators qtfwob needs that `mdfwob` does not ship.
//!
//! These implement `mdfwob`'s [`Indicator`] trait, so they flow through [`FeatureCache`] and
//! [`Signal`] exactly as the built-ins do — and, like them, they must be **causal**:
//! `tests/causality.rs` asserts it.
//!
//! [`FeatureCache`]: crate::features::FeatureCache
//! [`Signal`]: crate::signal::Signal

use mdfwob_core::analysis::Indicator;

use crate::model::Bar;

/// Average true range over `period` bars, with Wilder's smoothing.
///
/// True range is `max(high - low, |high - prev_close|, |prev_close - low|)`: the bar's own span,
/// widened to include an overnight gap. That gap is the whole point, and it is what separates ATR
/// from `vol:N`. Return volatility measures how much closes move *relative to each other*, in
/// fractions; ATR measures how far price actually travels, in quote units. A stop is placed in
/// quote units, against a move that may happen overnight, so ATR is the one that belongs there.
///
/// Smoothed the way Wilder defined it — `atr = (atr * (n - 1) + tr) / n`, seeded with the mean of
/// the first `n` true ranges — rather than as a plain moving average. The difference is not
/// cosmetic: Wilder's form has an effective lookback of about `2n - 1` bars, so an `Atr { period:
/// 20 }` responds like a 39-bar average, and a stop placed at `2 * atr` is correspondingly
/// steadier. Every published ATR-stop rule assumes this form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Atr {
    pub period: usize,
}

impl Indicator for Atr {
    fn name(&self) -> String {
        format!("atr_{}", self.period)
    }

    fn compute(&self, bars: &[Bar]) -> Vec<Option<f64>> {
        let mut out = vec![None; bars.len()];
        if self.period == 0 || bars.len() < self.period {
            return out;
        }

        let ranges: Vec<f64> = bars
            .iter()
            .enumerate()
            .map(|(i, bar)| {
                let span = bar.high - bar.low;
                // The first bar has no previous close, so its true range is just its span.
                if i == 0 {
                    return span;
                }
                let prev_close = bars[i - 1].close;
                span.max((bar.high - prev_close).abs())
                    .max((prev_close - bar.low).abs())
            })
            .collect();

        let n = self.period as f64;
        let mut atr = ranges[..self.period].iter().sum::<f64>() / n;
        out[self.period - 1] = Some(atr);
        for i in self.period..bars.len() {
            atr = (atr * (n - 1.0) + ranges[i]) / n;
            out[i] = Some(atr);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bar(high: f64, low: f64, close: f64) -> Bar {
        Bar {
            time: 0,
            open: close,
            high,
            low,
            close,
            volume: 1,
            vwap: close,
            trades: 1,
        }
    }

    #[test]
    fn warms_up_then_seeds_with_the_mean_true_range() {
        // Three bars with no gaps: true range is the span each time, 2.0, 4.0, 6.0.
        let bars = vec![
            bar(11.0, 9.0, 10.0),
            bar(12.0, 8.0, 10.0),
            bar(13.0, 7.0, 10.0),
        ];
        let atr = Atr { period: 3 }.compute(&bars);
        assert_eq!(atr[0], None, "no value before the period is filled");
        assert_eq!(atr[1], None);
        assert_eq!(atr[2], Some(4.0), "seed is the mean of the first 3 ranges");
    }

    #[test]
    fn a_gap_widens_the_range_beyond_the_bar_span() {
        // Second bar spans only 1.0 but opens 10.0 above the prior close: true range is 11.0,
        // not 1.0. This is the case `vol:N` on closes cannot see and a stop must.
        let bars = vec![bar(11.0, 9.0, 10.0), bar(21.0, 20.0, 20.5)];
        let atr = Atr { period: 2 }.compute(&bars);
        // ranges: 2.0, max(1.0, |21 - 10|, |10 - 20|) = 11.0 -> mean 6.5
        assert_eq!(atr[1], Some(6.5));
    }

    #[test]
    fn wilder_smoothing_decays_rather_than_dropping_the_oldest_bar() {
        let bars = vec![
            bar(11.0, 9.0, 10.0),  // tr 2
            bar(12.0, 10.0, 11.0), // tr 2
            bar(13.0, 11.0, 12.0), // tr 2
            bar(22.0, 12.0, 20.0), // tr max(10, |22-12|, |12-11|) = 10
        ];
        let atr = Atr { period: 3 }.compute(&bars).pop().flatten().unwrap();
        // Wilder: (2 * 2 + 10) / 3 = 4.666..., where a plain SMA of the last 3 would give 4.666
        // too -- so check the *next* step, where the forms diverge.
        assert!((atr - 14.0 / 3.0).abs() < 1e-12, "got {atr}");

        let mut longer = bars.clone();
        longer.push(bar(21.0, 19.0, 20.0)); // tr 2
        let atr = Atr { period: 3 }.compute(&longer).pop().flatten().unwrap();
        // Wilder: (14/3 * 2 + 2) / 3 = 3.777...; a 3-bar SMA of {2, 10, 2} would give 4.666.
        assert!((atr - 34.0 / 9.0).abs() < 1e-12, "got {atr}");
    }

    #[test]
    fn a_period_longer_than_the_series_yields_nothing() {
        let bars = vec![bar(11.0, 9.0, 10.0)];
        assert_eq!(Atr { period: 5 }.compute(&bars), vec![None]);
        assert_eq!(Atr { period: 0 }.compute(&bars), vec![None]);
    }

    #[test]
    fn the_name_carries_the_period_so_the_feature_cache_cannot_collide() {
        assert_eq!(Atr { period: 14 }.name(), "atr_14");
        assert_ne!(Atr { period: 20 }.name(), Atr { period: 14 }.name());
    }
}
