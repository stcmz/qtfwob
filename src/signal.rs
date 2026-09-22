//! Signals: a number per bar whose *ordering* is meant to predict something.
//!
//! A [`Signal`] is deliberately weaker than a [`Strategy`](crate::strategy::Strategy). It says
//! only "here is a score for this bar" — no orders, no position, no capital. That is the point:
//! measuring whether a number carries information is much cheaper than building a trading rule
//! around it, and a rule built on a signal with no information can still look profitable for a
//! while. Score first, trade second.
//!
//! Every signal must be **causal**: the value at index `i` may depend on bars `..=i` and nothing
//! later. The whole information-coefficient machinery reads a signal over the full series at once,
//! so a signal that peeks would report an edge that no strategy could ever capture.

use anyhow::{Result, bail};
use mdfwob_core::analysis::{Indicator, parse_spec};

use crate::model::Bar;

/// A causal per-bar score, aligned one-to-one with the bars it was computed from.
pub trait Signal {
    fn name(&self) -> String;
    /// Bars the signal needs before it produces a value. Informational; `compute` must return
    /// `None` for those bars regardless.
    fn warmup(&self) -> usize {
        0
    }
    /// One score per bar, `None` while warming up. Must be the same length as `bars`.
    fn compute(&self, bars: &[Bar]) -> Vec<Option<f64>>;
}

/// Adapts any `mdfwob` [`Indicator`] into a [`Signal`].
///
/// Note what this does and does not give you. An indicator that returns a *price level* (`sma:20`,
/// `ema:50`) makes a poor signal: its rank over time is essentially the rank of the price itself,
/// so its information coefficient measures whether the stock drifted up, not whether the indicator
/// predicted anything. Bounded or differenced indicators (`rsi:14`, `vol:20`, `ret:simple`) are
/// the ones worth scoring — as is [`Distance`], which turns a level into a deviation.
pub struct FromIndicator<I: Indicator>(pub I);

impl<I: Indicator> Signal for FromIndicator<I> {
    fn name(&self) -> String {
        self.0.name()
    }
    fn compute(&self, bars: &[Bar]) -> Vec<Option<f64>> {
        self.0.compute(bars)
    }
}

/// A boxed indicator is a signal too — which is what lets `mdfwob`'s own `parse_spec` feed this
/// layer directly. `Box<dyn Indicator>` does not implement `Indicator`, so [`FromIndicator`]
/// cannot wrap one; this impl covers the dynamic case instead of duplicating the parser.
impl Signal for Box<dyn Indicator> {
    fn name(&self) -> String {
        (**self).name()
    }
    fn compute(&self, bars: &[Bar]) -> Vec<Option<f64>> {
        (**self).compute(bars)
    }
}

/// Trailing `period`-bar simple return: `close[i] / close[i-period] - 1`.
///
/// The plain momentum signal. A positive score means the bar has risen over the window.
pub struct Momentum {
    pub period: usize,
}

impl Signal for Momentum {
    fn name(&self) -> String {
        format!("mom:{}", self.period)
    }
    fn warmup(&self) -> usize {
        self.period
    }
    fn compute(&self, bars: &[Bar]) -> Vec<Option<f64>> {
        let mut out = vec![None; bars.len()];
        if self.period == 0 {
            return out;
        }
        for i in self.period..bars.len() {
            let past = bars[i - self.period].close;
            if past > 0.0 {
                out[i] = Some(bars[i].close / past - 1.0);
            }
        }
        out
    }
}

/// Relative distance from the `period`-bar simple moving average: `close / sma - 1`.
///
/// The mean-reversion counterpart to [`Momentum`], and the more useful way to score a moving
/// average: a level has no cross-sectional meaning, a deviation from it does.
pub struct Distance {
    pub period: usize,
}

impl Signal for Distance {
    fn name(&self) -> String {
        format!("dist:{}", self.period)
    }
    fn warmup(&self) -> usize {
        self.period
    }
    fn compute(&self, bars: &[Bar]) -> Vec<Option<f64>> {
        let sma = mdfwob_core::analysis::Sma {
            period: self.period,
        }
        .compute(bars);
        sma.iter()
            .zip(bars)
            .map(|(mean, bar)| match mean {
                Some(mean) if *mean > 0.0 => Some(bar.close / mean - 1.0),
                _ => None,
            })
            .collect()
    }
}

/// Flips a signal's sign, turning a momentum score into a contrarian one and vice versa.
///
/// Worth being precise about what this buys you: rank correlation is odd, so
/// `IC(-s) == -IC(s)` **exactly**. Negating a signal produces no new evidence — a contrarian
/// result and its momentum mirror are one measurement reported twice, not two agreeing findings.
/// It exists so a strategy can consume the direction it actually trades.
pub struct Negate(pub Box<dyn Signal>);

impl Signal for Negate {
    fn name(&self) -> String {
        format!("-{}", self.0.name())
    }
    fn warmup(&self) -> usize {
        self.0.warmup()
    }
    fn compute(&self, bars: &[Bar]) -> Vec<Option<f64>> {
        self.0
            .compute(bars)
            .into_iter()
            .map(|v| v.map(|v| -v))
            .collect()
    }
}

/// Parses a signal spec: `mom:N`, `dist:N`, any `mdfwob` indicator spec (`rsi:14`, `vol:20`,
/// `ret:simple`, …), each optionally prefixed with `-` to invert it.
pub fn parse_signal(spec: &str) -> Result<Box<dyn Signal>> {
    if let Some(inner) = spec.strip_prefix('-') {
        return Ok(Box::new(Negate(parse_signal(inner)?)));
    }
    let (kind, arg) = spec.split_once(':').unwrap_or((spec, ""));
    match kind {
        "mom" => Ok(Box::new(Momentum {
            period: parse_period(kind, arg)?,
        })),
        "dist" => Ok(Box::new(Distance {
            period: parse_period(kind, arg)?,
        })),
        // A price-level quantity, so a poor *signal* for the same reason `sma:20` is — its rank
        // over time largely tracks the price's. It is here because strategies size and place stops
        // with it, and going through `Signal` is what puts it in the feature cache.
        "atr" => Ok(Box::new(FromIndicator(crate::indicators::Atr {
            period: parse_period(kind, arg)?,
        }))),
        _ => match parse_spec(spec) {
            Some(indicator) => Ok(Box::new(indicator?)),
            None => bail!(
                "unknown signal {spec:?}; use mom:N, dist:N, or an indicator spec \
                 (rsi:N, vol:N, atr:N, ret:simple, sma:N, ema:N, …), optionally prefixed with `-`"
            ),
        },
    }
}

fn parse_period(kind: &str, arg: &str) -> Result<usize> {
    let period: usize = arg
        .parse()
        .map_err(|_| anyhow::anyhow!("{kind} needs a whole-number period, e.g. {kind}:20"))?;
    if period == 0 {
        bail!("{kind} needs a period of at least 1");
    }
    Ok(period)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn series(closes: &[f64]) -> Vec<Bar> {
        closes
            .iter()
            .enumerate()
            .map(|(i, &c)| Bar {
                time: i as u32 + 1,
                open: c,
                high: c,
                low: c,
                close: c,
                volume: 10,
                vwap: c,
                trades: 1,
            })
            .collect()
    }

    #[test]
    fn momentum_is_the_trailing_return_over_its_window() {
        let bars = series(&[100.0, 110.0, 121.0]);
        let out = Momentum { period: 2 }.compute(&bars);
        assert_eq!(out[0], None);
        assert_eq!(out[1], None);
        assert!((out[2].unwrap() - 0.21).abs() < 1e-12);
    }

    #[test]
    fn distance_is_zero_on_a_flat_series() {
        let bars = series(&[50.0; 6]);
        let out = Distance { period: 3 }.compute(&bars);
        assert_eq!(out[1], None, "still warming up");
        assert!(out[5].unwrap().abs() < 1e-12);
    }

    /// The load-bearing property: a value must never move once later bars arrive. If it did,
    /// computing a signal over the full series — which is what `ic` does — would leak the future.
    #[test]
    fn a_signal_computed_over_a_prefix_matches_the_full_series() {
        let closes: Vec<f64> = (1..=40)
            .map(|i| 100.0 + (i as f64 * 0.4).sin() * 8.0)
            .collect();
        let bars = series(&closes);
        for spec in ["mom:5", "dist:10", "rsi:14", "-mom:3"] {
            let signal = parse_signal(spec).unwrap();
            let full = signal.compute(&bars);
            for t in 0..bars.len() {
                let prefix = signal.compute(&bars[..=t]);
                assert_eq!(
                    prefix.len(),
                    t + 1,
                    "{spec}: output must align with its input"
                );
                assert_eq!(
                    prefix[t].map(f64::to_bits),
                    full[t].map(f64::to_bits),
                    "{spec}: value at {t} changed once later bars were visible"
                );
            }
        }
    }

    #[test]
    fn negation_flips_every_value() {
        let bars = series(&[100.0, 110.0, 105.0, 120.0]);
        let plain = parse_signal("mom:1").unwrap().compute(&bars);
        let flipped = parse_signal("-mom:1").unwrap().compute(&bars);
        for (a, b) in plain.iter().zip(&flipped) {
            assert_eq!(a.map(|v| -v), *b);
        }
        assert_eq!(parse_signal("-mom:1").unwrap().name(), "-mom:1");
    }

    #[test]
    fn indicator_specs_are_accepted_and_nonsense_is_not() {
        assert!(parse_signal("rsi:14").is_ok());
        assert!(parse_signal("ret:simple").is_ok());
        assert!(parse_signal("mom:0").is_err());
        assert!(parse_signal("mom:x").is_err());
        assert!(parse_signal("nope:3").is_err());
    }
}
