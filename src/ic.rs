//! Information coefficient: does a signal's *ordering* line up with what happens next?
//!
//! The IC is the rank correlation between a signal's score at each bar and the return realised
//! over the following `horizon` bars. It answers "is there an edge at all" before any trading rule,
//! commission model, or position sizing is involved — and it answers it on a scale where the
//! honest numbers are small. A daily-bar IC of 0.05 is a real, tradable edge; anything above ~0.15
//! on liquid equities is far more likely to be a bug than a discovery.
//!
//! **Spearman, not Pearson.** Rank correlation is invariant to any monotone transform of the
//! signal, so it measures the ordering the signal actually implies rather than the units it
//! happens to be expressed in, and a single crash day cannot dominate it the way it dominates a
//! correlation of raw returns.
//!
//! Two flavours, and they answer different questions:
//!
//! - [`decay_curve`] is a **time-series** IC on one symbol: "when this signal is high *for this
//!   stock*, does this stock go up?" That is a timing question.
//! - [`cross_sectional_ic`] ranks symbols against each other on each date: "does the
//!   highest-scoring stock today beat the lowest-scoring one?" That is a picking question, and it
//!   is the one a long/short book actually harvests.
//!
//! Reading the decay curve across horizons also sets rebalance cadence. If the IC is as strong at
//! 20 bars as at 1, trading daily pays roughly twenty times the cost for the same information.

use crate::model::Bar;
use crate::signal::Signal;
use crate::universe::{Panel, SymbolId};

/// One IC measurement at one horizon.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IcResult {
    /// Bars ahead the return was measured over.
    pub horizon: usize,
    /// Spearman rank correlation in `[-1, 1]`. `NaN` when there was nothing to correlate.
    pub ic: f64,
    /// `ic * sqrt((n - 2) / (1 - ic^2))`. Roughly normal under the null of no relationship, so
    /// |t| > 2 is the usual "not obviously noise" bar.
    ///
    /// Treat it as generous. Overlapping horizons share bars, so the effective sample is far
    /// smaller than `n` for anything but `horizon = 1`, which inflates this statistic — badly at
    /// long horizons. It ranks candidates; it does not license a claim.
    pub t_stat: f64,
    /// Pairs that contributed.
    pub n: usize,
}

impl IcResult {
    fn empty(horizon: usize) -> Self {
        Self {
            horizon,
            ic: f64::NAN,
            t_stat: f64::NAN,
            n: 0,
        }
    }
}

/// Forward simple return over `horizon` bars: `close[i + horizon] / close[i] - 1`.
///
/// `None` for the final `horizon` bars, where the future does not exist yet. Aligned to `bars`.
pub fn forward_returns(bars: &[Bar], horizon: usize) -> Vec<Option<f64>> {
    let mut out = vec![None; bars.len()];
    if horizon == 0 {
        return out;
    }
    for i in 0..bars.len().saturating_sub(horizon) {
        let now = bars[i].close;
        if now > 0.0 {
            out[i] = Some(bars[i + horizon].close / now - 1.0);
        }
    }
    out
}

/// Spearman rank correlation between paired scores and forward returns.
///
/// Only indices where *both* are `Some` contribute; the rest are dropped rather than filled, since
/// a filled value would be an invented observation.
pub fn rank_ic(scores: &[Option<f64>], forward: &[Option<f64>], horizon: usize) -> IcResult {
    let (xs, ys): (Vec<f64>, Vec<f64>) = scores
        .iter()
        .zip(forward)
        .filter_map(|(s, f)| match (s, f) {
            (Some(s), Some(f)) if s.is_finite() && f.is_finite() => Some((*s, *f)),
            _ => None,
        })
        .unzip();

    let n = xs.len();
    if n < 3 {
        return IcResult::empty(horizon);
    }
    let ic = pearson(&ranks(&xs), &ranks(&ys));
    let t_stat = if ic.is_finite() && ic.abs() < 1.0 {
        ic * ((n as f64 - 2.0) / (1.0 - ic * ic)).sqrt()
    } else {
        f64::NAN
    };
    IcResult {
        horizon,
        ic,
        t_stat,
        n,
    }
}

/// Time-series IC for one symbol at each horizon — how long the signal's information survives.
pub fn decay_curve(signal: &dyn Signal, bars: &[Bar], horizons: &[usize]) -> Vec<IcResult> {
    let scores = signal.compute(bars);
    horizons
        .iter()
        .map(|&h| rank_ic(&scores, &forward_returns(bars, h), h))
        .collect()
}

/// One symbol's precomputed scores and forward returns, indexed by position in its own series.
struct Column {
    scores: Vec<Option<f64>>,
    forward: Vec<Option<f64>>,
}

/// Cross-sectional IC: on each date, rank the symbols by score against their forward returns.
///
/// Returns the mean of the per-date ICs, with `n` counting **dates**, not observations — a date
/// with five symbols is one draw of the strategy's luck, not five. Its `t_stat` is therefore
/// computed over the IC series (the standard "IC t-stat"), which is what makes this comparable
/// across universes of different width.
///
/// Dates with fewer than three symbols scoring are skipped: a rank correlation over two points is
/// always ±1 and carries no information.
pub fn cross_sectional_ic(signal: &dyn Signal, panel: &Panel, horizon: usize) -> IcResult {
    // Compute each symbol's column once over its own series, then index by panel date.
    let columns: Vec<Column> = (0..panel.len() as SymbolId)
        .map(|s| {
            let bars = panel.series(s);
            Column {
                scores: signal.compute(bars),
                forward: forward_returns(bars, horizon),
            }
        })
        .collect();

    let mut per_date = Vec::new();
    for t in 0..panel.bars() {
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for (s, Column { scores, forward }) in columns.iter().enumerate() {
            // Only a symbol that actually traded on this date takes part; a forward-filled mark
            // would contribute a stale score and a zero return to the cross-section.
            let Some(bar) = panel.bar(s as SymbolId, t) else {
                continue;
            };
            let Some(i) = panel.cursor(s as SymbolId, t) else {
                continue;
            };
            debug_assert_eq!(panel.series(s as SymbolId)[i].time, bar.time);
            if let (Some(x), Some(y)) = (scores[i], forward[i])
                && x.is_finite()
                && y.is_finite()
            {
                xs.push(x);
                ys.push(y);
            }
        }
        if xs.len() >= 3 {
            let ic = pearson(&ranks(&xs), &ranks(&ys));
            if ic.is_finite() {
                per_date.push(ic);
            }
        }
    }

    let n = per_date.len();
    if n < 2 {
        return IcResult::empty(horizon);
    }
    let mean = per_date.iter().sum::<f64>() / n as f64;
    let var = per_date.iter().map(|ic| (ic - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0);
    let t_stat = if var > 0.0 {
        mean / (var.sqrt() / (n as f64).sqrt())
    } else {
        f64::NAN
    };
    IcResult {
        horizon,
        ic: mean,
        t_stat,
        n,
    }
}

/// Fractional ranks with ties averaged, which is what makes Spearman well-defined on a signal
/// that plateaus (an RSI pinned at 100, a momentum window of identical closes).
fn ranks(values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));

    let mut out = vec![0.0; values.len()];
    let mut i = 0;
    while i < order.len() {
        let mut j = i + 1;
        while j < order.len() && values[order[j]] == values[order[i]] {
            j += 1;
        }
        // Average rank of the tied block, 1-based.
        let mean = (i + j - 1) as f64 / 2.0 + 1.0;
        for &idx in &order[i..j] {
            out[idx] = mean;
        }
        i = j;
    }
    out
}

fn pearson(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut cov = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for (x, y) in xs.iter().zip(ys) {
        let dx = x - mx;
        let dy = y - my;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    let denom = (vx * vy).sqrt();
    if denom > 0.0 { cov / denom } else { f64::NAN }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signal::{Momentum, parse_signal};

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

    fn some(values: &[f64]) -> Vec<Option<f64>> {
        values.iter().copied().map(Some).collect()
    }

    #[test]
    fn a_perfectly_ordered_pair_scores_one() {
        let ic = rank_ic(
            &some(&[1.0, 2.0, 3.0, 4.0]),
            &some(&[10.0, 20.0, 30.0, 40.0]),
            1,
        );
        assert!((ic.ic - 1.0).abs() < 1e-12);
        assert_eq!(ic.n, 4);
    }

    #[test]
    fn a_reversed_pair_scores_minus_one() {
        let ic = rank_ic(
            &some(&[1.0, 2.0, 3.0, 4.0]),
            &some(&[40.0, 30.0, 20.0, 10.0]),
            1,
        );
        assert!((ic.ic + 1.0).abs() < 1e-12);
    }

    /// Spearman is a rank correlation, so any monotone transform of the signal must leave it
    /// unchanged. This is the property that makes it robust where Pearson is not.
    #[test]
    fn a_monotone_transform_of_the_signal_leaves_the_ic_alone() {
        let scores = some(&[0.1, 0.4, 0.2, 0.9, 0.5]);
        let forward = some(&[0.01, -0.02, 0.03, 0.04, -0.01]);
        let plain = rank_ic(&scores, &forward, 1);
        let cubed: Vec<Option<f64>> = scores.iter().map(|s| s.map(|s| s.powi(3))).collect();
        let transformed = rank_ic(&cubed, &forward, 1);
        assert!((plain.ic - transformed.ic).abs() < 1e-12);
    }

    /// `IC(-s) == -IC(s)`, which is why a contrarian result and its momentum mirror are one
    /// finding rather than two.
    #[test]
    fn negating_a_signal_negates_the_ic_exactly() {
        let bars = series(
            &(0..60)
                .map(|i| 100.0 + (i as f64 * 0.5).sin() * 6.0)
                .collect::<Vec<_>>(),
        );
        let plain = decay_curve(&Momentum { period: 3 }, &bars, &[5])[0];
        let flipped = decay_curve(parse_signal("-mom:3").unwrap().as_ref(), &bars, &[5])[0];
        assert_eq!(plain.n, flipped.n);
        assert!((plain.ic + flipped.ic).abs() < 1e-12);
    }

    /// Ties must not silently order themselves by index — that would manufacture a correlation
    /// out of a signal that said nothing.
    #[test]
    fn tied_scores_average_their_ranks() {
        assert_eq!(ranks(&[5.0, 5.0, 9.0]), vec![1.5, 1.5, 3.0]);
        let flat = rank_ic(
            &some(&[1.0, 1.0, 1.0, 1.0]),
            &some(&[4.0, 3.0, 2.0, 1.0]),
            1,
        );
        assert!(flat.ic.is_nan(), "a constant signal cannot correlate");
    }

    #[test]
    fn forward_returns_stop_at_the_edge_of_the_data() {
        let bars = series(&[10.0, 11.0, 12.0]);
        let fwd = forward_returns(&bars, 1);
        assert!((fwd[0].unwrap() - 0.1).abs() < 1e-12);
        assert_eq!(fwd[2], None, "no bar exists after the last one");
    }

    /// A signal that is literally tomorrow's return must score a perfect IC at horizon 1. If this
    /// ever fails, the alignment between scores and forward returns is off by a bar — which is the
    /// bug that would make every other IC in the system quietly wrong.
    #[test]
    fn a_signal_that_knows_the_future_scores_a_perfect_ic() {
        struct Oracle;
        impl Signal for Oracle {
            fn name(&self) -> String {
                "oracle".into()
            }
            fn compute(&self, bars: &[Bar]) -> Vec<Option<f64>> {
                // Deliberately non-causal: used only to prove the alignment, never in a backtest.
                forward_returns(bars, 1)
            }
        }
        let closes: Vec<f64> = (0..40)
            .map(|i| 100.0 + (i as f64 * 0.9).sin() * 5.0)
            .collect();
        let curve = decay_curve(&Oracle, &series(&closes), &[1]);
        assert!((curve[0].ic - 1.0).abs() < 1e-9, "got {}", curve[0].ic);
    }

    #[test]
    fn a_cross_section_needs_at_least_three_symbols_to_mean_anything() {
        let a = series(&[10.0, 11.0, 12.0, 11.0, 13.0]);
        let b = series(&[20.0, 19.0, 21.0, 22.0, 20.0]);
        let panel = Panel::from_series(vec!["A".into(), "B".into()], vec![a, b]).unwrap();
        let ic = cross_sectional_ic(&Momentum { period: 1 }, &panel, 1);
        assert_eq!(ic.n, 0, "two symbols is never a cross-section");
        assert!(ic.ic.is_nan());
    }
}
