//! Validation discipline: splitting time honestly, and discounting a result for the number of
//! hypotheses it took to find.
//!
//! Two failures produce most of the backtests that do not survive contact with a live account:
//!
//! 1. **Leakage across the split.** A signal evaluated against a 20-bar forward return uses
//!    information from 20 bars past its own timestamp. Cut the data at bar `k` and the last 20
//!    training observations already know what happened in the test set. [`purge`] removes them;
//!    [`walk_forward`]'s embargo additionally drops bars just after the test window, where serial
//!    correlation carries the same information backwards.
//!
//! 2. **Selection under multiple testing.** Search 200 parameter pairs and the best cell will show
//!    a good Sharpe whether or not any edge exists. [`deflated_sharpe`] asks the only question that
//!    matters afterwards: *given that I looked this many times, how surprising is this number?*

use std::ops::Range;

/// A train/test partition, as index ranges into the run's bars.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Split {
    pub train: Range<usize>,
    pub test: Range<usize>,
}

/// Rolling walk-forward splits: train on `train` bars, test on the `test` bars that follow, then
/// slide forward by one test window.
///
/// `embargo` bars are dropped between train and test. That gap is not conservatism for its own
/// sake: with overlapping labels or any serial correlation, the bars either side of a boundary
/// share information, and a model fitted right up to the edge is partly fitted to its own test set.
///
/// Returns empty when the data cannot fit even one split, rather than silently returning a
/// degenerate one.
pub fn walk_forward(n: usize, train: usize, test: usize, embargo: usize) -> Vec<Split> {
    let mut splits = Vec::new();
    if train == 0 || test == 0 {
        return splits;
    }
    let mut start = 0usize;
    loop {
        let train_end = start + train;
        let test_start = train_end + embargo;
        let test_end = test_start + test;
        if test_end > n {
            break;
        }
        splits.push(Split {
            train: start..train_end,
            test: test_start..test_end,
        });
        start += test;
    }
    splits
}

/// Trims `label_horizon` bars off the end of each training window.
///
/// Those observations are labelled with returns that reach into the embargo or the test window, so
/// leaving them in trains the model on its own answers. Purging is required whenever the thing
/// being predicted spans more than one bar — which is every horizon in [`crate::ic`] except `h=1`.
pub fn purge(splits: &mut [Split], label_horizon: usize) {
    for split in splits {
        let end = split.train.end.saturating_sub(label_horizon);
        split.train = split.train.start.min(end)..end;
    }
}

/// Probability that the observed Sharpe exceeds what the *best of `trials`* would produce by luck
/// alone, after correcting for the return distribution's shape.
///
/// The deflated Sharpe ratio of Bailey & López de Prado (2014). Read it as a probability in
/// `[0, 1]`: above ~0.95 the result survives its own search, below ~0.5 it is indistinguishable
/// from the best of that many coin flips.
///
/// - `observed` — the Sharpe actually achieved, on the **same periodicity** as `n`. Annualizing one
///   and not the other silently inflates the answer.
/// - `trials` — how many configurations were evaluated to find it. This is what the registry
///   counts, and passing 1 for a search that tried 200 makes the whole statistic a lie.
/// - `n` — number of return observations.
/// - `skew`, `kurt` — skewness and **non-excess** kurtosis of the returns (3.0 is normal). Negative
///   skew and fat tails both make a given Sharpe less impressive, which is exactly the correction
///   a naive t-test misses.
///
/// `trials` is treated as at least 1. The variance of Sharpe *across trials* is taken as `1/n`,
/// the null sampling variance of the Sharpe estimator, which is the right fallback when the trial
/// Sharpes themselves were not retained. Taking it as 1 instead — an easy mistake — puts the null's
/// expected maximum at a per-bar Sharpe above 2, which deflates every real result to zero.
pub fn deflated_sharpe(observed: f64, trials: usize, n: usize, skew: f64, kurt: f64) -> f64 {
    if n < 2 || !observed.is_finite() {
        return f64::NAN;
    }
    let trials = trials.max(1) as f64;

    // Expected maximum Sharpe under the null of no skill, across `trials` independent draws,
    // scaled to the same per-observation units as `observed`.
    const EULER: f64 = 0.577_215_664_901_532_9;
    let across_trials = (1.0 / n as f64).sqrt();
    let expected_max = if trials <= 1.0 {
        0.0
    } else {
        across_trials
            * ((1.0 - EULER) * norm_ppf(1.0 - 1.0 / trials)
                + EULER * norm_ppf(1.0 - 1.0 / (trials * std::f64::consts::E)))
    };

    // Standard error of the Sharpe estimator under non-normal returns.
    let variance = 1.0 - skew * observed + (kurt - 1.0) / 4.0 * observed * observed;
    if variance <= 0.0 {
        return f64::NAN;
    }
    let z = (observed - expected_max) * ((n as f64 - 1.0).sqrt()) / variance.sqrt();
    norm_cdf(z)
}

/// Standard normal CDF, via Abramowitz & Stegun 7.1.26 (absolute error < 1.5e-7).
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

fn erf(x: f64) -> f64 {
    const P: f64 = 0.327_591_1;
    const A: [f64; 5] = [
        0.254_829_592,
        -0.284_496_736,
        1.421_413_741,
        -1.453_152_027,
        1.061_405_429,
    ];
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + P * x);
    let poly = A
        .iter()
        .rev()
        .fold(0.0, |acc, coefficient| (acc + coefficient) * t);
    sign * (1.0 - poly * (-x * x).exp())
}

/// Inverse standard normal CDF (Acklam's rational approximation, relative error < 1.2e-9).
///
/// The coefficients are transcribed verbatim from the published algorithm and carry more digits
/// than an `f64` holds. Keeping them intact makes them checkable against the source; hand-trimming
/// them to the representable width would only invite a transcription error.
#[allow(clippy::excessive_precision)]
pub fn norm_ppf(p: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_690e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const P_LOW: f64 = 0.02425;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= 1.0 - P_LOW {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Skewness and non-excess kurtosis of a sample, for [`deflated_sharpe`].
pub fn moments(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    if values.len() < 2 {
        return (0.0, 3.0);
    }
    let mean = values.iter().sum::<f64>() / n;
    let m2 = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    if m2 <= 0.0 {
        return (0.0, 3.0);
    }
    let m3 = values.iter().map(|v| (v - mean).powi(3)).sum::<f64>() / n;
    let m4 = values.iter().map(|v| (v - mean).powi(4)).sum::<f64>() / n;
    (m3 / m2.powf(1.5), m4 / (m2 * m2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walk_forward_rolls_without_overlapping_test_windows() {
        let splits = walk_forward(100, 40, 20, 0);
        assert_eq!(splits.len(), 3);
        assert_eq!(splits[0].train, 0..40);
        assert_eq!(splits[0].test, 40..60);
        assert_eq!(splits[1].test, 60..80);
        assert_eq!(splits[2].test, 80..100);
        // Test windows tile the data exactly once each.
        for pair in splits.windows(2) {
            assert_eq!(pair[0].test.end, pair[1].test.start);
        }
    }

    #[test]
    fn an_embargo_opens_a_gap_between_training_and_testing() {
        let splits = walk_forward(100, 40, 20, 5);
        assert_eq!(splits[0].train, 0..40);
        assert_eq!(splits[0].test, 45..65, "five bars sit out");
    }

    #[test]
    fn data_too_short_for_a_single_split_yields_none() {
        assert!(walk_forward(50, 40, 20, 0).is_empty());
        assert!(walk_forward(100, 0, 20, 0).is_empty());
        assert!(walk_forward(100, 40, 0, 0).is_empty());
    }

    /// The leakage this exists to stop: with a 20-bar label the last 20 training bars already know
    /// the start of the test window.
    #[test]
    fn purging_removes_the_training_bars_whose_labels_reach_into_the_test_set() {
        let mut splits = walk_forward(100, 40, 20, 0);
        purge(&mut splits, 20);
        assert_eq!(splits[0].train, 0..20);
        assert_eq!(splits[0].test, 40..60, "the test window is untouched");
    }

    #[test]
    fn purging_more_than_exists_empties_the_window_rather_than_underflowing() {
        let mut splits = walk_forward(100, 40, 20, 0);
        purge(&mut splits, 500);
        assert!(splits[0].train.is_empty());
    }

    #[test]
    fn the_normal_distribution_helpers_agree_with_known_values() {
        assert!((norm_cdf(0.0) - 0.5).abs() < 1e-9);
        assert!((norm_cdf(1.959_963_985) - 0.975).abs() < 1e-6);
        assert!((norm_cdf(-1.0) - 0.158_655_25).abs() < 1e-6);
        assert!((norm_ppf(0.975) - 1.959_963_985).abs() < 1e-6);
        assert!((norm_ppf(0.5)).abs() < 1e-9);
        // Round trip through both.
        for p in [0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99] {
            assert!((norm_cdf(norm_ppf(p)) - p).abs() < 1e-6, "p={p}");
        }
    }

    /// The property the whole statistic exists for: the same Sharpe is less impressive the more
    /// configurations were searched to find it.
    #[test]
    fn more_trials_deflate_the_same_sharpe() {
        let one = deflated_sharpe(0.15, 1, 1000, 0.0, 3.0);
        let fifty = deflated_sharpe(0.15, 50, 1000, 0.0, 3.0);
        let thousand = deflated_sharpe(0.15, 1000, 1000, 0.0, 3.0);
        assert!(
            one > fifty && fifty > thousand,
            "expected monotone deflation, got {one} {fifty} {thousand}"
        );
        assert!((0.0..=1.0).contains(&thousand));
    }

    /// Pins the *scale*, which monotonicity alone does not. A daily Sharpe of 0.063 is an annual
    /// Sharpe of about 1.0 over four years of bars: convincing when it was the only thing tried,
    /// and unremarkable as the best of fifty. If the null's expected maximum is ever mis-scaled,
    /// both of these collapse toward 0 or 1 and this test fails.
    #[test]
    fn a_plausible_sharpe_is_convincing_once_and_unremarkable_after_fifty_tries() {
        let daily = 1.0 / 252f64.sqrt();
        let alone = deflated_sharpe(daily, 1, 1000, 0.0, 3.0);
        let searched = deflated_sharpe(daily, 50, 1000, 0.0, 3.0);
        assert!(alone > 0.95, "one try should be convincing, got {alone}");
        assert!(
            (0.2..0.6).contains(&searched),
            "the best of fifty should be unremarkable, got {searched}"
        );
    }

    /// Negative skew and fat tails make a given Sharpe less trustworthy — the correction a plain
    /// t-test does not make.
    #[test]
    fn negative_skew_and_fat_tails_reduce_confidence() {
        let normal = deflated_sharpe(0.15, 10, 1000, 0.0, 3.0);
        let skewed = deflated_sharpe(0.15, 10, 1000, -1.5, 3.0);
        let fat = deflated_sharpe(0.15, 10, 1000, 0.0, 9.0);
        assert!(
            skewed < normal,
            "negative skew should cost: {skewed} vs {normal}"
        );
        assert!(fat < normal, "fat tails should cost: {fat} vs {normal}");
    }

    #[test]
    fn moments_recover_a_symmetric_sample() {
        let values: Vec<f64> = (-50..=50).map(|i| i as f64).collect();
        let (skew, kurt) = moments(&values);
        assert!(skew.abs() < 1e-9, "a symmetric sample has no skew");
        assert!(kurt < 3.0, "a uniform sample is platykurtic, got {kurt}");
    }

    #[test]
    fn degenerate_inputs_do_not_produce_a_number_that_looks_meaningful() {
        assert!(deflated_sharpe(0.1, 10, 1, 0.0, 3.0).is_nan());
        assert!(deflated_sharpe(f64::NAN, 10, 100, 0.0, 3.0).is_nan());
    }
}
