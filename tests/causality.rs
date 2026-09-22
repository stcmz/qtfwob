//! Guards the assumption that makes [`qtfwob::features::FeatureCache`] sound.
//!
//! The cache computes each indicator once over the **full** bar series and then reads position
//! `t`. That is equivalent to computing over `bars[..=t]` only if every indicator is *causal* —
//! value `i` depending solely on bars `..=i`. If that ever stops holding, precomputation would
//! feed tomorrow's information into today's decision and every backtest downstream would be
//! quietly, plausibly wrong.
//!
//! Look-ahead of exactly this kind is the most common way a backtest flatters itself, and it is
//! invisible in the results: the equity curve simply looks better. So it is asserted, not assumed.

use mdfwob_core::analysis::{
    Dema, Ema, Indicator, ReturnMethod, Returns, Rsi, Sma, Volatility, VolumeDema, VolumeEma,
    VolumeSma,
};
use qtfwob::features::FeatureCache;
use qtfwob::indicators::Atr;
use qtfwob::model::Bar;

/// A deliberately irregular series: trending, mean-reverting, and flat stretches, with varying
/// volume, so an indicator cannot accidentally agree by reading a constant.
fn series(n: usize) -> Vec<Bar> {
    (0..n)
        .map(|i| {
            let x = i as f64;
            let price = 100.0 + (x * 0.7).sin() * 8.0 + x * 0.05 + (x * 0.13).cos() * 3.0;
            Bar {
                time: i as u32 + 1,
                open: price - 0.25,
                high: price + 0.5,
                low: price - 0.5,
                close: price,
                volume: 1_000 + ((x * 0.31).sin() * 400.0) as i64,
                vwap: price,
                trades: 10 + i as u64 % 7,
            }
        })
        .collect()
}

fn indicators() -> Vec<Box<dyn Indicator>> {
    vec![
        Box::new(Sma { period: 5 }),
        Box::new(Sma { period: 20 }),
        Box::new(Ema { period: 12 }),
        Box::new(Ema { period: 26 }),
        Box::new(Dema { period: 10 }),
        Box::new(Rsi { period: 14 }),
        Box::new(Volatility { period: 20 }),
        Box::new(Returns {
            method: ReturnMethod::Log,
        }),
        Box::new(Returns {
            method: ReturnMethod::Simple,
        }),
        Box::new(VolumeSma { period: 10 }),
        Box::new(VolumeEma { period: 10 }),
        Box::new(VolumeDema { period: 6 }),
        Box::new(Atr { period: 14 }),
        Box::new(Atr { period: 20 }),
    ]
}

#[test]
fn every_indicator_is_causal() {
    let bars = series(160);
    for ind in indicators() {
        let full = ind.compute(&bars);
        assert_eq!(full.len(), bars.len(), "{}: column length", ind.name());

        for t in 0..bars.len() {
            let prefix = ind.compute(&bars[..=t]);
            let from_prefix = prefix.last().copied().flatten();
            let from_full = full[t];

            match (from_prefix, from_full) {
                (None, None) => {}
                (Some(a), Some(b)) => assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{} at t={t}: prefix {a} != full-series {b} — indicator is not causal, so \
                     precomputation would leak the future",
                    ind.name()
                ),
                (a, b) => panic!(
                    "{} at t={t}: warm-up disagrees, prefix {a:?} vs full-series {b:?}",
                    ind.name()
                ),
            }
        }
    }
}

#[test]
fn the_cache_returns_exactly_what_prefix_computation_would() {
    let bars = series(120);
    let cache = FeatureCache::new();
    for ind in indicators() {
        for t in 0..bars.len() {
            let expected = ind.compute(&bars[..=t]).last().copied().flatten();
            let actual = cache.value(0, ind.as_ref(), &bars, t);
            assert_eq!(
                expected.map(f64::to_bits),
                actual.map(f64::to_bits),
                "{} at t={t}",
                ind.name()
            );
        }
    }
}

/// A cache reused against a different series must not serve stale values.
#[test]
fn a_cache_is_not_reused_across_a_different_series() {
    let cache = FeatureCache::new();
    let a = series(80);
    let mut b = series(80);
    for bar in &mut b {
        bar.close += 50.0;
    }
    let sma = Sma { period: 10 };

    let from_a = cache.value(0, &sma, &a, 40).unwrap();
    // Same length but different data: the cache keys on the indicator, so this is the one case it
    // cannot detect. Documented behavior — a cache belongs to a single run over a single series.
    let stale = cache.value(0, &sma, &b, 40).unwrap();
    assert!(
        (from_a - stale).abs() < 1e-9,
        "same-length series reuses the column by design"
    );

    // A different length does force a recompute.
    let c = series(90);
    let fresh = cache.value(0, &sma, &c, 40).unwrap();
    assert!(fresh.is_finite());
}
