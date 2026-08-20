//! Precomputed indicator columns.
//!
//! [`Ctx`](crate::strategy::Ctx) used to call `Indicator::compute` over the bar prefix on every
//! access, which is `O(n)` per lookup and `O(n²)` per run — untenable once a run spans many
//! symbols and a sweep multiplies it again. Each indicator is instead computed **once over the
//! full series** and then indexed by bar.
//!
//! # Why this is not look-ahead
//!
//! Computing over the full series and reading position `t` is only equivalent to computing over
//! `bars[..=t]` because every `mdfwob` indicator is **causal**: its value at index `i` depends
//! solely on bars `..=i`. That is a load-bearing assumption rather than a stylistic one — if an
//! indicator ever looked forward (a centered average, say), precomputation would silently leak the
//! future into every strategy decision.
//!
//! `tests/causality.rs` asserts the equivalence directly for every shipped indicator, so a
//! non-causal addition fails the suite instead of quietly corrupting results.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use mdfwob_core::analysis::Indicator;

use crate::model::{Bar, SymbolId};

/// One indicator's values, aligned to a symbol's own series. Shared, so a column computed once can
/// be handed out cheaply.
pub type Column = Arc<Vec<Option<f64>>>;

/// Memoizes indicator columns per symbol.
///
/// Keyed by symbol plus [`Indicator::name`], which encodes the kind and its parameters (`sma_20`,
/// `rsi_14`), so neither distinct parameterizations nor distinct symbols can collide. Interior
/// mutability keeps the cache usable behind the shared `&Ctx` a strategy receives.
#[derive(Default)]
pub struct FeatureCache {
    cols: RefCell<HashMap<(SymbolId, String), Column>>,
}

impl FeatureCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// The indicator's full column, computing and memoizing it on first use.
    pub fn column(&self, symbol: SymbolId, ind: &dyn Indicator, bars: &[Bar]) -> Column {
        let key = (symbol, ind.name());
        {
            let cols = self.cols.borrow();
            if let Some(col) = cols.get(&key) {
                // A length mismatch means this cache is being reused across a different series;
                // recompute rather than return values for the wrong bars.
                if col.len() == bars.len() {
                    return Arc::clone(col);
                }
            }
        }
        let col = Arc::new(ind.compute(bars));
        self.cols.borrow_mut().insert(key, Arc::clone(&col));
        col
    }

    /// The indicator's value at bar `t`, or `None` during warm-up or past the end.
    pub fn value(
        &self,
        symbol: SymbolId,
        ind: &dyn Indicator,
        bars: &[Bar],
        t: usize,
    ) -> Option<f64> {
        self.column(symbol, ind, bars).get(t).copied().flatten()
    }

    /// Number of distinct columns held.
    pub fn len(&self) -> usize {
        self.cols.borrow().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// A [`Signal`](crate::signal::Signal)'s full column, memoized like an indicator's.
    ///
    /// Same causality argument, and it rests on the same test: `signal.rs` asserts that every
    /// shipped signal's value at index `i` is unchanged by later bars, so computing over the whole
    /// series and reading position `t` is equivalent to computing over `bars[..=t]`.
    ///
    /// Keys are namespaced with `sig:` so a signal and an indicator that happen to share a name
    /// cannot overwrite one another's column.
    pub fn signal_column(
        &self,
        symbol: SymbolId,
        sig: &dyn crate::signal::Signal,
        bars: &[Bar],
    ) -> Column {
        let key = (symbol, format!("sig:{}", sig.name()));
        {
            let cols = self.cols.borrow();
            if let Some(col) = cols.get(&key)
                && col.len() == bars.len()
            {
                return Arc::clone(col);
            }
        }
        let col = Arc::new(sig.compute(bars));
        self.cols.borrow_mut().insert(key, Arc::clone(&col));
        col
    }

    /// The signal's value at bar `t`, or `None` during warm-up or past the end.
    pub fn signal_value(
        &self,
        symbol: SymbolId,
        sig: &dyn crate::signal::Signal,
        bars: &[Bar],
        t: usize,
    ) -> Option<f64> {
        self.signal_column(symbol, sig, bars)
            .get(t)
            .copied()
            .flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mdfwob_core::analysis::{Rsi, Sma};

    fn bars(prices: &[f64]) -> Vec<Bar> {
        prices
            .iter()
            .enumerate()
            .map(|(i, &p)| Bar {
                time: i as u32 + 1,
                open: p,
                high: p,
                low: p,
                close: p,
                volume: 100,
                vwap: p,
                trades: 1,
            })
            .collect()
    }

    fn ramp(n: usize) -> Vec<Bar> {
        bars(
            &(0..n)
                .map(|i| 100.0 + (i as f64 * 0.7).sin() * 5.0)
                .collect::<Vec<_>>(),
        )
    }

    #[test]
    fn a_column_is_computed_once_and_reused() {
        let b = ramp(50);
        let cache = FeatureCache::new();
        let first = cache.column(0, &Sma { period: 10 }, &b);
        let second = cache.column(0, &Sma { period: 10 }, &b);
        assert!(Arc::ptr_eq(&first, &second), "second call should be cached");
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn distinct_parameters_get_distinct_columns() {
        let b = ramp(50);
        let cache = FeatureCache::new();
        cache.column(0, &Sma { period: 10 }, &b);
        cache.column(0, &Sma { period: 20 }, &b);
        cache.column(0, &Rsi { period: 10 }, &b);
        assert_eq!(cache.len(), 3);
    }

    /// Two symbols share indicator names, so a cache keyed only on the name would serve one
    /// symbol's values for the other — silently, and with plausible numbers.
    #[test]
    fn symbols_do_not_share_a_column() {
        let cache = FeatureCache::new();
        let a = ramp(50);
        let b: Vec<Bar> = a
            .iter()
            .map(|bar| Bar {
                close: bar.close + 100.0,
                ..*bar
            })
            .collect();
        let sma = Sma { period: 10 };

        let va = cache.value(0, &sma, &a, 40).unwrap();
        let vb = cache.value(1, &sma, &b, 40).unwrap();
        assert_eq!(cache.len(), 2, "one column per symbol");
        assert!((vb - va - 100.0).abs() < 1e-9, "{va} vs {vb}");
    }

    #[test]
    fn a_different_series_length_forces_a_recompute() {
        let cache = FeatureCache::new();
        let short = ramp(30);
        let long = ramp(60);
        assert_eq!(cache.column(0, &Sma { period: 5 }, &short).len(), 30);
        assert_eq!(cache.column(0, &Sma { period: 5 }, &long).len(), 60);
    }

    #[test]
    fn value_is_none_during_warmup_and_past_the_end() {
        let b = ramp(20);
        let cache = FeatureCache::new();
        let sma = Sma { period: 5 };
        assert!(cache.value(0, &sma, &b, 0).is_none(), "warm-up");
        assert!(
            cache.value(0, &sma, &b, 4).is_some(),
            "first valid at period-1"
        );
        assert!(cache.value(0, &sma, &b, 999).is_none(), "past the end");
    }
}
