//! Strategy authoring: the [`Strategy`] trait, the read-only [`Ctx`] a strategy
//! sees each bar (indicators come straight from `mdfwob_core`), and built-ins.

use mdfwob_core::analysis::{Indicator, Rsi, Sma};

use crate::features::FeatureCache;
use crate::model::{Bar, Fill, Order, Position};

/// The read-only view a strategy is given on each closed bar.
///
/// Holds the full series plus the index of the current bar. That is an implementation detail the
/// strategy can never observe: `bars` is private and every accessor is clamped to `..=t`, so no
/// strategy can reach a bar it should not have seen yet. Indicator lookups go through a
/// [`FeatureCache`], which is equivalent to computing over the prefix because every indicator is
/// causal — see the module docs on [`crate::features`].
pub struct Ctx<'a> {
    bars: &'a [Bar],
    t: usize,
    feats: &'a FeatureCache,
    position: Position,
    cash: f64,
}

impl<'a> Ctx<'a> {
    pub(crate) fn new(
        bars: &'a [Bar],
        t: usize,
        feats: &'a FeatureCache,
        position: Position,
        cash: f64,
    ) -> Self {
        debug_assert!(t < bars.len(), "current bar index out of range");
        Self {
            bars,
            t,
            feats,
            position,
            cash,
        }
    }

    pub fn position(&self) -> Position {
        self.position
    }
    pub fn cash(&self) -> f64 {
        self.cash
    }
    pub fn bar(&self) -> &Bar {
        &self.bars[self.t]
    }
    /// Every bar through the current one. Never includes the future.
    pub fn history(&self) -> &[Bar] {
        &self.bars[..=self.t]
    }
    pub fn time(&self) -> u32 {
        self.bar().time
    }
    pub fn equity(&self) -> f64 {
        self.cash + self.position.qty * self.bar().close
    }

    /// The indicator's value on the current bar (`None` during its warm-up).
    pub fn indicator<I: Indicator>(&self, ind: I) -> Option<f64> {
        self.feats.value(&ind, self.bars, self.t)
    }

    /// The indicator's value on the previous bar (for cross detection).
    pub fn indicator_prev<I: Indicator>(&self, ind: I) -> Option<f64> {
        let prev = self.t.checked_sub(1)?;
        self.feats.value(&ind, self.bars, prev)
    }

    pub fn sma(&self, period: usize) -> Option<f64> {
        self.indicator(Sma { period })
    }
    pub fn rsi(&self, period: usize) -> Option<f64> {
        self.indicator(Rsi { period })
    }
}

/// A trading strategy: turns bars + account state into orders (filled next bar).
pub trait Strategy {
    /// Bars to skip before signals are valid; the engine won't call `on_bar` until then.
    fn warmup(&self) -> usize {
        0
    }
    /// Decide on the current (closed) bar. Returned orders rest for the next bar.
    fn on_bar(&mut self, ctx: &Ctx<'_>) -> Vec<Order>;
    /// Optional hook to react to the strategy's own fills.
    fn on_fill(&mut self, _fill: &Fill) {}
}

/// Built-in fast/slow SMA crossover: go long one unit on an up-cross, flatten on a down-cross.
pub struct SmaCross {
    pub fast: usize,
    pub slow: usize,
    pub qty: f64,
}

impl SmaCross {
    pub fn new(fast: usize, slow: usize) -> Self {
        Self {
            fast,
            slow,
            qty: 1.0,
        }
    }
}

impl Strategy for SmaCross {
    fn warmup(&self) -> usize {
        self.slow
    }

    fn on_bar(&mut self, ctx: &Ctx<'_>) -> Vec<Order> {
        let (Some(fast), Some(slow)) = (ctx.sma(self.fast), ctx.sma(self.slow)) else {
            return vec![];
        };
        let (Some(prev_fast), Some(prev_slow)) = (
            ctx.indicator_prev(Sma { period: self.fast }),
            ctx.indicator_prev(Sma { period: self.slow }),
        ) else {
            return vec![];
        };
        let crossed_up = prev_fast <= prev_slow && fast > slow;
        let crossed_down = prev_fast >= prev_slow && fast < slow;

        if crossed_up && ctx.position().is_flat() {
            vec![Order::buy(self.qty)]
        } else if crossed_down && ctx.position().is_long() {
            vec![Order::sell(ctx.position().qty.abs())]
        } else {
            vec![]
        }
    }
}
