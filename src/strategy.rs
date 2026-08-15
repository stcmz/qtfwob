//! Strategy authoring: the [`Strategy`] trait, the read-only [`Ctx`] a strategy sees each bar
//! (indicators come straight from `mdfwob_core`), and built-ins.

use mdfwob_core::analysis::{Indicator, Rsi, Sma};

use crate::features::FeatureCache;
use crate::model::{Bar, Fill, Order, Position, SymbolId};
use crate::portfolio::{Account, Portfolio};
use crate::universe::Panel;

/// The read-only view a strategy is given on each closed bar.
///
/// Holds the whole panel plus the index of the current timestamp. That is an implementation detail
/// no strategy can observe: the fields are private and every accessor is clamped to `..=t`, so a
/// strategy cannot reach a bar it should not have seen. This is the invariant that makes the
/// engine's non-anticipation guarantee real, so it is enforced by the type rather than by care.
pub struct Ctx<'a> {
    panel: &'a Panel,
    t: usize,
    feats: &'a FeatureCache,
    portfolio: &'a Portfolio,
}

impl<'a> Ctx<'a> {
    pub(crate) fn new(
        panel: &'a Panel,
        t: usize,
        feats: &'a FeatureCache,
        portfolio: &'a Portfolio,
    ) -> Self {
        debug_assert!(t < panel.bars(), "current bar index out of range");
        Self {
            panel,
            t,
            feats,
            portfolio,
        }
    }

    /// Every symbol in the panel, indexed by [`SymbolId`].
    pub fn symbols(&self) -> &[String] {
        self.panel.symbols()
    }
    pub fn len(&self) -> usize {
        self.panel.len()
    }
    pub fn is_empty(&self) -> bool {
        self.panel.is_empty()
    }
    /// Iterator over every symbol id, for cross-sectional logic.
    pub fn ids(&self) -> impl Iterator<Item = SymbolId> {
        0..self.panel.len() as SymbolId
    }
    pub fn name(&self, symbol: SymbolId) -> &str {
        self.panel.name(symbol)
    }
    pub fn id(&self, symbol: &str) -> Option<SymbolId> {
        self.panel.id(symbol)
    }

    /// This symbol's bar at the current timestamp, or `None` when it had no session — in which
    /// case an order for it cannot fill on the next bar either.
    pub fn bar(&self, symbol: SymbolId) -> Option<&Bar> {
        self.panel.bar(symbol, self.t)
    }
    /// Last known close, forward-filled across gaps.
    pub fn mark(&self, symbol: SymbolId) -> Option<f64> {
        self.panel.mark(symbol, self.t)
    }
    /// Every bar of this symbol through the current timestamp. Never includes the future.
    pub fn history(&self, symbol: SymbolId) -> &[Bar] {
        self.panel.history_through(symbol, self.t)
    }
    /// The current timestamp on the panel's calendar.
    pub fn time(&self) -> u32 {
        self.panel.times()[self.t]
    }

    pub fn position(&self, symbol: SymbolId) -> Position {
        self.portfolio.position(symbol)
    }
    pub fn cash(&self) -> f64 {
        self.portfolio.cash()
    }
    /// Mark-to-market equity across every position plus cash.
    pub fn equity(&self) -> f64 {
        self.portfolio.equity(&self.panel.marks(self.t))
    }

    /// The indicator's value for `symbol` on its most recent bar at or before now (`None` during
    /// warm-up, or before the symbol has any bars).
    pub fn indicator<I: Indicator>(&self, symbol: SymbolId, ind: I) -> Option<f64> {
        let i = self.panel.cursor(symbol, self.t)?;
        self.feats.value(symbol, &ind, self.panel.series(symbol), i)
    }

    /// The indicator's value one bar earlier, for cross detection.
    pub fn indicator_prev<I: Indicator>(&self, symbol: SymbolId, ind: I) -> Option<f64> {
        let i = self.panel.cursor(symbol, self.t)?.checked_sub(1)?;
        self.feats.value(symbol, &ind, self.panel.series(symbol), i)
    }

    pub fn sma(&self, symbol: SymbolId, period: usize) -> Option<f64> {
        self.indicator(symbol, Sma { period })
    }
    pub fn rsi(&self, symbol: SymbolId, period: usize) -> Option<f64> {
        self.indicator(symbol, Rsi { period })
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

/// Buys with whatever cash is on hand and never sells — the benchmark a strategy has to beat, and
/// the only one that is honest about a funding schedule: fresh contributions get deployed as they
/// arrive rather than sitting in cash.
///
/// Sizing carries a small `buffer` because an order priced off this bar's close fills at the
/// *next* bar's open, which may gap up, and commission is charged on top. Without it a
/// fully-invested order could overdraw the account into an implicit margin loan. Whatever the
/// buffer leaves behind is simply bought on the following bar, so the drag decays geometrically
/// instead of persisting.
pub struct BuyHold {
    pub symbol: SymbolId,
    /// Fraction of the order's notional held back against a gap-up and commission.
    pub buffer: f64,
    /// Don't bother ordering below this cash value, so rounding dust doesn't trade forever.
    pub min_notional: f64,
}

impl BuyHold {
    pub fn new(symbol: SymbolId) -> Self {
        Self {
            symbol,
            buffer: 0.02,
            min_notional: 1.0,
        }
    }
}

impl Strategy for BuyHold {
    fn on_bar(&mut self, ctx: &Ctx<'_>) -> Vec<Order> {
        let Some(bar) = ctx.bar(self.symbol) else {
            return vec![];
        };
        let cash = ctx.cash();
        if cash < self.min_notional || bar.close <= 0.0 {
            return vec![];
        }
        vec![Order::buy(
            self.symbol,
            cash / (bar.close * (1.0 + self.buffer)),
        )]
    }
}

/// Built-in fast/slow SMA crossover on one symbol: go long one unit on an up-cross, flatten on a
/// down-cross.
pub struct SmaCross {
    pub symbol: SymbolId,
    pub fast: usize,
    pub slow: usize,
    pub qty: f64,
}

impl SmaCross {
    pub fn new(symbol: SymbolId, fast: usize, slow: usize) -> Self {
        Self {
            symbol,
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
        let s = self.symbol;
        let (Some(fast), Some(slow)) = (ctx.sma(s, self.fast), ctx.sma(s, self.slow)) else {
            return vec![];
        };
        let (Some(prev_fast), Some(prev_slow)) = (
            ctx.indicator_prev(s, Sma { period: self.fast }),
            ctx.indicator_prev(s, Sma { period: self.slow }),
        ) else {
            return vec![];
        };
        let crossed_up = prev_fast <= prev_slow && fast > slow;
        let crossed_down = prev_fast >= prev_slow && fast < slow;

        if crossed_up && ctx.position(s).is_flat() {
            vec![Order::buy(s, self.qty)]
        } else if crossed_down && ctx.position(s).is_long() {
            vec![Order::sell(s, ctx.position(s).qty.abs())]
        } else {
            vec![]
        }
    }
}
