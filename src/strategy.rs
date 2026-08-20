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

    /// How many bars into the run this is, counting from zero.
    ///
    /// Safe to expose: it says where the run has *reached*, not how long the run is. The panel's
    /// total length stays private, so a strategy still cannot tell whether it is near the end —
    /// which is the knowledge that would let it cheat.
    pub fn index(&self) -> usize {
        self.t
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

    /// A signal's value on this symbol's most recent bar at or before now.
    ///
    /// Cached over the symbol's full series and indexed by bar, exactly like `indicator`. A weight
    /// strategy that instead called `signal.compute(ctx.history(s))` each rebalance would recompute
    /// the whole column every time — quadratic in the run length, and the reason this exists.
    pub fn signal(&self, symbol: SymbolId, sig: &dyn crate::signal::Signal) -> Option<f64> {
        let i = self.panel.cursor(symbol, self.t)?;
        self.feats
            .signal_value(symbol, sig, self.panel.series(symbol), i)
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

/// Holds one symbol with the whole account, and never sells — the benchmark a strategy has to
/// beat, and the only one honest about a funding schedule: fresh contributions get deployed as
/// they arrive rather than sitting in cash.
///
/// Expressed as a *notional* buy of the cash on hand, so the engine sizes it at the fill price and
/// caps it at the cash that actually exists. An order sized from the current close against a
/// next-bar fill would need a safety buffer to survive a gap; here there is nothing to leave over.
///
/// Deliberately not a value target of `equity()`. That target is computed a bar before it fills,
/// so an overnight gap up leaves the position already worth more than it — and the order resolves
/// to a *sell*. Buy-and-hold would quietly liquidate every overnight gain and buy it back, which
/// cost 0.5% of a decade of AAPL before a regression test caught it.
pub struct BuyHold {
    pub symbol: SymbolId,
}

impl BuyHold {
    pub fn new(symbol: SymbolId) -> Self {
        Self { symbol }
    }
}

impl Strategy for BuyHold {
    fn on_bar(&mut self, ctx: &Ctx<'_>) -> Vec<Order> {
        // No bar means no fill is possible next bar either, so don't bother resting an order.
        if ctx.bar(self.symbol).is_none() {
            return vec![];
        }
        // "Spend everything I have." Once fully invested the remaining cash buys less than one
        // share, the order resolves to nothing, and the engine drops it.
        vec![Order::buy_notional(self.symbol, ctx.cash())]
    }
}

/// Built-in fast/slow SMA crossover on one symbol: commit cash on an up-cross, flatten on a
/// down-cross.
///
/// Sizes entries as a *notional* fraction of cash rather than a fixed share count. A fixed count is
/// what makes a crossover sweep meaningless: one share against a six-figure account leaves it 99.9%
/// cash, so every parameter pair scores a fraction of a percent and the ranking measures rounding
/// rather than the rule. What a timing rule is worth only shows up when it is actually invested.
pub struct SmaCross {
    pub symbol: SymbolId,
    pub fast: usize,
    pub slow: usize,
    /// Fraction of available cash to commit on an up-cross. 1.0 = fully invested.
    pub allocation: f64,
}

impl SmaCross {
    pub fn new(symbol: SymbolId, fast: usize, slow: usize) -> Self {
        Self {
            symbol,
            fast,
            slow,
            allocation: 1.0,
        }
    }

    /// Commit only this fraction of cash on entry.
    pub fn with_allocation(mut self, allocation: f64) -> Self {
        self.allocation = allocation;
        self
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
            // Notional, not a value target: the size is decided at the fill, so an overnight gap
            // cannot leave the order over-spent, and it can never reverse into a sell.
            vec![Order::buy_notional(s, ctx.cash() * self.allocation)]
        } else if crossed_down && ctx.position(s).is_long() {
            vec![Order::sell(s, ctx.position(s).qty.abs())]
        } else {
            vec![]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commission::{Commission, Slippage};
    use crate::engine::Backtest;
    use crate::execution::SimExecution;

    /// Down, then up, then down: the fast average crosses up mid-rally and back down in the
    /// decline, so the run contains one complete round trip.
    fn round_trip_panel() -> Panel {
        let prices = [
            20.0, 18.0, 16.0, 14.0, 12.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 18.0, 16.0, 14.0,
            12.0, 10.0,
        ];
        let bars = prices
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
            .collect();
        Panel::from_series(vec!["TEST".into()], vec![bars]).unwrap()
    }

    /// The lowest cash balance the run ever held — how deeply it was actually invested.
    fn low_water_cash(strategy: SmaCross) -> f64 {
        let exec = SimExecution::new(Commission::None, Slippage::None);
        let report = Backtest::new(10_000.0, exec)
            .run(&round_trip_panel(), &mut { strategy })
            .unwrap();
        report
            .equity
            .iter()
            .map(|point| point.cash)
            .fold(f64::INFINITY, f64::min)
    }

    /// The point of the notional sizing: an entry commits the account, not one token share. A
    /// fixed share count leaves a six-figure account 99.9% in cash, which is what made crossover
    /// sweeps rank rounding error instead of the rule.
    #[test]
    fn an_entry_commits_the_account_rather_than_a_single_share() {
        let cash = low_water_cash(SmaCross::new(0, 2, 3));
        assert!(
            cash < 1_000.0,
            "expected to be nearly fully invested, but cash never fell below {cash:.2}"
        );
    }

    #[test]
    fn allocation_scales_how_much_of_the_cash_is_committed() {
        let cash = low_water_cash(SmaCross::new(0, 2, 3).with_allocation(0.25));
        assert!(
            (7_000.0..=8_000.0).contains(&cash),
            "a quarter-allocation should leave about three quarters uninvested, got {cash:.2}"
        );
    }
}
