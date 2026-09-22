//! Cash, one signed position per symbol, realized PnL, and closed-trade recording.

use crate::model::{Fill, Position, Side, SymbolId, Trade};

/// A trading account. The backtest uses [`Portfolio`]; a future live broker can implement the same
/// trait so the engine loop is unchanged.
pub trait Account {
    fn cash(&self) -> f64;
    fn position(&self, symbol: SymbolId) -> Position;
    /// Mark-to-market equity given each symbol's latest mark (`None` = never traded).
    fn equity(&self, marks: &[Option<f64>]) -> f64;
}

/// Per-symbol bookkeeping for the currently open position.
#[derive(Debug, Clone, Copy, Default)]
struct Open {
    position: Position,
    /// When the open position was established, for the trade record.
    entry_time: u32,
    /// Commission paid to *open* the position still held. Apportioned on close, since a trade's
    /// cost is the round trip: charging only the exit fill understates it by half.
    entry_commission: f64,
}

/// In-memory simulated account.
#[derive(Debug, Clone)]
pub struct Portfolio {
    cash: f64,
    open: Vec<Open>,
    realized: f64,
    trades: Vec<Trade>,
    /// Sum of |notional| traded, for turnover.
    traded_notional: f64,
    /// Executions applied. A position opened and never closed still had a fill, which is why this
    /// is counted apart from the closed-trade list — reporting only closed trades makes a fully
    /// invested buy-and-hold look as though it never traded at all.
    fills: usize,
    /// Total deposited (positive) net of withdrawals.
    contributed: f64,
}

impl Portfolio {
    pub fn new(starting_cash: f64, symbols: usize) -> Self {
        Self {
            cash: starting_cash,
            open: vec![Open::default(); symbols],
            realized: 0.0,
            trades: Vec::new(),
            traded_notional: 0.0,
            fills: 0,
            contributed: starting_cash,
        }
    }

    /// How many executions were applied, opened-and-still-held ones included.
    pub fn fills(&self) -> usize {
        self.fills
    }

    pub fn trades(&self) -> &[Trade] {
        &self.trades
    }
    pub fn realized(&self) -> f64 {
        self.realized
    }
    pub fn traded_notional(&self) -> f64 {
        self.traded_notional
    }
    pub fn contributed(&self) -> f64 {
        self.contributed
    }

    /// Adds cash. Used by a funding schedule; tracked separately so return measures the strategy
    /// rather than the deposits.
    pub fn deposit(&mut self, amount: f64) {
        self.cash += amount;
        self.contributed += amount;
    }

    /// Removes cash, saturating at the available balance.
    pub fn withdraw(&mut self, amount: f64) -> f64 {
        let taken = amount.min(self.cash).max(0.0);
        self.cash -= taken;
        self.contributed -= taken;
        taken
    }

    /// Applies a fill to cash and the symbol's position, recording a [`Trade`] whenever the
    /// position is reduced, closed, or flipped through zero.
    pub fn apply(&mut self, fill: &Fill) {
        let delta = fill.side.sign() * fill.qty; // signed change to the position
        // A buy spends cash; a sell adds cash. Commission always costs.
        self.cash -= delta * fill.price;
        self.cash -= fill.commission;
        self.traded_notional += fill.qty * fill.price;
        self.fills += 1;

        let slot = &mut self.open[fill.symbol as usize];
        let old = slot.position.qty;
        let avg = slot.position.avg_price;

        // Opening from flat.
        if old == 0.0 {
            slot.position = Position {
                qty: delta,
                avg_price: fill.price,
            };
            slot.entry_time = fill.time;
            slot.entry_commission = fill.commission;
            return;
        }

        // Increasing in the same direction: weighted-average the entry, accumulate the cost.
        if old.signum() == delta.signum() {
            let new_qty = old + delta;
            slot.position.avg_price = (avg * old.abs() + fill.price * fill.qty) / new_qty.abs();
            slot.position.qty = new_qty;
            slot.entry_commission += fill.commission;
            return;
        }

        // Opposite direction: reduce / close / flip. Record the closed portion.
        let side = if old > 0.0 { Side::Long } else { Side::Short };
        let closed = old.abs().min(fill.qty);
        // Charge the share of the opening commission attributable to the closed quantity, plus
        // this fill's own. A round trip should show its full cost, not half of it.
        let entry_share = slot.entry_commission * (closed / old.abs());
        let commission = entry_share + fill.commission;
        let gross = side.sign() * (fill.price - avg) * closed;
        let pnl = gross - commission;
        let return_pct = side.sign() * (fill.price - avg) / avg;
        self.realized += pnl;
        self.trades.push(Trade {
            symbol: fill.symbol,
            entry_time: slot.entry_time,
            exit_time: fill.time,
            side,
            qty: closed,
            entry_price: avg,
            exit_price: fill.price,
            commission,
            pnl,
            return_pct,
        });
        slot.entry_commission -= entry_share;

        let new_qty = old + delta;
        if new_qty == 0.0 {
            *slot = Open::default();
        } else if new_qty.signum() == old.signum() {
            // Partial reduce: same side remains, average entry unchanged.
            slot.position.qty = new_qty;
        } else {
            // Flipped through zero: the remainder opens a fresh position at the fill price.
            slot.position = Position {
                qty: new_qty,
                avg_price: fill.price,
            };
            slot.entry_time = fill.time;
            slot.entry_commission = 0.0;
        }
    }

    /// Total absolute market value of open positions.
    pub fn gross_exposure(&self, marks: &[Option<f64>]) -> f64 {
        self.open
            .iter()
            .zip(marks)
            .filter_map(|(open, mark)| Some((open.position.qty * (*mark)?).abs()))
            .sum()
    }

    /// Signed sum of position quantities, kept for the equity artifact.
    pub fn net_qty(&self) -> f64 {
        self.open.iter().map(|open| open.position.qty).sum()
    }
}

impl Account for Portfolio {
    fn cash(&self) -> f64 {
        self.cash
    }
    fn position(&self, symbol: SymbolId) -> Position {
        self.open[symbol as usize].position
    }
    /// A position whose symbol has no mark yet contributes nothing — it cannot have one, since a
    /// position can only be opened against a bar that had a price.
    fn equity(&self, marks: &[Option<f64>]) -> f64 {
        self.cash
            + self
                .open
                .iter()
                .zip(marks)
                .filter_map(|(open, mark)| Some(open.position.qty * (*mark)?))
                .sum::<f64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(time: u32, side: Side, qty: f64, price: f64) -> Fill {
        Fill {
            symbol: 0,
            time,
            side,
            qty,
            price,
            commission: 0.0,
            tag: None,
        }
    }

    fn fill_on(symbol: SymbolId, time: u32, side: Side, qty: f64, price: f64) -> Fill {
        Fill {
            symbol,
            ..fill(time, side, qty, price)
        }
    }

    #[test]
    fn long_round_trip_pnl() {
        let mut pf = Portfolio::new(1_000.0, 1);
        pf.apply(&fill(1, Side::Long, 10.0, 100.0)); // buy 10 @ 100
        assert_eq!(pf.cash(), 0.0);
        assert!(pf.position(0).is_long());
        pf.apply(&fill(2, Side::Short, 10.0, 110.0)); // sell 10 @ 110
        assert_eq!(pf.cash(), 1_100.0);
        assert!(pf.position(0).is_flat());
        assert_eq!(pf.trades().len(), 1);
        assert!((pf.trades()[0].pnl - 100.0).abs() < 1e-9);
        assert!((pf.trades()[0].return_pct - 0.1).abs() < 1e-9);
    }

    #[test]
    fn short_round_trip_pnl() {
        let mut pf = Portfolio::new(1_000.0, 1);
        pf.apply(&fill(1, Side::Short, 10.0, 100.0));
        assert!(pf.position(0).is_short());
        pf.apply(&fill(2, Side::Long, 10.0, 90.0)); // cover -> +100
        assert!(pf.position(0).is_flat());
        assert_eq!(pf.trades().len(), 1);
        assert!((pf.trades()[0].pnl - 100.0).abs() < 1e-9);
    }

    #[test]
    fn flip_through_zero_records_close_and_opens_remainder() {
        let mut pf = Portfolio::new(10_000.0, 1);
        pf.apply(&fill(1, Side::Long, 10.0, 100.0));
        pf.apply(&fill(2, Side::Short, 15.0, 105.0)); // close 10, open 5 short
        assert_eq!(pf.trades().len(), 1);
        assert!((pf.trades()[0].pnl - 50.0).abs() < 1e-9);
        assert!(pf.position(0).is_short());
        assert!((pf.position(0).qty + 5.0).abs() < 1e-9);
        assert!((pf.position(0).avg_price - 105.0).abs() < 1e-9);
    }

    #[test]
    fn positions_are_tracked_per_symbol() {
        let mut pf = Portfolio::new(10_000.0, 3);
        pf.apply(&fill_on(0, 1, Side::Long, 10.0, 100.0));
        pf.apply(&fill_on(2, 1, Side::Short, 5.0, 50.0));
        assert!(pf.position(0).is_long());
        assert!(pf.position(1).is_flat(), "untouched symbol stays flat");
        assert!(pf.position(2).is_short());
        // 10000 - 1000 + 250
        assert!((pf.cash() - 9_250.0).abs() < 1e-9);
        assert!((pf.equity(&[Some(100.0), None, Some(50.0)]) - 10_000.0).abs() < 1e-9);
    }

    #[test]
    fn a_symbol_without_a_mark_contributes_nothing_to_equity() {
        let mut pf = Portfolio::new(1_000.0, 2);
        pf.apply(&fill_on(0, 1, Side::Long, 5.0, 100.0));
        // Symbol 1 was never traded, so its missing mark must not poison the total.
        assert!((pf.equity(&[Some(100.0), None]) - 1_000.0).abs() < 1e-9);
    }

    /// A round trip costs commission twice; charging only the exit understates it.
    #[test]
    fn a_trade_carries_both_legs_of_commission() {
        let mut pf = Portfolio::new(10_000.0, 1);
        let mut entry = fill(1, Side::Long, 10.0, 100.0);
        entry.commission = 5.0;
        let mut exit = fill(2, Side::Short, 10.0, 110.0);
        exit.commission = 7.0;
        pf.apply(&entry);
        pf.apply(&exit);

        let trade = &pf.trades()[0];
        assert!((trade.commission - 12.0).abs() < 1e-9, "5 in + 7 out");
        assert!((trade.pnl - 88.0).abs() < 1e-9, "gross 100 less 12");
        // The trade's PnL must reconcile with the cash actually moved.
        assert!((pf.cash() - 10_088.0).abs() < 1e-9);
    }

    /// Closing half the position should carry half the opening cost, not all of it.
    #[test]
    fn a_partial_close_carries_a_proportional_share_of_entry_cost() {
        let mut pf = Portfolio::new(10_000.0, 1);
        let mut entry = fill(1, Side::Long, 10.0, 100.0);
        entry.commission = 10.0;
        pf.apply(&entry);
        pf.apply(&fill(2, Side::Short, 4.0, 110.0)); // close 4 of 10, no exit commission
        assert!((pf.trades()[0].commission - 4.0).abs() < 1e-9, "4/10 of 10");

        pf.apply(&fill(3, Side::Short, 6.0, 120.0)); // close the rest
        assert!(
            (pf.trades()[1].commission - 6.0).abs() < 1e-9,
            "the other 6"
        );
    }

    #[test]
    fn deposits_and_withdrawals_track_contributed_capital() {
        let mut pf = Portfolio::new(1_000.0, 1);
        pf.deposit(500.0);
        assert_eq!(pf.cash(), 1_500.0);
        assert_eq!(pf.contributed(), 1_500.0);
        assert_eq!(pf.withdraw(200.0), 200.0);
        assert_eq!(pf.contributed(), 1_300.0);
        // A withdrawal cannot overdraw into an implicit loan.
        assert_eq!(pf.withdraw(10_000.0), 1_300.0);
        assert_eq!(pf.cash(), 0.0);
    }

    /// A buy is an execution even when nothing has been sold. Counting only closed round trips made
    /// a fully invested buy-and-hold report "0 trades", which reads as "never traded".
    #[test]
    fn an_open_position_still_counts_its_fill() {
        let mut p = Portfolio::new(1_000.0, 1);
        assert_eq!(p.fills(), 0);
        p.apply(&fill(1, Side::Long, 10.0, 50.0));
        assert_eq!(p.fills(), 1, "the buy happened");
        assert!(p.trades().is_empty(), "but nothing has closed");

        p.apply(&fill(2, Side::Short, 10.0, 60.0));
        assert_eq!(p.fills(), 2);
        assert_eq!(p.trades().len(), 1, "now the round trip is closed");
    }
}
