//! Cash + a single signed position + realized PnL and closed-trade recording.

use crate::model::{Fill, Position, Side, Trade};

/// A trading account. The backtest uses [`Portfolio`]; a future live broker can
/// implement the same trait so the engine loop is unchanged.
pub trait Account {
    fn cash(&self) -> f64;
    fn position(&self) -> Position;
    /// Mark-to-market equity with the instrument at `price`.
    fn equity(&self, price: f64) -> f64;
}

/// In-memory simulated account: cash, one signed position, realized PnL, closed trades.
#[derive(Debug, Clone)]
pub struct Portfolio {
    cash: f64,
    position: Position,
    /// Time the current open position was established (for trade records).
    entry_time: u32,
    realized: f64,
    trades: Vec<Trade>,
}

impl Portfolio {
    pub fn new(starting_cash: f64) -> Self {
        Self {
            cash: starting_cash,
            position: Position::default(),
            entry_time: 0,
            realized: 0.0,
            trades: Vec::new(),
        }
    }

    pub fn trades(&self) -> &[Trade] {
        &self.trades
    }

    pub fn realized(&self) -> f64 {
        self.realized
    }

    /// Applies a fill to cash and position, recording a [`Trade`] whenever the position is
    /// reduced, closed, or flipped through zero.
    pub fn apply(&mut self, fill: &Fill) {
        let delta = fill.side.sign() * fill.qty; // signed change to the position
        // A buy spends cash; a sell adds cash. Commission always costs.
        self.cash -= delta * fill.price;
        self.cash -= fill.commission;

        let old = self.position.qty;
        let avg = self.position.avg_price;

        // Opening from flat.
        if old == 0.0 {
            self.position = Position {
                qty: delta,
                avg_price: fill.price,
            };
            self.entry_time = fill.time;
            return;
        }

        // Increasing in the same direction: weighted-average the entry.
        if old.signum() == delta.signum() {
            let new_qty = old + delta;
            self.position.avg_price = (avg * old.abs() + fill.price * fill.qty) / new_qty.abs();
            self.position.qty = new_qty;
            return;
        }

        // Opposite direction: reduce / close / flip. Record the closed portion.
        let side = if old > 0.0 { Side::Long } else { Side::Short };
        let closed = old.abs().min(fill.qty);
        let pnl = side.sign() * (fill.price - avg) * closed - fill.commission;
        let return_pct = side.sign() * (fill.price - avg) / avg;
        self.realized += pnl;
        self.trades.push(Trade {
            entry_time: self.entry_time,
            exit_time: fill.time,
            side,
            qty: closed,
            entry_price: avg,
            exit_price: fill.price,
            commission: fill.commission,
            pnl,
            return_pct,
        });

        let new_qty = old + delta;
        if new_qty == 0.0 {
            self.position = Position::default();
        } else if new_qty.signum() == old.signum() {
            // Partial reduce: same side remains, average entry unchanged.
            self.position.qty = new_qty;
        } else {
            // Flipped through zero: the remainder opens a fresh position at the fill price.
            self.position = Position {
                qty: new_qty,
                avg_price: fill.price,
            };
            self.entry_time = fill.time;
        }
    }
}

impl Account for Portfolio {
    fn cash(&self) -> f64 {
        self.cash
    }
    fn position(&self) -> Position {
        self.position
    }
    fn equity(&self, price: f64) -> f64 {
        self.cash + self.position.qty * price
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(time: u32, side: Side, qty: f64, price: f64) -> Fill {
        Fill {
            time,
            side,
            qty,
            price,
            commission: 0.0,
        }
    }

    #[test]
    fn long_round_trip_pnl() {
        let mut pf = Portfolio::new(1_000.0);
        pf.apply(&fill(1, Side::Long, 10.0, 100.0)); // buy 10 @ 100
        assert_eq!(pf.cash(), 0.0);
        assert!(pf.position().is_long());
        pf.apply(&fill(2, Side::Short, 10.0, 110.0)); // sell 10 @ 110
        assert_eq!(pf.cash(), 1_100.0);
        assert!(pf.position().is_flat());
        assert_eq!(pf.trades().len(), 1);
        assert!((pf.trades()[0].pnl - 100.0).abs() < 1e-9);
        assert!((pf.trades()[0].return_pct - 0.1).abs() < 1e-9);
    }

    #[test]
    fn short_round_trip_pnl() {
        let mut pf = Portfolio::new(1_000.0);
        pf.apply(&fill(1, Side::Short, 10.0, 100.0)); // short 10 @ 100
        assert!(pf.position().is_short());
        pf.apply(&fill(2, Side::Long, 10.0, 90.0)); // cover 10 @ 90 -> +100
        assert!(pf.position().is_flat());
        assert_eq!(pf.trades().len(), 1);
        assert!((pf.trades()[0].pnl - 100.0).abs() < 1e-9);
    }

    #[test]
    fn flip_through_zero_records_close_and_opens_remainder() {
        let mut pf = Portfolio::new(10_000.0);
        pf.apply(&fill(1, Side::Long, 10.0, 100.0)); // +10 long
        pf.apply(&fill(2, Side::Short, 15.0, 105.0)); // sell 15: close 10, open 5 short
        assert_eq!(pf.trades().len(), 1);
        assert!((pf.trades()[0].pnl - 50.0).abs() < 1e-9); // (105-100)*10
        assert!(pf.position().is_short());
        assert!((pf.position().qty + 5.0).abs() < 1e-9);
        assert!((pf.position().avg_price - 105.0).abs() < 1e-9);
    }
}
