//! Order matching: resting orders resolved against each bar into fills.
//!
//! Decisions are made on a bar's close and orders rest until the *next* bar, so
//! a market order fills at the next bar's open — never with look-ahead. Limit /
//! stop / stop-limit / trailing-stop matching (over the bar's OHLC) is added in
//! the next increment; for now only [`OrderKind::Market`] fills.

use crate::commission::{Commission, Slippage};
use crate::model::{Bar, Fill, Order, OrderKind};

/// Resolves an order against a bar, producing a fill if it executes on that bar.
pub trait ExecutionModel {
    fn fill(&self, order: &Order, bar: &Bar) -> Option<Fill>;
}

/// The simulated cost model: commission + slippage on top of the matched price.
#[derive(Debug, Clone, Copy, Default)]
pub struct SimExecution {
    pub commission: Commission,
    pub slippage: Slippage,
}

impl SimExecution {
    pub fn new(commission: Commission, slippage: Slippage) -> Self {
        Self {
            commission,
            slippage,
        }
    }

    fn fill_at(&self, order: &Order, time: u32, raw_price: f64) -> Fill {
        let price = self.slippage.apply(order.side, raw_price);
        let commission = self.commission.charge(order.qty, price);
        Fill {
            time,
            side: order.side,
            qty: order.qty,
            price,
            commission,
        }
    }
}

impl ExecutionModel for SimExecution {
    fn fill(&self, order: &Order, bar: &Bar) -> Option<Fill> {
        match order.kind {
            OrderKind::Market => Some(self.fill_at(order, bar.time, bar.open)),
            // Trigger-based orders are matched against OHLC in the next increment.
            OrderKind::Limit { .. }
            | OrderKind::Stop { .. }
            | OrderKind::StopLimit { .. }
            | OrderKind::TrailingStop { .. } => None,
        }
    }
}
