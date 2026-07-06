//! Core engine value types: sides, orders, fills, positions, trades.

pub use mdfwob_core::analysis::Bar;

/// Direction of an order or position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Long,
    Short,
}

impl Side {
    /// +1 for long, -1 for short.
    pub fn sign(self) -> f64 {
        match self {
            Side::Long => 1.0,
            Side::Short => -1.0,
        }
    }
}

/// How an order is triggered and priced. Prices are in real quote units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OrderKind {
    /// Fill at the next bar's open.
    Market,
    /// Rest until price reaches `limit` (or better), then fill at the limit.
    Limit { limit: f64 },
    /// Rest until price trades through `stop`, then fill as a market order.
    Stop { stop: f64 },
    /// A stop that, once triggered, becomes a resting limit at `limit`.
    StopLimit { stop: f64, limit: f64 },
    /// A stop whose level trails the best price by `offset` (absolute quote units).
    TrailingStop { offset: f64 },
}

/// An order submitted by a strategy. `qty` is always positive; `side` gives direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Order {
    pub side: Side,
    pub qty: f64,
    pub kind: OrderKind,
}

impl Order {
    pub fn market(side: Side, qty: f64) -> Self {
        Self {
            side,
            qty,
            kind: OrderKind::Market,
        }
    }
    pub fn buy(qty: f64) -> Self {
        Self::market(Side::Long, qty)
    }
    pub fn sell(qty: f64) -> Self {
        Self::market(Side::Short, qty)
    }
    pub fn limit(side: Side, qty: f64, limit: f64) -> Self {
        Self {
            side,
            qty,
            kind: OrderKind::Limit { limit },
        }
    }
    pub fn stop(side: Side, qty: f64, stop: f64) -> Self {
        Self {
            side,
            qty,
            kind: OrderKind::Stop { stop },
        }
    }
    pub fn stop_limit(side: Side, qty: f64, stop: f64, limit: f64) -> Self {
        Self {
            side,
            qty,
            kind: OrderKind::StopLimit { stop, limit },
        }
    }
    pub fn trailing_stop(side: Side, qty: f64, offset: f64) -> Self {
        Self {
            side,
            qty,
            kind: OrderKind::TrailingStop { offset },
        }
    }
}

/// A completed fill against an order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fill {
    pub time: u32,
    pub side: Side,
    pub qty: f64,
    pub price: f64,
    pub commission: f64,
}

/// A signed position in one instrument. Positive = long, negative = short.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Position {
    /// Signed quantity (positive long, negative short, zero flat).
    pub qty: f64,
    /// Average entry price of the open position (0 when flat).
    pub avg_price: f64,
}

impl Position {
    pub fn is_flat(&self) -> bool {
        self.qty == 0.0
    }
    pub fn is_long(&self) -> bool {
        self.qty > 0.0
    }
    pub fn is_short(&self) -> bool {
        self.qty < 0.0
    }
}

/// A closed (or partially closed) trade, emitted when a position is reduced or flipped.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Trade {
    pub entry_time: u32,
    pub exit_time: u32,
    /// Side of the position that was closed.
    pub side: Side,
    pub qty: f64,
    pub entry_price: f64,
    pub exit_price: f64,
    pub commission: f64,
    pub pnl: f64,
    pub return_pct: f64,
}
