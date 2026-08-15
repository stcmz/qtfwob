//! Core engine value types: sides, orders, fills, positions, trades.

pub use mdfwob_core::analysis::Bar;

pub use crate::universe::SymbolId;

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

/// How an order's quantity is decided.
///
/// The distinction is *when* the number of shares is known. `Shares` is fixed when the strategy
/// writes the order, off the current bar's close — but the order fills at the next bar's open, so
/// a gap makes the cash it consumes an estimate. `TargetValue` defers both the direction and the
/// quantity to the fill itself, which is the only way to spend an exact amount of cash.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Size {
    /// Exactly this many shares, in `side`'s direction.
    Shares { side: Side, qty: f64 },
    /// Trade this much *cash value* in `side`'s direction, sized at the fill price.
    ///
    /// "Spend $X", not "end up owning $X". The direction is fixed by the strategy, so this can
    /// never reverse into a trade it did not intend.
    Notional { side: Side, value: f64 },
    /// Trade whatever it takes to leave the position worth this much (signed; negative targets a
    /// short). Resolved against the actual fill price.
    ///
    /// The target is computed a bar before it is filled, so the position's value has moved in the
    /// meantime — which means **the direction can flip**. Targeting "everything I have" and then
    /// gapping up resolves to a sell, because the position already exceeds the stale target. That
    /// is correct for a periodic rebalance, where the drift being corrected is the point, and
    /// wrong for deploying cash. Use [`Size::Notional`] for the latter.
    TargetValue(f64),
}

impl Size {
    /// The direction, when it is known before the fill.
    ///
    /// `None` for a value target, whose sign depends on the position it lands against — which is
    /// why a value target is only ever a market order.
    pub fn side(self) -> Option<Side> {
        match self {
            Self::Shares { side, .. } | Self::Notional { side, .. } => Some(side),
            Self::TargetValue(_) => None,
        }
    }
}

/// An order submitted by a strategy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Order {
    /// Which symbol this order is for, as an index into the panel.
    pub symbol: SymbolId,
    pub size: Size,
    pub kind: OrderKind,
}

impl Order {
    fn shares(symbol: SymbolId, side: Side, qty: f64, kind: OrderKind) -> Self {
        Self {
            symbol,
            size: Size::Shares { side, qty },
            kind,
        }
    }
    pub fn market(symbol: SymbolId, side: Side, qty: f64) -> Self {
        Self::shares(symbol, side, qty, OrderKind::Market)
    }
    pub fn buy(symbol: SymbolId, qty: f64) -> Self {
        Self::market(symbol, Side::Long, qty)
    }
    pub fn sell(symbol: SymbolId, qty: f64) -> Self {
        Self::market(symbol, Side::Short, qty)
    }

    /// Spend `value` of cash buying this symbol, sized by the engine at the fill price.
    ///
    /// The engine caps it at the cash actually available, so "buy everything I have" is safe to
    /// write literally and needs no safety margin against an overnight gap.
    pub fn buy_notional(symbol: SymbolId, value: f64) -> Self {
        Self::notional(symbol, Side::Long, value)
    }
    /// Sell `value` worth of this symbol, sized by the engine at the fill price.
    pub fn sell_notional(symbol: SymbolId, value: f64) -> Self {
        Self::notional(symbol, Side::Short, value)
    }
    pub fn notional(symbol: SymbolId, side: Side, value: f64) -> Self {
        Self {
            symbol,
            size: Size::Notional { side, value },
            kind: OrderKind::Market,
        }
    }

    /// Trade into a position worth `value`, sized by the engine at the fill price.
    ///
    /// Always a market order: a trigger kind needs a direction to test the bar against, and this
    /// order's direction is not known until it meets the position. Keeping that combination
    /// unconstructable is why the trigger paths can assume a side exists.
    pub fn target_value(symbol: SymbolId, value: f64) -> Self {
        Self {
            symbol,
            size: Size::TargetValue(value),
            kind: OrderKind::Market,
        }
    }

    pub fn limit(symbol: SymbolId, side: Side, qty: f64, limit: f64) -> Self {
        Self::shares(symbol, side, qty, OrderKind::Limit { limit })
    }
    pub fn stop(symbol: SymbolId, side: Side, qty: f64, stop: f64) -> Self {
        Self::shares(symbol, side, qty, OrderKind::Stop { stop })
    }
    pub fn stop_limit(symbol: SymbolId, side: Side, qty: f64, stop: f64, limit: f64) -> Self {
        Self::shares(symbol, side, qty, OrderKind::StopLimit { stop, limit })
    }
    pub fn trailing_stop(symbol: SymbolId, side: Side, qty: f64, offset: f64) -> Self {
        Self::shares(symbol, side, qty, OrderKind::TrailingStop { offset })
    }
}

/// A completed fill against an order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fill {
    pub symbol: SymbolId,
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
    pub symbol: SymbolId,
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
