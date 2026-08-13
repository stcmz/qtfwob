//! Order matching: resting orders resolved against each bar's OHLC into fills.
//!
//! Decisions are made on a bar's close and orders rest until the *next* bar, so a
//! market order fills at the next bar's open — never with look-ahead. Trigger-based
//! kinds are matched against the bar's OHLC with **conservative** (pessimistic)
//! assumptions, since OHLC alone doesn't reveal the intrabar path:
//!
//! - **Limit** fills at the limit or better; a gap through the limit fills at the
//!   (better) open. Limit fills take no slippage — the price is a guarantee.
//! - **Stop** becomes a market order when price trades through the stop; a gap
//!   through the stop fills at the (worse) open. Market/stop fills take slippage.
//! - **Stop-limit** arms a resting limit once its stop triggers.
//! - **Trailing-stop** trails the best price by `offset`, ratcheting each bar, and
//!   triggers like a stop when breached (checked against the level from prior bars,
//!   then ratcheted).

use crate::commission::{Commission, Slippage};
use crate::model::{Bar, Fill, Order, OrderKind, Side};

/// A resting order plus the per-bar state some kinds need.
#[derive(Debug, Clone)]
pub struct Working {
    pub order: Order,
    /// Trailing-stop level: lazily initialized on the first worked bar, then ratcheted.
    trail: Option<f64>,
    /// Whether a stop / stop-limit's stop has fired (it then behaves as market / limit).
    triggered: bool,
}

impl Working {
    pub fn new(order: Order) -> Self {
        Self {
            order,
            trail: None,
            triggered: false,
        }
    }
}

/// Advances a working order by one bar, producing a fill if it executes.
pub trait ExecutionModel {
    /// Steps `working` against `bar`. Returns `Some(fill)` if it fills; otherwise the order
    /// remains working, with any state updated in place.
    fn step(&self, working: &mut Working, bar: &Bar) -> Option<Fill>;
}

/// The simulated cost model: commission on every fill, slippage on market-type fills.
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

    fn make_fill(&self, order: &Order, time: u32, price: f64, slip: bool) -> Fill {
        let price = if slip {
            self.slippage.apply(order.side, price)
        } else {
            price
        };
        let commission = self.commission.charge(order.qty, price);
        Fill {
            symbol: order.symbol,
            time,
            side: order.side,
            qty: order.qty,
            price,
            commission,
        }
    }

    /// A limit fill if the bar reaches `limit`; fills at the limit or the better open, no slippage.
    fn limit(&self, order: &Order, bar: &Bar, limit: f64) -> Option<Fill> {
        let price = match order.side {
            Side::Long if bar.open <= limit => bar.open,
            Side::Long if bar.low <= limit => limit,
            Side::Short if bar.open >= limit => bar.open,
            Side::Short if bar.high >= limit => limit,
            _ => return None,
        };
        Some(self.make_fill(order, bar.time, price, false))
    }

    /// The gap-aware market price a stop at `stop` would fill at, if it triggers this bar.
    fn stop_trigger(side: Side, bar: &Bar, stop: f64) -> Option<f64> {
        match side {
            // Buy stop: triggers rising through the stop; a gap up fills at the worse open.
            Side::Long if bar.open >= stop => Some(bar.open),
            Side::Long if bar.high >= stop => Some(stop),
            // Sell stop: triggers falling through the stop; a gap down fills at the worse open.
            Side::Short if bar.open <= stop => Some(bar.open),
            Side::Short if bar.low <= stop => Some(stop),
            _ => None,
        }
    }
}

impl ExecutionModel for SimExecution {
    fn step(&self, w: &mut Working, bar: &Bar) -> Option<Fill> {
        match w.order.kind {
            OrderKind::Market => Some(self.make_fill(&w.order, bar.time, bar.open, true)),

            OrderKind::Limit { limit } => self.limit(&w.order, bar, limit),

            OrderKind::Stop { stop } => Self::stop_trigger(w.order.side, bar, stop)
                .map(|price| self.make_fill(&w.order, bar.time, price, true)),

            OrderKind::StopLimit { stop, limit } => {
                if !w.triggered {
                    // The stop must fire before the limit is armed; bail while it hasn't.
                    Self::stop_trigger(w.order.side, bar, stop)?;
                    w.triggered = true;
                }
                // Armed: behave as a resting limit from this bar onward.
                self.limit(&w.order, bar, limit)
            }

            OrderKind::TrailingStop { offset } => {
                let side = w.order.side;
                // Initialize the trail from the first worked bar's open.
                let trail = *w.trail.get_or_insert(match side {
                    Side::Short => bar.open - offset, // sell trailing stop (protects a long)
                    Side::Long => bar.open + offset,  // buy trailing stop (protects a short)
                });
                // Check the trigger against the level established by prior bars.
                let hit = match side {
                    Side::Short if bar.low <= trail => Some(bar.open.min(trail)),
                    Side::Long if bar.high >= trail => Some(bar.open.max(trail)),
                    _ => None,
                };
                if let Some(price) = hit {
                    return Some(self.make_fill(&w.order, bar.time, price, true));
                }
                // Not hit: ratchet the trail toward price for the next bar.
                w.trail = Some(match side {
                    Side::Short => trail.max(bar.high - offset),
                    Side::Long => trail.min(bar.low + offset),
                });
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commission::{Commission, Slippage};

    fn bar(open: f64, high: f64, low: f64, close: f64) -> Bar {
        Bar {
            time: 1,
            open,
            high,
            low,
            close,
            volume: 0,
            vwap: close,
            trades: 0,
        }
    }

    fn exec() -> SimExecution {
        SimExecution::new(Commission::None, Slippage::None)
    }

    fn step_once(order: Order, b: &Bar) -> Option<Fill> {
        exec().step(&mut Working::new(order), b)
    }

    #[test]
    fn market_fills_at_open() {
        assert_eq!(
            step_once(Order::buy(0, 1.0), &bar(10.0, 11.0, 9.0, 10.5))
                .unwrap()
                .price,
            10.0
        );
    }

    #[test]
    fn buy_limit_fills_at_limit_or_better_else_none() {
        // Open above the limit, low reaches it -> fill at the limit.
        assert_eq!(
            step_once(
                Order::limit(0, Side::Long, 1.0, 9.5),
                &bar(10.0, 10.5, 9.0, 9.8)
            )
            .unwrap()
            .price,
            9.5
        );
        // Open already below the limit -> fill at the better open.
        assert_eq!(
            step_once(
                Order::limit(0, Side::Long, 1.0, 9.5),
                &bar(9.0, 9.5, 8.5, 9.2)
            )
            .unwrap()
            .price,
            9.0
        );
        // Never reaches the limit -> no fill.
        assert!(
            step_once(
                Order::limit(0, Side::Long, 1.0, 9.5),
                &bar(10.0, 10.5, 9.6, 10.2)
            )
            .is_none()
        );
    }

    #[test]
    fn sell_limit_fills_when_price_rises_to_it() {
        assert_eq!(
            step_once(
                Order::limit(0, Side::Short, 1.0, 10.5),
                &bar(10.0, 11.0, 9.8, 10.2)
            )
            .unwrap()
            .price,
            10.5
        );
        assert!(
            step_once(
                Order::limit(0, Side::Short, 1.0, 10.5),
                &bar(10.0, 10.3, 9.8, 10.1)
            )
            .is_none()
        );
    }

    #[test]
    fn buy_stop_triggers_intrabar_and_on_gaps() {
        // Intrabar: high reaches the stop -> fill at the stop.
        assert_eq!(
            step_once(
                Order::stop(0, Side::Long, 1.0, 10.5),
                &bar(10.0, 11.0, 9.8, 10.7)
            )
            .unwrap()
            .price,
            10.5
        );
        // Gap up through the stop -> fill at the worse open.
        assert_eq!(
            step_once(
                Order::stop(0, Side::Long, 1.0, 10.5),
                &bar(11.0, 11.5, 10.8, 11.2)
            )
            .unwrap()
            .price,
            11.0
        );
        assert!(
            step_once(
                Order::stop(0, Side::Long, 1.0, 10.5),
                &bar(10.0, 10.3, 9.8, 10.1)
            )
            .is_none()
        );
    }

    #[test]
    fn sell_stop_triggers_intrabar_and_on_gaps() {
        assert_eq!(
            step_once(
                Order::stop(0, Side::Short, 1.0, 9.5),
                &bar(10.0, 10.2, 9.0, 9.3)
            )
            .unwrap()
            .price,
            9.5
        );
        // Gap down through the stop -> fill at the worse open.
        assert_eq!(
            step_once(
                Order::stop(0, Side::Short, 1.0, 9.5),
                &bar(9.0, 9.4, 8.5, 8.8)
            )
            .unwrap()
            .price,
            9.0
        );
    }

    #[test]
    fn stop_limit_arms_then_fills_on_a_later_bar() {
        let mut w = Working::new(Order::stop_limit(0, Side::Long, 1.0, 10.5, 10.55));
        // Bar 1 gaps up through the stop (arms) but stays above the limit -> no fill yet.
        assert!(exec().step(&mut w, &bar(10.6, 11.0, 10.58, 10.9)).is_none());
        // Bar 2 trades back to the limit -> fills at the limit-or-better open.
        assert_eq!(
            exec()
                .step(&mut w, &bar(10.5, 10.7, 10.4, 10.6))
                .unwrap()
                .price,
            10.5
        );
    }

    #[test]
    fn sell_trailing_stop_ratchets_up_then_triggers() {
        let mut w = Working::new(Order::trailing_stop(0, Side::Short, 1.0, 1.0));
        // Bar 1: trail inits at open-offset = 9.0; low 9.9 doesn't hit; ratchets to high-offset = 11.
        assert!(exec().step(&mut w, &bar(10.0, 12.0, 9.9, 11.5)).is_none());
        // Bar 2: low 11.5 doesn't hit trail 11; ratchets to high-offset = 12.
        assert!(exec().step(&mut w, &bar(12.0, 13.0, 11.5, 12.5)).is_none());
        // Bar 3: low 11.5 <= trail 12 -> triggers, fills at min(open, trail) = 12.
        assert_eq!(
            exec()
                .step(&mut w, &bar(12.2, 12.3, 11.5, 11.8))
                .unwrap()
                .price,
            12.0
        );
    }

    #[test]
    fn slippage_applies_to_stops_not_limits() {
        let ex = SimExecution::new(Commission::None, Slippage::Bps(100.0)); // 1%
        // Buy stop fills at 10.5, slippage pays up 1% -> 10.605.
        let f = ex
            .step(
                &mut Working::new(Order::stop(0, Side::Long, 1.0, 10.5)),
                &bar(10.0, 11.0, 9.8, 10.7),
            )
            .unwrap();
        assert!((f.price - 10.605).abs() < 1e-9);
        // Buy limit fills exactly at the limit — no slippage.
        let f = ex
            .step(
                &mut Working::new(Order::limit(0, Side::Long, 1.0, 9.5)),
                &bar(10.0, 10.5, 9.0, 9.8),
            )
            .unwrap();
        assert_eq!(f.price, 9.5);
    }
}
