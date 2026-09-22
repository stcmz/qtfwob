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
use crate::model::{Bar, Fill, Order, OrderKind, Position, Side, Size};

/// The tradable quantity grid.
///
/// Whole shares is the default because that is what a venue actually trades; fractional is real
/// but is a broker feature, so it should be asked for rather than assumed. Rounding is always
/// *toward zero*, which is what makes a target impossible to overshoot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Lot {
    /// Round down to a multiple of this many shares.
    Shares(f64),
    /// Any real quantity, as fractional-share brokers offer.
    Fractional,
}

impl Default for Lot {
    fn default() -> Self {
        Self::Shares(1.0)
    }
}

impl Lot {
    /// Snaps a positive quantity onto the grid, never rounding up.
    pub fn round(self, qty: f64) -> f64 {
        match self {
            Self::Fractional => qty.max(0.0),
            Self::Shares(size) if size > 0.0 => (qty / size).floor().max(0.0) * size,
            Self::Shares(_) => qty.max(0.0),
        }
    }
}

/// What the execution model needs to know about the account to size an order at fill time.
#[derive(Debug, Clone, Copy, Default)]
pub struct AccountView {
    pub position: Position,
    pub cash: f64,
}

/// The outcome of working an order for one bar.
///
/// Three states rather than `Option<Fill>`: an order that produces no fill has either not
/// triggered yet (`Working`) or has nothing left to do (`Done`). Collapsing those would leave a
/// market order whose size rounded to zero shares resting forever, retrying every bar.
#[derive(Debug, Clone, PartialEq)]
pub enum Step {
    Filled(Fill),
    Working,
    Done,
}

impl Step {
    /// The fill, if this step produced one.
    pub fn filled(self) -> Option<Fill> {
        match self {
            Self::Filled(fill) => Some(fill),
            _ => None,
        }
    }
    /// Whether the order should be carried to the next bar.
    pub fn is_working(&self) -> bool {
        matches!(self, Self::Working)
    }
}

/// Advances a working order by one bar, producing a fill if it executes.
pub trait ExecutionModel {
    /// Steps `working` against `bar`, sizing against `account` where the order defers that.
    fn step(&self, working: &mut Working, bar: &Bar, account: AccountView) -> Step;
}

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

/// The simulated cost model: commission on every fill, slippage on market-type fills.
#[derive(Debug, Clone, Copy, Default)]
pub struct SimExecution {
    pub commission: Commission,
    pub slippage: Slippage,
    pub lot: Lot,
}

impl SimExecution {
    pub fn new(commission: Commission, slippage: Slippage) -> Self {
        Self {
            commission,
            slippage,
            lot: Lot::default(),
        }
    }

    /// Sets the tradable quantity grid (default: whole shares).
    pub fn with_lot(mut self, lot: Lot) -> Self {
        self.lot = lot;
        self
    }

    /// Resolves an order's size against the price it is about to fill at.
    ///
    /// Returns `None` when there is nothing to trade — a value target already met, or a quantity
    /// that rounds below one lot.
    fn resolve(&self, order: &Order, base: f64, slip: bool, account: AccountView) -> Option<Fill> {
        // Direction first, since slippage is signed. For a value target the sign comes from the
        // gap between the target and the position marked at the untouched price; slippage is far
        // too small to flip it, so resolving direction before price is safe.
        let side = match order.size {
            Size::Shares { side, .. } | Size::Notional { side, .. } => side,
            Size::TargetValue(target) => {
                if target - account.position.qty * base > 0.0 {
                    Side::Long
                } else {
                    Side::Short
                }
            }
        };
        let price = if slip {
            self.slippage.apply(side, base)
        } else {
            base
        };
        if price <= 0.0 || !price.is_finite() {
            return None;
        }

        let mut qty = match order.size {
            Size::Shares { qty, .. } => self.lot.round(qty),
            // Size against the price actually paid, so the cash consumed is exact rather than
            // estimated from the stale close the strategy saw.
            Size::Notional { value, .. } => self.lot.round(value.abs() / price),
            Size::TargetValue(target) => self
                .lot
                .round((target - account.position.qty * price).abs() / price),
        };

        // A buy spends cash, and a cash-sized order was written a bar before it fills. Cap it at
        // what is actually there, so "buy everything I have" survives an overnight gap without a
        // safety margin. Explicit share orders are deliberately left alone — silently filling
        // fewer shares than a strategy asked for would be a worse failure than a visible overdraft.
        let engine_sized = matches!(order.size, Size::Notional { .. } | Size::TargetValue(_));
        if side == Side::Long && engine_sized {
            qty = qty.min(self.lot.round(self.commission.max_qty(account.cash, price)));
        }
        // Never sell more than is held: a cash-sized sell is a request to raise money, not to open
        // a short the strategy never asked for.
        if side == Side::Short && matches!(order.size, Size::Notional { .. }) {
            qty = qty.min(self.lot.round(account.position.qty.max(0.0)));
        }
        if qty <= 0.0 {
            return None;
        }

        Some(Fill {
            symbol: order.symbol,
            time: 0, // filled in by the caller, which owns the bar
            side,
            qty,
            price,
            commission: self.commission.charge(qty, price),
            tag: order.tag,
        })
    }

    fn fill_at(&self, order: &Order, bar: &Bar, price: f64, slip: bool, acct: AccountView) -> Step {
        match self.resolve(order, price, slip, acct) {
            Some(fill) => Step::Filled(Fill {
                time: bar.time,
                ..fill
            }),
            None => Step::Done,
        }
    }

    /// The price a limit at `limit` fills at this bar: the limit, or a better open on a gap.
    fn limit_price(side: Side, bar: &Bar, limit: f64) -> Option<f64> {
        match side {
            Side::Long if bar.open <= limit => Some(bar.open),
            Side::Long if bar.low <= limit => Some(limit),
            Side::Short if bar.open >= limit => Some(bar.open),
            Side::Short if bar.high >= limit => Some(limit),
            _ => None,
        }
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
    fn step(&self, w: &mut Working, bar: &Bar, account: AccountView) -> Step {
        // Every trigger kind needs a direction to test the bar against. `Order::target_value` is
        // always a market order, so this is unreachable for a value target by construction.
        let triggered_side = || {
            w.order
                .size
                .side()
                .expect("a value target is always a market order")
        };

        match w.order.kind {
            OrderKind::Market => self.fill_at(&w.order, bar, bar.open, true, account),

            OrderKind::Limit { limit } => {
                match Self::limit_price(triggered_side(), bar, limit) {
                    // A limit price is a guarantee, so it takes no slippage.
                    Some(price) => self.fill_at(&w.order, bar, price, false, account),
                    None => Step::Working,
                }
            }

            OrderKind::Stop { stop } => match Self::stop_trigger(triggered_side(), bar, stop) {
                Some(price) => self.fill_at(&w.order, bar, price, true, account),
                None => Step::Working,
            },

            OrderKind::StopLimit { stop, limit } => {
                let side = triggered_side();
                if !w.triggered {
                    // The stop must fire before the limit is armed; wait while it hasn't.
                    if Self::stop_trigger(side, bar, stop).is_none() {
                        return Step::Working;
                    }
                    w.triggered = true;
                }
                // Armed: behave as a resting limit from this bar onward.
                match Self::limit_price(side, bar, limit) {
                    Some(price) => self.fill_at(&w.order, bar, price, false, account),
                    None => Step::Working,
                }
            }

            OrderKind::TrailingStop { offset } => {
                let side = triggered_side();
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
                    return self.fill_at(&w.order, bar, price, true, account);
                }
                // Not hit: ratchet the trail toward price for the next bar.
                w.trail = Some(match side {
                    Side::Short => trail.max(bar.high - offset),
                    Side::Long => trail.min(bar.low + offset),
                });
                Step::Working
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

    /// Works one bar against a flat, cashless account — enough for every trigger test, since only
    /// value-target sizing consults the account.
    fn work(w: &mut Working, b: &Bar) -> Option<Fill> {
        work_with(exec(), w, b)
    }

    fn work_with(ex: SimExecution, w: &mut Working, b: &Bar) -> Option<Fill> {
        ex.step(w, b, AccountView::default()).filled()
    }

    /// An account holding `qty` shares with `cash` to spend.
    fn account(qty: f64, cash: f64) -> AccountView {
        AccountView {
            position: Position {
                qty,
                avg_price: 0.0,
            },
            cash,
        }
    }

    fn step_once(order: Order, b: &Bar) -> Option<Fill> {
        work(&mut Working::new(order), b)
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
        assert!(work(&mut w, &bar(10.6, 11.0, 10.58, 10.9)).is_none());
        // Bar 2 trades back to the limit -> fills at the limit-or-better open.
        assert_eq!(
            work(&mut w, &bar(10.5, 10.7, 10.4, 10.6)).unwrap().price,
            10.5
        );
    }

    #[test]
    fn sell_trailing_stop_ratchets_up_then_triggers() {
        let mut w = Working::new(Order::trailing_stop(0, Side::Short, 1.0, 1.0));
        // Bar 1: trail inits at open-offset = 9.0; low 9.9 doesn't hit; ratchets to high-offset = 11.
        assert!(work(&mut w, &bar(10.0, 12.0, 9.9, 11.5)).is_none());
        // Bar 2: low 11.5 doesn't hit trail 11; ratchets to high-offset = 12.
        assert!(work(&mut w, &bar(12.0, 13.0, 11.5, 12.5)).is_none());
        // Bar 3: low 11.5 <= trail 12 -> triggers, fills at min(open, trail) = 12.
        assert_eq!(
            work(&mut w, &bar(12.2, 12.3, 11.5, 11.8)).unwrap().price,
            12.0
        );
    }

    #[test]
    fn slippage_applies_to_stops_not_limits() {
        let ex = SimExecution::new(Commission::None, Slippage::Bps(100.0)); // 1%
        // Buy stop fills at 10.5, slippage pays up 1% -> 10.605.
        let f = work_with(
            ex,
            &mut Working::new(Order::stop(0, Side::Long, 1.0, 10.5)),
            &bar(10.0, 11.0, 9.8, 10.7),
        )
        .unwrap();
        assert!((f.price - 10.605).abs() < 1e-9);
        // Buy limit fills exactly at the limit — no slippage.
        let f = work_with(
            ex,
            &mut Working::new(Order::limit(0, Side::Long, 1.0, 9.5)),
            &bar(10.0, 10.5, 9.0, 9.8),
        )
        .unwrap();
        assert_eq!(f.price, 9.5);
    }

    // --- sizing -------------------------------------------------------------------------------

    #[test]
    fn a_value_target_buys_up_to_the_target_at_the_fill_price() {
        // Flat with $1000; open is 10, so 100 shares reaches a $1000 position.
        let f = exec()
            .step(
                &mut Working::new(Order::target_value(0, 1_000.0)),
                &bar(10.0, 11.0, 9.0, 10.5),
                account(0.0, 1_000.0),
            )
            .filled()
            .unwrap();
        assert_eq!(f.side, Side::Long);
        assert_eq!(f.qty, 100.0);
        assert_eq!(f.price, 10.0, "sized at the price actually paid");
    }

    #[test]
    fn a_value_target_sells_down_and_derives_its_own_direction() {
        // Holding 100 shares worth $1000 at the open; target $400 means selling 60.
        let f = exec()
            .step(
                &mut Working::new(Order::target_value(0, 400.0)),
                &bar(10.0, 11.0, 9.0, 10.5),
                account(100.0, 0.0),
            )
            .filled()
            .unwrap();
        assert_eq!(f.side, Side::Short);
        assert_eq!(f.qty, 60.0);
    }

    /// The reason the buffer in `BuyHold` could be deleted: the cap makes overdraft impossible
    /// even when the target was computed against a price that has since gapped down.
    #[test]
    fn a_value_target_can_never_spend_more_cash_than_the_account_holds() {
        // Yesterday the position was worth $1000 and the target was set to $2000. Overnight the
        // price halved, so restoring $2000 would need far more than the $1000 of cash on hand.
        let f = exec()
            .step(
                &mut Working::new(Order::target_value(0, 2_000.0)),
                &bar(5.0, 6.0, 4.0, 5.5),
                account(100.0, 1_000.0),
            )
            .filled()
            .unwrap();
        assert_eq!(
            f.qty, 200.0,
            "capped at $1000 / $5, not the $300 target gap"
        );
        assert!(f.qty * f.price <= 1_000.0 + 1e-9);
    }

    /// The trap that made buy-and-hold churn: a target computed a bar ago is stale, so an
    /// overnight gap up leaves the position already above it and the order reverses into a sell.
    /// Correct for a rebalance, catastrophic for a hold — which is why cash deployment is a
    /// notional order instead.
    #[test]
    fn a_stale_value_target_reverses_on_a_gap_up_but_a_notional_buy_does_not() {
        // Yesterday: 100 shares at 10 plus $0 cash, so equity was $1000. Today opens at 11.
        let gapped = bar(11.0, 12.0, 10.5, 11.5);

        let reversed = exec()
            .step(
                &mut Working::new(Order::target_value(0, 1_000.0)),
                &gapped,
                account(100.0, 0.0),
            )
            .filled()
            .unwrap();
        assert_eq!(
            reversed.side,
            Side::Short,
            "the stale target sells the gain"
        );

        // The same intent as a notional buy of the cash on hand simply does nothing.
        assert_eq!(
            exec().step(
                &mut Working::new(Order::buy_notional(0, 0.0)),
                &gapped,
                account(100.0, 0.0),
            ),
            Step::Done,
            "no cash to deploy means no trade, never a sale"
        );
    }

    #[test]
    fn a_notional_buy_spends_its_cash_and_never_more() {
        let f = exec()
            .step(
                &mut Working::new(Order::buy_notional(0, 1_000.0)),
                &bar(10.0, 11.0, 9.0, 10.5),
                account(0.0, 1_000.0),
            )
            .filled()
            .unwrap();
        assert_eq!(f.side, Side::Long);
        assert_eq!(f.qty, 100.0);

        // Asking for more than the account holds is capped, not overdrawn.
        let f = exec()
            .step(
                &mut Working::new(Order::buy_notional(0, 5_000.0)),
                &bar(10.0, 11.0, 9.0, 10.5),
                account(0.0, 1_000.0),
            )
            .filled()
            .unwrap();
        assert_eq!(f.qty, 100.0);
    }

    /// A cash-sized sell raises money; it must not tip into a short the strategy never asked for.
    #[test]
    fn a_notional_sell_stops_at_the_position_it_holds() {
        let f = exec()
            .step(
                &mut Working::new(Order::sell_notional(0, 5_000.0)),
                &bar(10.0, 11.0, 9.0, 10.5),
                account(30.0, 0.0),
            )
            .filled()
            .unwrap();
        assert_eq!(f.side, Side::Short);
        assert_eq!(f.qty, 30.0, "the whole position, and not one share more");
    }

    #[test]
    fn a_value_target_already_met_does_not_rest_forever() {
        // Holding exactly the target: nothing to do, and the order must not be carried.
        let step = exec().step(
            &mut Working::new(Order::target_value(0, 1_000.0)),
            &bar(10.0, 11.0, 9.0, 10.5),
            account(100.0, 0.0),
        );
        assert_eq!(step, Step::Done, "a market order never rests");
    }

    #[test]
    fn whole_shares_are_the_default_and_fractional_is_opt_in() {
        // $1005 at $10 buys 100 shares and leaves $5 — not 100.5 shares.
        let whole = exec()
            .step(
                &mut Working::new(Order::target_value(0, 1_005.0)),
                &bar(10.0, 11.0, 9.0, 10.5),
                account(0.0, 1_005.0),
            )
            .filled()
            .unwrap();
        assert_eq!(whole.qty, 100.0);

        let frac = exec()
            .with_lot(Lot::Fractional)
            .step(
                &mut Working::new(Order::target_value(0, 1_005.0)),
                &bar(10.0, 11.0, 9.0, 10.5),
                account(0.0, 1_005.0),
            )
            .filled()
            .unwrap();
        assert!((frac.qty - 100.5).abs() < 1e-9);
    }

    #[test]
    fn an_explicit_share_order_is_rounded_down_to_the_lot() {
        let f = step_once(Order::buy(0, 3.7), &bar(10.0, 11.0, 9.0, 10.5)).unwrap();
        assert_eq!(f.qty, 3.0);
        // Below one lot there is nothing to trade, and the order is finished rather than resting.
        assert_eq!(
            exec().step(
                &mut Working::new(Order::buy(0, 0.4)),
                &bar(10.0, 11.0, 9.0, 10.5),
                AccountView::default(),
            ),
            Step::Done
        );
    }

    /// Commission has to come out of the same cash the shares do, or a fully-invested target
    /// overdraws by exactly the fee.
    #[test]
    fn the_cash_cap_leaves_room_for_commission() {
        let ex = SimExecution::new(Commission::PerShare(0.01), Slippage::None);
        let f = ex
            .step(
                &mut Working::new(Order::target_value(0, 1_000.0)),
                &bar(10.0, 11.0, 9.0, 10.5),
                account(0.0, 1_000.0),
            )
            .filled()
            .unwrap();
        // 1000 / 10.01 = 99.9, floored to 99 shares.
        assert_eq!(f.qty, 99.0);
        assert!(f.qty * f.price + f.commission <= 1_000.0 + 1e-9);
    }

    #[test]
    fn a_bounded_schedule_charges_its_floor_on_small_orders_and_its_cap_on_cheap_ones() {
        let ib = Commission::Bounded {
            per_share: 0.0035,
            min: 0.35,
            max_pct: 0.01,
        };
        // 10 shares at 0.0035 is 3.5 cents, so the 35-cent floor binds.
        assert!((ib.charge(10.0, 50.0) - 0.35).abs() < 1e-9);
        // 1000 shares at 0.0035 is $3.50, between floor and 1% of $50,000.
        assert!((ib.charge(1_000.0, 50.0) - 3.5).abs() < 1e-9);
        // A penny stock: 1% of notional is less than the per-share rate, so the cap binds.
        assert!((ib.charge(1_000.0, 0.10) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn max_qty_is_consistent_with_charge_for_every_model() {
        let price = 37.5;
        let cash = 10_000.0;
        for commission in [
            Commission::None,
            Commission::PerShare(0.005),
            Commission::PerTrade(1.0),
            Commission::Percent(0.001),
            Commission::Bounded {
                per_share: 0.0035,
                min: 0.35,
                max_pct: 0.01,
            },
            Commission::Bounded {
                per_share: 0.0035,
                min: 100.0,
                max_pct: 0.01,
            },
        ] {
            let qty = commission.max_qty(cash, price);
            let spend = qty * price + commission.charge(qty, price);
            assert!(
                spend <= cash + 1e-6,
                "{commission:?} overspends: {spend} > {cash}"
            );
            // And it is the *largest* such quantity: one more share must not fit.
            let more = qty + 1.0;
            assert!(
                more * price + commission.charge(more, price) > cash,
                "{commission:?} leaves room for another share"
            );
        }
    }
}
