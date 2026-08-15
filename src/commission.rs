//! Commission and slippage models. Both are deliberately small enums so new
//! formulas slot in without touching the engine.

use crate::model::Side;

/// Commission charged per fill.
#[derive(Debug, Clone, Copy, Default)]
pub enum Commission {
    #[default]
    None,
    /// Fixed cost per share / contract.
    PerShare(f64),
    /// Fixed cost per fill.
    PerTrade(f64),
    /// Fraction of notional (e.g. `0.001` = 10 bps).
    Percent(f64),
    /// Per share, with a floor per order and a cap as a fraction of trade value.
    ///
    /// This is the shape real broker schedules actually take, and the floor is the part that
    /// matters: a plain per-share rate charges a 10-share trade almost nothing, while a $0.35
    /// minimum makes that same trade cost 10x the headline rate per share. A strategy that trades
    /// small and often looks profitable under `PerShare` and is not under this.
    Bounded {
        per_share: f64,
        /// Minimum charged per order.
        min: f64,
        /// Cap as a fraction of `qty * price` (e.g. `0.01` = 1%).
        max_pct: f64,
    },
}

impl Commission {
    /// Commission for filling `qty` (> 0) at `price`.
    pub fn charge(&self, qty: f64, price: f64) -> f64 {
        match *self {
            Commission::None => 0.0,
            Commission::PerShare(c) => c * qty,
            Commission::PerTrade(c) => c,
            Commission::Percent(f) => f * qty * price,
            Commission::Bounded {
                per_share,
                min,
                max_pct,
            } => (per_share * qty).max(min).min(max_pct * qty * price),
        }
    }

    /// The largest quantity `cash` can buy at `price` once this commission is paid.
    ///
    /// Solved in closed form per model rather than by stepping a quantity down until it fits: the
    /// per-trade case in particular has a fixed cost that no proportional shrink converges on
    /// cleanly. Returns 0 when the fee alone exhausts the cash.
    pub fn max_qty(&self, cash: f64, price: f64) -> f64 {
        if price <= 0.0 || cash <= 0.0 || !price.is_finite() {
            return 0.0;
        }
        let qty = match *self {
            Commission::None => cash / price,
            // Each share costs price + c, so the fee folds into the unit price.
            Commission::PerShare(c) => cash / (price + c).max(f64::MIN_POSITIVE),
            // A flat fee comes off the top; what remains buys shares.
            Commission::PerTrade(c) => (cash - c) / price,
            // Notional grows by the fee fraction, so the affordable notional shrinks by it.
            Commission::Percent(f) => cash / (price * (1.0 + f)).max(f64::MIN_POSITIVE),
            Commission::Bounded {
                per_share,
                min,
                max_pct,
            } => {
                // Which of the three regimes binds does not depend on the quantity, so each can be
                // solved directly rather than searched for.
                if per_share > max_pct * price {
                    // The cap binds at every size: the fee is a flat fraction of notional.
                    cash / (price * (1.0 + max_pct)).max(f64::MIN_POSITIVE)
                } else {
                    let uncapped = cash / (price + per_share).max(f64::MIN_POSITIVE);
                    if per_share * uncapped >= min {
                        uncapped
                    } else {
                        // The floor binds: it comes off the top, and the rest buys shares.
                        (cash - min) / price
                    }
                }
            }
        };
        qty.max(0.0)
    }
}

/// Slippage applied to a fill so it is always worse for the taker.
#[derive(Debug, Clone, Copy, Default)]
pub enum Slippage {
    #[default]
    None,
    /// Basis points of price.
    Bps(f64),
    /// Absolute quote units per share.
    PerShare(f64),
}

impl Slippage {
    /// Worsens a fill `price` for `side`: a buy pays up, a sell receives less.
    pub fn apply(&self, side: Side, price: f64) -> f64 {
        let delta = match *self {
            Slippage::None => 0.0,
            Slippage::Bps(b) => price * b / 10_000.0,
            Slippage::PerShare(d) => d,
        };
        price + side.sign() * delta
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commission_formulas() {
        assert_eq!(Commission::None.charge(100.0, 10.0), 0.0);
        assert_eq!(Commission::PerShare(0.005).charge(100.0, 10.0), 0.5);
        assert_eq!(Commission::PerTrade(1.0).charge(100.0, 10.0), 1.0);
        assert!((Commission::Percent(0.001).charge(100.0, 10.0) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn slippage_worsens_both_sides() {
        assert!((Slippage::Bps(10.0).apply(Side::Long, 100.0) - 100.1).abs() < 1e-9);
        assert!((Slippage::Bps(10.0).apply(Side::Short, 100.0) - 99.9).abs() < 1e-9);
        assert!((Slippage::PerShare(0.02).apply(Side::Long, 100.0) - 100.02).abs() < 1e-9);
    }
}
