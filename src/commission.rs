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
}

impl Commission {
    /// Commission for filling `qty` (> 0) at `price`.
    pub fn charge(&self, qty: f64, price: f64) -> f64 {
        match *self {
            Commission::None => 0.0,
            Commission::PerShare(c) => c * qty,
            Commission::PerTrade(c) => c,
            Commission::Percent(f) => f * qty * price,
        }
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
