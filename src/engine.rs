//! The deterministic backtest event loop.
//!
//! For each bar: (1) fill orders resting from the previous bar against this bar,
//! (2) mark equity at the close, (3) after warm-up, let the strategy decide —
//! its new orders rest for the next bar. Decisions therefore see data only
//! through the current bar; fills land on the next.

use crate::execution::{ExecutionModel, SimExecution, Working};
use crate::features::FeatureCache;
use crate::metrics::{BacktestReport, EquityPoint, compute_metrics};
use crate::model::Bar;
use crate::portfolio::{Account, Portfolio};
use crate::strategy::{Ctx, Strategy};

/// A configured backtest: starting capital and the execution/cost model.
pub struct Backtest {
    capital: f64,
    exec: SimExecution,
}

impl Backtest {
    pub fn new(capital: f64, exec: SimExecution) -> Self {
        Self { capital, exec }
    }

    /// Runs `strategy` over `bars` and returns the equity curve, trades, and metrics.
    pub fn run(&self, bars: &[Bar], strategy: &mut dyn Strategy) -> BacktestReport {
        let mut portfolio = Portfolio::new(self.capital);
        let mut resting: Vec<Working> = Vec::new();
        let mut equity: Vec<EquityPoint> = Vec::with_capacity(bars.len());
        let warmup = strategy.warmup();
        // One cache per run: each indicator is computed once over the whole series, then indexed
        // by bar. Safe because indicators are causal (see `crate::features`).
        let feats = FeatureCache::new();

        for (i, bar) in bars.iter().enumerate() {
            // 1) Step orders resting from the previous bar; carry unfilled ones forward.
            let mut carry = Vec::new();
            for mut working in resting.drain(..) {
                match self.exec.step(&mut working, bar) {
                    Some(fill) => {
                        portfolio.apply(&fill);
                        strategy.on_fill(&fill);
                    }
                    None => carry.push(working),
                }
            }
            resting = carry;

            // 2) Mark equity at this bar's close.
            equity.push(EquityPoint {
                time: bar.time,
                equity: portfolio.equity(bar.close),
                cash: portfolio.cash(),
                position: portfolio.position().qty,
            });

            // 3) After warm-up, the strategy decides; new orders rest for the next bar.
            if i + 1 >= warmup {
                let ctx = Ctx::new(bars, i, &feats, portfolio.position(), portfolio.cash());
                resting.extend(strategy.on_bar(&ctx).into_iter().map(Working::new));
            }
        }

        let metrics = compute_metrics(&equity, portfolio.trades(), self.capital);
        BacktestReport {
            equity,
            trades: portfolio.trades().to_vec(),
            metrics,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commission::{Commission, Slippage};
    use crate::strategy::SmaCross;

    fn bar(time: u32, price: f64) -> Bar {
        Bar {
            time,
            open: price,
            high: price,
            low: price,
            close: price,
            volume: 100,
            vwap: price,
            trades: 1,
        }
    }

    #[test]
    fn sma_cross_round_trips_on_a_rise_then_fall() {
        // Down, then up, then down: the fast SMA starts below the slow one, crosses up (buy)
        // during the rally, and crosses back down (sell) in the decline — a clean round trip
        // that isn't lost to the warm-up boundary.
        let prices = [
            20.0, 18.0, 16.0, 14.0, 12.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 18.0, 16.0, 14.0,
            12.0, 10.0,
        ];
        let bars: Vec<Bar> = prices
            .iter()
            .enumerate()
            .map(|(i, &p)| bar(i as u32 + 1, p))
            .collect();

        let exec = SimExecution::new(Commission::PerShare(0.01), Slippage::None);
        let report = Backtest::new(10_000.0, exec).run(&bars, &mut SmaCross::new(2, 3));

        // One equity sample per bar; at least one completed round trip.
        assert_eq!(report.equity.len(), bars.len());
        assert!(report.metrics.num_trades >= 1, "expected a round trip");
        assert_eq!(report.trades.len(), report.metrics.num_trades);
        // Ended flat (down-cross flattens the long) and equity is finite.
        assert_eq!(report.equity.last().unwrap().position, 0.0);
        assert!(report.metrics.end_equity.is_finite());
    }

    #[test]
    fn deterministic_across_runs() {
        let bars: Vec<Bar> = (1..=30u32)
            .map(|i| bar(i, 100.0 + (i as f64 * 0.7).sin() * 5.0))
            .collect();
        let exec = SimExecution::new(Commission::None, Slippage::Bps(1.0));
        let a = Backtest::new(50_000.0, exec).run(&bars, &mut SmaCross::new(3, 8));
        let b = Backtest::new(50_000.0, exec).run(&bars, &mut SmaCross::new(3, 8));
        assert_eq!(a.metrics.num_trades, b.metrics.num_trades);
        assert_eq!(
            a.metrics.end_equity.to_bits(),
            b.metrics.end_equity.to_bits()
        );
    }
}
