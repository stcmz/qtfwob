//! The deterministic backtest event loop.
//!
//! For each timestamp on the panel's union calendar: (1) fill orders resting from the previous bar
//! against this one, (2) mark equity, (3) after warm-up, let the strategy decide — its new orders
//! rest for the next bar. Decisions therefore see data only through the current bar; fills land on
//! the next. That ordering is what makes look-ahead structurally impossible rather than merely
//! discouraged, so it is preserved exactly as symbols are added.

use crate::execution::{ExecutionModel, SimExecution, Working};
use crate::features::FeatureCache;
use crate::metrics::{BacktestReport, EquityPoint, compute_metrics};
use crate::portfolio::{Account, Portfolio};
use crate::strategy::{Ctx, Strategy};
use crate::universe::Panel;

/// A configured backtest: starting capital and the execution/cost model.
pub struct Backtest {
    capital: f64,
    exec: SimExecution,
}

impl Backtest {
    pub fn new(capital: f64, exec: SimExecution) -> Self {
        Self { capital, exec }
    }

    /// Runs `strategy` over `panel` and returns the equity curve, trades, and metrics.
    pub fn run(&self, panel: &Panel, strategy: &mut dyn Strategy) -> BacktestReport {
        let mut portfolio = Portfolio::new(self.capital, panel.len());
        let mut resting: Vec<Working> = Vec::new();
        let mut equity: Vec<EquityPoint> = Vec::with_capacity(panel.bars());
        let warmup = strategy.warmup();
        // One cache per run: each indicator is computed once per symbol over its whole series,
        // then indexed by bar. Safe because indicators are causal (see `crate::features`).
        let feats = FeatureCache::new();

        for t in 0..panel.bars() {
            // 1) Step orders resting from the previous bar; carry unfilled ones forward.
            //    A symbol with no bar at `t` simply has no price to fill against, so its orders
            //    wait rather than filling at a stale one.
            let mut carry = Vec::new();
            for mut working in resting.drain(..) {
                let Some(bar) = panel.bar(working.order.symbol, t) else {
                    carry.push(working);
                    continue;
                };
                match self.exec.step(&mut working, bar) {
                    Some(fill) => {
                        portfolio.apply(&fill);
                        strategy.on_fill(&fill);
                    }
                    None => carry.push(working),
                }
            }
            resting = carry;

            // 2) Mark equity on the last known price of every symbol.
            let marks = panel.marks(t);
            equity.push(EquityPoint {
                time: panel.times()[t],
                equity: portfolio.equity(&marks),
                cash: portfolio.cash(),
                position: portfolio.net_qty(),
            });

            // 3) After warm-up, the strategy decides; new orders rest for the next bar.
            if t + 1 >= warmup {
                let ctx = Ctx::new(panel, t, &feats, &portfolio);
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
    use crate::model::Bar;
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

    fn single(prices: &[f64]) -> Panel {
        let bars = prices
            .iter()
            .enumerate()
            .map(|(i, &p)| bar(i as u32 + 1, p))
            .collect();
        Panel::from_series(vec!["TEST".into()], vec![bars]).unwrap()
    }

    #[test]
    fn sma_cross_round_trips_on_a_rise_then_fall() {
        // Down, then up, then down: the fast SMA starts below the slow one, crosses up (buy)
        // during the rally, and crosses back down (sell) in the decline — a clean round trip
        // that isn't lost to the warm-up boundary.
        let panel = single(&[
            20.0, 18.0, 16.0, 14.0, 12.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 18.0, 16.0, 14.0,
            12.0, 10.0,
        ]);
        let exec = SimExecution::new(Commission::PerShare(0.01), Slippage::None);
        let report = Backtest::new(10_000.0, exec).run(&panel, &mut SmaCross::new(0, 2, 3));

        assert_eq!(report.equity.len(), panel.bars());
        assert!(report.metrics.num_trades >= 1, "expected a round trip");
        assert_eq!(report.trades.len(), report.metrics.num_trades);
        assert_eq!(report.equity.last().unwrap().position, 0.0);
        assert!(report.metrics.end_equity.is_finite());
    }

    #[test]
    fn deterministic_across_runs() {
        let prices: Vec<f64> = (1..=30)
            .map(|i| 100.0 + (i as f64 * 0.7).sin() * 5.0)
            .collect();
        let panel = single(&prices);
        let exec = SimExecution::new(Commission::None, Slippage::Bps(1.0));
        let a = Backtest::new(50_000.0, exec).run(&panel, &mut SmaCross::new(0, 3, 8));
        let b = Backtest::new(50_000.0, exec).run(&panel, &mut SmaCross::new(0, 3, 8));
        assert_eq!(a.metrics.num_trades, b.metrics.num_trades);
        assert_eq!(
            a.metrics.end_equity.to_bits(),
            b.metrics.end_equity.to_bits()
        );
    }

    /// A symbol that stops trading must keep its position valued rather than dropping out of
    /// equity, which would look like an instant total loss.
    #[test]
    fn a_gap_in_one_symbol_does_not_dent_equity() {
        use crate::model::Order;

        // A trades days 1-2 then stops; B trades days 2-3, keeping the calendar alive.
        let panel = Panel::from_series(
            vec!["A".into(), "B".into()],
            vec![
                vec![bar(1, 10.0), bar(2, 10.0)],
                vec![bar(2, 50.0), bar(3, 50.0)],
            ],
        )
        .unwrap();

        /// Buys one share of A on the first bar and then does nothing.
        struct BuyAOnce(bool);
        impl Strategy for BuyAOnce {
            fn on_bar(&mut self, _ctx: &Ctx<'_>) -> Vec<Order> {
                if self.0 {
                    return vec![];
                }
                self.0 = true;
                vec![Order::buy(0, 1.0)]
            }
        }

        let exec = SimExecution::new(Commission::None, Slippage::None);
        let report = Backtest::new(1_000.0, exec).run(&panel, &mut BuyAOnce(false));

        // Filled on day 2 at A's open of 10: cash 990, position worth 10.
        assert!((report.equity[1].equity - 1_000.0).abs() < 1e-9);
        // Day 3: A has no bar. Its 10 must still be counted.
        assert!(
            (report.equity[2].equity - 1_000.0).abs() < 1e-9,
            "equity on the gap day was {}",
            report.equity[2].equity
        );
    }
}
