//! The deterministic backtest event loop.
//!
//! For each timestamp on the panel's union calendar: (0) land any investor cash due, (1) fill
//! orders resting from the previous bar against this one, (2) mark equity, (3) after warm-up, let
//! the strategy decide — its new orders rest for the next bar. Decisions therefore see data only
//! through the current bar; fills land on the next. That ordering is what makes look-ahead
//! structurally impossible rather than merely discouraged, so it is preserved exactly as symbols
//! and funding are added.
//!
//! Cash arriving *before* the bar is marked is deliberate: it makes the invested base over the step
//! exactly `previous equity + this bar's flow`, which is what lets [`crate::metrics`] strip
//! contributions out of the return series exactly rather than approximately.

use anyhow::Result;

use crate::execution::{AccountView, ExecutionModel, SimExecution, Step, Working};
use crate::features::FeatureCache;
use crate::funding::FundingSchedule;
use crate::metrics::{BacktestReport, EquityPoint, compute_metrics};
use crate::portfolio::{Account, Portfolio};
use crate::strategy::{Ctx, Strategy};
use crate::universe::Panel;

/// A configured backtest: where the cash comes from, and the execution/cost model.
pub struct Backtest {
    funding: FundingSchedule,
    exec: SimExecution,
}

impl Backtest {
    /// A run funded by a single lump on the first bar — the common case.
    pub fn new(capital: f64, exec: SimExecution) -> Self {
        Self::funded(FundingSchedule::Lump { amount: capital }, exec)
    }

    /// A run funded by an arbitrary schedule.
    pub fn funded(funding: FundingSchedule, exec: SimExecution) -> Self {
        Self { funding, exec }
    }

    /// Runs `strategy` over `panel` and returns the equity curve, trades, and metrics.
    ///
    /// Fails only if the funding schedule cannot be resolved against the panel's calendar — which
    /// is checked up front, so a run either starts fully funded or does not start.
    pub fn run(&self, panel: &Panel, strategy: &mut dyn Strategy) -> Result<BacktestReport> {
        let flows = self.funding.materialize(panel.times())?;
        let mut flow_cursor = 0usize;

        // Contributions are booked by the schedule, so the account opens empty.
        let mut portfolio = Portfolio::new(0.0, panel.len());
        let mut resting: Vec<Working> = Vec::new();
        let mut equity: Vec<EquityPoint> = Vec::with_capacity(panel.bars());
        let warmup = strategy.warmup();
        // One cache per run: each indicator is computed once per symbol over its whole series,
        // then indexed by bar. Safe because indicators are causal (see `crate::features`).
        let feats = FeatureCache::new();

        for t in 0..panel.bars() {
            let time = panel.times()[t];

            // 0) Investor cash lands before anything can trade against it.
            //    `<=` rather than `==`: materializing already snapped every flow onto a real bar,
            //    so equality is what actually happens — but were a flow ever to land between bars,
            //    this books it at the next one instead of parking it forever behind the cursor and
            //    silently losing every contribution after it.
            let mut flow = 0.0;
            while flow_cursor < flows.len() && flows[flow_cursor].time <= time {
                let amount = flows[flow_cursor].amount;
                if amount >= 0.0 {
                    portfolio.deposit(amount);
                    flow += amount;
                } else {
                    // A withdrawal is capped at the cash on hand: the alternative is an implicit,
                    // interest-free margin loan that would flatter every result after it. Record
                    // what actually moved, so the metrics reconcile with the account.
                    let taken = portfolio.withdraw(-amount);
                    if taken < -amount - 1e-9 {
                        tracing::warn!(
                            requested = -amount,
                            taken,
                            time,
                            "withdrawal exceeded available cash and was capped"
                        );
                    }
                    flow -= taken;
                }
                flow_cursor += 1;
            }

            // 1) Step orders resting from the previous bar; carry unfilled ones forward.
            //    A symbol with no bar at `t` simply has no price to fill against, so its orders
            //    wait rather than filling at a stale one.
            let mut carry = Vec::new();
            for mut working in resting.drain(..) {
                let symbol = working.order.symbol;
                let Some(bar) = panel.bar(symbol, t) else {
                    carry.push(working);
                    continue;
                };
                // Read the account fresh per order: an order sized against the position must see
                // fills that landed earlier on this same bar, not the state before them.
                let account = AccountView {
                    position: portfolio.position(symbol),
                    cash: portfolio.cash(),
                };
                match self.exec.step(&mut working, bar, account) {
                    Step::Filled(fill) => {
                        portfolio.apply(&fill);
                        strategy.on_fill(&fill);
                    }
                    Step::Working => carry.push(working),
                    Step::Done => {}
                }
            }
            resting = carry;

            // 2) Mark equity on the last known price of every symbol.
            let marks = panel.marks(t);
            equity.push(EquityPoint {
                time,
                equity: portfolio.equity(&marks),
                cash: portfolio.cash(),
                position: portfolio.net_qty(),
                flow,
            });

            // 3) After warm-up, the strategy decides; new orders rest for the next bar.
            if t + 1 >= warmup {
                let ctx = Ctx::new(panel, t, &feats, &portfolio);
                for order in strategy.on_bar(&ctx) {
                    // A tagged order replaces the resting one it is the successor of. This is what
                    // lets a strategy re-place a stop whose level it recomputed, rather than
                    // needing a cancel API — and it is why the replacement cannot half-happen.
                    if let Some(tag) = order.tag {
                        resting.retain(|w: &Working| {
                            w.order.symbol != order.symbol || w.order.tag != Some(tag)
                        });
                    }
                    resting.push(Working::new(order));
                }
            }
        }

        let metrics = compute_metrics(
            &equity,
            portfolio.trades(),
            portfolio.traded_notional(),
            portfolio.fills(),
        );
        Ok(BacktestReport {
            equity,
            trades: portfolio.trades().to_vec(),
            metrics,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commission::{Commission, Slippage};
    use crate::model::Bar;
    use crate::model::{Fill, Order, Side};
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
        let report = Backtest::new(10_000.0, exec)
            .run(&panel, &mut SmaCross::new(0, 2, 3))
            .unwrap();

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
        let a = Backtest::new(50_000.0, exec)
            .run(&panel, &mut SmaCross::new(0, 3, 8))
            .unwrap();
        let b = Backtest::new(50_000.0, exec)
            .run(&panel, &mut SmaCross::new(0, 3, 8))
            .unwrap();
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
        let report = Backtest::new(1_000.0, exec)
            .run(&panel, &mut BuyAOnce(false))
            .unwrap();

        // Filled on day 2 at A's open of 10: cash 990, position worth 10.
        assert!((report.equity[1].equity - 1_000.0).abs() < 1e-9);
        // Day 3: A has no bar. Its 10 must still be counted.
        assert!(
            (report.equity[2].equity - 1_000.0).abs() < 1e-9,
            "equity on the gap day was {}",
            report.equity[2].equity
        );
    }

    // --- funding -------------------------------------------------------------------------------

    use crate::funding::{CashFlow, FundingSchedule, Period};

    /// Trades nothing, so the equity curve is the funding schedule and nothing else.
    struct Idle;
    impl Strategy for Idle {
        fn on_bar(&mut self, _ctx: &Ctx<'_>) -> Vec<Order> {
            vec![]
        }
    }

    fn free() -> SimExecution {
        SimExecution::new(Commission::None, Slippage::None)
    }

    /// Epoch seconds for local midnight in New York, where a daily bar starts.
    fn day(y: i16, m: i8, d: i8) -> u32 {
        jiff::civil::date(y, m, d)
            .in_tz("America/New_York")
            .unwrap()
            .timestamp()
            .as_second() as u32
    }

    #[test]
    fn scheduled_deposits_land_on_their_bars_and_accumulate() {
        let panel = Panel::from_series(
            vec!["A".into()],
            vec![vec![bar(1, 10.0), bar(2, 10.0), bar(3, 10.0)]],
        )
        .unwrap();
        let funding = FundingSchedule::Explicit {
            flows: vec![
                CashFlow {
                    time: 1,
                    amount: 100.0,
                },
                CashFlow {
                    time: 3,
                    amount: 100.0,
                },
            ],
        };
        let report = Backtest::funded(funding, free())
            .run(&panel, &mut Idle)
            .unwrap();

        let flows: Vec<f64> = report.equity.iter().map(|p| p.flow).collect();
        assert_eq!(flows, vec![100.0, 0.0, 100.0]);
        assert_eq!(report.equity[1].equity, 100.0, "nothing arrived on bar 2");
        assert_eq!(report.metrics.contributed, 200.0);
        assert_eq!(report.metrics.end_equity, 200.0);
        assert_eq!(report.metrics.twr, 0.0, "untraded cash earns nothing");
    }

    /// Cash must be spendable on the bar it lands, which means the deposit has to happen before the
    /// strategy is asked to decide — not after.
    #[test]
    fn a_deposit_is_visible_to_the_strategy_on_the_bar_it_arrives() {
        struct Watch(Vec<f64>);
        impl Strategy for Watch {
            fn on_bar(&mut self, ctx: &Ctx<'_>) -> Vec<Order> {
                self.0.push(ctx.cash());
                vec![]
            }
        }

        let panel =
            Panel::from_series(vec!["A".into()], vec![vec![bar(1, 10.0), bar(2, 10.0)]]).unwrap();
        let funding = FundingSchedule::Explicit {
            flows: vec![
                CashFlow {
                    time: 1,
                    amount: 50.0,
                },
                CashFlow {
                    time: 2,
                    amount: 25.0,
                },
            ],
        };
        let mut watch = Watch(Vec::new());
        Backtest::funded(funding, free())
            .run(&panel, &mut watch)
            .unwrap();
        assert_eq!(watch.0, vec![50.0, 75.0]);
    }

    /// Overdrawing would be an interest-free margin loan that flatters everything after it.
    #[test]
    fn a_withdrawal_is_capped_at_the_cash_on_hand() {
        let panel =
            Panel::from_series(vec!["A".into()], vec![vec![bar(1, 10.0), bar(2, 10.0)]]).unwrap();
        let funding = FundingSchedule::Explicit {
            flows: vec![
                CashFlow {
                    time: 1,
                    amount: 100.0,
                },
                CashFlow {
                    time: 2,
                    amount: -500.0,
                },
            ],
        };
        let report = Backtest::funded(funding, free())
            .run(&panel, &mut Idle)
            .unwrap();

        // The curve records what actually moved, so it still reconciles with the account.
        assert_eq!(report.equity[1].flow, -100.0, "only 100 was there to take");
        assert_eq!(report.equity[1].equity, 0.0);
        assert_eq!(report.metrics.contributed, 0.0);
    }

    #[test]
    fn a_monthly_salary_funds_every_month_of_the_run() {
        let times = [
            day(2024, 1, 2),
            day(2024, 1, 31),
            day(2024, 2, 1),
            day(2024, 3, 1),
        ];
        let bars = times.iter().map(|&t| bar(t, 10.0)).collect();
        let panel = Panel::from_series(vec!["A".into()], vec![bars]).unwrap();
        let funding = FundingSchedule::Periodic {
            amount: 1_000.0,
            period: Period::Month,
            tz: "America/New_York".into(),
            start: None,
        };
        let report = Backtest::funded(funding, free())
            .run(&panel, &mut Idle)
            .unwrap();

        let flows: Vec<f64> = report.equity.iter().map(|p| p.flow).collect();
        assert_eq!(flows, vec![1_000.0, 0.0, 1_000.0, 1_000.0]);
        assert_eq!(report.metrics.contributed, 3_000.0);
    }

    /// A schedule that cannot be honoured stops the run rather than quietly funding less.
    #[test]
    fn a_flow_that_falls_outside_the_calendar_fails_the_run() {
        let panel = Panel::from_series(vec!["A".into()], vec![vec![bar(1, 10.0)]]).unwrap();
        let funding = FundingSchedule::Explicit {
            flows: vec![CashFlow {
                time: 99,
                amount: 1.0,
            }],
        };
        assert!(
            Backtest::funded(funding, free())
                .run(&panel, &mut Idle)
                .is_err()
        );
    }

    /// A strategy that buys once, then re-places a protective stop under a rising price every
    /// bar. Without replacement each bar would leave another live sell order behind.
    struct RatchetingStop {
        tag: crate::model::OrderTag,
        placed_entry: bool,
        stop: f64,
        fills: std::rc::Rc<std::cell::RefCell<Vec<Fill>>>,
    }

    impl Strategy for RatchetingStop {
        fn on_bar(&mut self, ctx: &Ctx<'_>) -> Vec<Order> {
            let mut orders = Vec::new();
            if !self.placed_entry {
                self.placed_entry = true;
                orders.push(Order::buy(0, 10.0));
                return orders;
            }
            if ctx.position(0).qty > 0.0 {
                // Trail 5 below the close, ratcheting up only -- a level that changes every bar,
                // which is exactly what a fixed `TrailingStop { offset }` cannot express.
                self.stop = self.stop.max(ctx.mark(0).unwrap_or(0.0) - 5.0);
                orders.push(Order::stop(0, Side::Short, 10.0, self.stop).tagged(self.tag));
            }
            orders
        }
        fn on_fill(&mut self, fill: &Fill) {
            self.fills.borrow_mut().push(*fill);
        }
    }

    /// The property order tags exist for: N placements of the same tag leave one resting order.
    #[test]
    fn a_tagged_order_replaces_its_predecessor_rather_than_stacking() {
        // Rise to 30, then collapse through every stop level the strategy ever set.
        let panel = single(&[10.0, 12.0, 14.0, 16.0, 20.0, 30.0, 1.0, 1.0]);
        let fills = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let mut strategy = RatchetingStop {
            tag: 7,
            placed_entry: false,
            stop: 0.0,
            fills: fills.clone(),
        };
        let exec = SimExecution::new(Commission::None, Slippage::None);
        let report = Backtest::new(10_000.0, exec)
            .run(&panel, &mut strategy)
            .unwrap();

        // One buy, one stop-out. Were the stops stacking, the crash bar would have filled every
        // one of the five resting sells and opened a 40-share short.
        let fills = fills.borrow();
        assert_eq!(fills.len(), 2, "expected entry + one stop, got {fills:?}");
        assert_eq!(report.trades.len(), 1);
        assert_eq!(
            report.equity.last().unwrap().position,
            0.0,
            "flat after the stop, not short"
        );

        // The fill carries the tag, which is how a strategy knows its stop fired rather than an
        // exit it placed itself.
        assert_eq!(fills[0].tag, None, "the entry was anonymous");
        assert_eq!(fills[1].tag, Some(7), "the stop is identifiable");
    }

    /// Replacement is scoped per symbol: one tag can mean "my stop" across the whole book.
    #[test]
    fn the_same_tag_on_two_symbols_does_not_collide() {
        let bars = |prices: &[f64]| -> Vec<Bar> {
            prices
                .iter()
                .enumerate()
                .map(|(i, &p)| bar(i as u32 + 1, p))
                .collect()
        };
        let panel = Panel::from_series(
            vec!["A".into(), "B".into()],
            vec![bars(&[10.0, 10.0, 1.0]), bars(&[10.0, 10.0, 10.0])],
        )
        .unwrap();

        struct TwoStops(bool);
        impl Strategy for TwoStops {
            fn on_bar(&mut self, _ctx: &Ctx<'_>) -> Vec<Order> {
                if std::mem::replace(&mut self.0, true) {
                    return Vec::new();
                }
                vec![
                    Order::buy(0, 10.0),
                    Order::buy(1, 10.0),
                    // Same tag, different symbols: both must survive.
                    Order::stop(0, Side::Short, 10.0, 5.0).tagged(1),
                    Order::stop(1, Side::Short, 10.0, 5.0).tagged(1),
                ]
            }
        }

        let exec = SimExecution::new(Commission::None, Slippage::None);
        let report = Backtest::new(10_000.0, exec)
            .run(&panel, &mut TwoStops(false))
            .unwrap();
        // A's stop fires on the collapse; B's is still resting and its position is intact.
        assert_eq!(report.trades.len(), 1, "only A stopped out");
        assert_eq!(report.trades[0].symbol, 0);
    }
}
