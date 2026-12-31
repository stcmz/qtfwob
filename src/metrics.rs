//! Backtest performance metrics computed from the equity curve and closed trades.
//!
//! Two numbers here are routinely confused, and the difference matters more than any other choice
//! in this module:
//!
//! - **TWR** (time-weighted return) chains per-bar returns with each bar's cash flow removed from
//!   the base. It measures the *strategy*, and is unaffected by when money arrived.
//! - **IRR** (money-weighted, via [`xirr`]) discounts the actual flows. It measures the
//!   *investor's outcome* under one particular contribution schedule.
//!
//! **Rank strategies on TWR; describe an outcome with IRR.** Selecting on IRR fits the contribution
//! dates as much as the strategy — a rule that happens to buy just before a payday looks brilliant
//! and is not.
//!
//! For the same reason, drawdown, Sharpe and Sortino are all computed over the TWR index rather
//! than raw equity: a deposit lifts equity without being a gain, and would otherwise show up as
//! recovery from a drawdown that never happened. With a single lump sum the two coincide exactly.
//!
//! Annualization does not use the nominal bar interval. It is measured from the equity curve's own
//! timestamps — `(n-1)` steps across the actual span — so a daily series correctly reports ~252
//! periods per year rather than 365, holidays included, with no interval to thread through and get
//! wrong.

use crate::funding::CashFlow;
use crate::model::Trade;

/// Mean tropical year, matching the Gregorian calendar's average.
const SECONDS_PER_YEAR: f64 = 31_556_952.0;
/// XIRR is quoted on a simple `/365` day count, the market convention.
const XIRR_DAYS_PER_YEAR: f64 = 365.0;

/// One mark-to-market sample of the account at a bar close.
#[derive(Debug, Clone, Copy)]
pub struct EquityPoint {
    pub time: u32,
    pub equity: f64,
    pub cash: f64,
    /// Signed position size held into this bar's close.
    pub position: f64,
    /// Investor cash that landed at the *start* of this bar (`+` deposit, `-` withdrawal). Recorded
    /// as actually moved, not as scheduled, so the metrics reconcile with the account.
    pub flow: f64,
}

/// Summary performance of a run.
///
/// Serializable so a run can be recorded verbatim in the registry — the trial count that a
/// deflated Sharpe needs is only trustworthy if the numbers beside it were never retyped.
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub struct Metrics {
    /// Net investor capital put in (deposits less withdrawals).
    pub contributed: f64,
    pub end_equity: f64,
    /// `end_equity / contributed - 1`. Simple and intuitive, but **not comparable across funding
    /// schedules** — money that arrived in the last month had no time to compound.
    pub total_return: f64,
    /// Time-weighted return: cash-flow neutral, for ranking strategies.
    pub twr: f64,
    /// Money-weighted (internal) rate of return, annualized. `0.0` when it cannot be bracketed.
    pub irr: f64,
    /// Annualized growth rate of the TWR index.
    pub cagr: f64,
    /// Deepest peak-to-trough fall of the TWR index, as a positive fraction.
    pub max_drawdown: f64,
    /// Annualized Sharpe (excess over a zero risk-free rate).
    pub sharpe: f64,
    /// Annualized Sortino: like Sharpe, but only downside deviation is treated as risk.
    pub sortino: f64,
    /// `cagr / max_drawdown` — return per unit of worst loss.
    pub calmar: f64,
    /// Notional traded per year as a multiple of average equity.
    pub turnover: f64,
    /// Executions, including a position opened and still held.
    pub num_fills: usize,
    /// Closed round trips. Zero while a position is open and never exited.
    pub num_trades: usize,
    /// Share of closed trades that were profitable; `NaN` when none have closed.
    pub win_rate: f64,
    /// Mean PnL of the winning trades; `NaN` when none won.
    pub avg_win: f64,
    /// Mean PnL of the losing trades, as a **positive** magnitude; `NaN` when none lost.
    pub avg_loss: f64,
    /// `avg_win / avg_loss` — how many losers one winner pays for.
    ///
    /// This is the number a trend-follower is actually managed to. A rule designed to take many
    /// small losses and let a few winners run reports a *low* win rate by construction, and
    /// judging it on that alone reads a working strategy as a broken one. Win rate and payoff are
    /// only meaningful together: the break-even payoff is `(1 - win_rate) / win_rate`, so a 35%
    /// win rate needs a payoff above 1.86 and a 60% win rate needs only 0.67.
    ///
    /// `NaN` when either side is empty — a run with no losing trade has no payoff ratio, it has
    /// too little history.
    pub payoff: f64,
    /// Mean PnL per closed trade: `win_rate * avg_win - (1 - win_rate) * avg_loss`.
    ///
    /// The single number that decides whether the edge is positive. Currency, not a ratio, so it
    /// is comparable across strategies only at the same position size.
    pub expectancy: f64,
    /// Gross profit divided by gross loss. `f64::INFINITY` when nothing lost.
    pub profit_factor: f64,
    /// Mean days a closed position was held, entry fill to exit fill.
    pub avg_hold_days: f64,
    /// Bars per year implied by the equity curve's timestamps, used for annualization.
    pub periods_per_year: f64,
}

/// The full result of a backtest.
#[derive(Debug, Clone)]
pub struct BacktestReport {
    pub equity: Vec<EquityPoint>,
    pub trades: Vec<Trade>,
    pub metrics: Metrics,
}

/// Computes summary [`Metrics`] from the equity curve and closed trades.
///
/// `traded_notional` is the run's total `|qty * price|`, used for turnover.
/// Per-bar returns with the bar's own inflow removed from the base.
///
/// The flow lands before the bar is marked, so the capital at risk over the step is the previous
/// close plus that flow — which makes this exact under our timing convention, not a Dietz
/// approximation. Exposed because the shape of this series (its skew and kurtosis) is what
/// [`crate::validate::deflated_sharpe`] needs to discount a Sharpe honestly.
pub fn bar_returns(equity: &[EquityPoint]) -> Vec<f64> {
    equity
        .windows(2)
        .map(|w| {
            let base = w[0].equity + w[1].flow;
            if base.abs() > f64::EPSILON {
                w[1].equity / base - 1.0
            } else {
                0.0
            }
        })
        .collect()
}

pub fn compute_metrics(
    equity: &[EquityPoint],
    trades: &[Trade],
    traded_notional: f64,
    fills: usize,
) -> Metrics {
    let contributed: f64 = equity.iter().map(|p| p.flow).sum();
    let end_equity = equity.last().map_or(0.0, |p| p.equity);
    let total_return = if contributed > 0.0 {
        end_equity / contributed - 1.0
    } else {
        0.0
    };

    let returns = bar_returns(equity);

    // Growth of one unit: the equity curve with contributions factored out.
    let mut index = 1.0_f64;
    let mut peak = 1.0_f64;
    let mut max_drawdown = 0.0_f64;
    for r in &returns {
        index *= 1.0 + r;
        peak = peak.max(index);
        if peak > 0.0 {
            max_drawdown = max_drawdown.max((peak - index) / peak);
        }
    }
    let twr = index - 1.0;

    let years = span_years(equity);
    let periods_per_year = match (returns.len(), years) {
        (n, Some(y)) if n > 0 && y > 0.0 => n as f64 / y,
        _ => 0.0,
    };
    let annualize = if periods_per_year > 0.0 {
        periods_per_year.sqrt()
    } else {
        0.0
    };

    let cagr = match years {
        // A negative index means the account was wiped past zero; a fractional power of it is not
        // a real number, so report no growth rate rather than a NaN.
        Some(y) if y > 0.0 && index > 0.0 => index.powf(1.0 / y) - 1.0,
        _ => 0.0,
    };

    let (mean, sd) = mean_sd(&returns);
    let sharpe = if sd > 0.0 { mean / sd * annualize } else { 0.0 };
    let downside = downside_deviation(&returns);
    let sortino = if downside > 0.0 {
        mean / downside * annualize
    } else {
        0.0
    };
    let calmar = if max_drawdown > 0.0 {
        cagr / max_drawdown
    } else {
        0.0
    };

    let avg_equity = if equity.is_empty() {
        0.0
    } else {
        equity.iter().map(|p| p.equity).sum::<f64>() / equity.len() as f64
    };
    let turnover = match years {
        Some(y) if y > 0.0 && avg_equity > 0.0 => traded_notional / avg_equity / y,
        _ => 0.0,
    };

    let irr = equity
        .last()
        .and_then(|last| {
            let flows: Vec<CashFlow> = equity
                .iter()
                .filter(|p| p.flow != 0.0)
                .map(|p| CashFlow {
                    time: p.time,
                    amount: p.flow,
                })
                .collect();
            xirr(
                &flows,
                CashFlow {
                    time: last.time,
                    amount: last.equity,
                },
            )
        })
        .unwrap_or(0.0);

    let wins = trades.iter().filter(|t| t.pnl > 0.0).count();
    // Undefined rather than zero when nothing has closed. Reporting 0% for a fully invested
    // buy-and-hold reads as "every trade lost" when the truth is "no trade has finished".
    let win_rate = if trades.is_empty() {
        f64::NAN
    } else {
        wins as f64 / trades.len() as f64
    };
    let payoffs = trade_payoffs(trades);

    Metrics {
        contributed,
        end_equity,
        total_return,
        twr,
        irr,
        cagr,
        max_drawdown,
        sharpe,
        sortino,
        calmar,
        turnover,
        num_fills: fills,
        num_trades: trades.len(),
        win_rate,
        avg_win: payoffs.avg_win,
        avg_loss: payoffs.avg_loss,
        payoff: payoffs.payoff,
        expectancy: payoffs.expectancy,
        profit_factor: payoffs.profit_factor,
        avg_hold_days: payoffs.avg_hold_days,
        periods_per_year,
    }
}

/// The shape of the closed trades, as distinct from how many of them won.
struct Payoffs {
    avg_win: f64,
    avg_loss: f64,
    payoff: f64,
    expectancy: f64,
    profit_factor: f64,
    avg_hold_days: f64,
}

/// Splits closed trades into winners and losers and summarizes each side.
///
/// A trade at exactly zero PnL counts as neither, matching `win_rate`'s `pnl > 0.0` test: it moves
/// the expectancy (through the divisor) without claiming to be a win or a loss.
fn trade_payoffs(trades: &[Trade]) -> Payoffs {
    let mut gross_win = 0.0;
    let mut gross_loss = 0.0; // positive magnitude
    let (mut wins, mut losses) = (0usize, 0usize);
    let mut held = 0.0;
    for trade in trades {
        if trade.pnl > 0.0 {
            gross_win += trade.pnl;
            wins += 1;
        } else if trade.pnl < 0.0 {
            gross_loss -= trade.pnl;
            losses += 1;
        }
        held += f64::from(trade.exit_time.saturating_sub(trade.entry_time));
    }

    let mean = |total: f64, n: usize| {
        if n == 0 { f64::NAN } else { total / n as f64 }
    };
    let avg_win = mean(gross_win, wins);
    let avg_loss = mean(gross_loss, losses);
    Payoffs {
        avg_win,
        avg_loss,
        // NaN propagates through the division on its own, which is the answer we want: with no
        // loser yet, the ratio is unknown rather than infinite.
        payoff: avg_win / avg_loss,
        expectancy: if trades.is_empty() {
            f64::NAN
        } else {
            (gross_win - gross_loss) / trades.len() as f64
        },
        profit_factor: if gross_loss > 0.0 {
            gross_win / gross_loss
        } else if gross_win > 0.0 {
            f64::INFINITY
        } else {
            f64::NAN
        },
        avg_hold_days: if trades.is_empty() {
            f64::NAN
        } else {
            held / trades.len() as f64 / 86_400.0
        },
    }
}

/// Years covered by the curve, or `None` when it is too short to span any time.
fn span_years(equity: &[EquityPoint]) -> Option<f64> {
    let (first, last) = (equity.first()?, equity.last()?);
    let span = f64::from(last.time.checked_sub(first.time)?);
    (span > 0.0).then_some(span / SECONDS_PER_YEAR)
}

fn mean_sd(returns: &[f64]) -> (f64, f64) {
    if returns.len() < 2 {
        return (0.0, 0.0);
    }
    let n = returns.len() as f64;
    let mean = returns.iter().sum::<f64>() / n;
    let var = returns.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}

/// Root-mean-square of the negative returns, with zero as the target. Upside volatility is not
/// risk, which is the whole point of preferring this to the plain standard deviation.
fn downside_deviation(returns: &[f64]) -> f64 {
    if returns.len() < 2 {
        return 0.0;
    }
    let sum: f64 = returns.iter().map(|r| r.min(0.0).powi(2)).sum();
    (sum / (returns.len() as f64 - 1.0)).sqrt()
}

/// Annualized internal rate of return over irregularly spaced flows.
///
/// `flows` use the account's sign convention (`+` = deposit); `terminal` is the account's closing
/// value. Returns `None` when no rate in `(-100%, +1000%]` zeroes the present value — which happens
/// when there are no flows, or when every flow points the same way.
pub fn xirr(flows: &[CashFlow], terminal: CashFlow) -> Option<f64> {
    if flows.is_empty() {
        return None;
    }
    let t0 = flows.iter().map(|f| f.time).min()?;
    // From the investor's side a deposit is money out, so its sign flips; the terminal value is
    // the money that comes back.
    let mut points: Vec<(f64, f64)> = flows
        .iter()
        .map(|f| (years_from(t0, f.time), -f.amount))
        .collect();
    points.push((years_from(t0, terminal.time), terminal.amount));

    let npv = |rate: f64| -> f64 {
        points
            .iter()
            .map(|(t, amount)| amount / (1.0 + rate).powf(*t))
            .sum()
    };

    let (mut lo, mut hi) = (-0.999_999_f64, 10.0_f64);
    let (mut f_lo, f_hi) = (npv(lo), npv(hi));
    if !f_lo.is_finite() || !f_hi.is_finite() || f_lo.signum() == f_hi.signum() {
        return None;
    }
    // Bisection rather than Newton: slower, but it cannot diverge, and an IRR solver that
    // occasionally reports nonsense is worse than one that takes 200 cheap iterations.
    for _ in 0..200 {
        let mid = (lo + hi) / 2.0;
        let f_mid = npv(mid);
        if f_mid.signum() == f_lo.signum() {
            lo = mid;
            f_lo = f_mid;
        } else {
            hi = mid;
        }
    }
    let rate = (lo + hi) / 2.0;
    rate.is_finite().then_some(rate)
}

fn years_from(origin: u32, time: u32) -> f64 {
    (f64::from(time) - f64::from(origin)) / 86_400.0 / XIRR_DAYS_PER_YEAR
}

#[cfg(test)]
mod tests {
    use super::*;

    const DAY: u32 = 86_400;

    fn point(time: u32, equity: f64, flow: f64) -> EquityPoint {
        EquityPoint {
            time,
            equity,
            cash: equity,
            position: 0.0,
            flow,
        }
    }

    /// 100 in, 200 out a year later, is exactly 100%/yr.
    #[test]
    fn xirr_doubles_in_a_year() {
        let rate = xirr(
            &[CashFlow {
                time: 0,
                amount: 100.0,
            }],
            CashFlow {
                time: 365 * DAY,
                amount: 200.0,
            },
        )
        .unwrap();
        assert!((rate - 1.0).abs() < 1e-9, "got {rate}");
    }

    /// 100 now, 100 in a year, 220 back after two. Solving `100x^2 + 100x - 220 = 0` by hand gives
    /// `x = (-1 + sqrt(9.8)) / 2`, so the rate is that less one.
    #[test]
    fn xirr_matches_a_hand_solved_two_flow_case() {
        let rate = xirr(
            &[
                CashFlow {
                    time: 0,
                    amount: 100.0,
                },
                CashFlow {
                    time: 365 * DAY,
                    amount: 100.0,
                },
            ],
            CashFlow {
                time: 730 * DAY,
                amount: 220.0,
            },
        )
        .unwrap();
        let expected = (9.8_f64.sqrt() - 1.0) / 2.0 - 1.0;
        assert!(
            (rate - expected).abs() < 1e-9,
            "got {rate}, want {expected}"
        );
    }

    #[test]
    fn xirr_reports_a_loss_as_a_negative_rate() {
        let rate = xirr(
            &[CashFlow {
                time: 0,
                amount: 1_000.0,
            }],
            CashFlow {
                time: 365 * DAY,
                amount: 900.0,
            },
        )
        .unwrap();
        assert!((rate + 0.1).abs() < 1e-9, "got {rate}");
    }

    /// Money in and no money back has no rate that balances; saying so beats inventing one.
    #[test]
    fn xirr_declines_to_answer_when_it_cannot_bracket() {
        assert!(
            xirr(
                &[CashFlow {
                    time: 0,
                    amount: 100.0
                }],
                CashFlow {
                    time: 365 * DAY,
                    amount: 0.0
                },
            )
            .is_none()
        );
        assert!(
            xirr(
                &[],
                CashFlow {
                    time: 0,
                    amount: 1.0
                }
            )
            .is_none()
        );
    }

    /// The property that *defines* time-weighted return: the same market path must score the same
    /// TWR whether the investor drip-feeds or pays a lump up front. IRR must not, since the two
    /// investors genuinely did differently.
    #[test]
    fn twr_is_invariant_to_the_funding_schedule_but_irr_is_not() {
        // Three annual marks, each +10% on whatever is invested.
        let year = 365 * DAY;
        let lump = [
            point(0, 300.0, 300.0),
            point(year, 330.0, 0.0),
            point(2 * year, 363.0, 0.0),
        ];
        // The same +10% steps, but 100 arrives at the start of each year.
        let drip = [
            point(0, 100.0, 100.0),
            point(year, 220.0, 100.0),     // (100 + 100) * 1.1
            point(2 * year, 352.0, 100.0), // (220 + 100) * 1.1
        ];
        let a = compute_metrics(&lump, &[], 0.0, 0);
        let b = compute_metrics(&drip, &[], 0.0, 0);

        assert!((a.twr - 0.21).abs() < 1e-9, "lump twr {}", a.twr);
        assert!((b.twr - 0.21).abs() < 1e-9, "drip twr {}", b.twr);
        assert!(
            (a.twr - b.twr).abs() < 1e-9,
            "TWR must not see the schedule: {} vs {}",
            a.twr,
            b.twr
        );
        // Both put in 300; the drip investor put it in later, so ends with less in the account.
        assert!((a.contributed - 300.0).abs() < 1e-9);
        assert!((b.contributed - 300.0).abs() < 1e-9);
        assert!(b.end_equity < a.end_equity);

        // Lump: 300 in, 363 back after two years, so exactly 10%/yr.
        assert!((a.irr - 0.1).abs() < 1e-6, "lump irr {}", a.irr);
        // Drip: solving `100x^2 + 100x - 252 = 0` by hand gives `x = (sqrt(11.08) - 1) / 2`. The
        // same market, the same TWR, and a visibly different investor outcome — which is precisely
        // why the two numbers are both reported and never interchanged.
        let expected = (11.08_f64.sqrt() - 1.0) / 2.0 - 1.0;
        assert!((b.irr - expected).abs() < 1e-6, "drip irr {}", b.irr);
        assert!(b.irr > a.irr);
    }

    /// A deposit is not a recovery. Measuring drawdown on raw equity would let a contribution paper
    /// over a loss; on the TWR index it cannot.
    #[test]
    fn a_deposit_does_not_heal_a_drawdown() {
        // Down 50%, then 100 is added, then flat.
        let curve = [
            point(0, 100.0, 100.0),
            point(DAY, 50.0, 0.0),
            point(2 * DAY, 150.0, 100.0),
        ];
        let m = compute_metrics(&curve, &[], 0.0, 0);
        assert!(
            (m.max_drawdown - 0.5).abs() < 1e-9,
            "drawdown was {}",
            m.max_drawdown
        );
        assert!((m.twr + 0.5).abs() < 1e-9, "twr was {}", m.twr);
        // Raw equity ended above its start, which is exactly the illusion being avoided.
        assert!(m.end_equity > curve[0].equity);
    }

    /// Daily bars skip weekends, so a "1d" series does not deliver 365 samples a year. Deriving the
    /// rate from the timestamps gets this right for free; taking it from the interval token would
    /// overstate the sample count by 45% and inflate every Sharpe by ~19%.
    #[test]
    fn annualization_is_measured_from_the_calendar_not_the_nominal_interval() {
        // A stylized trading calendar: five daily bars, then a two-day weekend, repeating.
        let mut curve = Vec::new();
        let mut time = 0u32;
        for i in 0..261 {
            let flow = if i == 0 { 100.0 } else { 0.0 };
            curve.push(point(time, 100.0 + f64::from(i), flow));
            time += if i % 5 == 4 { 3 * DAY } else { DAY };
        }
        let m = compute_metrics(&curve, &[], 0.0, 0);
        // 5/7 of 365.2425 is 260.9 bars a year — the weekday count, holidays aside.
        assert!(
            (m.periods_per_year - 260.9).abs() < 1.0,
            "expected ~261 periods per year, got {}",
            m.periods_per_year
        );
        assert!(
            m.periods_per_year < 300.0,
            "must not be the 365 of the token"
        );
    }

    #[test]
    fn a_steady_climb_annualizes_to_a_positive_cagr_and_no_drawdown() {
        let mut curve = vec![point(0, 100.0, 100.0)];
        for i in 1..=365u32 {
            let equity = 100.0 * 1.001_f64.powi(i as i32);
            curve.push(point(i * DAY, equity, 0.0));
        }
        let m = compute_metrics(&curve, &[], 0.0, 0);
        assert_eq!(m.max_drawdown, 0.0);
        assert!(m.cagr > 0.4 && m.cagr < 0.5, "cagr {}", m.cagr);
        assert!(m.sharpe > 0.0, "a noiseless climb is all reward, no risk");
        assert_eq!(m.sortino, 0.0, "no downside deviation to divide by");
        assert_eq!(m.calmar, 0.0, "no drawdown to divide by");
    }

    #[test]
    fn a_degenerate_curve_yields_zeros_rather_than_nans() {
        let m = compute_metrics(&[], &[], 0.0, 0);
        assert_eq!(m.end_equity, 0.0);
        assert!(m.twr.is_finite() && m.sharpe.is_finite() && m.cagr.is_finite());

        let single = [point(0, 100.0, 100.0)];
        let m = compute_metrics(&single, &[], 0.0, 0);
        assert_eq!(m.periods_per_year, 0.0, "no span, so nothing to annualize");
        assert!(m.cagr.is_finite() && m.turnover.is_finite());
    }

    #[test]
    fn turnover_is_annualized_against_average_equity() {
        // Two years, flat at 1000, with 4000 of notional traded: 2x average equity per year.
        let curve = [point(0, 1_000.0, 1_000.0), point(730 * DAY, 1_000.0, 0.0)];
        let m = compute_metrics(&curve, &[], 4_000.0, 0);
        assert!((m.turnover - 2.0).abs() < 0.01, "turnover {}", m.turnover);
    }

    #[test]
    fn win_rate_counts_profitable_closed_trades() {
        use crate::model::Side;
        let trade = |pnl: f64| Trade {
            symbol: 0,
            entry_time: 0,
            exit_time: DAY,
            side: Side::Long,
            qty: 1.0,
            entry_price: 10.0,
            exit_price: 11.0,
            commission: 0.0,
            pnl,
            return_pct: 0.1,
        };
        let curve = [point(0, 100.0, 100.0), point(DAY, 110.0, 0.0)];
        let m = compute_metrics(&curve, &[trade(1.0), trade(-1.0), trade(2.0)], 0.0, 3);
        assert_eq!(m.num_trades, 3);
        assert!((m.win_rate - 2.0 / 3.0).abs() < 1e-9);
    }

    fn closed(pnl: f64, held_days: u32) -> Trade {
        Trade {
            symbol: 0,
            entry_time: DAY,
            exit_time: DAY + held_days * DAY,
            side: crate::model::Side::Long,
            qty: 1.0,
            entry_price: 100.0,
            exit_price: 100.0 + pnl,
            commission: 0.0,
            pnl,
            return_pct: pnl / 100.0,
        }
    }

    /// The case the payoff block exists for: a losing-looking win rate over a winning strategy.
    #[test]
    fn a_low_win_rate_with_a_high_payoff_is_a_positive_edge() {
        // Three small losses, one large win: cis's stated shape.
        let trades = [
            closed(-100.0, 5),
            closed(-100.0, 3),
            closed(-100.0, 4),
            closed(900.0, 60),
        ];
        let p = trade_payoffs(&trades);
        assert_eq!(p.avg_win, 900.0);
        assert_eq!(p.avg_loss, 100.0, "reported as a positive magnitude");
        assert_eq!(p.payoff, 9.0);
        assert_eq!(p.expectancy, 150.0, "(900 - 300) / 4");
        assert_eq!(p.profit_factor, 3.0);
        assert_eq!(p.avg_hold_days, 18.0, "(5 + 3 + 4 + 60) / 4");

        // The 25% win rate alone would read as failure; the break-even payoff is what disputes it.
        let win_rate = 0.25;
        assert!(
            p.payoff > (1.0 - win_rate) / win_rate,
            "3.0 is the bar, 9.0 clears it"
        );
    }

    /// The break-even identity the report prints, checked rather than asserted in a comment.
    #[test]
    fn expectancy_is_zero_exactly_at_the_break_even_payoff() {
        // 40% win rate: break-even payoff is 0.6/0.4 = 1.5.
        let trades = [
            closed(150.0, 1),
            closed(150.0, 1),
            closed(-100.0, 1),
            closed(-100.0, 1),
            closed(-100.0, 1),
        ];
        let p = trade_payoffs(&trades);
        assert_eq!(p.payoff, 1.5);
        assert!(p.expectancy.abs() < 1e-12, "got {}", p.expectancy);
        assert_eq!(p.profit_factor, 1.0);
    }

    /// An empty side has no ratio. Reporting 0 would claim the losers were free.
    #[test]
    fn a_missing_side_is_undefined_rather_than_zero() {
        let only_wins = [closed(100.0, 1)];
        let p = trade_payoffs(&only_wins);
        assert!(p.avg_loss.is_nan(), "no losing trade");
        assert!(p.payoff.is_nan(), "no payoff ratio without a loser");
        assert_eq!(p.profit_factor, f64::INFINITY);
        assert_eq!(p.expectancy, 100.0);

        let none: [Trade; 0] = [];
        let p = trade_payoffs(&none);
        assert!(p.expectancy.is_nan() && p.avg_hold_days.is_nan());
    }

    /// A scratch trade is neither a win nor a loss, but it did consume a slot.
    #[test]
    fn a_flat_trade_dilutes_expectancy_without_counting_as_either_side() {
        let trades = [closed(100.0, 1), closed(0.0, 1)];
        let p = trade_payoffs(&trades);
        assert_eq!(p.avg_win, 100.0);
        assert!(p.avg_loss.is_nan());
        assert_eq!(p.expectancy, 50.0, "averaged over both trades");
    }
}
