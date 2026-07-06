//! Backtest performance metrics computed from the equity curve and closed trades.

use crate::model::Trade;

/// One mark-to-market sample of the account at a bar close.
#[derive(Debug, Clone, Copy)]
pub struct EquityPoint {
    pub time: u32,
    pub equity: f64,
    pub cash: f64,
    /// Signed position size held into this bar's close.
    pub position: f64,
}

/// Summary performance of a run.
#[derive(Debug, Clone, Copy)]
pub struct Metrics {
    pub start_equity: f64,
    pub end_equity: f64,
    pub total_return: f64,
    pub max_drawdown: f64,
    /// Per-bar Sharpe (mean / stdev of bar returns); annualize in a later pass.
    pub sharpe: f64,
    pub num_trades: usize,
    pub win_rate: f64,
}

/// The full result of a backtest.
#[derive(Debug, Clone)]
pub struct BacktestReport {
    pub equity: Vec<EquityPoint>,
    pub trades: Vec<Trade>,
    pub metrics: Metrics,
}

/// Computes summary [`Metrics`] from the equity curve and closed trades.
pub fn compute_metrics(equity: &[EquityPoint], trades: &[Trade], start_capital: f64) -> Metrics {
    let end_equity = equity.last().map_or(start_capital, |p| p.equity);
    let total_return = if start_capital != 0.0 {
        end_equity / start_capital - 1.0
    } else {
        0.0
    };

    let returns: Vec<f64> = equity
        .windows(2)
        .filter(|w| w[0].equity != 0.0)
        .map(|w| w[1].equity / w[0].equity - 1.0)
        .collect();
    let sharpe = sharpe_ratio(&returns);

    let mut peak = f64::NEG_INFINITY;
    let mut max_drawdown = 0.0_f64;
    for point in equity {
        peak = peak.max(point.equity);
        if peak > 0.0 {
            max_drawdown = max_drawdown.max((peak - point.equity) / peak);
        }
    }

    let wins = trades.iter().filter(|t| t.pnl > 0.0).count();
    let win_rate = if trades.is_empty() {
        0.0
    } else {
        wins as f64 / trades.len() as f64
    };

    Metrics {
        start_equity: start_capital,
        end_equity,
        total_return,
        max_drawdown,
        sharpe,
        num_trades: trades.len(),
        win_rate,
    }
}

fn sharpe_ratio(returns: &[f64]) -> f64 {
    if returns.len() < 2 {
        return 0.0;
    }
    let n = returns.len() as f64;
    let mean = returns.iter().sum::<f64>() / n;
    let var = returns.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let sd = var.sqrt();
    if sd == 0.0 { 0.0 } else { mean / sd }
}
