//! Rendering a backtest to a chart by reusing `mdfwob-core`'s plotting: the
//! market bars as candles, with the equity curve and drawdown as stacked panels.

use std::path::Path;

use anyhow::Result;
use mdfwob_core::analysis::plot::{PlotOptions, Series, render};

use crate::metrics::BacktestReport;
use crate::model::Bar;

/// Writes an equity/drawdown chart (over the price candles) to a PNG at `path`.
pub fn write_chart(path: &Path, symbol: &str, bars: &[Bar], report: &BacktestReport) -> Result<()> {
    // Equity curve, one value per bar (aligned to `bars`).
    let equity: Vec<Option<f64>> = report.equity.iter().map(|p| Some(p.equity)).collect();

    // Percent drawdown from the running equity peak (0 or negative).
    let mut peak = f64::NEG_INFINITY;
    let drawdown: Vec<Option<f64>> = report
        .equity
        .iter()
        .map(|p| {
            peak = peak.max(p.equity);
            Some(if peak > 0.0 {
                (p.equity / peak - 1.0) * 100.0
            } else {
                0.0
            })
        })
        .collect();

    let m = &report.metrics;
    let opts = PlotOptions {
        width: 1600,
        height: 900,
        title: format!(
            "{symbol}  backtest   return {:.1}%   maxDD {:.1}%   trades {}",
            m.total_return * 100.0,
            m.max_drawdown * 100.0,
            m.num_trades
        ),
        tz: jiff::tz::TimeZone::UTC,
        panels: vec![
            Series {
                label: "equity".into(),
                values: equity,
            },
            Series {
                label: "drawdown %".into(),
                values: drawdown,
            },
        ],
        ..Default::default()
    };

    render(bars, &opts).write_png(path)
}
