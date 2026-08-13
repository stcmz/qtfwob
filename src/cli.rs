//! The `qtfwob` command-line shell over the engine library.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use mdfwob_core::analysis::{ActionTable, AdjustmentMode, Interval, load_actions};

use crate::commission::{Commission, Slippage};
use crate::engine::Backtest;
use crate::execution::SimExecution;
use crate::feed::{FeedOptions, load_bars};
use crate::metrics::Metrics;
use crate::strategy::{SmaCross, Strategy};
use crate::sweep::{SweepMetric, expand_params};
use crate::universe::Panel;

#[derive(Parser)]
#[command(name = "qtfwob", version)]
#[command(about = "Backtest trading strategies over FWOB market data")]
pub struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Backtest a strategy over a tick or bar FWOB file.
    Backtest(BacktestArgs),
}

impl Cli {
    pub fn run(self) -> Result<()> {
        match self.command {
            Command::Backtest(args) => args.run(),
        }
    }
}

#[derive(Args)]
#[command(override_usage = "qtfwob backtest PATH [INTERVAL] STRATEGY [OPTIONS]")]
#[command(after_help = "Tokens (any order):
  interval:  1s 5m 1h 1d ...   (required for a tick file; ignored for a bar file)
  strategy:  sma-cross:FAST,SLOW

Options:
  --capital N            starting cash (default 100000)
  --commission SPEC      none | per-share:X | per-trade:X | percent:X
  --slippage SPEC        none | bps:X | per-share:X
  --extended             include pre/post-market (default: regular hours only)
  --session HH:MM-HH:MM  override the session window
  --tz IANA              timezone the session is expressed in
  --adjust MODE          raw | split-only (default) | total-return
  --actions FILE.toml    corporate actions ([actions] table)
  --no-sidecar           resample from source, ignoring any .bars.fwob")]
struct BacktestArgs {
    /// Tick or bar FWOB file.
    path: PathBuf,
    /// An optional interval token and a required strategy token (see below).
    #[arg(value_name = "TOKEN", num_args = 0..)]
    tokens: Vec<String>,
    /// Starting cash.
    #[arg(long, default_value_t = 100_000.0)]
    capital: f64,
    /// Commission model: none | per-share:X | per-trade:X | percent:X.
    #[arg(long, default_value = "none")]
    commission: String,
    /// Slippage model: none | bps:X | per-share:X.
    #[arg(long, default_value = "none")]
    slippage: String,
    /// Write `<symbol>.trades.fwob` and `<symbol>.equity.fwob` into this directory.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Write an equity/drawdown chart to this PNG file.
    #[arg(long)]
    report: Option<PathBuf>,
    /// Run every parameter combination in the strategy spec's `{a,b,...}` sets and rank them.
    #[arg(long)]
    sweep: bool,
    /// Metric to rank a `--sweep` by: sharpe | return | drawdown.
    #[arg(long, default_value = "sharpe")]
    metric: String,
    /// Show at most this many rows of a `--sweep` leaderboard.
    #[arg(long, default_value_t = 20)]
    top: usize,
    /// Include pre/post-market activity (default: regular trading hours only).
    #[arg(long)]
    extended: bool,
    /// Session window as HH:MM-HH:MM, overriding the regular/extended default.
    #[arg(long)]
    session: Option<String>,
    /// IANA timezone the session is expressed in.
    #[arg(long, default_value = mdfwob_core::analysis::config::DEFAULT_TZ)]
    tz: String,
    /// Emit flat bars for empty buckets inside a session.
    #[arg(long)]
    fill: bool,
    /// Corporate-action handling: raw | split-only | total-return.
    #[arg(long, default_value = "split-only")]
    adjust: String,
    /// TOML file holding an `[actions]` table (other sections are ignored).
    #[arg(long)]
    actions: Option<PathBuf>,
    /// Ignore any materialized `<symbol>.<interval>.bars.fwob` and resample from the source.
    #[arg(long)]
    no_sidecar: bool,
}

impl BacktestArgs {
    fn run(self) -> Result<()> {
        let mut interval = None;
        let mut strategy_spec = None;
        for token in &self.tokens {
            if let Some(parsed) = Interval::parse(token) {
                interval = Some(parsed?);
            } else if strategy_spec.replace(token.clone()).is_some() {
                bail!("more than one strategy token given");
            }
        }
        let spec = strategy_spec.context("a strategy is required, e.g. sma-cross:20,50")?;
        let exec = SimExecution::new(
            parse_commission(&self.commission)?,
            parse_slippage(&self.slippage)?,
        );

        let adjust = AdjustmentMode::from_token(&self.adjust).with_context(|| {
            format!(
                "unknown --adjust {:?}; expected raw, split-only, or total-return",
                self.adjust
            )
        })?;
        let actions = match &self.actions {
            Some(path) => load_actions(path)?,
            None => ActionTable::default(),
        };
        if adjust != AdjustmentMode::Raw && actions.is_empty() {
            // Silence here would look identical to "this symbol never split", so say it once.
            tracing::warn!(
                "no corporate actions loaded; pass --actions FILE.toml if this symbol has splits"
            );
        }
        let feed = FeedOptions {
            interval,
            tz: self.tz.clone(),
            hours: self.session.clone(),
            use_rth: !self.extended,
            fill: self.fill,
            adjust,
            actions,
            use_sidecar: !self.no_sidecar,
            ..Default::default()
        };
        let (symbol, bars) = load_bars(&self.path, &feed)?;
        if bars.is_empty() {
            bail!("no bars to backtest in {}", self.path.display());
        }

        // The CLI is single-symbol today; the engine takes a panel, so wrap the one series.
        let panel = Panel::from_series(vec![symbol.clone()], vec![bars])?;

        if self.sweep {
            return self.run_sweep(&symbol, &panel, exec, &spec);
        }

        let mut strategy = parse_strategy(&spec)?;
        let report = Backtest::new(self.capital, exec).run(&panel, strategy.as_mut());
        let m = &report.metrics;
        println!("symbol            {symbol}");
        println!("bars              {}", report.equity.len());
        println!("trades            {}", m.num_trades);
        println!("win rate          {:.1}%", m.win_rate * 100.0);
        println!("start equity      {:.2}", m.start_equity);
        println!("end equity        {:.2}", m.end_equity);
        println!("total return      {:.2}%", m.total_return * 100.0);
        println!("max drawdown      {:.2}%", m.max_drawdown * 100.0);
        println!("sharpe (per-bar)  {:.3}", m.sharpe);

        if let Some(dir) = &self.output {
            let (trades, equity) =
                crate::persist::write_artifacts(dir, &symbol, &report.trades, &report.equity)?;
            println!("wrote             {}", trades.display());
            println!("wrote             {}", equity.display());
        }
        if let Some(path) = &self.report {
            crate::report::write_chart(path, &symbol, panel.series_of(&symbol), &report)?;
            println!("wrote             {}", path.display());
        }
        Ok(())
    }

    /// Runs every parameter combination in `spec` and prints a leaderboard ranked by `--metric`.
    fn run_sweep(self, symbol: &str, panel: &Panel, exec: SimExecution, spec: &str) -> Result<()> {
        let (name, params) = spec.split_once(':').unwrap_or((spec, ""));
        let metric = SweepMetric::parse(&self.metric)?;
        let combos = expand_params(params)?;

        let mut rows: Vec<(String, Metrics)> = Vec::with_capacity(combos.len());
        for combo in &combos {
            let run_spec = if params.is_empty() {
                name.to_string()
            } else {
                format!("{name}:{}", combo.join(","))
            };
            let mut strategy = parse_strategy(&run_spec)?;
            let report = Backtest::new(self.capital, exec).run(panel, strategy.as_mut());
            rows.push((run_spec, report.metrics));
        }
        rows.sort_by(|a, b| metric.score(&b.1).total_cmp(&metric.score(&a.1)));

        println!(
            "{symbol}   bars {}   runs {}   ranked by {}",
            panel.bars(),
            rows.len(),
            self.metric
        );
        println!(
            "{:>4}  {:<22} {:>7} {:>10} {:>9} {:>8}",
            "rank", "strategy", "trades", "return%", "maxDD%", "sharpe"
        );
        for (i, (label, m)) in rows.iter().take(self.top).enumerate() {
            println!(
                "{:>4}  {:<22} {:>7} {:>10.2} {:>9.2} {:>8.3}",
                i + 1,
                label,
                m.num_trades,
                m.total_return * 100.0,
                m.max_drawdown * 100.0,
                m.sharpe
            );
        }
        Ok(())
    }
}

fn parse_strategy(spec: &str) -> Result<Box<dyn Strategy>> {
    let (name, params) = spec.split_once(':').unwrap_or((spec, ""));
    match name {
        "sma-cross" => {
            let nums: Vec<usize> = params
                .split(',')
                .filter(|s| !s.is_empty())
                .map(str::parse)
                .collect::<Result<_, _>>()
                .context("sma-cross parameters must be integers, e.g. sma-cross:20,50")?;
            let [fast, slow] = nums[..] else {
                bail!("sma-cross needs FAST,SLOW, e.g. sma-cross:20,50");
            };
            Ok(Box::new(SmaCross::new(0, fast, slow)))
        }
        other => bail!("unknown strategy {other:?}; available: sma-cross"),
    }
}

fn parse_commission(spec: &str) -> Result<Commission> {
    let (kind, value) = spec.split_once(':').unwrap_or((spec, ""));
    Ok(match kind {
        "none" => Commission::None,
        "per-share" => Commission::PerShare(value.parse().context("per-share value")?),
        "per-trade" => Commission::PerTrade(value.parse().context("per-trade value")?),
        "percent" => Commission::Percent(value.parse().context("percent value")?),
        other => bail!("unknown commission {other:?}; use none|per-share:X|per-trade:X|percent:X"),
    })
}

fn parse_slippage(spec: &str) -> Result<Slippage> {
    let (kind, value) = spec.split_once(':').unwrap_or((spec, ""));
    Ok(match kind {
        "none" => Slippage::None,
        "bps" => Slippage::Bps(value.parse().context("bps value")?),
        "per-share" => Slippage::PerShare(value.parse().context("per-share value")?),
        other => bail!("unknown slippage {other:?}; use none|bps:X|per-share:X"),
    })
}
