//! The `qtfwob` command-line shell over the engine library.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use mdfwob_core::analysis::{ActionTable, AdjustmentMode, Interval, load_actions};

use crate::commission::{Commission, Slippage};
use crate::engine::Backtest;
use crate::execution::{Lot, SimExecution};
use crate::feed::{FeedOptions, load_bars};
use crate::funding::{FundingSchedule, Period};
use crate::metrics::Metrics;
use crate::strategy::{BuyHold, SmaCross, Strategy};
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
  strategy:  buy-hold | sma-cross:FAST,SLOW

Options:
  --capital N            lump sum on the first bar (default 100000)
  --deposit N --every P  recurring contribution; P = weekly|monthly|quarterly|yearly
  --commission SPEC      none | per-share:X | per-trade:X | percent:X
                         bounded:PER_SHARE,MIN,MAX_PCT  (a real broker schedule)
  --slippage SPEC        none | bps:X | per-share:X
  --fractional           allow fractional shares (default: whole shares)
  --extended             include pre/post-market (default: regular hours only)
  --session HH:MM-HH:MM  override the session window
  --tz IANA              timezone the session is expressed in
  --adjust MODE          raw | split-only (default) | total-return
  --actions FILE.toml    corporate actions ([actions] table)
  --from DATE --to DATE  backtest window (YYYY-MM-DD, both inclusive)
  --no-sidecar           resample from source, ignoring any .bars.fwob")]
struct BacktestArgs {
    /// Tick or bar FWOB file.
    path: PathBuf,
    /// An optional interval token and a required strategy token (see below).
    #[arg(value_name = "TOKEN", num_args = 0..)]
    tokens: Vec<String>,
    /// Lump sum deposited on the first bar.
    #[arg(long, default_value_t = 100_000.0)]
    capital: f64,
    /// Recurring contribution, deposited on the first bar of every `--every` period.
    #[arg(long, default_value_t = 0.0)]
    deposit: f64,
    /// How often `--deposit` lands: weekly | monthly | quarterly | yearly.
    #[arg(long)]
    every: Option<String>,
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
    /// Allow fractional shares (default: whole shares, as a venue actually trades).
    #[arg(long)]
    fractional: bool,
    /// Start of the backtest window: `YYYY-MM-DD` (inclusive) or an RFC3339 instant.
    #[arg(long)]
    from: Option<String>,
    /// End of the backtest window: `YYYY-MM-DD` (inclusive, whole day) or an RFC3339 instant.
    #[arg(long)]
    to: Option<String>,
}

/// Resolves `YYYY-MM-DD` or an RFC3339 instant to an epoch second.
///
/// A bare date is local midnight in `tz`; as an `end` it means the *whole* day, so it resolves to
/// the last second before the next midnight. Anything else would silently drop the final session.
fn parse_time(text: &str, tz: &str, end: bool) -> Result<u32> {
    let seconds = if let Ok(date) = text.parse::<jiff::civil::Date>() {
        let zoned = date
            .in_tz(tz)
            .with_context(|| format!("{text:?} is not a valid date in timezone {tz:?}"))?;
        if end {
            zoned
                .tomorrow()
                .context("date is at the end of the representable range")?
                .timestamp()
                .as_second()
                - 1
        } else {
            zoned.timestamp().as_second()
        }
    } else {
        text.parse::<jiff::Timestamp>()
            .with_context(|| {
                format!("{text:?} is neither a YYYY-MM-DD date nor an RFC3339 instant")
            })?
            .as_second()
    };
    u32::try_from(seconds).with_context(|| format!("{text:?} is outside the representable range"))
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
        )
        .with_lot(if self.fractional {
            Lot::Fractional
        } else {
            Lot::default()
        });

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
        let start = self
            .from
            .as_deref()
            .map(|text| parse_time(text, &self.tz, false))
            .transpose()?;
        let end = self
            .to
            .as_deref()
            .map(|text| parse_time(text, &self.tz, true))
            .transpose()?;
        if let (Some(start), Some(end)) = (start, end)
            && start > end
        {
            bail!("--from is after --to");
        }
        let feed = FeedOptions {
            interval,
            tz: self.tz.clone(),
            hours: self.session.clone(),
            use_rth: !self.extended,
            fill: self.fill,
            start,
            end,
            adjust,
            actions,
            use_sidecar: !self.no_sidecar,
        };
        let (symbol, bars) = load_bars(&self.path, &feed)?;
        if bars.is_empty() {
            bail!("no bars to backtest in {}", self.path.display());
        }

        // The CLI is single-symbol today; the engine takes a panel, so wrap the one series.
        let panel = Panel::from_series(vec![symbol.clone()], vec![bars])?;
        let funding = self.funding(panel.times())?;

        if self.sweep {
            return self.run_sweep(&symbol, &panel, exec, funding, &spec);
        }

        let mut strategy = parse_strategy(&spec)?;
        let report = Backtest::funded(funding, exec).run(&panel, strategy.as_mut())?;
        let m = &report.metrics;
        println!("symbol            {symbol}");
        println!("bars              {}", report.equity.len());
        println!("trades            {}", m.num_trades);
        println!("win rate          {:.1}%", m.win_rate * 100.0);
        println!("contributed       {:.2}", m.contributed);
        println!("end equity        {:.2}", m.end_equity);
        println!("total return      {:.2}%", m.total_return * 100.0);
        // TWR scores the strategy; IRR scores this investor's schedule. They coincide only when
        // every dollar arrived on day one, so printing both keeps the distinction in view.
        println!("TWR               {:.2}%", m.twr * 100.0);
        println!("IRR (annual)      {:.2}%", m.irr * 100.0);
        println!("CAGR              {:.2}%", m.cagr * 100.0);
        println!("max drawdown      {:.2}%", m.max_drawdown * 100.0);
        println!("sharpe            {:.3}", m.sharpe);
        println!("sortino           {:.3}", m.sortino);
        println!("calmar            {:.3}", m.calmar);
        println!("turnover          {:.2}x/yr", m.turnover);
        println!("bars per year     {:.1}", m.periods_per_year);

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

    /// Resolves `--capital` and `--deposit/--every` into one schedule on the panel's calendar.
    ///
    /// Materializing both up front and merging them means the engine sees a single flat list, and
    /// any impossible flow is reported before the run starts rather than part-way through it.
    fn funding(&self, times: &[u32]) -> Result<FundingSchedule> {
        let mut flows = FundingSchedule::Lump {
            amount: self.capital,
        }
        .materialize(times)?;

        match (&self.every, self.deposit) {
            (Some(token), amount) => {
                if amount == 0.0 {
                    bail!("--every without a non-zero --deposit contributes nothing");
                }
                let period = Period::parse(token).with_context(|| {
                    format!("unknown --every {token:?}; use weekly, monthly, quarterly, or yearly")
                })?;
                flows.extend(
                    FundingSchedule::Periodic {
                        amount,
                        period,
                        tz: self.tz.clone(),
                        start: None,
                    }
                    .materialize(times)?,
                );
            }
            (None, deposit) if deposit != 0.0 => {
                bail!("--deposit needs --every to say how often it lands");
            }
            (None, _) => {}
        }

        if flows.is_empty() {
            bail!("the run has no funding; pass --capital or --deposit with --every");
        }
        flows.sort_by_key(|flow| flow.time);
        Ok(FundingSchedule::Explicit { flows })
    }

    /// Runs every parameter combination in `spec` and prints a leaderboard ranked by `--metric`.
    fn run_sweep(
        self,
        symbol: &str,
        panel: &Panel,
        exec: SimExecution,
        funding: FundingSchedule,
        spec: &str,
    ) -> Result<()> {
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
            let report = Backtest::funded(funding.clone(), exec).run(panel, strategy.as_mut())?;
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
            "{:>4}  {:<22} {:>7} {:>9} {:>8} {:>9} {:>8} {:>8}",
            "rank", "strategy", "trades", "TWR%", "IRR%", "maxDD%", "sharpe", "calmar"
        );
        for (i, (label, m)) in rows.iter().take(self.top).enumerate() {
            println!(
                "{:>4}  {:<22} {:>7} {:>9.2} {:>8.2} {:>9.2} {:>8.3} {:>8.3}",
                i + 1,
                label,
                m.num_trades,
                m.twr * 100.0,
                m.irr * 100.0,
                m.max_drawdown * 100.0,
                m.sharpe,
                m.calmar
            );
        }
        Ok(())
    }
}

fn parse_strategy(spec: &str) -> Result<Box<dyn Strategy>> {
    let (name, params) = spec.split_once(':').unwrap_or((spec, ""));
    match name {
        "buy-hold" => Ok(Box::new(BuyHold::new(0))),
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
        other => bail!("unknown strategy {other:?}; available: buy-hold, sma-cross"),
    }
}

fn parse_commission(spec: &str) -> Result<Commission> {
    let (kind, value) = spec.split_once(':').unwrap_or((spec, ""));
    Ok(match kind {
        "none" => Commission::None,
        "per-share" => Commission::PerShare(value.parse().context("per-share value")?),
        "per-trade" => Commission::PerTrade(value.parse().context("per-trade value")?),
        "percent" => Commission::Percent(value.parse().context("percent value")?),
        "bounded" => {
            let nums: Vec<f64> = value
                .split(',')
                .filter(|s| !s.is_empty())
                .map(str::parse)
                .collect::<Result<_, _>>()
                .context("bounded takes PER_SHARE,MIN,MAX_PCT, e.g. bounded:0.005,1.00,0.01")?;
            let [per_share, min, max_pct] = nums[..] else {
                bail!("bounded needs PER_SHARE,MIN,MAX_PCT, e.g. bounded:0.005,1.00,0.01");
            };
            Commission::Bounded {
                per_share,
                min,
                max_pct,
            }
        }
        other => bail!(
            "unknown commission {other:?}; use none | per-share:X | per-trade:X | percent:X | \
             bounded:PER_SHARE,MIN,MAX_PCT"
        ),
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
