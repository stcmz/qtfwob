//! The `qtfwob` command-line shell over the engine library.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use mdfwob_core::analysis::{ActionTable, AdjustmentMode, Interval, load_actions};

use crate::alloc::{Cadence, EqualWeight, Rebalancer, SignalTilt, WeightAdapter, Weights};
use crate::commission::{Commission, Slippage};
use crate::config::Experiment;
use crate::deploy::{Deployed, DeploymentPolicy};
use crate::engine::Backtest;
use crate::execution::{Lot, SimExecution};
use crate::feed::FeedOptions;
use crate::funding::{FundingSchedule, Period};
use crate::ic::{cross_sectional_ic, decay_curve};
use crate::metrics::Metrics;
use crate::registry;
use crate::signal::parse_signal;
use crate::strategy::{BuyHold, SmaCross, Strategy};
use crate::sweep::{SweepMetric, expand_params};
use crate::universe::Panel;
use crate::validate;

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
    /// Score a signal's predictive power without trading it.
    Ic(IcArgs),
    /// Run an experiment described by a TOML file, recording it for provenance.
    Run(RunArgs),
}

impl Cli {
    pub fn run(self) -> Result<()> {
        match self.command {
            Command::Backtest(args) => args.run(),
            Command::Ic(args) => args.run(),
            Command::Run(args) => args.run(),
        }
    }
}

/// Flags that describe *which bars to read*, shared by every subcommand that reads bars.
///
/// One definition so a window or an adjustment mode cannot come to mean different things in
/// different subcommands — a signal scored on raw prices and a strategy run on adjusted ones would
/// silently be studying two different assets.
#[derive(Args)]
struct FeedArgs {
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
    /// Start of the window: `YYYY-MM-DD` (inclusive) or an RFC3339 instant.
    #[arg(long)]
    from: Option<String>,
    /// End of the window: `YYYY-MM-DD` (inclusive, whole day) or an RFC3339 instant.
    #[arg(long)]
    to: Option<String>,
}

impl FeedArgs {
    fn resolve(&self, interval: Option<Interval>) -> Result<FeedOptions> {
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
        Ok(FeedOptions {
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
        })
    }
}

#[derive(Args)]
#[command(override_usage = "qtfwob backtest PATH... [INTERVAL] STRATEGY [OPTIONS]")]
#[command(after_help = "Tokens (any order):
  paths:     one or more .fwob files; several make it a portfolio run
  interval:  1s 5m 1h 1d ...   (required for a tick file; ignored for a bar file)
  strategy:  single-symbol   buy-hold | sma-cross:FAST,SLOW
             portfolio       equal-weight | signal-tilt:SIGNAL:GAIN

Options:
  --capital N            lump sum on the first bar (default 100000)
  --deposit N --every P  recurring contribution; P = weekly|monthly|quarterly|yearly
  --commission SPEC      none | per-share:X | per-trade:X | percent:X
                         bounded:PER_SHARE,MIN,MAX_PCT  (a real broker schedule)
  --slippage SPEC        none | bps:X | per-share:X
  --fractional           allow fractional shares (default: whole shares)
  --rebalance SPEC       always | bars:N | weekly | monthly (default) | quarterly | yearly
  --band F               no-trade band as a fraction of equity (default 0.02)
  --max-turnover F       cap on traded value per rebalance (default 1.0)
  --cash-first           sell only what cash cannot cover; pairs with --band
  --deploy SPEC          immediate (default) | linear:BARS | gated:SIGNAL:THRESHOLD
  --extended             include pre/post-market (default: regular hours only)
  --session HH:MM-HH:MM  override the session window
  --tz IANA              timezone the session is expressed in
  --adjust MODE          raw | split-only (default) | total-return
  --actions FILE.toml    corporate actions ([actions] table)
  --from DATE --to DATE  backtest window (YYYY-MM-DD, both inclusive)
  --no-sidecar           resample from source, ignoring any .bars.fwob")]
struct BacktestArgs {
    /// One or more FWOB files, an optional interval token, and a strategy token (see below).
    #[arg(value_name = "TOKEN", num_args = 1..)]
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
    /// Metric to rank a `--sweep` by: sharpe | sortino | calmar | twr | irr | return | drawdown.
    #[arg(long, default_value = "sharpe")]
    metric: String,
    /// Show at most this many rows of a `--sweep` leaderboard.
    #[arg(long, default_value_t = 20)]
    top: usize,
    /// Allow fractional shares (default: whole shares, as a venue actually trades).
    #[arg(long)]
    fractional: bool,
    /// How often a weight strategy rebalances: always | bars:N | weekly | monthly | quarterly | yearly.
    #[arg(long, default_value = "monthly")]
    rebalance: String,
    /// No-trade band: ignore drift smaller than this fraction of equity.
    #[arg(long, default_value_t = 0.02)]
    band: f64,
    /// Cap on traded value per rebalance, as a fraction of equity.
    #[arg(long, default_value_t = 1.0)]
    max_turnover: f64,
    /// Sell only what cash cannot cover (pairs with a non-zero `--band`).
    #[arg(long)]
    cash_first: bool,
    /// How fast capital is committed: immediate | linear:BARS | gated:SIGNAL:THRESHOLD.
    #[arg(long, default_value = "immediate")]
    deploy: String,
    #[command(flatten)]
    feed: FeedArgs,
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
        let mut paths: Vec<PathBuf> = Vec::new();
        for token in &self.tokens {
            // A path is recognized by being one — an extension or an entry on disk — so files,
            // the interval, and the strategy can be given in any order.
            if token.ends_with(".fwob") || Path::new(token).exists() {
                paths.push(PathBuf::from(token));
            } else if let Some(parsed) = Interval::parse(token) {
                interval = Some(parsed?);
            } else if strategy_spec.replace(token.clone()).is_some() {
                bail!("more than one strategy token given");
            }
        }
        if paths.is_empty() {
            bail!("at least one FWOB file is required");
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

        let feed = self.feed.resolve(interval)?;
        let panel = Panel::load(&paths, &feed)?;
        let label = panel.symbols().join(", ");
        let funding = self.funding(panel.times())?;

        if self.sweep {
            return self.run_sweep(&label, &panel, exec, funding, &spec);
        }

        let mut strategy = self.strategy(&spec, panel.len())?;
        let report = Backtest::funded(funding, exec).run(&panel, strategy.as_mut())?;
        print_report(&label, &report);

        // Artifacts are per-symbol; with a panel there is one equity curve but several series, so
        // name them for the first symbol rather than inventing a combined identity.
        let primary = panel.name(0).to_string();
        if let Some(dir) = &self.output {
            let (trades, equity) =
                crate::persist::write_artifacts(dir, &primary, &report.trades, &report.equity)?;
            println!("wrote             {}", trades.display());
            println!("wrote             {}", equity.display());
        }
        if let Some(path) = &self.report {
            crate::report::write_chart(path, &primary, panel.series_of(&primary), &report)?;
            println!("wrote             {}", path.display());
        }
        Ok(())
    }

    /// Builds the strategy named by `spec`, wiring the portfolio flags in for weight strategies.
    fn strategy(&self, spec: &str, symbols: usize) -> Result<Box<dyn Strategy>> {
        build_strategy(
            spec,
            symbols,
            Rebalancer::new(self.band, self.max_turnover, self.cash_first),
            &self.rebalance,
            &self.deploy,
            &self.feed.tz,
        )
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
                        tz: self.feed.tz.clone(),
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

        // (spec, metrics, (per-bar sharpe, observations, skew, kurtosis))
        type Row = (String, Metrics, (f64, usize, f64, f64));
        let mut rows: Vec<Row> = Vec::with_capacity(combos.len());
        for combo in &combos {
            let run_spec = if params.is_empty() {
                name.to_string()
            } else {
                format!("{name}:{}", combo.join(","))
            };
            let mut strategy = self.strategy(&run_spec, panel.len())?;
            let report = Backtest::funded(funding.clone(), exec).run(panel, strategy.as_mut())?;
            // Deflation needs the per-bar returns' shape, not just their Sharpe: negative skew and
            // fat tails make the same number less impressive.
            let returns = crate::metrics::bar_returns(&report.equity);
            let (skew, kurt) = validate::moments(&returns);
            let per_bar = if report.metrics.periods_per_year > 0.0 {
                report.metrics.sharpe / report.metrics.periods_per_year.sqrt()
            } else {
                0.0
            };
            rows.push((
                run_spec,
                report.metrics,
                (per_bar, returns.len(), skew, kurt),
            ));
        }
        rows.sort_by(|a, b| metric.score(&b.1).total_cmp(&metric.score(&a.1)));

        // Every cell is a trial, whether or not it was the one reported. Counting them is what
        // makes the deflated Sharpe meaningful rather than decorative.
        let trials = rows.len();

        println!(
            "{symbol}   bars {}   runs {}   ranked by {}",
            panel.bars(),
            trials,
            self.metric
        );
        println!(
            "{:>4}  {:<22} {:>7} {:>9} {:>8} {:>9} {:>8} {:>8} {:>7}",
            "rank", "strategy", "trades", "TWR%", "IRR%", "maxDD%", "sharpe", "calmar", "DSR"
        );
        for (i, (label, m, (per_bar, n, skew, kurt))) in rows.iter().take(self.top).enumerate() {
            let dsr = validate::deflated_sharpe(*per_bar, trials, *n, *skew, *kurt);
            println!(
                "{:>4}  {:<22} {:>7} {:>9.2} {:>8.2} {:>9.2} {:>8.3} {:>8.3} {:>7.3}",
                i + 1,
                label,
                m.num_trades,
                m.twr * 100.0,
                m.irr * 100.0,
                m.max_drawdown * 100.0,
                m.sharpe,
                m.calmar,
                dsr
            );
        }
        println!(
            "\nDSR is the probability this Sharpe beats the best of {trials} lucky draws; \
             ~0.95+ survives its own search."
        );
        Ok(())
    }
}

#[derive(Args)]
#[command(after_help = "Signals:
  mom:N        trailing N-bar return (momentum)
  dist:N       distance from the N-bar SMA, as a fraction (mean reversion)
  rsi:N vol:N ret:simple ret:log sma:N ema:N dema:N   (any mdfwob indicator)
  -SPEC        invert any of the above

Reading the output:
  IC is a rank correlation, so honest daily-bar numbers are small: |IC| around
  0.03 is a real edge, and anything past ~0.15 is more likely a bug. The t-stat
  is optimistic at long horizons, where overlapping windows share bars.")]
struct IcArgs {
    /// One or more tick or bar FWOB files.
    #[arg(value_name = "PATH", required = true)]
    paths: Vec<PathBuf>,
    /// Signal to score, e.g. `rsi:14`, `mom:20`, `-dist:50`.
    #[arg(long)]
    signal: String,
    /// Forward-return horizons in bars.
    #[arg(long, default_value = "1,5,20,60", value_delimiter = ',')]
    horizons: Vec<usize>,
    /// Bar interval, e.g. `1d` (required for tick files, ignored for bar files).
    #[arg(long)]
    interval: Option<String>,
    #[command(flatten)]
    feed: FeedArgs,
}

impl IcArgs {
    fn run(self) -> Result<()> {
        if self.horizons.contains(&0) {
            bail!("a horizon of 0 bars has no forward return to correlate against");
        }
        let signal = parse_signal(&self.signal)?;
        let interval = match &self.interval {
            Some(token) => Some(
                Interval::parse(token)
                    .with_context(|| format!("unknown --interval {token:?}"))??,
            ),
            None => None,
        };
        let feed = self.feed.resolve(interval)?;
        let panel = Panel::load(&self.paths, &feed)?;

        println!("signal   {}", signal.name());
        println!("bars     {}   symbols {}", panel.bars(), panel.len());
        println!();

        let width = 15;
        print!("{:<8}", "symbol");
        for h in &self.horizons {
            print!("{:>width$}", format!("h={h}"));
        }
        println!();

        // Time-series IC, one row per symbol: "when this signal is high for this stock, does
        // this stock rise?" — the timing question.
        let mut sums = vec![(0.0, 0usize); self.horizons.len()];
        for s in 0..panel.len() as crate::universe::SymbolId {
            print!("{:<8}", panel.name(s));
            for (col, result) in decay_curve(signal.as_ref(), panel.series(s), &self.horizons)
                .iter()
                .enumerate()
            {
                if result.ic.is_finite() {
                    sums[col].0 += result.ic;
                    sums[col].1 += 1;
                    print!(
                        "{:>width$}",
                        format!("{:+.3} ({:+.1})", result.ic, result.t_stat)
                    );
                } else {
                    print!("{:>width$}", "-");
                }
            }
            println!();
        }
        if panel.len() > 1 {
            print!("{:<8}", "mean");
            for (sum, count) in &sums {
                match count {
                    0 => print!("{:>width$}", "-"),
                    n => print!("{:>width$}", format!("{:+.3}", sum / *n as f64)),
                }
            }
            println!();
        }

        // Cross-sectional IC: "does today's highest-scoring symbol beat today's lowest?" — the
        // picking question, and a different claim entirely from any row above.
        if panel.len() >= 3 {
            println!();
            println!("cross-sectional (ranking symbols against each other on each date)");
            for &h in &self.horizons {
                let result = cross_sectional_ic(signal.as_ref(), &panel, h);
                if result.ic.is_finite() {
                    println!(
                        "  h={:<4} IC {:+.4}   t {:+.2}   dates {}",
                        h, result.ic, result.t_stat, result.n
                    );
                } else {
                    println!("  h={h:<4} not enough overlapping symbols");
                }
            }
        } else {
            println!();
            println!(
                "(cross-sectional IC needs at least 3 symbols; got {})",
                panel.len()
            );
        }
        Ok(())
    }
}

/// Builds a strategy from a spec, wiring in the portfolio and deployment settings.
///
/// One definition shared by `backtest` and `run`, so a spec cannot mean two different things
/// depending on whether it arrived on the command line or in a config file.
fn build_strategy(
    spec: &str,
    symbols: usize,
    rebalancer: Rebalancer,
    rebalance: &str,
    deploy: &str,
    tz: &str,
) -> Result<Box<dyn Strategy>> {
    let (name, params) = spec.split_once(':').unwrap_or((spec, ""));
    let cadence = Cadence::parse(rebalance, tz)?;
    let policy = DeploymentPolicy::parse(deploy)?;

    match name {
        "equal-weight" => Ok(Box::new(WeightAdapter::new(
            Deployed::new(EqualWeight, policy),
            rebalancer,
            cadence,
        )?)),
        "signal-tilt" => {
            let (signal, gain) = params
                .rsplit_once(':')
                .context("signal-tilt needs SIGNAL:GAIN, e.g. signal-tilt:-dist:20:0.5")?;
            let base = Weights::new(vec![1.0 / symbols as f64; symbols])?;
            let tilt = SignalTilt {
                base,
                signal: parse_signal(signal)?,
                gain: gain.parse().context("signal-tilt gain must be a number")?,
                // One name may reach twice its equal share before the cap binds.
                cap: 2.0 / symbols as f64,
            };
            Ok(Box::new(WeightAdapter::new(
                Deployed::new(tilt, policy),
                rebalancer,
                cadence,
            )?))
        }
        _ => {
            if symbols > 1 {
                bail!(
                    "{name:?} trades a single symbol, but {symbols} were given; use \
                     equal-weight or signal-tilt for a panel"
                );
            }
            parse_strategy(spec)
        }
    }
}

fn print_report(label: &str, report: &crate::metrics::BacktestReport) {
    let m = &report.metrics;
    println!("symbol            {label}");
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
}

#[derive(Args)]
struct RunArgs {
    /// TOML experiment file. See `experiment.example.toml`.
    config: PathBuf,
    /// Append a record of this run to `<DIR>/runs.jsonl`.
    #[arg(long)]
    registry: Option<PathBuf>,
    /// Run the `test` window instead of `train`.
    ///
    /// The holdout is spendable once. Naming it explicitly is deliberate friction — a window you
    /// have to ask for by name is one you cannot burn by forgetting which config you loaded.
    #[arg(long)]
    test: bool,
}

impl RunArgs {
    fn run(self) -> Result<()> {
        let experiment = Experiment::load(&self.config)?;
        let window = if self.test {
            experiment.period.test.as_ref()
        } else {
            experiment.period.train.as_ref()
        };

        let interval = match &experiment.data.interval {
            Some(token) => Some(
                Interval::parse(token).with_context(|| format!("unknown interval {token:?}"))??,
            ),
            None => None,
        };
        let adjust = AdjustmentMode::from_token(&experiment.data.adjust).with_context(|| {
            format!(
                "unknown [data] adjust {:?}; expected raw, split-only, or total-return",
                experiment.data.adjust
            )
        })?;
        let actions = match &experiment.data.actions {
            Some(path) => load_actions(path)?,
            None => ActionTable::default(),
        };
        let tz = experiment.data.tz.clone();
        let feed = FeedOptions {
            interval,
            tz: tz.clone(),
            hours: None,
            use_rth: experiment.data.use_rth,
            fill: false,
            start: window.map(|w| parse_time(&w[0], &tz, false)).transpose()?,
            end: window.map(|w| parse_time(&w[1], &tz, true)).transpose()?,
            adjust,
            actions,
            use_sidecar: true,
        };

        let panel = Panel::load(&experiment.paths(), &feed)?;
        let label = panel.symbols().join(", ");

        let mut flows = FundingSchedule::Lump {
            amount: experiment.funding.capital,
        }
        .materialize(panel.times())?;
        if let Some(token) = &experiment.funding.every {
            let period = Period::parse(token)
                .with_context(|| format!("unknown [funding] every {token:?}"))?;
            flows.extend(
                FundingSchedule::Periodic {
                    amount: experiment.funding.deposit,
                    period,
                    tz: tz.clone(),
                    start: None,
                }
                .materialize(panel.times())?,
            );
        }
        flows.sort_by_key(|flow| flow.time);
        let funding = FundingSchedule::Explicit { flows };

        let exec = SimExecution::new(
            parse_commission(&experiment.costs.commission)?,
            parse_slippage(&experiment.costs.slippage)?,
        )
        .with_lot(if experiment.costs.fractional {
            Lot::Fractional
        } else {
            Lot::default()
        });

        let mut strategy = build_strategy(
            &experiment.strategy.kind,
            panel.len(),
            Rebalancer::new(
                experiment.portfolio.band,
                experiment.portfolio.max_turnover,
                experiment.portfolio.cash_first,
            ),
            &experiment.portfolio.rebalance,
            &experiment.strategy.deploy,
            &tz,
        )?;
        let report = Backtest::funded(funding, exec).run(&panel, strategy.as_mut())?;

        println!(
            "window            {}",
            if self.test { "test" } else { "train" }
        );
        print_report(&label, &report);

        if let Some(dir) = &self.registry {
            let record = build_record(&experiment, &panel, &report, self.test);
            registry::append(dir, &record)?;
            let trials = registry::trials(dir, &record.family)?;
            println!("registry          {} (trial {trials})", record.run_id);
        }
        Ok(())
    }
}

/// Builds the provenance record for a run.
///
/// The data fingerprint carries the *actual* first and last bar times rather than the requested
/// window, so a run against an archive that has since grown does not silently compare against one
/// that saw different bars.
fn build_record(
    experiment: &Experiment,
    panel: &Panel,
    report: &crate::metrics::BacktestReport,
    test: bool,
) -> registry::RunRecord {
    let times = panel.times();
    let fingerprint = format!(
        "{}|{}|{}|{}|{}",
        panel.symbols().join(","),
        experiment.data.interval.as_deref().unwrap_or("native"),
        experiment.data.adjust,
        times.first().copied().unwrap_or(0),
        times.last().copied().unwrap_or(0),
    );
    let config = toml::to_string(experiment).unwrap_or_default();
    let config_hash = registry::hash(&config);

    let mut params = std::collections::BTreeMap::new();
    params.insert("strategy".into(), experiment.strategy.kind.clone());
    params.insert("deploy".into(), experiment.strategy.deploy.clone());
    params.insert("rebalance".into(), experiment.portfolio.rebalance.clone());
    params.insert("band".into(), experiment.portfolio.band.to_string());
    params.insert("commission".into(), experiment.costs.commission.clone());
    params.insert("window".into(), if test { "test" } else { "train" }.into());

    registry::RunRecord {
        run_id: format!("{config_hash}-{}", registry::hash(&fingerprint)),
        config_hash,
        git_sha: registry::git_sha(Path::new(".")),
        data_fingerprint: registry::hash(&fingerprint),
        // The family groups everything that differs only by parameters, which is what a trial
        // count has to span.
        family: experiment
            .strategy
            .kind
            .split(':')
            .next()
            .unwrap_or("unknown")
            .to_string(),
        timestamp: times.last().copied().unwrap_or(0),
        params,
        metrics: report.metrics,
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
