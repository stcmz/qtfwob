//! The `qtfwob` command-line shell over the engine library.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use mdfwob_core::analysis::{ActionTable, AdjustmentMode, Interval, load_actions};

use rayon::prelude::*;

use crate::alloc::{Cadence, EqualWeight, Rebalancer, SignalTilt, WeightAdapter, Weights};
use crate::cis::Cis;
use crate::commission::{Commission, Slippage};
use crate::config::Experiment;
use crate::deploy::{Deployed, DeploymentPolicy};
use crate::engine::Backtest;
use crate::execution::{Lot, SimExecution};
use crate::feed::FeedOptions;
use crate::funding::{FundingSchedule, Period};
use crate::ic::{cross_sectional_ic, decay_curve};
use crate::metrics::Metrics;
use crate::model::SymbolId;
use crate::registry;
use crate::signal::parse_signal;
use crate::strategy::{BuyHold, SmaCross, Strategy};
use crate::sweep::{SweepMetric, expand_params};
use crate::universe::Panel;
use crate::validate;

/// Help text is the only documentation most people read, so the examples live here as constants
/// and are parsed by a test — see `every_help_example_parses`. An example that no longer works is
/// worse than no example: it is a confident instruction to do something that fails.
const CLI_AFTER_HELP: &str = "Examples:
  qtfwob ic MSFT.fwob AAPL.fwob 1d --signal mom:20
  qtfwob bt MSFT.fwob 1d rth sma-cross:50,200 --commission per-share:0.005
  qtfwob wf experiment.toml

Three questions, in that order. `ic` asks whether the signal orders the future
at all, before a trading rule can flatter it. `bt` asks whether the edge
survives costs. `wf` asks whether it was there all along, or only in the window
it was fitted to. Failing one does not earn the next.";

const BT_AFTER_HELP: &str = "Two ways in, one operation: command-line tokens, or an experiment
TOML recording the same run. Passing both is refused rather than resolved by
precedence -- a run and the file describing it must not be able to disagree.

Tokens (any order), matching mdfwob:
  paths:     one or more .fwob files; several make it a portfolio run
  interval:  1s 5m 1h 1d ...  (a tick file needs one; a bar file ignores it)
  rth:       restrict to regular trading hours (default: extended)
  range:     START..END, either side optional (`..2026-01-01` is valid)
  strategy:  single-symbol   buy-hold | sma-cross:FAST,SLOW
             portfolio       equal-weight | signal-tilt:SIGNAL:GAIN
                             cis[:RISK,STOP_ATR,TRAIL_ATR,TOP]

Examples:
  hold one name across a decade of extended-hours daily bars
    qtfwob bt MSFT.fwob 1d 2016-01-01..2026-01-01 buy-hold

  a crossover on regular hours, priced with a real broker's schedule
    qtfwob bt MSFT.fwob 1d rth sma-cross:50,200 --commission bounded:0.0035,0.35,0.01

  dollar-cost averaging: $1000 a month on top of the opening capital
    qtfwob bt SPY.fwob 1d buy-hold --capital 10000 --deposit 1000 --every monthly

  intraday, with slippage, over one half-year
    qtfwob bt MSFT.fwob 5m rth 2026-01-01..2026-07-01 sma-cross:20,60 --slippage bps:2

  an equal-weight book, rebalanced quarterly, ignoring drift under 2%
    qtfwob bt AAPL.fwob MSFT.fwob 1d equal-weight --rebalance quarterly --band 0.02

  the same book tilted by 20-bar momentum, capping turnover per rebalance
    qtfwob bt AAPL.fwob MSFT.fwob 1d signal-tilt:mom:20:0.5 --max-turnover 0.25

  trend-following across a universe, gated on the market's own 200-day trend
    qtfwob bt *.fwob SPY.fwob 1d rth cis --benchmark SPY

  rank every crossover pair in the set (quote the braces for the shell)
    qtfwob bt MSFT.fwob 1d 'sma-cross:{10,20,50},{100,200}' --sweep --metric sortino

  keep the trades, the equity curve and a chart
    qtfwob bt MSFT.fwob 1d buy-hold --output runs/ --report equity.png

  run an experiment file, recording it for later comparison
    qtfwob bt experiment.toml --registry runs/

  spend the holdout -- once, and on purpose
    qtfwob bt experiment.toml --test --i-am-burning-the-holdout";

const IC_AFTER_HELP: &str = "Signals:
  mom:N        trailing N-bar return (momentum)
  dist:N       distance from the N-bar SMA, as a fraction (mean reversion)
  rsi:N vol:N ret:simple ret:log sma:N ema:N dema:N   (any mdfwob indicator)
  -SPEC        invert any of the above

Examples:
  is 20-bar momentum worth trading on this name, and for how long
    qtfwob ic MSFT.fwob 1d --signal mom:20

  the picking question instead: does it rank these names against each other
    qtfwob ic AAPL.fwob MSFT.fwob NVDA.fwob 1d --signal mom:20

  mean reversion, inverted, scored only where it should act (note the `=`:
  a leading `-` is otherwise read as a flag)
    qtfwob ic MSFT.fwob 1d rth --signal=-dist:50 --horizons 1,3,5

Reading the output:
  IC is a rank correlation, so honest daily-bar numbers are small: |IC| around
  0.03 is a real edge, and anything past ~0.15 is more likely a bug. The t-stat
  is optimistic at long horizons, where overlapping windows share bars.

  Inverting a signal is not a second hypothesis. IC(-s) == -IC(s) exactly, so a
  promising number found by flipping the sign of a disappointing one is the same
  measurement read backwards, and costs a trial either way.";

const WF_AFTER_HELP: &str = "Each split trains on `--train` bars and is scored on the `--test` bars
that follow, with `--embargo` bars dropped between them. Only the test window is
scored: the training bars run so indicators are warm, and their equity is
discarded.

Examples:
  three years in, one year out, the default
    qtfwob wf experiment.toml

  shorter windows for a shorter history, recording every split
    qtfwob wf experiment.toml --train 252 --test 63 --registry runs/

Return-based metrics only. TWR, Sharpe and drawdown are meaningful on a
sub-window; contributed capital, IRR and total return are not, because the
capital arrived before the window opened.";

#[derive(Parser)]
#[command(name = "qtfwob", bin_name = "qtfwob", version)]
#[command(about = "Backtest trading strategies over FWOB market data")]
#[command(after_help = CLI_AFTER_HELP)]
pub struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Backtest a strategy, from command-line tokens or an experiment TOML.
    Bt(Box<BacktestArgs>),
    /// Score a signal's predictive power without trading it.
    Ic(IcArgs),
    /// Walk an experiment forward through rolling out-of-sample windows.
    Wf(WfArgs),
}

impl Cli {
    pub fn run(self) -> Result<()> {
        match self.command {
            Command::Bt(args) => (*args).run(),
            Command::Ic(args) => args.run(),
            Command::Wf(args) => args.run(),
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
    /// Restrict to regular trading hours (default: include pre/post-market).
    ///
    /// Matches `mdfwob`, where extended hours are the default and `rth` narrows it. The sidecar
    /// filename encodes this choice, so a qtfwob that defaulted the other way would ask for an
    /// `<SYM>.<INTERVAL>.rth.bars.fwob` that a `.ext.` archive does not have — and silently
    /// resample every run from ticks instead.
    #[arg(long = "use-rth")]
    use_rth: bool,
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
    /// Window start: `YYYY-MM-DD` or an RFC3339 instant. Overrides a `START..END` token's start.
    #[arg(long)]
    start: Option<String>,
    /// Window end (a bare date covers the whole local day). Overrides a `START..END` token's end.
    #[arg(long)]
    end: Option<String>,
}

impl FeedArgs {
    /// `rth_token` is the positional `rth` token, which turns regular-hours filtering on exactly
    /// as the flag does — mirroring `mdfwob`, where either spelling works and neither is required.
    /// `range` is a positional `START..END` token; the flags override either side of it.
    fn resolve(
        &self,
        interval: Option<Interval>,
        rth_token: bool,
        range: (Option<String>, Option<String>),
    ) -> Result<FeedOptions> {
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
        // A flag wins over the token's corresponding side, as in mdfwob.
        let start = self
            .start
            .clone()
            .or(range.0)
            .map(|text| parse_time(&text, &self.tz, false))
            .transpose()?;
        let end = self
            .end
            .clone()
            .or(range.1)
            .map(|text| parse_time(&text, &self.tz, true))
            .transpose()?;
        if let (Some(start), Some(end)) = (start, end)
            && start > end
        {
            bail!("the window starts after it ends");
        }
        Ok(FeedOptions {
            interval,
            tz: self.tz.clone(),
            hours: self.session.clone(),
            use_rth: self.use_rth || rth_token,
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
#[command(
    override_usage = "qtfwob bt PATH... [INTERVAL] [rth] [START..END] STRATEGY [OPTIONS]
       qtfwob bt EXPERIMENT.toml [OPTIONS]"
)]
#[command(after_help = BT_AFTER_HELP)]
struct BacktestArgs {
    /// One or more FWOB files, an optional interval token, and a strategy token (see below).
    #[arg(value_name = "TOKEN", num_args = 1.., required = true)]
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
    /// Commission model: none | per-share:X | per-trade:X | percent:X |
    /// bounded:PER_SHARE,MIN,MAX_PCT (a real broker schedule).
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
    /// Append a record of this run to `<DIR>/runs.jsonl`.
    #[arg(long)]
    registry: Option<PathBuf>,
    /// With a config, run its `test` window instead of `train`.
    #[arg(long)]
    test: bool,
    /// Confirms that spending the holdout is intended.
    ///
    /// Deliberate friction, and the flag is long and ugly on purpose. A holdout is spendable
    /// exactly once, and it is usually spent by an absent-minded rerun rather than by a decision.
    #[arg(long)]
    i_am_burning_the_holdout: bool,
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
    /// Symbol read as the market regime and never traded, e.g. `SPY` (pass its file too).
    #[arg(long)]
    benchmark: Option<String>,
    #[command(flatten)]
    feed: FeedArgs,
}

/// The positional `rth` token, mirroring `mdfwob`. Either this or `--use-rth` turns regular-hours
/// filtering on; neither is required, because extended hours are the default in both tools.
const RTH_TOKEN: &str = "rth";

/// Whether a string is shaped like a time bound, so a range token can be told from a path.
fn looks_like_bound(value: &str) -> bool {
    value.parse::<jiff::Timestamp>().is_ok()
        || value.parse::<jiff::civil::DateTime>().is_ok()
        || value.parse::<jiff::civil::Date>().is_ok()
}

/// Parses a `START..END` token, either side optional (`2024-01-01..2026-01-01`, `..2026-01-01`).
///
/// Returns `None` when the token is not range-shaped, so it falls through to path handling — a
/// relative path like `..\AAPL.fwob` must not be mistaken for an open-ended range. Mirrors
/// `mdfwob`'s parser; the duplication is deliberate for now, since mdfwob keeps this private to
/// its binary rather than in `mdfwob-core` where a consumer could share it.
fn parse_range_token(token: &str) -> Option<(Option<String>, Option<String>)> {
    let (lhs, rhs) = token.split_once("..")?;
    if lhs.is_empty() && rhs.is_empty() {
        return None;
    }
    if !lhs.is_empty() && !looks_like_bound(lhs) {
        return None;
    }
    if !rhs.is_empty() && !looks_like_bound(rhs) {
        return None;
    }
    Some((
        (!lhs.is_empty()).then(|| lhs.to_owned()),
        (!rhs.is_empty()).then(|| rhs.to_owned()),
    ))
}

/// Free-form positional tokens, sorted into what they are.
///
/// One grammar for every subcommand that takes tokens, so `rth` and `START..END` cannot mean
/// different things in `backtest` and `ic`. Anything unrecognized lands in `leftover` for the
/// caller to interpret — a strategy spec, for instance.
#[derive(Default)]
struct Tokens {
    paths: Vec<PathBuf>,
    interval: Option<Interval>,
    rth: bool,
    range: (Option<String>, Option<String>),
    leftover: Vec<String>,
}

impl Tokens {
    fn classify(tokens: &[String]) -> Result<Self> {
        let mut out = Self::default();
        for token in tokens {
            // Paths are tested first so a relative path like `..\AAPL.fwob` cannot be read as an
            // open-ended range.
            if token.ends_with(".fwob") || Path::new(token).exists() {
                out.paths.push(PathBuf::from(token));
            } else if token == RTH_TOKEN {
                out.rth = true;
            } else if let Some(parsed) = parse_range_token(token) {
                out.range = parsed;
            } else if let Some(parsed) = Interval::parse(token) {
                out.interval = Some(parsed?);
            } else {
                out.leftover.push(token.clone());
            }
        }
        if out.paths.is_empty() {
            bail!("at least one FWOB file is required");
        }
        Ok(out)
    }

    /// Refuses any token the grammar could not place, for subcommands that expect none left over.
    fn expect_no_leftover(self) -> Result<Self> {
        if let Some(unknown) = self.leftover.first() {
            bail!("unrecognized token {unknown:?}");
        }
        Ok(self)
    }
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
        // A `.toml` among the tokens means the experiment is described by a file rather than by
        // this command line. Same operation either way — only the calling protocol differs, which
        // is why this is one subcommand and not two.
        match self.config_token() {
            Some(config) => self.run_experiment(&config),
            None => self.run_tokens(),
        }
    }

    /// The `.toml` token, if one was given, and a refusal if it was mixed with inline parameters.
    fn config_token(&self) -> Option<PathBuf> {
        self.tokens
            .iter()
            .find(|t| t.ends_with(".toml"))
            .map(PathBuf::from)
    }

    /// Runs an experiment file. Run-level flags still apply; anything describing the experiment
    /// itself must live in the file, so the record and the run cannot disagree.
    fn run_experiment(&self, config: &Path) -> Result<()> {
        if self.tokens.len() > 1 {
            bail!(
                "a config describes the whole experiment; move the other tokens into it or drop \
                 the config"
            );
        }
        let experiment = Experiment::load(config)?;
        let window = if self.test {
            self.burn_the_holdout(&experiment)?
        } else {
            experiment.period.train.as_ref()
        };

        let prepared = Prepared::build(&experiment, window)?;
        let funding = prepared.funding(&experiment)?;
        let mut strategy = prepared.strategy(&experiment, prepared.panel.len())?;
        let report =
            Backtest::funded(funding, prepared.exec).run(&prepared.panel, strategy.as_mut())?;

        println!(
            "window            {}",
            if self.test { "test" } else { "train" }
        );
        print_report(&prepared.label, &report);

        if let Some(dir) = &self.registry {
            let record = build_record(&experiment, &prepared.panel, &report, self.test);
            registry::append(dir, &record)?;
            let trials = registry::trials(dir, &record.family)?;
            println!("registry          {} (trial {trials})", record.run_id);
        }
        Ok(())
    }

    /// Guards the holdout behind a second, deliberately awkward flag.
    ///
    /// The friction is the feature. A holdout is spendable exactly once, and the way it usually
    /// gets spent is not a decision but an absent-minded rerun — so the flag is long, ugly, and
    /// impossible to type by accident.
    fn burn_the_holdout<'a>(&self, experiment: &'a Experiment) -> Result<Option<&'a [String; 2]>> {
        if !self.i_am_burning_the_holdout {
            bail!(
                "--test spends the holdout, which is spendable once. Pass \
                 --i-am-burning-the-holdout as well if that is genuinely what you mean."
            );
        }
        if experiment.period.test.is_none() {
            bail!("--test was given but [period] test is not set in the config");
        }
        Ok(experiment.period.test.as_ref())
    }

    fn run_tokens(self) -> Result<()> {
        // Whatever the shared grammar cannot place is the strategy spec.
        let mut tokens = Tokens::classify(&self.tokens)?;
        if tokens.leftover.len() > 1 {
            bail!("more than one strategy token given: {:?}", tokens.leftover);
        }
        let spec = tokens
            .leftover
            .pop()
            .context("a strategy is required, e.g. sma-cross:20,50")?;
        let (paths, interval, rth_token, range) =
            (tokens.paths, tokens.interval, tokens.rth, tokens.range);
        let exec = SimExecution::new(
            parse_commission(&self.commission)?,
            parse_slippage(&self.slippage)?,
        )
        .with_lot(if self.fractional {
            Lot::Fractional
        } else {
            Lot::default()
        });

        let feed = self.feed.resolve(interval, rth_token, range)?;
        let panel = Panel::load(&paths, &feed)?;
        let label = panel.symbols().join(", ");
        let funding = self.funding(panel.times())?;

        if self.sweep {
            return self.run_sweep(&label, &panel, exec, funding, &spec);
        }

        let mut strategy = self.strategy(&spec, &panel)?;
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
    fn strategy(&self, spec: &str, panel: &Panel) -> Result<Box<dyn Strategy>> {
        build_strategy(
            spec,
            panel.len(),
            Rebalancer::new(self.band, self.max_turnover, self.cash_first),
            &self.rebalance,
            &self.deploy,
            &self.feed.tz,
            self.benchmark_id(panel)?,
        )
    }

    /// Resolves `--benchmark` against the loaded panel.
    ///
    /// A name that is not in the panel is an error rather than a silent `None`: the regime filter
    /// is the difference between trading a bear market and sitting it out, so a typo must not
    /// quietly turn it off.
    fn benchmark_id(&self, panel: &Panel) -> Result<Option<SymbolId>> {
        let Some(name) = &self.benchmark else {
            return Ok(None);
        };
        panel.id(name).map(Some).with_context(|| {
            format!(
                "--benchmark {name:?} is not among the loaded symbols ({}); pass its file too",
                panel.symbols().join(", ")
            )
        })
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
        // Cells are independent — each builds its own strategy and portfolio over a shared,
        // read-only panel — so they parallelize without coordination. Results are collected and
        // then sorted, which keeps the leaderboard identical to the serial version regardless of
        // completion order; a sweep whose ranking depended on thread scheduling would not be
        // reproducible, and reproducibility is the property the registry is built on.
        let mut rows: Vec<Row> = combos
            .par_iter()
            .map(|combo| -> Result<Row> {
                let run_spec = if params.is_empty() {
                    name.to_string()
                } else {
                    format!("{name}:{}", combo.join(","))
                };
                let mut strategy = self.strategy(&run_spec, panel)?;
                let report =
                    Backtest::funded(funding.clone(), exec).run(panel, strategy.as_mut())?;
                // Deflation needs the per-bar returns' shape, not just their Sharpe: negative skew
                // and fat tails make the same number less impressive.
                let returns = crate::metrics::bar_returns(&report.equity);
                let (skew, kurt) = validate::moments(&returns);
                let per_bar = if report.metrics.periods_per_year > 0.0 {
                    report.metrics.sharpe / report.metrics.periods_per_year.sqrt()
                } else {
                    0.0
                };
                Ok((
                    run_spec,
                    report.metrics,
                    (per_bar, returns.len(), skew, kurt),
                ))
            })
            .collect::<Result<Vec<Row>>>()?;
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
#[command(after_help = IC_AFTER_HELP)]
struct IcArgs {
    /// FWOB files, an optional interval, an optional `rth` token, and an optional `START..END`.
    #[arg(value_name = "TOKEN", num_args = 1.., required = true)]
    tokens: Vec<String>,
    /// Signal to score, e.g. `rsi:14`, `mom:20`, `-dist:50`.
    #[arg(long)]
    signal: String,
    /// Forward-return horizons in bars.
    #[arg(long, default_value = "1,5,20,60", value_delimiter = ',')]
    horizons: Vec<usize>,
    /// Bar interval, e.g. `1d`. Also accepted as a positional token.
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
        let tokens = Tokens::classify(&self.tokens)?.expect_no_leftover()?;
        let interval = match &self.interval {
            Some(token) => Some(
                Interval::parse(token)
                    .with_context(|| format!("unknown --interval {token:?}"))??,
            ),
            None => tokens.interval,
        };
        let feed = self.feed.resolve(interval, tokens.rth, tokens.range)?;
        let panel = Panel::load(&tokens.paths, &feed)?;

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
    benchmark: Option<SymbolId>,
) -> Result<Box<dyn Strategy>> {
    let (name, params) = spec.split_once(':').unwrap_or((spec, ""));
    let cadence = Cadence::parse(rebalance, tz)?;
    let policy = DeploymentPolicy::parse(deploy)?;

    match name {
        // Picks its own names and sizes its own orders, so none of the weight-layer policies
        // apply: `--rebalance`, `--band` and `--deploy` describe a target mix, and this strategy
        // never forms one. They are ignored rather than silently reinterpreted.
        "cis" => Ok(Box::new(Cis::new(Cis::parse(params)?, benchmark))),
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
    println!("fills             {}", m.num_fills);
    println!("closed trades     {}", m.num_trades);
    // A rate over nothing is not zero. Printing 0% for a still-open position reads as total loss.
    match m.num_trades {
        0 => println!("win rate          n/a"),
        _ => println!("win rate          {:.1}%", m.win_rate * 100.0),
    }
    // Win rate alone misreads any rule built on asymmetric payoffs, so the shape of the trades is
    // printed beside it rather than left for the reader to infer. `--` where a side is empty: with
    // no losing trade there is no payoff ratio, which is not the same as a payoff of zero.
    if m.num_trades > 0 {
        let or_dash = |v: f64, width: usize| match v.is_finite() {
            true => format!("{v:>width$.2}"),
            false => format!("{:>width$}", "--"),
        };
        println!(
            "avg win / loss    {} / {}",
            or_dash(m.avg_win, 1),
            or_dash(m.avg_loss, 1)
        );
        println!("payoff ratio      {}", or_dash(m.payoff, 1));
        // The bar a payoff must clear at this win rate for the edge to be positive at all.
        if m.win_rate > 0.0 && m.win_rate < 1.0 {
            println!("  break-even at   {:.2}", (1.0 - m.win_rate) / m.win_rate);
        }
        println!("expectancy/trade  {}", or_dash(m.expectancy, 1));
        println!("profit factor     {}", or_dash(m.profit_factor, 1));
        println!("avg hold          {:.1} days", m.avg_hold_days);
    }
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

/// Everything an [`Experiment`] resolves to before a strategy is chosen.
///
/// Shared by `run` and `wf` so a config cannot mean two different things depending on which
/// subcommand read it — the walk-forward windows would otherwise be scored against subtly
/// different bars than the single run they are meant to validate.
struct Prepared {
    panel: Panel,
    exec: SimExecution,
    tz: String,
    label: String,
}

impl Prepared {
    fn build(experiment: &Experiment, window: Option<&[String; 2]>) -> Result<Self> {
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
        let exec = SimExecution::new(
            parse_commission(&experiment.costs.commission)?,
            parse_slippage(&experiment.costs.slippage)?,
        )
        .with_lot(if experiment.costs.fractional {
            Lot::Fractional
        } else {
            Lot::default()
        });

        Ok(Self {
            panel,
            exec,
            tz,
            label,
        })
    }

    /// The funding schedule materialized against `times`, which is the whole panel for a single
    /// run and one split's calendar for a walk-forward window.
    fn funding_for(&self, experiment: &Experiment, times: &[u32]) -> Result<FundingSchedule> {
        let mut flows = FundingSchedule::Lump {
            amount: experiment.funding.capital,
        }
        .materialize(times)?;
        if let Some(token) = &experiment.funding.every {
            let period = Period::parse(token)
                .with_context(|| format!("unknown [funding] every {token:?}"))?;
            flows.extend(
                FundingSchedule::Periodic {
                    amount: experiment.funding.deposit,
                    period,
                    tz: self.tz.clone(),
                    start: None,
                }
                .materialize(times)?,
            );
        }
        flows.sort_by_key(|flow| flow.time);
        Ok(FundingSchedule::Explicit { flows })
    }

    fn funding(&self, experiment: &Experiment) -> Result<FundingSchedule> {
        self.funding_for(experiment, self.panel.times())
    }

    fn strategy(&self, experiment: &Experiment, symbols: usize) -> Result<Box<dyn Strategy>> {
        build_strategy(
            &experiment.strategy.kind,
            symbols,
            Rebalancer::new(
                experiment.portfolio.band,
                experiment.portfolio.max_turnover,
                experiment.portfolio.cash_first,
            ),
            &experiment.portfolio.rebalance,
            &experiment.strategy.deploy,
            &self.tz,
            self.benchmark_id(experiment)?,
        )
    }

    /// Resolves `[strategy] benchmark` against the panel this experiment loaded.
    ///
    /// Unknown names fail loudly for the same reason `--benchmark` does: a regime filter that
    /// silently switched itself off would change what the strategy is, not just how it performs.
    fn benchmark_id(&self, experiment: &Experiment) -> Result<Option<SymbolId>> {
        let Some(name) = &experiment.strategy.benchmark else {
            return Ok(None);
        };
        self.panel.id(name).map(Some).with_context(|| {
            format!(
                "[strategy] benchmark {name:?} is not among [data] symbols ({})",
                self.panel.symbols().join(", ")
            )
        })
    }
}

#[derive(Args)]
#[command(after_help = WF_AFTER_HELP)]
struct WfArgs {
    /// TOML experiment file. See `experiment.example.toml`.
    config: PathBuf,
    /// Bars each split trains on.
    #[arg(long, default_value_t = 756)]
    train: usize,
    /// Bars each split is scored on.
    #[arg(long, default_value_t = 252)]
    test: usize,
    /// Bars dropped between training and testing.
    ///
    /// Serial correlation carries information across a hard boundary, so a model fitted right up
    /// to the edge is partly fitted to its own test set.
    #[arg(long, default_value_t = 20)]
    embargo: usize,
    /// Append each split to `<DIR>/runs.jsonl`.
    #[arg(long)]
    registry: Option<PathBuf>,
}

impl WfArgs {
    fn run(self) -> Result<()> {
        let experiment = Experiment::load(&self.config)?;
        // Walk inside the training period by default. The holdout stays untouched — validating a
        // strategy must not be a way to spend it by the back door.
        let prepared = Prepared::build(&experiment, experiment.period.train.as_ref())?;
        let splits =
            validate::walk_forward(prepared.panel.bars(), self.train, self.test, self.embargo);
        if splits.is_empty() {
            bail!(
                "{} bars cannot fit a {}+{}+{} split; shorten --train/--test or widen [period] train",
                prepared.panel.bars(),
                self.train,
                self.embargo,
                self.test
            );
        }

        println!("symbol            {}", prepared.label);
        println!("bars              {}", prepared.panel.bars());
        println!(
            "splits            {} (train {}, embargo {}, test {})",
            splits.len(),
            self.train,
            self.embargo,
            self.test
        );
        println!();
        println!(
            "{:>5}  {:>12} {:>8} {:>9} {:>8} {:>7}",
            "split", "test bars", "trades", "TWR%", "maxDD%", "sharpe"
        );

        let mut scores = Vec::with_capacity(splits.len());
        for (i, split) in splits.iter().enumerate() {
            // Run from the start of training so indicators are warm by the time the test window
            // opens, then score only the test portion.
            let sub = prepared.panel.slice(split.train.start..split.test.end)?;
            let funding = prepared.funding_for(&experiment, sub.times())?;
            let mut strategy = prepared.strategy(&experiment, sub.len())?;
            let report = Backtest::funded(funding, prepared.exec).run(&sub, strategy.as_mut())?;

            let metrics = score_window(&report, split.test.start - split.train.start);
            println!(
                "{:>5}  {:>12} {:>8} {:>9.2} {:>8.2} {:>7.3}",
                i + 1,
                metrics.0,
                metrics.1.num_trades,
                metrics.1.twr * 100.0,
                metrics.1.max_drawdown * 100.0,
                metrics.1.sharpe
            );
            scores.push(metrics.1);

            if let Some(dir) = &self.registry {
                let mut record = build_record(&experiment, &sub, &report, false);
                record.run_id = format!("{}-wf{}", record.run_id, i + 1);
                record.metrics = metrics.1;
                record
                    .params
                    .insert("window".into(), format!("wf-split-{}", i + 1));
                registry::append(dir, &record)?;
            }
        }

        let twrs: Vec<f64> = scores.iter().map(|m| m.twr).collect();
        let positive = twrs.iter().filter(|t| **t > 0.0).count();
        let mean = twrs.iter().sum::<f64>() / twrs.len() as f64;
        let mean_sharpe = scores.iter().map(|m| m.sharpe).sum::<f64>() / scores.len() as f64;
        let worst = twrs.iter().copied().fold(f64::INFINITY, f64::min);

        println!();
        println!("mean TWR          {:.2}%", mean * 100.0);
        println!("worst split       {:.2}%", worst * 100.0);
        println!("mean sharpe       {mean_sharpe:.3}");
        println!("splits positive   {}/{}", positive, twrs.len());
        // Consistency across splits is the point. A high mean carried by one window says the rule
        // worked once, which is what an in-sample fit looks like from the outside.
        println!(
            "\nConsistency matters more than the mean here: a high average carried by one split \
             is what an overfit rule looks like from outside."
        );
        Ok(())
    }
}

/// Re-scores a report over just the bars from `offset` onward.
///
/// Returns the observation count alongside the metrics. Only return-based figures survive this
/// slicing: the capital was contributed before the window opened, so `contributed`, `irr` and
/// `total_return` describe the whole run rather than this window and must not be read from here.
fn score_window(report: &crate::metrics::BacktestReport, offset: usize) -> (usize, Metrics) {
    let equity = &report.equity[offset.min(report.equity.len())..];
    if equity.len() < 2 {
        return (equity.len(), Metrics::default());
    }
    let opened = equity[0].time;
    let trades: Vec<crate::model::Trade> = report
        .trades
        .iter()
        .filter(|trade| trade.exit_time >= opened)
        .copied()
        .collect();
    // Notional traded inside the window, derived from its trades — the portfolio's running total
    // spans the whole run and would overstate turnover here.
    let traded: f64 = trades
        .iter()
        .map(|t| t.qty * (t.entry_price + t.exit_price))
        .sum();
    (
        equity.len(),
        crate::metrics::compute_metrics(equity, &trades, traded, trades.len()),
    )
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feed::FeedOptions;
    use clap::Parser;

    // Everything below is the CLI's own parsing and wiring, tested without touching an archive.
    // These are the specs a user types, so a silent misreading here would misprice or mis-size a
    // whole run while every engine-level test stayed green.

    #[test]
    fn commission_specs_parse_to_the_right_model() {
        assert!(matches!(
            parse_commission("none").unwrap(),
            Commission::None
        ));
        assert!(matches!(
            parse_commission("per-share:0.005").unwrap(),
            Commission::PerShare(v) if v == 0.005
        ));
        assert!(matches!(
            parse_commission("per-trade:1").unwrap(),
            Commission::PerTrade(v) if v == 1.0
        ));
        assert!(matches!(
            parse_commission("percent:0.001").unwrap(),
            Commission::Percent(v) if v == 0.001
        ));
    }

    /// The IBKR Pro Tiered schedule, which is the one the example config ships.
    #[test]
    fn a_bounded_schedule_carries_its_floor_and_cap() {
        let bounded = parse_commission("bounded:0.0035,0.35,0.01").unwrap();
        let Commission::Bounded {
            per_share,
            min,
            max_pct,
        } = bounded
        else {
            panic!("expected a bounded schedule, got {bounded:?}");
        };
        assert_eq!((per_share, min, max_pct), (0.0035, 0.35, 0.01));
        // A tiny order pays the floor, not the per-share rate.
        assert_eq!(bounded.charge(10.0, 50.0), 0.35);
        // The cap binds only when the per-share rate exceeds a percent of the price, which means
        // low-priced stock: at 10c a share, 0.0035 per share is 3.5% of notional and gets cut to 1%.
        assert_eq!(bounded.charge(100_000.0, 0.10), 0.01 * 100_000.0 * 0.10);
        // At a normal price the per-share rate is nowhere near the cap.
        assert_eq!(bounded.charge(100_000.0, 1.0), 350.0);
    }

    #[test]
    fn malformed_cost_specs_are_refused_rather_than_defaulted() {
        assert!(parse_commission("per-share").is_err(), "no value");
        assert!(parse_commission("per-share:abc").is_err(), "not a number");
        assert!(
            parse_commission("bounded:0.005,1.00").is_err(),
            "needs three numbers"
        );
        assert!(parse_commission("free").is_err(), "unknown kind");
        assert!(parse_slippage("bps").is_err());
        assert!(parse_slippage("percent:1").is_err());
        assert!(matches!(parse_slippage("bps:2").unwrap(), Slippage::Bps(v) if v == 2.0));
    }

    /// A bare end date must mean the *whole* day. Resolving it to local midnight would silently
    /// drop the final session from every run given a `--to`.
    #[test]
    fn a_bare_end_date_covers_the_whole_day() {
        let tz = "America/New_York";
        let start = parse_time("2024-03-15", tz, false).unwrap();
        let end = parse_time("2024-03-15", tz, true).unwrap();
        assert!(end > start);
        assert_eq!(
            end - start,
            86_400 - 1,
            "midnight to one second before the next"
        );
    }

    #[test]
    fn times_accept_an_instant_and_reject_nonsense() {
        let tz = "America/New_York";
        assert!(parse_time("2024-03-15T13:30:00Z", tz, false).is_ok());
        assert!(parse_time("15/03/2024", tz, false).is_err());
        assert!(parse_time("", tz, false).is_err());
        assert!(parse_time("2024-03-15", "Not/AZone", false).is_err());
    }

    #[test]
    fn strategy_specs_build_the_named_strategy() {
        assert!(parse_strategy("buy-hold").is_ok());
        assert!(parse_strategy("sma-cross:20,50").is_ok());
        assert!(parse_strategy("sma-cross:20").is_err(), "needs two periods");
        assert!(parse_strategy("sma-cross:a,b").is_err(), "not integers");
        assert!(parse_strategy("moon-phase").is_err());
    }

    fn build(spec: &str, symbols: usize) -> Result<Box<dyn Strategy>> {
        build_strategy(
            spec,
            symbols,
            Rebalancer::default(),
            "monthly",
            "immediate",
            "America/New_York",
            None,
        )
    }

    #[test]
    fn portfolio_strategies_build_over_a_panel() {
        assert!(build("equal-weight", 5).is_ok());
        assert!(build("signal-tilt:-dist:20:0.5", 5).is_ok());
        assert!(build("signal-tilt:dist:20", 5).is_err(), "gain is missing");
        assert!(
            build("signal-tilt:nope:3:0.5", 5).is_err(),
            "unknown signal"
        );
    }

    /// Silently trading only the first symbol would be the worst outcome here: the run would look
    /// successful and quietly ignore four fifths of the panel.
    #[test]
    fn a_single_symbol_strategy_refuses_a_panel() {
        assert!(build("sma-cross:20,50", 1).is_ok());
        let error = match build("sma-cross:20,50", 5) {
            Err(error) => error.to_string(),
            Ok(_) => panic!("a single-symbol strategy must refuse a five-symbol panel"),
        };
        assert!(error.contains("single symbol"), "{error}");
        assert!(
            error.contains("equal-weight"),
            "the error should say what to use instead"
        );
    }

    #[test]
    fn bad_cadence_and_deployment_specs_are_refused() {
        let rb = Rebalancer::default();
        let tz = "America/New_York";
        assert!(
            build_strategy("equal-weight", 3, rb, "fortnightly", "immediate", tz, None).is_err()
        );
        assert!(build_strategy("equal-weight", 3, rb, "monthly", "someday", tz, None).is_err());
    }

    fn holdout_args(confirmed: bool) -> BacktestArgs {
        let mut argv = vec!["qtfwob", "bt", "e.toml", "--test"];
        if confirmed {
            argv.push("--i-am-burning-the-holdout");
        }
        match Cli::parse_from(argv).command {
            Command::Bt(args) => *args,
            _ => unreachable!("bt was requested"),
        }
    }

    /// The holdout guard. `--test` alone must not spend it.
    #[test]
    fn the_holdout_needs_a_second_deliberate_flag() {
        let mut experiment = Experiment::default();
        experiment.period.test = Some(["2021-01-01".into(), "2021-12-31".into()]);

        let error = holdout_args(false)
            .burn_the_holdout(&experiment)
            .unwrap_err()
            .to_string();
        assert!(error.contains("spendable once"), "{error}");

        assert!(
            holdout_args(true)
                .burn_the_holdout(&experiment)
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn burning_a_holdout_that_was_never_defined_is_an_error() {
        let error = holdout_args(true)
            .burn_the_holdout(&Experiment::default())
            .unwrap_err()
            .to_string();
        assert!(error.contains("[period] test"), "{error}");
    }

    #[test]
    fn the_clap_wiring_accepts_every_subcommand() {
        assert!(Cli::try_parse_from(["qtfwob", "bt", "A.fwob", "1d", "buy-hold"]).is_ok());
        assert!(
            Cli::try_parse_from(["qtfwob", "bt", "A.fwob", "B.fwob", "1d", "equal-weight"]).is_ok(),
            "several files make it a portfolio run"
        );
        assert!(Cli::try_parse_from(["qtfwob", "ic", "A.fwob", "--signal", "rsi:14"]).is_ok());
        assert!(Cli::try_parse_from(["qtfwob", "bt", "e.toml"]).is_ok());
        assert!(Cli::try_parse_from(["qtfwob", "wf", "e.toml", "--train", "500"]).is_ok());
        assert!(Cli::try_parse_from(["qtfwob", "bt"]).is_err(), "no tokens");
        assert!(
            Cli::try_parse_from(["qtfwob", "ic", "A.fwob"]).is_err(),
            "--signal is required"
        );
        assert!(Cli::try_parse_from(["qtfwob", "nonsense"]).is_err());
    }

    /// Scoring a walk-forward window must not read the training bars that warmed it up.
    #[test]
    fn a_scored_window_starts_where_it_was_told_to() {
        use crate::metrics::{BacktestReport, EquityPoint};

        let equity: Vec<EquityPoint> = (0..10)
            .map(|i| EquityPoint {
                time: (i as u32 + 1) * 86_400,
                equity: 1_000.0 + i as f64 * 10.0,
                cash: 0.0,
                position: 1.0,
                flow: if i == 0 { 1_000.0 } else { 0.0 },
            })
            .collect();
        let report = BacktestReport {
            equity,
            trades: Vec::new(),
            metrics: Metrics::default(),
        };

        let (n, _) = score_window(&report, 6);
        assert_eq!(n, 4, "only the bars from the offset onward are scored");

        // An offset past the end must not panic; it yields nothing to score.
        let (none, _) = score_window(&report, 99);
        assert_eq!(none, 0);
    }

    /// A `FeedArgs` with every flag at its clap default, for exercising `resolve` directly.
    fn feed_args(use_rth: bool, start: Option<&str>, end: Option<&str>) -> FeedArgs {
        FeedArgs {
            use_rth,
            session: None,
            tz: "America/New_York".into(),
            fill: false,
            adjust: "raw".into(),
            actions: None,
            no_sidecar: false,
            start: start.map(str::to_string),
            end: end.map(str::to_string),
        }
    }

    /// Extended hours are the default, matching mdfwob, where `rth` narrows. Pinned because the
    /// sidecar filename encodes the choice: defaulting the two tools differently makes qtfwob ask
    /// for a sidecar the archive does not have and resample from ticks on every run.
    #[test]
    fn extended_hours_are_the_default_and_rth_narrows() {
        let args = feed_args(false, None, None);
        assert!(
            !args.resolve(None, false, (None, None)).unwrap().use_rth,
            "extended is the default"
        );
        assert!(
            args.resolve(None, true, (None, None)).unwrap().use_rth,
            "the positional `rth` token narrows to regular hours"
        );
        assert!(
            feed_args(true, None, None)
                .resolve(None, false, (None, None))
                .unwrap()
                .use_rth,
            "the flag is the other spelling of the same thing"
        );
    }

    #[test]
    fn the_feed_default_is_extended_too() {
        assert!(
            !FeedOptions::default().use_rth,
            "library and CLI defaults must agree, or a config and a command line diverge"
        );
        assert!(!crate::config::DataConfig::default().use_rth);
    }

    #[test]
    fn a_range_token_parses_either_side() {
        assert_eq!(
            parse_range_token("2024-01-01..2026-01-01"),
            Some((Some("2024-01-01".into()), Some("2026-01-01".into())))
        );
        assert_eq!(
            parse_range_token("..2026-01-01"),
            Some((None, Some("2026-01-01".into())))
        );
        assert_eq!(
            parse_range_token("2024-01-01.."),
            Some((Some("2024-01-01".into()), None))
        );
        assert_eq!(
            parse_range_token("2024-01-01T12:00:00Z..")
                .unwrap()
                .0
                .unwrap(),
            "2024-01-01T12:00:00Z"
        );
    }

    /// The guard that keeps a relative path from being read as an open-ended range.
    #[test]
    fn a_relative_path_is_not_a_range() {
        assert_eq!(parse_range_token("../AAPL.fwob"), None);
        assert_eq!(parse_range_token("..\\AAPL.fwob"), None);
        assert_eq!(parse_range_token(".."), None);
        assert_eq!(parse_range_token("sma-cross:20,50"), None);
        assert_eq!(parse_range_token("1d"), None);
    }

    #[test]
    fn a_range_token_sets_the_window_and_flags_override_it() {
        let tz = "America/New_York";
        let token = (
            Some("2024-01-01".to_string()),
            Some("2024-12-31".to_string()),
        );

        let from_token = feed_args(false, None, None)
            .resolve(None, false, token.clone())
            .unwrap();
        assert_eq!(
            from_token.start,
            Some(parse_time("2024-01-01", tz, false).unwrap())
        );
        assert_eq!(
            from_token.end,
            Some(parse_time("2024-12-31", tz, true).unwrap())
        );

        // `--start` wins over the token's start, and leaves its end alone.
        let overridden = feed_args(false, Some("2024-06-01"), None)
            .resolve(None, false, token)
            .unwrap();
        assert_eq!(
            overridden.start,
            Some(parse_time("2024-06-01", tz, false).unwrap())
        );
        assert_eq!(
            overridden.end,
            Some(parse_time("2024-12-31", tz, true).unwrap())
        );
    }

    #[test]
    fn an_inverted_window_is_refused() {
        let backwards = (
            Some("2026-01-01".to_string()),
            Some("2024-01-01".to_string()),
        );
        assert!(
            feed_args(false, None, None)
                .resolve(None, false, backwards)
                .is_err()
        );
    }

    /// One grammar for every subcommand that takes tokens, in any order.
    #[test]
    fn tokens_classify_in_any_order() {
        let tokens: Vec<String> = [
            "sma-cross:20,50",
            "A.fwob",
            "rth",
            "1d",
            "2024-01-01..2026-01-01",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let t = Tokens::classify(&tokens).unwrap();
        let (paths, interval, rth, range, leftover) =
            (t.paths, t.interval, t.rth, t.range, t.leftover);
        assert_eq!(paths.len(), 1);
        assert!(interval.is_some());
        assert!(rth);
        assert_eq!(range.0.as_deref(), Some("2024-01-01"));
        assert_eq!(leftover, vec!["sma-cross:20,50".to_string()]);
    }

    #[test]
    fn the_token_grammar_is_shared_by_bt_and_ic() {
        assert!(Cli::try_parse_from(["qtfwob", "bt", "A.fwob", "1d", "rth", "buy-hold"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "qtfwob",
                "ic",
                "A.fwob",
                "1d",
                "rth",
                "2024-01-01..2026-01-01",
                "--signal",
                "rsi:14"
            ])
            .is_ok(),
            "ic takes the same tokens, not a different dialect"
        );
    }

    /// One subcommand, two calling protocols. A config token routes to the experiment path; bare
    /// tokens route to the inline path. Mixing them is refused rather than silently resolved, so a
    /// recorded run and the file describing it can never disagree.
    #[test]
    fn bt_takes_either_a_config_or_tokens_but_not_both() {
        let of = |argv: [&str; 4]| match Cli::parse_from(argv).command {
            Command::Bt(args) => *args,
            _ => unreachable!("bt was requested"),
        };

        let config = of(["qtfwob", "bt", "e.toml", "--test"]);
        assert!(
            config.config_token().is_some(),
            "a .toml routes to a config"
        );

        let tokens = of(["qtfwob", "bt", "A.fwob", "buy-hold"]);
        assert!(tokens.config_token().is_none(), "bare tokens stay inline");

        let mixed = match Cli::parse_from(["qtfwob", "bt", "e.toml", "A.fwob", "buy-hold"]).command
        {
            Command::Bt(args) => *args,
            _ => unreachable!(),
        };
        let error = mixed
            .run_experiment(Path::new("e.toml"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("describes the whole experiment"), "{error}");
    }

    /// Every example printed in `--help` must actually parse.
    ///
    /// Help is the only documentation most people read, and it drifts silently: nothing fails
    /// when a flag is renamed out from under an example. This is the cheapest possible guard --
    /// it proves the example is still *accepted*, not that it still does what the line above it
    /// claims, which is the part a reader still has to keep honest.
    #[test]
    fn every_help_example_parses() {
        let mut checked = 0;
        for text in [CLI_AFTER_HELP, BT_AFTER_HELP, IC_AFTER_HELP, WF_AFTER_HELP] {
            for line in text.lines().map(str::trim) {
                if !line.starts_with("qtfwob ") {
                    continue;
                }
                // Examples quote brace sets so a POSIX shell does not expand them first; argv as
                // the program receives it has those quotes already stripped.
                let argv = line.split_whitespace().map(|arg| arg.trim_matches('\''));
                if let Err(error) = Cli::try_parse_from(argv) {
                    panic!("help example does not parse:\n    {line}\n{error}");
                }
                checked += 1;
            }
        }
        assert!(
            checked >= 12,
            "expected examples in the help texts, found {checked}"
        );
    }
}
