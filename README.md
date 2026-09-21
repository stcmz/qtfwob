# qtfwob

[![CI](https://github.com/stcmz/qtfwob/actions/workflows/ci.yml/badge.svg)](https://github.com/stcmz/qtfwob/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/qtfwob.svg)](https://crates.io/crates/qtfwob)

An event-driven **backtesting / trading engine** built on the FWOB toolchain. It reads market data
and indicators from [`mdfwob-core`](https://crates.io/crates/mdfwob-core) and persists run artifacts
as FWOB files via [`fwob`](https://crates.io/crates/fwob). The split of concerns is deliberate:

```
fwob         generic binary persistence
mdfwob       market-data download + analysis (indicators, resampling, plotting)
qtfwob       the trading pipeline: strategies, orders, portfolio, backtests
```

`mdfwob` stays market-data centric; `qtfwob` owns everything trading-specific.

## Pipeline

A strategy decides on each closed bar, its orders are matched by an execution model into fills, a
portfolio books cash / positions / PnL, and metrics summarize the resulting equity curve — all
driven by a deterministic event loop:

```
feed → strategy → orders → execution → fills → portfolio → metrics → report
```

The loop is strictly non-anticipating: a strategy decides on a bar's **close** using only data
through that bar, and its orders rest until the **next** bar. A market order therefore fills at the
next bar's open — never with look-ahead.

## Orders

Both **long and short** are supported, with five order kinds matched conservatively against each
bar's OHLC (OHLC alone can't reveal the intrabar path, so assumptions are pessimistic):

| Kind | Matching |
| --- | --- |
| `Market` | fills at the next bar's open |
| `Limit` | fills at the limit or the better open; a gap through it fills at the open. No slippage — the price is a guarantee |
| `Stop` | becomes a market order once price trades through the stop; a gap through fills at the worse open. Slippage applies |
| `StopLimit` | arms a resting limit once the stop fires |
| `TrailingStop` | trails the best price by an offset, ratchets each bar, and triggers like a stop (checked against the prior level, then ratcheted) |

**Commission** is `per-share`, `per-trade`, or `percent` of notional. **Slippage** is `bps` or
`per-share`, and always worsens the fill (buys pay up, sells receive less). Slippage is charged on
market-type fills, not on limit fills.

## Writing a strategy

A strategy is a Rust type implementing one trait. It reads features from the same indicator engine
`mdfwob` uses (`Sma`, `Ema`, `Rsi`, …) and returns orders, which fill on the next bar.

```rust
use qtfwob::model::{Order, SymbolId};
use qtfwob::strategy::{Ctx, Strategy};

pub struct SmaCross { pub symbol: SymbolId, pub fast: usize, pub slow: usize, pub allocation: f64 }

impl Strategy for SmaCross {
    // Stay flat until the slow average is warm — no cold-start trades, no look-ahead.
    fn warmup(&self) -> usize { self.slow }

    fn on_bar(&mut self, ctx: &Ctx<'_>) -> Vec<Order> {
        let s = self.symbol;
        let (Some(fast), Some(slow)) = (ctx.sma(s, self.fast), ctx.sma(s, self.slow)) else {
            return vec![];
        };
        // Cross detection compares this bar to the previous one — the future is never in scope.
        let up = ctx.indicator_prev(s, mdfwob_core::analysis::Sma { period: self.fast })
            <= ctx.indicator_prev(s, mdfwob_core::analysis::Sma { period: self.slow })
            && fast > slow;

        if up && ctx.position(s).is_flat() {
            // Sized at the fill price, so a gap can't over-spend the cash on hand.
            vec![Order::buy_notional(s, ctx.cash() * self.allocation)]
        } else if fast < slow && ctx.position(s).is_long() {
            vec![Order::sell(s, ctx.position(s).qty.abs())]
        } else {
            vec![]
        }
    }
}
```

A run covers a **panel** of symbols on one union calendar, each addressed by a `SymbolId`. `Ctx`
exposes `ids()`, `name(s)`, `bar(s)`, `mark(s)`, `history(s)`, `position(s)`, `cash()`, `equity()`,
`time()`, `indicator(s, ind)` / `indicator_prev(s, ind)` (any `mdfwob_core` indicator), and the
sugar `sma(s, n)` / `rsi(s, n)`. Orders are built with
`Order::{buy, sell, market, limit, stop, stop_limit, trailing_stop}`, all taking the symbol first.

Two distinctions the panel keeps deliberately separate: `bar(s)` returns `None` when a symbol had
no session — so no fill is possible — while `mark(s)` forward-fills the last close, so a held
position stays valued through a gap instead of dropping out of equity and manufacturing a drawdown.

`Ctx`'s fields are private and every accessor is clamped to the current bar, so cross-sectional
logic cannot reach forward even by accident.

## Usage

```text
qtfwob bt AAPL.fwob 1d rth sma-cross:20,50 --capital 100000 --commission per-share:0.005
qtfwob bt AAPL.fwob 5m sma-cross:10,30 --slippage bps:1 --output run/ --report run/equity.png
qtfwob bt MSFT.fwob 1d 2016-08-08..2026-08-06 buy-hold --capital 0 --deposit 1000 --every monthly
qtfwob ic MSFT.fwob AAPL.fwob GOOGL.fwob 1d rth --signal rsi:14 --horizons 1,5,20,60
qtfwob bt experiment.toml --registry runs/
qtfwob wf experiment.toml --train 756 --test 252 --embargo 20
```

Positional tokens are order-independent and match mdfwob: one or more `.fwob` files, an interval
(`1d`, `5m`, … — required for a tick file, ignored for a bar file), an optional `rth` token, an
optional `START..END` range (either side may be omitted), and a strategy. Single-symbol strategies
are `buy-hold` and `sma-cross:FAST,SLOW`; several files make it a portfolio run, taking
`equal-weight` or `signal-tilt:SIGNAL:GAIN` instead.

Options:

```text
--capital N            lump sum on the first bar (default 100000)
--deposit N --every P  recurring contribution; P = weekly|monthly|quarterly|yearly
--commission SPEC      none | per-share:X | per-trade:X | percent:X
                       bounded:PER_SHARE,MIN,MAX_PCT
--slippage SPEC        none | bps:X | per-share:X
--fractional           allow fractional shares (default: whole shares)
--rebalance SPEC       always | bars:N | weekly | monthly (default) | quarterly | yearly
--band F               no-trade band as a fraction of equity (default 0.02)
--max-turnover F       cap on traded value per rebalance (default 1.0)
--cash-first           sell only what cash cannot cover; pairs with --band
--deploy SPEC          immediate (default) | linear:BARS | gated:SIGNAL:THRESHOLD
--output DIR           write <symbol>.trades.fwob and <symbol>.equity.fwob
--report FILE.png      write an equity + drawdown chart over the price candles
--use-rth              regular trading hours only (default: extended); same as the `rth` token
--session HH:MM-HH:MM  override the session window
--tz IANA              timezone the session is expressed in
--adjust MODE          raw | split-only (default) | total-return
--actions FILE.toml    corporate actions ([actions] table)
--start D --end D      override either side of a START..END token
--no-sidecar           resample from source, ignoring any .bars.fwob
```

## Sizing: whole shares, and who decides the quantity

Positions are **whole shares by default**, because that is what a venue trades; `--fractional`
opts into the slivers a retail broker will sell you. Rounding is always toward zero, so a target is
never overshot and a buy can never overdraw.

An order sized from the current bar's close fills at the *next* bar's open, so its cash cost is an
estimate. Two order sizes let the engine settle that at the fill instead:

```rust
Order::buy_notional(sym, ctx.cash())   // "spend $X"        — direction fixed by the strategy
Order::target_value(sym, 0.25 * eq)    // "own $X of it"    — direction derived at the fill
```

Use `buy_notional` to deploy cash and `target_value` to rebalance. They are not interchangeable: a
value target is computed a bar before it fills, so an overnight gap up leaves the position already
*above* the stale target and the order reverses into a sell. That is the point of a rebalance and a
disaster for a hold — buy-and-hold expressed as `target_value(equity)` liquidates every overnight
gain and buys it back.

`--commission bounded:PER_SHARE,MIN,MAX_PCT` models a real broker schedule: a per-share rate with a
per-order floor and a cap as a fraction of trade value. The floor is the part that matters — a flat
per-share rate charges a 10-share trade almost nothing, while a 35-cent minimum makes that trade
cost 10x the headline rate per share. A strategy that trades small and often looks profitable
without it.

## Funding: when the money arrives

`--capital` is one lump on day one. `--deposit N --every P` adds a recurring contribution, landing
on the **first bar at or after** each period boundary — so a monthly salary lands on the first
trading day of the month, never on a weekend. The two combine.

This is not a cosmetic option. The same rule, the same data, funded two ways:

```text
MSFT buy-hold, 2016-08-08 .. 2026-08-06     lump 100K      1000/month
contributed                                   100,000         121,000
end equity                                    859,395         369,591
TWR   (scores the strategy)                    759.40%        764.15%
IRR   (scores the investor)                     24.00%         21.21%
max drawdown                                    37.55%         37.55%
```

TWR barely moves, because it is the same strategy on the same market. IRR moves a lot, because the
salaried investor bought in at an average price nothing like the first day's. **Rank strategies on
TWR; describe an outcome with IRR** — selecting on IRR fits the contribution dates as much as the
strategy, and a rule that happens to buy just before payday will look brilliant.

Drawdown, Sharpe and Sortino are measured on the TWR index rather than raw equity for the same
reason: a deposit lifts equity without being a gain, and would otherwise read as recovery from a
drawdown that never happened. Note above that both runs report the same 37.55%.

A withdrawal larger than the cash on hand is capped rather than borrowed, and the equity curve
records what actually moved — so the metrics always reconcile with the account.

## Sessions, splits, and sidecars

Bars are built over **extended hours by default**, and the positional `rth` token
(or `--use-rth`) narrows them to regular trading hours. This mirrors mdfwob
exactly, where `rth` is likewise opt-in.

Matching matters more than the choice itself. Pre/post-market prints are thin and
distort the range — for MSFT on 2026-08-03 they widen the low from $423.64 to
$379.83 — which is a fine reason to pass `rth`, but not a reason for the two tools
to disagree about the default. The sidecar filename records `rth` or `ext`, so a
qtfwob that defaulted the other way asks for a sidecar an `ext` archive does not
have, and silently resamples from ticks on every run.

Stored prices are raw trade prints, so **splits are corrected on read** from an
`[actions]` table (see the mdfwob README). AAPL's 2020 4-for-1 otherwise reads as
a −74% day. `--adjust raw` is available but must be asked for.

**qtfwob does not know how a symbol is stored.** It asks mdfwob for "1d, regular
hours, this window" and gets the same bars whether the file holds raw ticks, 1m
bars, or a materialized daily sidecar. That is not just tidiness: the trading
session is a *row filter* against ticks and must not be one against bars, whose
timestamps are bucket starts, and a consumer that decided this for itself got it
wrong the moment a sidecar appeared underneath it. Sidecars are mdfwob's to
manage; `--no-sidecar` is only an escape hatch for verifying that.

When a materialized `<SYMBOL>.<INTERVAL>.<rth|ext>.bars.fwob` sits beside a tick
file, it is read instead of resampling — for a decade of MSFT that is **52 s down
to 0.2 s**. Two guards keep that from being a footgun:

- The session is part of the filename, because it is part of the contents. A run
  asking for extended hours will not silently receive regular-hours bars.
- A sidecar older than its source is **refused**, with the command to refresh it.
  Both checks are O(1) header reads.

Sidecars hold raw bars and adjustment happens after, so the result is identical
either way — and recording a new split never invalidates a materialized file.
Build them with `mdfwob sync SYMBOL.fwob 1d rth`.

### Parameter sweeps

Wrap any parameter in a `{a,b,...}` set and pass `--sweep` to run the full cartesian grid, ranked by
a metric — the same idea as a hyperparameter grid search:

```text
qtfwob bt AAPL.fwob 1d sma-cross:{10,20,50},{100,200} --sweep --metric sharpe --top 10
```

`--metric` is `sharpe` (default), `sortino`, `calmar`, `twr`, `irr`, `return`, or `drawdown`.
Prefer `twr` over `irr` when comparing strategies — see Funding above. Ranking by Sharpe
(risk-adjusted return)
rather than raw return favors settings that make money smoothly instead of the most reckless ones.
A broad plateau of good neighboring results is a better sign than a single lucky spike, which is
usually overfit.

The leaderboard's last column is the **deflated Sharpe ratio**: the probability this cell's Sharpe
beats the best of that many lucky draws, given how many cells the sweep evaluated. Read it as the
antidote to the leaderboard above it — the top row of any sweep looks good by construction, and DSR
is what says whether it survives its own search. Roughly 0.95+ is a result; below 0.5 is
indistinguishable from the best of that many coin flips.

## Portfolios: weights, rebalancing, deployment

Pass several files and a portfolio strategy, and the run becomes a panel on one union calendar:

```text
qtfwob bt MSFT.fwob AAPL.fwob GOOGL.fwob 1d equal-weight --rebalance monthly --band 0.02
```

A **weight strategy** says only what mix to hold — `equal-weight`, or `signal-tilt:SIGNAL:GAIN`,
which scales each name by its cross-sectional rank on a signal. Weights are long-only, non-negative,
and sum to at most 1, so a target can never lever the account; the remainder is cash. Shorting stays
at the order level, because a short's cash accounting is not "one minus the invested fraction" and
pretending otherwise would misstate exposure.

Ship `equal-weight` as the comparison in every report. Naive 1/N beat a long list of optimizers
out-of-sample in DeMiguel, Garlappi & Uppal (2009) — an allocator that cannot beat it has not earned
its complexity.

The **rebalancer** turns that mix into orders, and every knob on it exists to avoid trading:

```text
--rebalance monthly    cadence: always | bars:N | weekly | monthly | quarterly | yearly
--band 0.02            ignore drift smaller than this fraction of equity
--max-turnover 0.25    cap traded value per rebalance; trades scale down together
--cash-first           sell only what cash cannot cover
```

`--cash-first` is narrower than it sounds, and worth knowing when it does nothing: for a target that
sums to 1 with no band, `buys − sells = cash` identically, so every rebalance is *already*
self-funding and the flag cannot change a single order. It bites only when the band breaks that
identity — underweights inside the band, an overweight outside it — where the plain path sells to
fund nothing. That is why it pairs with a non-zero `--band`.

**Deployment** is the third axis: not what to own, but how fast to get there.

```text
--deploy immediate           commit as soon as there is a target (default)
--deploy linear:250          average in over 250 bars
--deploy gated:-rsi:14:-30   hold cash until RSI drops below 30, per symbol
```

Gating tests `score >= threshold`, so invert the signal with `-` to gate on the low side. Keeping
this separate is what makes **allocation × deployment × funding** three axes you can vary one at a
time — a "strategy" that tangles them cannot be attributed, which is how an allocation accident gets
reported as an edge.

## Signals: is there an edge at all?

A backtest answers "would this rule have made money", which bundles the signal, the sizing, the
costs, and the calendar into one number. `qtfwob ic` answers the cheaper question first — does this
number's *ordering* predict the return that follows? — with no capital, no orders, and no costs
involved.

```text
qtfwob ic MSFT.fwob AAPL.fwob GOOGL.fwob --interval 1d --signal dist:20 --horizons 1,5,20,60
```

Signals are `mom:N` (trailing N-bar return), `dist:N` (distance from the N-bar SMA, as a fraction),
or any mdfwob indicator spec (`rsi:14`, `vol:20`, `ret:simple`, …). Prefix with `-` to invert.

The measure is the **information coefficient**: the Spearman rank correlation between the score and
the forward return. Rank, not Pearson, so it is invariant to any monotone rescaling of the signal
and one crash day cannot dominate it.

Two numbers come back, and they are different claims:

- **Per symbol** (one row each) — a *timing* question: when this signal is high for this stock, does
  this stock rise?
- **Cross-sectional** — a *picking* question: does today's highest-scoring symbol beat today's
  lowest? This is what a long/short book actually harvests, and it needs at least three symbols.

Honest daily-bar ICs are small. Around 0.03 is a real, tradable edge; past ~0.15 on liquid equities,
suspect a bug before a discovery. The reported t-stat is deliberately generous — overlapping
horizons share bars, so the effective sample is far below `n` at anything but `h=1`. It ranks
candidates; it does not license a claim.

Inverting a signal is not a second opinion: `IC(-s) == -IC(s)` exactly, so a contrarian result and
its momentum mirror are one measurement reported twice.

The decay curve across horizons also sets **rebalance cadence**. If the IC is as strong at 20 bars
as at 1, trading daily pays roughly twenty times the cost for the same information.

## Experiments as data

`bt` takes its parameters either as tokens or as a TOML file — one operation, two calling
protocols. A command line is fine for one question and hopeless as a record. `experiment.example.toml`
describes a whole run — symbols, window, strategy, costs, funding — in one file that can be diffed,
reviewed, and committed next to the finding it produced:

```text
qtfwob bt experiment.toml --registry runs/
qtfwob bt experiment.toml --registry runs/ --test    # spend the holdout, deliberately
```

Unknown keys are a hard error. A `band` misspelled `bands` would otherwise revert to its default and
quietly report a different strategy than the one written down.

`--test` selects the `[period] test` window instead of `train`. Having to name it is the point: a
holdout you must ask for by name is one you cannot burn by forgetting which config you loaded.

### The run registry

`--registry DIR` appends one JSON line per run to `DIR/runs.jsonl` — config hash, git sha, data
fingerprint, parameters, and the metrics verbatim. It exists for one reason: **you cannot discount a
result for multiple testing if you did not count the tests.** A sweep of 200 parameter pairs returns
a flattering best cell whether or not any edge exists, and the only defence is knowing that 200
hypotheses were burned to find it.

The data fingerprint records the *actual* first and last bar times, not the requested window, so a
run against an archive that has since grown is not silently compared against one that saw different
bars. Append-only, never rewritten: a registry you can edit is one that can lose an inconvenient
trial.

### Walk-forward validation

One backtest over one window says a rule worked once. `qtfwob wf` rolls it forward instead:

```text
qtfwob wf experiment.toml --train 756 --test 252 --embargo 20
```

Each split trains on `--train` bars and is scored on the `--test` bars that follow, with
`--embargo` bars dropped between them. **Only the test window is scored** — the training bars run
so indicators are warm, and their equity is discarded. Splits walk inside the `[period] train`
window, so validating a strategy is never a back door to spending the holdout.

Return-based metrics only. TWR, Sharpe and drawdown are meaningful on a sub-window; contributed
capital, IRR and total return are not, because the capital arrived before the window opened.

Read the consistency, not the mean. A high average carried by one split is what an overfit rule
looks like from outside, which is why the summary reports the worst split and how many were
positive alongside the average.

### Spending the holdout

`qtfwob bt` uses the `train` window. Reaching the `test` window takes two flags:

```text
qtfwob bt experiment.toml --test --i-am-burning-the-holdout
```

The second one is long and ugly on purpose. A holdout is spendable exactly once, and it is usually
spent by an absent-minded rerun rather than by a decision.

### Validation

`qtfwob::validate` provides the splitting and discounting the rest of the tooling is meant to feed:

```rust
walk_forward(n, train, test, embargo) -> Vec<Split>   // rolling, non-overlapping test windows
purge(&mut splits, label_horizon)                     // drop training bars whose labels leak
deflated_sharpe(observed, trials, n, skew, kurt)      // discount for the search that found it
```

Both leakage guards exist for the same reason. A signal scored against a 20-bar forward return
knows about 20 bars past its own timestamp, so the last 20 training observations already contain the
start of the test set; `purge` removes them, and the embargo drops bars just after the test window
where serial correlation carries the same information backwards. Any horizon but `h=1` needs both.

### Broker costs

`bounded:PER_SHARE,MIN,MAX_PCT` is the shape a real schedule takes — a per-share rate, a per-order
floor, and a cap as a fraction of trade value. The three US-stock schedules Interactive Brokers
publishes map onto it directly:

| Plan | Spec |
|---|---|
| IBKR Lite | `none` — $0 on US listed stocks and ETFs |
| IBKR Pro Fixed | `bounded:0.005,1.00,0.01` |
| IBKR Pro Tiered | `bounded:0.0035,0.35,0.01` (first tier, ≤300k shares/month) |

Note what `bounded` does **not** model: Tiered quotes commission only and adds pass-through clearing
(~$0.0002/share), exchange fees, and regulatory fees on top. Folding clearing into the rate — 0.0037
rather than 0.0035 — gets closer; exchange fees vary by venue and can be a rebate, so they are left
out rather than guessed. Tiered is therefore modelled slightly *cheap*, which is the wrong direction
for a backtest to err.

## Artifacts

`--output` writes two FWOB files with the same fixed-point convention as mdfwob, so they are
inspectable with the `fwob` CLI and re-analyzable with `mdfwob`:

```text
run/AAPL.trades.fwob   exit_time, entry_time, side, qty, entry_price, exit_price, commission, pnl, return_pct
run/AAPL.equity.fwob   time, equity, cash, position, flow

fwob cat run/AAPL.trades.fwob md      # the trade blotter, human-readable
fwob inspect run/AAPL.equity.fwob     # schema + page layout
```

`--report` renders the equity curve and drawdown as stacked panels over the price candles (a PNG),
reusing mdfwob's plotting.

## Metrics

Each run reports contributed capital, end equity, total return, TWR, IRR, CAGR, max drawdown,
annualized Sharpe / Sortino / Calmar, turnover, win rate, and trade count.

Annualization is measured from the equity curve's **own timestamps** — `(n-1)` steps across the
actual span — not from the interval token. A `1d` series is ~252 bars a year, not 365; taking the
count from the token would overstate the sample size by 45% and inflate every Sharpe by ~19%.

`IRR` and `CAGR` differ by a hair even for a lump sum (24.00% vs 24.02% over a decade). That is
deliberate: XIRR is quoted on the market's `/365` day count so it matches a broker statement and
Excel, while CAGR uses the calendar year of 365.2425 days.

## Library

The engine is a library first; the CLI is a thin shell. `Backtest::new(capital, exec).run(&panel,
&mut strategy)` returns `Result<BacktestReport { equity, trades, metrics }>`; `Backtest::funded`
takes a `FundingSchedule` instead of a lump. See the modules `model`, `strategy`, `execution`,
`portfolio`, `engine`, `funding`, `metrics`, `feed`, `universe`, `persist`, `report`, `sweep`,
`alloc`, `deploy`, `config`, `registry`, `validate`, and — independent of the engine — `signal`
and `ic`. Sweeps run in parallel via rayon and are sorted after collection, so the leaderboard is
identical regardless of completion order.

## Install

```text
cargo install qtfwob
```

For a reproducible build using the pinned `Cargo.lock`, add `--locked`.

## Build

Rust 1.88 or newer.

```text
cargo build --release
```

The repository ships a tracked pre-commit hook (`.githooks/pre-commit`) that runs `cargo fmt
--check`, matching the CI formatting gate. Enable it once per clone with:

```text
git config core.hooksPath .githooks
```

## Roadmap

Live broker / real-time portfolio (behind the `Account` / `ExecutionModel` traits), borrow /
financing costs, latency models, and weights that can express a short.

## Release

From a clean `main` that matches `origin/main`:

```powershell
.\scripts\release.ps1 patch
```

The script bumps `Cargo.toml`/`Cargo.lock`, runs fmt/clippy/tests/build, then pushes the release
commit and `vX.Y.Z` tag; CI publishes to crates.io and attaches binaries.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
