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

pub struct SmaCross { pub symbol: SymbolId, pub fast: usize, pub slow: usize, pub qty: f64 }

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
            vec![Order::buy(s, self.qty)]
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
qtfwob backtest AAPL.fwob 1d sma-cross:20,50 --capital 100000 --commission per-share:0.005
qtfwob backtest AAPL.fwob 5m sma-cross:10,30 --slippage bps:1 --output run/ --report run/equity.png
qtfwob backtest MSFT.fwob 1d buy-hold --capital 0 --deposit 1000 --every monthly
```

Positional tokens are order-independent: an interval (`1d`, `5m`, … — required for a tick file,
ignored for a bar file) and a strategy (`buy-hold` or `sma-cross:FAST,SLOW`). A tick file is
resampled to the interval; a bar file is used as-is.

Options:

```text
--capital N            lump sum on the first bar (default 100000)
--deposit N --every P  recurring contribution; P = weekly|monthly|quarterly|yearly
--commission SPEC      none | per-share:X | per-trade:X | percent:X
                       bounded:PER_SHARE,MIN,MAX_PCT
--slippage SPEC        none | bps:X | per-share:X
--fractional           allow fractional shares (default: whole shares)
--output DIR           write <symbol>.trades.fwob and <symbol>.equity.fwob
--report FILE.png      write an equity + drawdown chart over the price candles
--extended             include pre/post-market (default: regular hours only)
--session HH:MM-HH:MM  override the session window
--tz IANA              timezone the session is expressed in
--adjust MODE          raw | split-only (default) | total-return
--actions FILE.toml    corporate actions ([actions] table)
--from DATE --to DATE  backtest window (YYYY-MM-DD, both inclusive)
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

Bars are built over **regular trading hours by default**. Pre/post-market prints
are thin and distort the range — for MSFT on 2026-08-03, extended hours widen the
low from $423.64 to $379.83 — so including them is opt-in via `--extended`.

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
qtfwob backtest AAPL.fwob 1d sma-cross:{10,20,50},{100,200} --sweep --metric sharpe --top 10
```

`--metric` is `sharpe` (default), `sortino`, `calmar`, `twr`, `irr`, `return`, or `drawdown`.
Prefer `twr` over `irr` when comparing strategies — see Funding above. Ranking by Sharpe
(risk-adjusted return)
rather than raw return favors settings that make money smoothly instead of the most reckless ones.
A broad plateau of good neighboring results is a better sign than a single lucky spike, which is
usually overfit.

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
`portfolio`, `engine`, `funding`, `metrics`, `feed`, `universe`, `persist`, `report`, `sweep`.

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

Target-weight strategies with a banded rebalancer, a signal layer with information-coefficient and
decay studies, experiment config-as-data with a run registry, walk-forward validation with trial
counting and deflated Sharpe, parallel sweeps. Then: live broker / real-time portfolio (behind the
`Account` / `ExecutionModel` traits), borrow / financing costs, latency models.

## Release

From a clean `main` that matches `origin/main`:

```powershell
.\scripts\release.ps1 patch
```

The script bumps `Cargo.toml`/`Cargo.lock`, runs fmt/clippy/tests/build, then pushes the release
commit and `vX.Y.Z` tag; CI publishes to crates.io and attaches binaries.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
