# qtfwob

An event-driven **backtesting / trading engine** built on the `fwob` toolchain. It reads market
data and indicators from [`mdfwob-core`](https://crates.io/crates/mdfwob-core) and (will) persist run
artifacts as FWOB files via [`fwob`](https://crates.io/crates/fwob). `mdfwob` stays market-data
centric; `qtfwob` owns the trading pipeline.

## Pipeline

A strategy decides on each closed bar, its orders are matched by an execution model into fills, a
portfolio books cash / positions / PnL, and metrics summarize the resulting equity curve — all
driven by a deterministic event loop:

```
feed → strategy → orders → execution → fills → portfolio → metrics → report
```

Decisions see data only *through the current bar*; fills land on the *next* bar (no look-ahead).

## Status

First stage — a working walking skeleton:

- **Long & short** positions with signed PnL and closed-trade records.
- **Market orders** filled at the next bar's open, with **commission** (per-share / per-trade /
  percent) and **slippage** (bps / per-share).
- Built-in `sma-cross` strategy; strategies are a small Rust trait consuming `mdfwob-core` indicators.
- Metrics: total return, max drawdown, per-bar Sharpe, win rate.
- CLI: `qtfwob backtest`.

Next: limit / stop / stop-limit / trailing-stop matching over OHLC, FWOB trade/equity persistence,
equity/drawdown charts, and parameter sweeps.

## Usage

```text
qtfwob backtest AAPL.fwob 1d sma-cross:20,50 --capital 100000 --commission per-share:0.005
```

Tokens are order-independent: an interval (`1d`, `5m`, … — required for a tick file, ignored for a
bar file) and a strategy (`sma-cross:FAST,SLOW`).

## Build

Rust 1.88 or newer.

```text
cargo build --release
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
