//! End-to-end checks of the funding and metrics layer against a real FWOB archive.
//!
//! The expected values here were produced by a **separate implementation** earlier in this project
//! (a standalone Node.js backtest over CSV exports), so they are a genuine cross-check rather than
//! a snapshot of this code's own output. Skipped when the archive is absent.
//!
//! Point `QTFWOB_TEST_ARCHIVE` at a directory holding `MSFT.fwob` to enable.

use std::path::PathBuf;

use mdfwob_core::analysis::{ActionTable, AdjustmentMode, Interval};
use qtfwob::commission::{Commission, Slippage};
use qtfwob::engine::Backtest;
use qtfwob::execution::SimExecution;
use qtfwob::feed::FeedOptions;
use qtfwob::funding::{FundingSchedule, Period};
use qtfwob::metrics::Metrics;
use qtfwob::strategy::BuyHold;
use qtfwob::universe::Panel;

const TZ: &str = "America/New_York";

fn archive() -> Option<PathBuf> {
    let dir = PathBuf::from(
        std::env::var("QTFWOB_TEST_ARCHIVE")
            .unwrap_or_else(|_| r"C:\Users\mc\Downloads\StockData".to_string()),
    );
    dir.join("MSFT.fwob").exists().then_some(dir)
}

fn et_midnight(y: i16, m: i8, d: i8) -> u32 {
    jiff::civil::date(y, m, d)
        .in_tz(TZ)
        .expect("valid ET date")
        .timestamp()
        .as_second() as u32
}

/// The splits inside the test window. AAPL's 4-for-1 would otherwise register as a -75% day.
fn actions() -> ActionTable {
    toml::from_str::<toml::Value>(
        "[actions]\n\
         AAPL = [{ date = \"2020-08-31\", split = 4 }]\n\
         MSFT = []\n",
    )
    .ok()
    .and_then(|v| v.get("actions").cloned())
    .and_then(|v| v.try_into().ok())
    .expect("inline actions table")
}

/// The decade the earlier analysis covered: 2016-08-08 through 2026-08-06.
fn feed() -> FeedOptions {
    FeedOptions {
        interval: Some(Interval::parse("1d").unwrap().unwrap()),
        start: Some(et_midnight(2016, 8, 8)),
        end: Some(et_midnight(2026, 8, 7) - 1),
        adjust: AdjustmentMode::SplitOnly,
        actions: actions(),
        // Stated, never inherited. The reference numbers came from an independent implementation
        // over *regular-hours* daily bars, so this test must pin the session it means — leaving it
        // to the default would silently re-point the cross-check at different bars the day that
        // default changes, which is exactly what happened when it did.
        use_rth: true,
        ..Default::default()
    }
}

/// Runs buy-and-hold on one symbol under `funding`, or `None` when the fixture needs a resync.
///
/// The skip is deliberately narrow. A live archive outgrows its sidecars and refusing a stale one
/// is intended behavior, so *that* is worth skipping over. Anything else is a real failure, and
/// swallowing it would let these tests pass by not running — which is strictly worse than failing.
fn run(dir: &std::path::Path, symbol: &str, funding: FundingSchedule) -> Option<Metrics> {
    let path = dir.join(format!("{symbol}.fwob"));
    let panel = match Panel::load(&[path], &feed()) {
        Ok(panel) => panel,
        Err(error) => {
            let text = format!("{error:#}");
            assert!(
                text.contains("is stale"),
                "{symbol}: {text}\n(only a stale sidecar is a skippable fixture problem)"
            );
            eprintln!("skipping {symbol}: needs `mdfwob sync`");
            return None;
        }
    };
    let exec = SimExecution::new(Commission::None, Slippage::None);
    let report = Backtest::funded(funding, exec)
        .run(&panel, &mut BuyHold::new(0))
        .expect("funding resolves against the panel calendar");
    Some(report.metrics)
}

fn lump(amount: f64) -> FundingSchedule {
    FundingSchedule::Lump { amount }
}

/// Buy-and-hold a lump sum, against numbers computed independently.
///
/// The end values land ~0.2% (MSFT) and ~0.6% (AAPL) below the reference because this engine
/// decides on a bar's close and fills at the *next* bar's open, while the reference bought at the
/// first day's own price. That lag is the non-anticipation guarantee doing its job, and it is
/// exactly the gap between the two entry prices: MSFT 58.05 -> 58.17 is -0.207%, AAPL
/// 107.55 -> 108.22 is -0.623%. Drawdown carries no such lag and must match outright.
#[test]
fn lump_sum_buy_and_hold_matches_an_independent_implementation() {
    let Some(dir) = archive() else {
        eprintln!("skipping: no archive");
        return;
    };

    for (symbol, end_equity, irr, max_dd) in [
        ("MSFT", 861_171.0, 0.2402, 0.3755),
        ("AAPL", 1_162_213.0, 0.2780, 0.3878),
    ] {
        let Some(m) = run(&dir, symbol, lump(100_000.0)) else {
            continue;
        };
        assert_eq!(m.contributed, 100_000.0);

        let shortfall = 1.0 - m.end_equity / end_equity;
        assert!(
            (0.0..0.01).contains(&shortfall),
            "{symbol}: end equity {:.0} vs reference {end_equity:.0} is {:+.2}% — an entry-lag \
             gap should be small and negative; a positive one means look-ahead crept in",
            m.end_equity,
            -shortfall * 100.0
        );
        assert!(
            (m.irr - irr).abs() < 0.005,
            "{symbol}: IRR {:.4} vs reference {irr:.4}",
            m.irr
        );
        assert!(
            (m.max_drawdown - max_dd).abs() < 0.002,
            "{symbol}: maxDD {:.4} vs reference {max_dd:.4}",
            m.max_drawdown
        );

        // With one lump on day one, the money-weighted and time-weighted views describe the same
        // investor. They differ only by day count: XIRR uses the market's /365, CAGR the calendar
        // year — worth ~2bp over a decade, and deliberate rather than a rounding slip.
        assert!(
            (m.irr - m.cagr).abs() < 0.001,
            "{symbol}: IRR {:.4} and CAGR {:.4} must agree for a lump sum",
            m.irr,
            m.cagr
        );
        assert!((m.twr - m.total_return).abs() < 1e-9, "{symbol}");
    }
}

/// The point of the whole phase: the same rule on the same data, funded two ways.
///
/// TWR describes the strategy and must barely move. IRR describes the investor and must move a
/// lot — a decade of monthly pay buys in at an average price nothing like the first day's.
#[test]
fn a_monthly_salary_leaves_twr_intact_but_moves_the_investors_irr() {
    let Some(dir) = archive() else {
        eprintln!("skipping: no archive");
        return;
    };
    let salary = FundingSchedule::Periodic {
        amount: 1_000.0,
        period: Period::Month,
        tz: TZ.to_string(),
        start: None,
    };
    let (Some(a), Some(b)) = (
        run(&dir, "MSFT", lump(100_000.0)),
        run(&dir, "MSFT", salary),
    ) else {
        return;
    };

    // 121 monthly deposits across the decade.
    assert!(
        (b.contributed - 121_000.0).abs() < 1e-6,
        "contributed {:.0}",
        b.contributed
    );

    assert!(
        (a.twr - b.twr).abs() < 0.10,
        "TWR must be near-identical across schedules: {:.4} vs {:.4}",
        a.twr,
        b.twr
    );
    assert!(
        (a.irr - b.irr).abs() > 0.02,
        "IRR must separate the two investors: {:.4} vs {:.4}",
        a.irr,
        b.irr
    );

    // Cross-checked against the closed-form future value of a 121-payment annuity at this rate,
    // which lands within 0.3% — the residual being trading days versus exact month anniversaries.
    let monthly = (1.0 + b.irr).powf(1.0 / 12.0) - 1.0;
    let annuity = 1_000.0 * ((1.0 + monthly).powi(121) - 1.0) / monthly;
    assert!(
        (annuity / b.end_equity - 1.0).abs() < 0.01,
        "annuity FV {annuity:.0} vs end equity {:.0}",
        b.end_equity
    );

    // A contribution is not a recovery: measuring drawdown on the TWR index keeps a decade of
    // deposits from papering over the 2022 fall.
    assert!(
        (a.max_drawdown - b.max_drawdown).abs() < 0.02,
        "drawdown must not be diluted by deposits: {:.4} vs {:.4}",
        a.max_drawdown,
        b.max_drawdown
    );
}
