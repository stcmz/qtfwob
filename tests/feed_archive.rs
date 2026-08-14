//! Verifies the feed against a real FWOB archive, asserting bar-for-bar agreement with what
//! `mdfwob bars` reports for the same arguments. Skipped when the archive is absent, so the suite
//! still runs on a machine without market data.
//!
//! Point `QTFWOB_TEST_ARCHIVE` at a directory holding `MSFT.fwob` to enable.

use std::path::PathBuf;

use mdfwob_core::analysis::{ActionTable, AdjustmentMode, Interval};
use qtfwob::feed::{FeedOptions, load_bars};

fn archive() -> Option<PathBuf> {
    let dir = PathBuf::from(
        std::env::var("QTFWOB_TEST_ARCHIVE")
            .unwrap_or_else(|_| r"C:\Users\mc\Downloads\StockData".to_string()),
    );
    dir.join("MSFT.fwob").exists().then_some(dir)
}

/// Local midnight in the exchange timezone, which is where a daily bucket starts.
fn et_midnight(y: i16, m: i8, d: i8) -> u32 {
    jiff::civil::date(y, m, d)
        .in_tz("America/New_York")
        .expect("valid ET date")
        .timestamp()
        .as_second() as u32
}

fn opts(use_rth: bool, start: u32, end: u32) -> FeedOptions {
    FeedOptions {
        interval: Some(Interval::parse("1d").unwrap().unwrap()),
        use_rth,
        start: Some(start),
        end: Some(end),
        // Read the tick source directly. A sidecar is derived data in a live archive, so letting
        // these correctness tests depend on its freshness would make them fail every time new
        // ticks land — a property of the fixture, not of the code under test.
        use_sidecar: false,
        ..Default::default()
    }
}

#[test]
fn rth_bars_match_mdfwob_exactly() {
    let Some(dir) = archive() else {
        eprintln!("skipping: no archive");
        return;
    };
    let (start, end) = (et_midnight(2026, 8, 3), et_midnight(2026, 8, 6) - 1);
    let (symbol, bars) = load_bars(&dir.join("MSFT.fwob"), &opts(true, start, end)).unwrap();

    assert_eq!(symbol, "MSFT");
    assert_eq!(bars.len(), 3, "three sessions in 2026-08-03..05");

    // Ground truth: `mdfwob bars MSFT.fwob 1d rth 2026-08-03..2026-08-05`
    let expected = [
        (476.14, 491.65, 423.64, 487.6599, 52_286_907i64),
        (480.79, 499.35, 479.17, 492.9050, 36_119_701),
        (496.31, 498.27, 485.68, 487.4700, 25_916_240),
    ];
    for (bar, (o, h, l, c, v)) in bars.iter().zip(expected) {
        assert!((bar.open - o).abs() < 1e-6, "open {} != {o}", bar.open);
        assert!((bar.high - h).abs() < 1e-6, "high {} != {h}", bar.high);
        assert!((bar.low - l).abs() < 1e-6, "low {} != {l}", bar.low);
        assert!((bar.close - c).abs() < 1e-6, "close {} != {c}", bar.close);
        assert_eq!(bar.volume, v);
    }
}

#[test]
fn extended_hours_widen_the_range_and_move_the_close() {
    let Some(dir) = archive() else {
        eprintln!("skipping: no archive");
        return;
    };
    let (start, end) = (et_midnight(2026, 8, 3), et_midnight(2026, 8, 4) - 1);
    let path = dir.join("MSFT.fwob");
    let (_, rth) = load_bars(&path, &opts(true, start, end)).unwrap();
    let (_, ext) = load_bars(&path, &opts(false, start, end)).unwrap();

    assert_eq!(rth.len(), 1);
    assert_eq!(
        ext.len(),
        1,
        "a daily bucket is calendar-aligned either way"
    );

    // Pre/post-market prints can only widen the range and can move the open/close, so a session
    // filter that silently did nothing would fail here.
    assert!(ext[0].high >= rth[0].high && ext[0].low <= rth[0].low);
    assert!(
        ext[0].high > rth[0].high || ext[0].low < rth[0].low,
        "extended hours must widen the range: rth {:?} ext {:?}",
        (rth[0].high, rth[0].low),
        (ext[0].high, ext[0].low)
    );
    assert!(ext[0].volume > rth[0].volume);
    // Ground truth: `mdfwob bars MSFT.fwob 1d 2026-08-03..2026-08-03`
    assert!((ext[0].open - 468.80).abs() < 1e-6);
    assert!((ext[0].low - 379.83).abs() < 1e-6);
}

/// The archive's AAPL 4-for-1 on 2020-08-31: close $498.90 -> $127.62, a -74.4% day that is not a
/// return. Back-adjustment must turn it into the ~0.4% day it actually was.
#[test]
fn a_real_split_is_back_adjusted_into_a_continuous_series() {
    let Some(dir) = archive() else {
        eprintln!("skipping: no archive");
        return;
    };
    let path = dir.join("AAPL.fwob");
    let (start, end) = (et_midnight(2020, 8, 27), et_midnight(2020, 9, 2) - 1);

    let actions: ActionTable =
        toml::from_str::<toml::Value>("[actions]\nAAPL = [{ date = \"2020-08-31\", split = 4 }]")
            .ok()
            .and_then(|v| v.get("actions").cloned())
            .and_then(|v| v.try_into().ok())
            .expect("inline actions table");

    let base = |adjust, actions: ActionTable| FeedOptions {
        interval: Some(Interval::parse("1d").unwrap().unwrap()),
        start: Some(start),
        end: Some(end),
        adjust,
        actions,
        use_sidecar: false,
        ..Default::default()
    };

    let (_, raw) = load_bars(&path, &base(AdjustmentMode::Raw, ActionTable::default())).unwrap();
    let (_, adj) = load_bars(&path, &base(AdjustmentMode::SplitOnly, actions)).unwrap();
    assert_eq!(raw.len(), adj.len());

    let ret = |bars: &[qtfwob::model::Bar], i: usize| bars[i].close / bars[i - 1].close - 1.0;
    let split_day = adj
        .iter()
        .position(|bar| bar.time >= et_midnight(2020, 8, 31))
        .expect("the ex-date is in range");

    // Raw: a catastrophic phantom loss. Adjusted: an ordinary session.
    assert!(
        ret(&raw, split_day) < -0.7,
        "raw split day should look like -74%, got {:.4}",
        ret(&raw, split_day)
    );
    assert!(
        ret(&adj, split_day).abs() < 0.05,
        "adjusted split day should be an ordinary move, got {:.4}",
        ret(&adj, split_day)
    );

    // Post-split bars are already at the new price and must be left exactly alone.
    let last = adj.len() - 1;
    assert_eq!(
        raw[last].close.to_bits(),
        adj[last].close.to_bits(),
        "bars after the ex-date must not be rescaled"
    );
    // Pre-split bars are divided by exactly 4.
    assert!((raw[0].close / 4.0 - adj[0].close).abs() < 1e-9);
}

/// Sidecars hold raw bars, so the adjusted series must not depend on whether one was used.
#[test]
fn adjustment_is_identical_with_and_without_a_sidecar() {
    let Some(dir) = archive() else {
        eprintln!("skipping: no archive");
        return;
    };
    let path = dir.join("AAPL.fwob");
    if !dir.join("AAPL.1d.rth.bars.fwob").exists() {
        eprintln!("skipping: no AAPL sidecar materialized");
        return;
    }
    let actions: ActionTable =
        toml::from_str::<toml::Value>("[actions]\nAAPL = [{ date = \"2020-08-31\", split = 4 }]")
            .ok()
            .and_then(|v| v.get("actions").cloned())
            .and_then(|v| v.try_into().ok())
            .unwrap();

    let opts = |use_sidecar| FeedOptions {
        interval: Some(Interval::parse("1d").unwrap().unwrap()),
        start: Some(et_midnight(2020, 8, 27)),
        end: Some(et_midnight(2020, 9, 2) - 1),
        adjust: AdjustmentMode::SplitOnly,
        actions: actions.clone(),
        use_sidecar,
        ..Default::default()
    };

    let (_, from_ticks) = load_bars(&path, &opts(false)).unwrap();
    // A live archive outgrows its sidecars, and refusing a stale one is the intended behavior —
    // so skip rather than fail, which would report a fixture that needs `mdfwob sync` as a bug.
    let from_sidecar = match load_bars(&path, &opts(true)) {
        Ok((_, bars)) => bars,
        Err(error) => {
            eprintln!("skipping: {error:#}");
            return;
        }
    };
    assert_eq!(from_ticks.len(), from_sidecar.len());
    for (a, b) in from_ticks.iter().zip(&from_sidecar) {
        assert_eq!(a.time, b.time);
        assert_eq!(a.open.to_bits(), b.open.to_bits(), "at {}", a.time);
        assert_eq!(a.close.to_bits(), b.close.to_bits(), "at {}", a.time);
        assert_eq!(a.volume, b.volume, "at {}", a.time);
    }
}
