//! End-to-end: write a bar FWOB file, then run `qtfwob backtest` over it.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use fwob::Writer;
use fwob_v2::WriterOptions;
use mdfwob_core::analysis::Bar;
use mdfwob_core::analysis::schema::{bar_schema, encode_bar};

fn temp_dir(tag: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("qtfwob-e2e-{tag}-{nonce}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Writes an `AAPL.fwob` bar file with a down/up/down price path so an SMA cross round-trips.
fn write_bar_file(dir: &std::path::Path) -> PathBuf {
    let path = dir.join("AAPL.fwob");
    let mut writer =
        Writer::create_v2(&path, bar_schema(), WriterOptions::new("AAPL")).expect("create");
    let prices = [
        20.0, 18.0, 16.0, 14.0, 12.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 18.0, 16.0, 14.0, 12.0,
        10.0,
    ];
    let mut buf = Vec::new();
    for (i, &p) in prices.iter().enumerate() {
        let bar = Bar {
            time: 1_704_067_200 + i as u32 * 86_400, // daily bars from 2024-01-01
            open: p,
            high: p,
            low: p,
            close: p,
            volume: 100,
            vwap: p,
            trades: 1,
        };
        encode_bar(&bar, &mut buf);
    }
    writer.append_presorted_frames(&buf).unwrap();
    writer.finish().unwrap();
    path
}

#[test]
fn cli_backtest_runs_over_a_bar_file() {
    let dir = temp_dir("cli");
    let path = write_bar_file(&dir);
    let exe = env!("CARGO_BIN_EXE_qtfwob");

    let out_dir = dir.join("out");
    let chart = dir.join("chart.png");
    let out = Command::new(exe)
        .args([
            "backtest",
            path.to_str().unwrap(),
            "sma-cross:2,3",
            "--capital",
            "10000",
            "--commission",
            "per-share:0.01",
            "--output",
            out_dir.to_str().unwrap(),
            "--report",
            chart.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "backtest failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("symbol            AAPL"), "{stdout}");
    assert!(stdout.contains("trades"), "{stdout}");
    assert!(stdout.contains("end equity"), "{stdout}");

    // Persisted FWOB artifacts and the chart exist.
    assert!(
        out_dir.join("AAPL.trades.fwob").exists(),
        "trades.fwob missing"
    );
    assert!(
        out_dir.join("AAPL.equity.fwob").exists(),
        "equity.fwob missing"
    );
    let png = fs::read(&chart).unwrap();
    assert!(
        png.len() > 8 && &png[0..4] == b"\x89PNG",
        "chart is not a PNG"
    );

    let _ = fs::remove_dir_all(dir);
}

#[test]
fn cli_sweep_ranks_a_parameter_grid() {
    let dir = temp_dir("sweep");
    let path = write_bar_file(&dir);
    let exe = env!("CARGO_BIN_EXE_qtfwob");

    let out = Command::new(exe)
        .args([
            "backtest",
            path.to_str().unwrap(),
            "sma-cross:{2,3},{3,4}", // 2x2 grid -> 4 runs
            "--sweep",
            "--metric",
            "sharpe",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "sweep failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("runs 4"), "{stdout}");
    assert!(stdout.contains("ranked by sharpe"), "{stdout}");
    assert!(stdout.contains("sma-cross:"), "{stdout}");

    let _ = fs::remove_dir_all(dir);
}
