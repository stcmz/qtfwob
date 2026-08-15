//! Persisting run artifacts as FWOB files: `<symbol>.trades.fwob` and
//! `<symbol>.equity.fwob`, using the same fixed-point convention as mdfwob so
//! they are inspectable with `fwob cat` / `fwob inspect`.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use fwob::Writer;
use fwob_core::{Field, FieldSemantic, FieldType, Schema, TimestampUnit};
use fwob_v2::WriterOptions;

use crate::metrics::EquityPoint;
use crate::model::Trade;

/// Fixed-point scale (4 decimals) shared by every non-time column.
const SCALE: f64 = 10_000.0;

fn fx(value: f64) -> i64 {
    (value * SCALE).round() as i64
}

fn fx32(value: f64) -> i32 {
    (value * SCALE)
        .round()
        .clamp(f64::from(i32::MIN + 1), f64::from(i32::MAX)) as i32
}

fn u32_field(name: &str, offset: u32) -> Field {
    Field::new(name, FieldType::UnsignedInteger, 4, offset)
        .with_semantic(FieldSemantic::UnixTimestamp(TimestampUnit::Seconds))
}

fn i64_fixed(name: &str, offset: u32) -> Field {
    Field::new(name, FieldType::SignedInteger, 8, offset)
        .with_semantic(FieldSemantic::FixedPoint(4))
}

/// Schema for `<symbol>.trades.fwob`, keyed on `exit_time` (trades close in order).
pub fn trade_schema() -> Schema {
    Schema::new(
        "Trade",
        vec![
            u32_field("exit_time", 0),
            u32_field("entry_time", 4),
            Field::new("side", FieldType::SignedInteger, 4, 8), // +1 long, -1 short
            i64_fixed("qty", 12),
            i64_fixed("entry_price", 20),
            i64_fixed("exit_price", 28),
            i64_fixed("commission", 36),
            i64_fixed("pnl", 44),
            Field::new("return_pct", FieldType::SignedInteger, 4, 52)
                .with_semantic(FieldSemantic::FixedPoint(4)),
        ],
        0,
    )
    .expect("static Trade schema is valid")
}

/// Schema for `<symbol>.equity.fwob`, keyed on `time`.
///
/// `flow` is carried alongside equity because without it the curve cannot be re-analysed: there is
/// no way to tell a deposit from a gain after the fact, so TWR, IRR and drawdown would all be
/// unrecoverable from the artifact.
pub fn equity_schema() -> Schema {
    Schema::new(
        "Equity",
        vec![
            u32_field("time", 0),
            i64_fixed("equity", 4),
            i64_fixed("cash", 12),
            i64_fixed("position", 20),
            i64_fixed("flow", 28),
        ],
        0,
    )
    .expect("static Equity schema is valid")
}

fn encode_trade(trade: &Trade, out: &mut Vec<u8>) {
    out.extend_from_slice(&trade.exit_time.to_le_bytes());
    out.extend_from_slice(&trade.entry_time.to_le_bytes());
    out.extend_from_slice(&(trade.side.sign() as i32).to_le_bytes());
    out.extend_from_slice(&fx(trade.qty).to_le_bytes());
    out.extend_from_slice(&fx(trade.entry_price).to_le_bytes());
    out.extend_from_slice(&fx(trade.exit_price).to_le_bytes());
    out.extend_from_slice(&fx(trade.commission).to_le_bytes());
    out.extend_from_slice(&fx(trade.pnl).to_le_bytes());
    out.extend_from_slice(&fx32(trade.return_pct).to_le_bytes());
}

fn encode_equity(point: &EquityPoint, out: &mut Vec<u8>) {
    out.extend_from_slice(&point.time.to_le_bytes());
    out.extend_from_slice(&fx(point.equity).to_le_bytes());
    out.extend_from_slice(&fx(point.cash).to_le_bytes());
    out.extend_from_slice(&fx(point.position).to_le_bytes());
    out.extend_from_slice(&fx(point.flow).to_le_bytes());
}

fn write_file(path: &Path, schema: Schema, title: &str, frames: &[u8]) -> Result<()> {
    let mut writer = Writer::create_v2(path, schema, WriterOptions::new(title))
        .with_context(|| format!("failed to create {}", path.display()))?;
    if !frames.is_empty() {
        writer.append_presorted_frames(frames)?;
    }
    writer.finish()?;
    Ok(())
}

/// Writes `<symbol>.trades.fwob` and `<symbol>.equity.fwob` into `dir`, returning their paths.
pub fn write_artifacts(
    dir: &Path,
    symbol: &str,
    trades: &[Trade],
    equity: &[EquityPoint],
) -> Result<(PathBuf, PathBuf)> {
    std::fs::create_dir_all(dir).with_context(|| format!("failed to create {}", dir.display()))?;

    let trades_path = dir.join(format!("{symbol}.trades.fwob"));
    let mut buf = Vec::with_capacity(trades.len() * 56);
    for trade in trades {
        encode_trade(trade, &mut buf);
    }
    write_file(&trades_path, trade_schema(), symbol, &buf)?;

    let equity_path = dir.join(format!("{symbol}.equity.fwob"));
    let mut buf = Vec::with_capacity(equity.len() * 28);
    for point in equity {
        encode_equity(point, &mut buf);
    }
    write_file(&equity_path, equity_schema(), symbol, &buf)?;

    Ok((trades_path, equity_path))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Side;
    use fwob::Reader;

    #[test]
    fn schemas_are_contiguous() {
        assert_eq!(trade_schema().frame_len, 56);
        assert_eq!(equity_schema().frame_len, 36);
    }

    #[test]
    fn artifacts_round_trip_through_fwob() {
        let dir = std::env::temp_dir().join(format!("qtfwob-persist-{}", std::process::id()));
        let trades = vec![Trade {
            symbol: 0,
            entry_time: 100,
            exit_time: 200,
            side: Side::Long,
            qty: 10.0,
            entry_price: 100.0,
            exit_price: 110.0,
            commission: 0.1,
            pnl: 99.9,
            return_pct: 0.1,
        }];
        let equity = vec![
            EquityPoint {
                time: 100,
                equity: 10_000.0,
                cash: 10_000.0,
                position: 0.0,
                flow: 10_000.0,
            },
            EquityPoint {
                time: 200,
                equity: 10_099.9,
                cash: 10_099.9,
                position: 0.0,
                flow: 0.0,
            },
        ];
        let (tp, ep) = write_artifacts(&dir, "AAPL", &trades, &equity).unwrap();

        let trade_reader = Reader::open(&tp).unwrap();
        assert_eq!(trade_reader.frame_count(), 1);
        assert_eq!(trade_reader.schema().frame_type, "Trade");
        let equity_reader = Reader::open(&ep).unwrap();
        assert_eq!(equity_reader.frame_count(), 2);
        assert_eq!(equity_reader.schema().frame_type, "Equity");

        let _ = std::fs::remove_dir_all(dir);
    }
}
