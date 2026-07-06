//! Loading bars for a backtest, reusing the `mdfwob-core` reader/resampler.

use std::path::Path;

use anyhow::{Context, Result};
use mdfwob_core::analysis::read::{InputKind, input_kind};
use mdfwob_core::analysis::{BarClock, Interval, TickQuery, read_bars, read_ticks, resample};

use crate::model::Bar;

/// Loads a symbol's bars from a tick or bar FWOB file. A tick file is resampled to `interval`
/// (required); a bar file is used at its stored resolution.
pub fn load_bars(path: &Path, interval: Option<Interval>) -> Result<(String, Vec<Bar>)> {
    match input_kind(path)? {
        InputKind::Bar => read_bars(path),
        InputKind::Tick => {
            let interval = interval
                .context("an interval token (e.g. 1d, 5m) is required to backtest a tick file")?;
            let (symbol, ticks) = read_ticks(path, &TickQuery::default())?;
            let bars = resample(&ticks, interval, false, &BarClock::Utc);
            Ok((symbol, bars))
        }
    }
}
