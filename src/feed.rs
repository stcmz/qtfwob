//! Loading bars for a backtest, reusing the `mdfwob-core` reader/resampler.
//!
//! Bucketing is always anchored to a trading session (so intraday bars start at the open, not at a
//! UTC midnight), and `use_rth` additionally installs that session as a row filter. This mirrors
//! the precedence `mdfwob`'s own CLI and MCP server use, so a backtest sees exactly the bars
//! `mdfwob bars` would print for the same arguments.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use fwob::Reader;
use fwob_core::Key;
use jiff::tz::TimeZone;
use mdfwob_core::analysis::config::{DEFAULT_EXTENDED_HOURS, DEFAULT_RTH_HOURS, DEFAULT_TZ};
use mdfwob_core::analysis::output::format_epoch_tz;
use mdfwob_core::analysis::read::{InputKind, file_symbol, input_kind};
use mdfwob_core::analysis::resample::BarResampler;
use mdfwob_core::analysis::{
    ActionTable, AdjustmentMode, BarClock, ForwardFiller, Interval, Resampler, Session, TickQuery,
    adjust_bars, open_tick_reader, sidecar_path, stream_bars_file, stream_ticks,
};

use crate::model::Bar;

/// How a symbol's bars are built: which session anchors the buckets, whether to keep only
/// regular-hours activity, the target interval, and the time window.
#[derive(Clone, Debug)]
pub struct FeedOptions {
    /// Target bar interval. Required for a tick file; for a bar file, `None` keeps the stored
    /// resolution and `Some` re-resamples (e.g. 1s -> 1m).
    pub interval: Option<Interval>,
    /// IANA timezone the session is expressed in.
    pub tz: String,
    /// Session window as `HH:MM-HH:MM`. `None` picks the regular or extended default per
    /// [`FeedOptions::use_rth`].
    pub hours: Option<String>,
    /// Keep only in-session activity. When false, the extended window still anchors buckets.
    pub use_rth: bool,
    /// Emit flat bars for empty buckets inside a session.
    pub fill: bool,
    /// Inclusive start epoch (seconds), or `None` for the file's start.
    pub start: Option<u32>,
    /// Inclusive end epoch (seconds), or `None` for the file's end.
    pub end: Option<u32>,
    /// Which corporate-action adjustments to apply. Defaults to splits only — raw prices must be
    /// asked for explicitly, since a split left in place reads as a -75% day.
    pub adjust: AdjustmentMode,
    /// Corporate actions, keyed by symbol.
    pub actions: ActionTable,
    /// Prefer a materialized `<SYMBOL>.<interval>.bars.fwob` beside the source when one exists.
    pub use_sidecar: bool,
}

impl Default for FeedOptions {
    /// Regular trading hours on the default exchange timezone — the sane research default, since
    /// pre/post-market prints are thin and price-distorting.
    fn default() -> Self {
        Self {
            interval: None,
            tz: DEFAULT_TZ.to_string(),
            hours: None,
            use_rth: true,
            fill: false,
            start: None,
            end: None,
            adjust: AdjustmentMode::default(),
            actions: ActionTable::default(),
            use_sidecar: true,
        }
    }
}

impl FeedOptions {
    /// Builds the trading session these options describe.
    pub fn session(&self) -> Result<Session> {
        let hours = self.hours.as_deref().unwrap_or(if self.use_rth {
            DEFAULT_RTH_HOURS
        } else {
            DEFAULT_EXTENDED_HOURS
        });
        Session::new(&self.tz, hours)
            .with_context(|| format!("invalid session {hours:?} in timezone {:?}", self.tz))
    }
}

/// The last key of a FWOB file, when it has one.
fn last_key(path: &Path) -> Result<Option<u32>> {
    let mut reader =
        Reader::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    if reader.frame_count() == 0 {
        return Ok(None);
    }
    Ok(match reader.last_key()? {
        Some(Key::U32(time)) => Some(time),
        _ => None,
    })
}

/// Picks a materialized sidecar over the tick source when one is present and current.
///
/// A sidecar is derived data and the archive is live, so a file materialized last week silently
/// truncates every run that reads it. Both checks are O(1) — `last_key` reads a page header, not
/// data — so the guard is free relative to the ~40 s it saves.
fn resolve_sidecar(
    source: &Path,
    symbol: &str,
    interval: Interval,
    use_rth: bool,
    clock: &BarClock,
    tz: &TimeZone,
) -> Result<Option<PathBuf>> {
    let Some(dir) = source.parent() else {
        return Ok(None);
    };
    let side = sidecar_path(dir, symbol, interval, use_rth);
    if !side.exists() {
        return Ok(None);
    }

    let (Some(bars_last), Some(tick_last)) = (last_key(&side)?, last_key(source)?) else {
        return Ok(None); // an empty file on either side: fall back to the source
    };

    // Stale only when a whole bucket beyond the last stored one could be formed. Extra ticks
    // inside the final bucket make it partial, which `mdfwob refresh` re-derives anyway.
    let next = clock.next_bucket_start(interval, bars_last);
    if tick_last >= next {
        bail!(
            "{} is stale.\n  sidecar ends {}\n  source has ticks through {}\nRefresh it with: \
             mdfwob refresh {} {} {}",
            side.display(),
            format_epoch_tz(bars_last, tz),
            format_epoch_tz(tick_last, tz),
            source.display(),
            interval.label(),
            if use_rth { "rth" } else { "" },
        );
    }
    Ok(Some(side))
}

/// Loads a symbol's bars from a tick or bar FWOB file.
///
/// Ticks are streamed rather than materialized, so a narrow window over a multi-gigabyte file
/// stays proportionally cheap. When a current `<SYMBOL>.<interval>.bars.fwob` sits beside a tick
/// source it is read instead, turning a ~40 s resample into a seek. Corporate-action adjustment is
/// applied last, in memory, so it is identical either way.
pub fn load_bars(path: &Path, opts: &FeedOptions) -> Result<(String, Vec<Bar>)> {
    let session = opts.session()?;
    let clock = BarClock::Session(session.clone());
    let mut kind = input_kind(path)?;

    // Prefer a materialized sidecar, which is already at the requested interval.
    //
    // Only the two standard session windows are expressible in a sidecar's name, so a custom
    // window or forward-fill has to resample from the source: silently serving bars built with
    // different parameters is precisely the failure this naming scheme exists to prevent.
    let expressible = opts.hours.is_none() && !opts.fill;
    let mut path = path.to_path_buf();
    let mut interval = opts.interval;
    if opts.use_sidecar
        && expressible
        && kind == InputKind::Tick
        && let Some(want) = opts.interval
    {
        let symbol = file_symbol(&path)?;
        if let Some(side) = resolve_sidecar(
            &path,
            &symbol,
            want,
            opts.use_rth,
            &clock,
            &session.time_zone(),
        )? {
            path = side;
            kind = InputKind::Bar;
            interval = None; // already at `want`; re-resampling would be a no-op scan
        }
    }
    let path = path.as_path();
    let opts = &FeedOptions {
        interval,
        ..opts.clone()
    };

    // A stored bar carries its bucket-start timestamp, which for a daily bar is local midnight —
    // outside every intraday session window. Filtering those by session would discard the entire
    // file, so the row filter is a tick-only concern; a bar file was already bucketed upstream.
    let query = TickQuery {
        start: opts.start,
        end: opts.end,
        session: match kind {
            InputKind::Tick if opts.use_rth => Some(session.clone()),
            _ => None,
        },
    };

    let mut bars = Vec::new();
    let symbol = match kind {
        InputKind::Tick => {
            let interval = opts
                .interval
                .context("an interval token (e.g. 1d, 5m) is required to backtest a tick file")?;
            let (mut reader, symbol) = open_tick_reader(path)?;
            let mut filler = ForwardFiller::new(interval, clock.clone(), opts.fill, |bar| {
                bars.push(bar);
                Ok(())
            });
            let mut resampler = Resampler::new(interval, clock);
            stream_ticks(&mut reader, &query, |tick| {
                resampler.push(&tick, &mut |bar| filler.push(bar))
            })?;
            resampler.finish(&mut |bar| filler.push(bar))?;
            symbol
        }
        InputKind::Bar => match opts.interval {
            None => stream_bars_file(path, &query, |bar| {
                bars.push(bar);
                Ok(())
            })?,
            Some(interval) => {
                let mut filler = ForwardFiller::new(interval, clock.clone(), opts.fill, |bar| {
                    bars.push(bar);
                    Ok(())
                });
                let mut resampler = BarResampler::new(interval, clock);
                let symbol = stream_bars_file(path, &query, |bar| {
                    resampler.push(&bar, &mut |bar| filler.push(bar))
                })?;
                resampler.finish(&mut |bar| filler.push(bar))?;
                symbol
            }
        },
    };

    // Applied last so raw ticks, a raw sidecar, and a re-resampled bar file all yield the same
    // adjusted series. Keeping sidecars raw is what lets a newly recorded split take effect
    // without regenerating a single materialized file.
    if opts.adjust != AdjustmentMode::Raw {
        let actions = opts.actions.resolve(&symbol, &session.time_zone())?;
        adjust_bars(&mut bars, &actions, opts.adjust);
    }

    Ok((symbol, bars))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rth_and_extended_pick_different_default_windows() {
        let rth = FeedOptions {
            use_rth: true,
            ..Default::default()
        };
        let ext = FeedOptions {
            use_rth: false,
            ..Default::default()
        };
        // 09:30-16:00 is 6.5h; 04:00-20:00 is 16h.
        assert_eq!(rth.session().unwrap().length_seconds(), 23_400);
        assert_eq!(ext.session().unwrap().length_seconds(), 57_600);
    }

    #[test]
    fn explicit_hours_override_the_rth_default() {
        let opts = FeedOptions {
            hours: Some("10:00-11:00".to_string()),
            use_rth: true,
            ..Default::default()
        };
        assert_eq!(opts.session().unwrap().length_seconds(), 3_600);
    }

    #[test]
    fn an_unparsable_session_is_reported_not_silently_defaulted() {
        let opts = FeedOptions {
            hours: Some("nonsense".to_string()),
            ..Default::default()
        };
        assert!(opts.session().is_err());
    }
}
