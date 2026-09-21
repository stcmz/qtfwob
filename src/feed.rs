//! Loading bars for a backtest, reusing the `mdfwob-core` reader/resampler.
//!
//! Bucketing is always anchored to a trading session (so intraday bars start at the open, not at a
//! UTC midnight), and `use_rth` additionally installs that session as a row filter. This mirrors
//! the precedence `mdfwob`'s own CLI and MCP server use, so a backtest sees exactly the bars
//! `mdfwob bars` would print for the same arguments.

use std::path::Path;

use anyhow::{Context, Result};
use mdfwob_core::analysis::config::{DEFAULT_EXTENDED_HOURS, DEFAULT_RTH_HOURS, DEFAULT_TZ};
use mdfwob_core::analysis::read::file_symbol;
use mdfwob_core::analysis::{
    ActionTable, AdjustmentMode, BarRequest, Interval, Session, adjust_bars, request_bars,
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
    /// Extended hours on the default exchange timezone, matching `mdfwob`, where regular hours are
    /// opt-in via the `rth` token.
    ///
    /// Thin pre/post-market prints are a real hazard, but silently narrowing the session is the
    /// worse one: the sidecar filename records `rth` or `ext`, so defaulting the two layers
    /// differently makes qtfwob request a sidecar the archive does not have and resample from
    /// ticks on every run — slow, and invisible.
    fn default() -> Self {
        Self {
            interval: None,
            tz: DEFAULT_TZ.to_string(),
            hours: None,
            use_rth: false,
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

/// Loads a symbol's bars from a FWOB file.
///
/// Whether that file holds raw ticks, 1-minute bars, or a materialized daily sidecar is `mdfwob`'s
/// business, not this crate's: the request says which bars are wanted and the answer is the same
/// either way. That includes the session, which is a row filter against ticks and must *not* be
/// one against bars — a distinction that belongs next to the storage it describes, and that
/// silently emptied a windowed backtest the last time this crate tried to make it itself.
///
/// What *is* this crate's concern is corporate-action adjustment, applied last over the
/// materialized series so `total-return` works — which a forward streaming pass cannot do.
pub fn load_bars(path: &Path, opts: &FeedOptions) -> Result<(String, Vec<Bar>)> {
    let session = opts.session()?;
    let symbol = file_symbol(path)?;

    let paths = [path.to_path_buf()];
    let mut bars = Vec::new();
    request_bars(
        &symbol,
        BarRequest::new(&paths, opts.interval, &session)
            .use_rth(opts.use_rth)
            .fill(opts.fill)
            .window(opts.start, opts.end)
            // A custom session window is not expressible in a sidecar's name, so it must read the
            // source rather than risk a file built with different parameters.
            .prefer_sidecar(opts.use_sidecar && opts.hours.is_none()),
        |bar| {
            bars.push(bar);
            Ok(())
        },
    )?;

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
