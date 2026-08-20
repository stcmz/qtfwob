//! A multi-symbol bar panel: several symbols aligned onto one calendar.
//!
//! Alignment is the whole difficulty. Symbols do not share sessions — a halt, a late listing, or a
//! missing file leaves gaps — and conflating "no bar today" with "no position today" produces
//! silently wrong equity. The panel therefore distinguishes two things a naive design merges:
//!
//! - [`Panel::bar`] returns a bar only when the symbol **traded** at that timestamp. No bar means
//!   no fill is possible.
//! - [`Panel::mark`] forward-fills the last known close, so a held position stays valued through a
//!   gap instead of vanishing from equity and manufacturing a drawdown.

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::feed::{FeedOptions, load_bars};
use crate::model::Bar;

/// Index of a symbol within a [`Panel`]. Small and `Copy`, so orders can carry it freely.
pub type SymbolId = u16;

/// Several symbols' bars on one ascending union calendar.
pub struct Panel {
    symbols: Vec<String>,
    times: Vec<u32>,
    /// Each symbol's own bars, gap-free and ascending. Indicators run over these.
    history: Vec<Vec<Bar>>,
    /// `last_idx[s][t]` indexes the most recent bar of `s` at or before `times[t]`.
    last_idx: Vec<Vec<Option<usize>>>,
}

impl Panel {
    /// Loads every path into one aligned panel. Paths may be tick or bar files.
    pub fn load(paths: &[impl AsRef<Path>], opts: &FeedOptions) -> Result<Self> {
        if paths.is_empty() {
            bail!("a panel needs at least one symbol");
        }
        let mut symbols = Vec::with_capacity(paths.len());
        let mut history = Vec::with_capacity(paths.len());
        for path in paths {
            let path = path.as_ref();
            let (symbol, bars) = load_bars(path, opts)
                .with_context(|| format!("failed to load {}", path.display()))?;
            if symbols.contains(&symbol) {
                bail!("symbol {symbol} appears twice in the panel");
            }
            symbols.push(symbol);
            history.push(bars);
        }
        Self::from_series(symbols, history)
    }

    /// Builds a panel from already-loaded series. Each series must be ascending by time.
    pub fn from_series(symbols: Vec<String>, history: Vec<Vec<Bar>>) -> Result<Self> {
        if symbols.len() != history.len() {
            bail!("symbol and series counts differ");
        }
        if symbols.len() > SymbolId::MAX as usize {
            bail!("a panel holds at most {} symbols", SymbolId::MAX);
        }
        for (symbol, bars) in symbols.iter().zip(&history) {
            if bars.windows(2).any(|w| w[0].time >= w[1].time) {
                bail!("{symbol}: bars are not strictly ascending in time");
            }
        }

        for (symbol, bars) in symbols.iter().zip(&history) {
            if bars.is_empty() {
                // Legitimate for a symbol that had not listed yet, but far more often a typo or a
                // window that missed the data, so say it rather than letting it vanish.
                tracing::warn!(
                    symbol,
                    "no bars in range; it can be marked but never traded"
                );
            }
        }

        let times: Vec<u32> = history
            .iter()
            .flat_map(|bars| bars.iter().map(|bar| bar.time))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if times.is_empty() {
            // Every metric of an empty run is zero, which reads as a flat strategy rather than as
            // the absent data it actually is. That is the failure mode worth refusing outright.
            bail!("no bars in range for any symbol; check the window, interval, and symbols");
        }

        // One merge pass per symbol: both sequences are ascending, so this is linear.
        let last_idx = history
            .iter()
            .map(|bars| {
                let mut out = Vec::with_capacity(times.len());
                let mut cursor: Option<usize> = None;
                let mut next = 0usize;
                for &time in &times {
                    while next < bars.len() && bars[next].time <= time {
                        cursor = Some(next);
                        next += 1;
                    }
                    out.push(cursor);
                }
                out
            })
            .collect();

        Ok(Self {
            symbols,
            times,
            history,
            last_idx,
        })
    }

    pub fn symbols(&self) -> &[String] {
        &self.symbols
    }
    pub fn len(&self) -> usize {
        self.symbols.len()
    }
    pub fn is_empty(&self) -> bool {
        self.symbols.is_empty()
    }
    pub fn times(&self) -> &[u32] {
        &self.times
    }
    pub fn bars(&self) -> usize {
        self.times.len()
    }
    pub fn name(&self, s: SymbolId) -> &str {
        &self.symbols[s as usize]
    }
    pub fn id(&self, symbol: &str) -> Option<SymbolId> {
        self.symbols
            .iter()
            .position(|s| s == symbol)
            .map(|i| i as SymbolId)
    }

    /// The symbol's whole series. Only the engine and the feature cache see this; a strategy is
    /// handed prefixes through [`Panel::history_through`].
    pub(crate) fn series(&self, s: SymbolId) -> &[Bar] {
        &self.history[s as usize]
    }

    /// Index into [`Panel::series`] of the most recent bar at or before `t`.
    pub(crate) fn cursor(&self, s: SymbolId, t: usize) -> Option<usize> {
        self.last_idx[s as usize][t]
    }

    /// The bar this symbol traded at `t`, or `None` when it had no session.
    ///
    /// `None` must mean "cannot trade": the execution model has no price to fill against.
    pub fn bar(&self, s: SymbolId, t: usize) -> Option<&Bar> {
        let i = self.cursor(s, t)?;
        let bar = &self.history[s as usize][i];
        (bar.time == self.times[t]).then_some(bar)
    }

    /// Last known close at or before `t`, for marking a held position through a gap.
    pub fn mark(&self, s: SymbolId, t: usize) -> Option<f64> {
        let i = self.cursor(s, t)?;
        Some(self.history[s as usize][i].close)
    }

    /// Every bar of `s` through `t`. Never includes the future.
    pub fn history_through(&self, s: SymbolId, t: usize) -> &[Bar] {
        match self.cursor(s, t) {
            Some(i) => &self.history[s as usize][..=i],
            None => &[],
        }
    }

    /// A named symbol's whole series, for rendering. Empty when the symbol is not in the panel.
    pub fn series_of(&self, symbol: &str) -> &[Bar] {
        match self.id(symbol) {
            Some(s) => self.series(s),
            None => &[],
        }
    }

    /// Marks for every symbol at `t`, indexed by [`SymbolId`].
    pub fn marks(&self, t: usize) -> Vec<Option<f64>> {
        (0..self.len() as SymbolId)
            .map(|s| self.mark(s, t))
            .collect()
    }

    /// A panel restricted to `range` of this one's calendar.
    ///
    /// Used to score a walk-forward split out of sample. Symbols keep only the bars that fall
    /// inside the window, so a symbol that never traded in it drops out of the calendar entirely
    /// rather than lingering as a column of `None`.
    pub fn slice(&self, range: std::ops::Range<usize>) -> Result<Self> {
        if range.start >= range.end || range.end > self.times.len() {
            bail!(
                "slice {}..{} is not inside a panel of {} bars",
                range.start,
                range.end,
                self.times.len()
            );
        }
        let first = self.times[range.start];
        let last = self.times[range.end - 1];
        let history: Vec<Vec<Bar>> = (0..self.len() as SymbolId)
            .map(|s| {
                self.series(s)
                    .iter()
                    .filter(|bar| bar.time >= first && bar.time <= last)
                    .copied()
                    .collect()
            })
            .collect();
        Self::from_series(self.symbols.clone(), history)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bar(time: u32, close: f64) -> Bar {
        Bar {
            time,
            open: close,
            high: close,
            low: close,
            close,
            volume: 1,
            vwap: close,
            trades: 1,
        }
    }

    /// A and B share day 2; A alone trades day 1, B alone day 3.
    fn panel() -> Panel {
        Panel::from_series(
            vec!["A".into(), "B".into()],
            vec![
                vec![bar(1, 10.0), bar(2, 11.0)],
                vec![bar(2, 20.0), bar(3, 21.0)],
            ],
        )
        .unwrap()
    }

    #[test]
    fn the_calendar_is_the_union_of_every_symbol() {
        let p = panel();
        assert_eq!(p.times(), &[1, 2, 3]);
        assert_eq!(p.len(), 2);
    }

    #[test]
    fn a_symbol_without_a_session_is_markable_but_not_tradable() {
        let p = panel();
        let b = p.id("B").unwrap();
        // B has no bar on day 1 at all.
        assert!(p.bar(b, 0).is_none());
        assert!(p.mark(b, 0).is_none(), "nothing known yet");
        // On day 3 A is gone, but a position in A must still be valued.
        let a = p.id("A").unwrap();
        assert!(p.bar(a, 2).is_none(), "no bar means no fill is possible");
        assert_eq!(p.mark(a, 2), Some(11.0), "forward-filled from day 2");
    }

    #[test]
    fn history_never_reaches_past_the_current_bar() {
        let p = panel();
        let a = p.id("A").unwrap();
        assert_eq!(p.history_through(a, 0).len(), 1);
        assert_eq!(p.history_through(a, 1).len(), 2);
        // Day 3: A has no bar, so its history is still just the two it has.
        assert_eq!(p.history_through(a, 2).len(), 2);
        let b = p.id("B").unwrap();
        assert!(p.history_through(b, 0).is_empty(), "B has not started");
    }

    #[test]
    fn marks_line_up_with_symbol_ids() {
        let p = panel();
        assert_eq!(p.marks(1), vec![Some(11.0), Some(20.0)]);
    }

    /// Every metric of a bar-less run is zero, which reads as a flat strategy rather than as the
    /// missing data it is. Refusing outright is the difference between an error and a wrong answer.
    #[test]
    fn a_panel_with_no_bars_anywhere_is_refused() {
        let Err(error) = Panel::from_series(vec!["A".into(), "B".into()], vec![vec![], vec![]])
        else {
            panic!("an empty panel cannot be backtested");
        };
        assert!(
            format!("{error:#}").contains("no bars in range"),
            "{error:#}"
        );

        // One symbol with data is enough to run; the empty one is markable but never tradable.
        let panel = Panel::from_series(
            vec!["A".into(), "B".into()],
            vec![vec![], vec![bar(1, 5.0)]],
        )
        .expect("a partly-empty panel still has a calendar");
        assert_eq!(panel.bars(), 1);
        assert!(panel.bar(0, 0).is_none());
        assert!(panel.mark(0, 0).is_none());
    }

    #[test]
    fn duplicate_or_unsorted_input_is_rejected() {
        assert!(
            Panel::from_series(vec!["A".into()], vec![vec![bar(2, 1.0), bar(1, 1.0)]]).is_err(),
            "descending bars"
        );
        assert!(
            Panel::from_series(vec!["A".into()], vec![vec![bar(1, 1.0), bar(1, 2.0)]]).is_err(),
            "duplicate timestamps"
        );
    }

    #[test]
    fn a_slice_keeps_only_the_bars_inside_its_window() {
        let a: Vec<Bar> = (1..=10).map(|i| bar(i, i as f64)).collect();
        let b: Vec<Bar> = (1..=10).map(|i| bar(i, 100.0 - i as f64)).collect();
        let panel = Panel::from_series(vec!["A".into(), "B".into()], vec![a, b]).unwrap();

        let sliced = panel.slice(3..7).unwrap();
        assert_eq!(sliced.bars(), 4);
        assert_eq!(sliced.times(), &[4, 5, 6, 7]);
        assert_eq!(sliced.symbols(), panel.symbols());
        assert_eq!(sliced.mark(0, 0), Some(4.0), "the window's first close");
    }

    /// A symbol absent from the window must not linger as an all-`None` column: it would be
    /// counted in an equal-weight target and strand its share of the book in cash.
    #[test]
    fn a_symbol_that_never_traded_in_the_window_drops_out() {
        let early = vec![bar(1, 5.0), bar(2, 6.0)];
        let late: Vec<Bar> = (1..=8).map(|i| bar(i, i as f64)).collect();
        let panel =
            Panel::from_series(vec!["EARLY".into(), "LATE".into()], vec![early, late]).unwrap();

        let sliced = panel.slice(4..8).unwrap();
        assert_eq!(sliced.bars(), 4);
        assert!(
            (0..sliced.bars()).all(|t| sliced.bar(0, t).is_none()),
            "EARLY has no bar anywhere in this window"
        );
        assert!(sliced.bar(1, 0).is_some(), "LATE still trades");
    }

    #[test]
    fn an_out_of_bounds_slice_is_refused_rather_than_clamped() {
        let panel = Panel::from_series(
            vec!["A".into()],
            vec![(1..=5).map(|i| bar(i, 1.0)).collect()],
        )
        .unwrap();
        assert!(panel.slice(0..99).is_err(), "past the end");
        assert!(panel.slice(3..3).is_err(), "empty");
        // Built rather than written as a literal: `4..2` is a clippy error on sight.
        let inverted = std::ops::Range { start: 4, end: 2 };
        assert!(panel.slice(inverted).is_err(), "inverted");
    }
}
