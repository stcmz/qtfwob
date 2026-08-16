//! Target weights: *what mix do I want to hold*, expressed scale-free.
//!
//! A [`Strategy`] emits orders, which forces every rule to know how much cash exists and how many
//! shares that buys. A [`WeightStrategy`] says only "35% of the book in this name" and lets
//! [`Rebalancer`] work out the trades. That separation is what makes stock *picking* measurable
//! apart from *timing*: two weight schemes over the same calendar differ only in what they chose to
//! hold.
//!
//! Long-only for now. Weights are non-negative and sum to at most 1, with the remainder held in
//! cash — so a target can never lever the account. Shorting is expressible through the order-level
//! [`Strategy`] trait; it is not yet expressible as a weight, because a short's cash accounting is
//! not simply "one minus the invested fraction" and pretending otherwise would silently misstate
//! exposure.

use anyhow::{Result, bail};
use jiff::tz::TimeZone;

use crate::funding::Period;
use crate::model::{Fill, Order, SymbolId};
use crate::signal::Signal;
use crate::strategy::{Ctx, Strategy};

/// A target portfolio as fractions of equity, indexed by [`SymbolId`].
///
/// Invariants, checked at construction: every weight is finite and non-negative, and they sum to at
/// most 1. The unallocated remainder is cash.
#[derive(Debug, Clone, PartialEq)]
pub struct Weights(Vec<f64>);

impl Weights {
    /// Tolerance on the sum, so a set of weights built by dividing does not fail on the last bit.
    const SLACK: f64 = 1e-9;

    pub fn new(weights: Vec<f64>) -> Result<Self> {
        let mut total = 0.0;
        for (i, &w) in weights.iter().enumerate() {
            if !w.is_finite() || w < 0.0 {
                bail!("weight {i} is {w}; weights must be finite and non-negative");
            }
            total += w;
        }
        if total > 1.0 + Self::SLACK {
            bail!("weights sum to {total:.6}; that is leverage, which is not supported");
        }
        Ok(Self(weights))
    }

    /// All cash: hold nothing.
    pub fn flat(len: usize) -> Self {
        Self(vec![0.0; len])
    }

    /// Rescales to sum to 1 when anything is allocated, so callers can pass raw scores.
    ///
    /// Zero and all-zero inputs stay flat rather than becoming an equal split — "no opinion" and
    /// "hold everything equally" are different instructions.
    pub fn normalized(weights: Vec<f64>) -> Result<Self> {
        let total: f64 = weights.iter().filter(|w| w.is_finite()).sum();
        if total <= 0.0 {
            return Ok(Self::flat(weights.len()));
        }
        Self::new(
            weights
                .into_iter()
                .map(|w| if w.is_finite() { w / total } else { 0.0 })
                .collect(),
        )
    }

    pub fn get(&self, symbol: SymbolId) -> f64 {
        self.0.get(symbol as usize).copied().unwrap_or(0.0)
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    /// Fraction of equity that is allocated; `1 - invested` is the cash target.
    pub fn invested(&self) -> f64 {
        self.0.iter().sum()
    }
    pub fn as_slice(&self) -> &[f64] {
        &self.0
    }
}

/// Decides the target mix on each bar it is asked.
pub trait WeightStrategy {
    fn name(&self) -> String;
    /// Bars to skip before the target is meaningful.
    fn warmup(&self) -> usize {
        0
    }
    fn target(&mut self, ctx: &Ctx<'_>) -> Weights;
}

/// Turns a target mix into orders, subject to the frictions that decide whether the mix is worth
/// holding at all.
///
/// Every field here exists to *avoid* trading. A backtest with none of them will happily churn the
/// book every bar for a drift of a basis point, which is profitable only in a simulator.
#[derive(Debug, Clone, Copy)]
pub struct Rebalancer {
    /// Ignore any position whose weight is within this much of its target. A no-trade band is the
    /// single most effective turnover control: drift inside the band is noise, and correcting
    /// noise is a pure cost.
    pub band: f64,
    /// Cap on total traded value per rebalance, as a fraction of equity. Trades are scaled down
    /// together when the cap binds, preserving their relative sizes rather than filling some
    /// symbols fully and starving the rest.
    pub max_turnover: f64,
    /// Sell only what cash cannot cover.
    ///
    /// Narrower than it sounds, and worth knowing exactly when it does nothing. For a target that
    /// sums to 1 with no band, the deltas satisfy `buys - sells = cash` identically — every
    /// rebalance is *already* self-funding, and this flag cannot change a single order.
    ///
    /// It bites when the band breaks that identity: when drift on the underweights is inside the
    /// band and only an overweight is outside it, the plain path sells the overweight into idle
    /// cash — realising a gain, and paying commission, to fund nothing. With this set, that sale
    /// does not happen and the contribution corrects the drift instead. That is the concrete payoff
    /// of modelling funding honestly, and it is why the flag pairs with a non-zero `band`.
    pub cash_first: bool,
}

impl Default for Rebalancer {
    fn default() -> Self {
        Self {
            band: 0.0,
            max_turnover: 1.0,
            cash_first: false,
        }
    }
}

impl Rebalancer {
    pub fn new(band: f64, max_turnover: f64, cash_first: bool) -> Self {
        Self {
            band,
            max_turnover,
            cash_first,
        }
    }

    /// Orders that move the book toward `target`.
    ///
    /// Emitted as [`Order::target_value`], which is the case value targets are *for*: the drift
    /// being corrected is measured a bar before the fill, and a gap that changes the required
    /// direction is exactly the correction the rebalance wanted to make.
    pub fn orders(&self, target: &Weights, ctx: &Ctx<'_>) -> Vec<Order> {
        let equity = ctx.equity();
        if equity <= 0.0 || !equity.is_finite() {
            return Vec::new();
        }

        // Desired change in value per symbol, before any capping.
        let mut deltas: Vec<(SymbolId, f64, f64)> = Vec::new(); // (symbol, current, delta)
        for s in ctx.ids() {
            // No bar means no fill next bar either; ordering would just leave a resting order.
            if ctx.bar(s).is_none() {
                continue;
            }
            let Some(mark) = ctx.mark(s) else { continue };
            let current = ctx.position(s).qty * mark;
            let wanted = target.get(s) * equity;
            let delta = wanted - current;
            if (delta / equity).abs() < self.band {
                continue;
            }
            deltas.push((s, current, delta));
        }

        if self.cash_first {
            // Sell only what cash cannot cover. An all-or-nothing rule ("skip the sells if cash
            // covers every buy") looks equivalent but is inert in practice: a fully invested
            // account almost never holds enough cash to fund a whole rebalance, so it would trim
            // nothing. Scaling the sells down to the shortfall is what actually spends new money
            // before realising a gain.
            let buys: f64 = deltas.iter().map(|(_, _, d)| d.max(0.0)).sum();
            let sells: f64 = deltas.iter().map(|(_, _, d)| (-*d).max(0.0)).sum();
            let shortfall = (buys - ctx.cash()).max(0.0);
            if sells > shortfall {
                let keep = if sells > 0.0 { shortfall / sells } else { 0.0 };
                for (_, _, delta) in &mut deltas {
                    if *delta < 0.0 {
                        *delta *= keep;
                    }
                }
                deltas.retain(|(_, _, delta)| *delta != 0.0);
            }
        }

        // Scale every trade by the same factor when the turnover cap binds, so the resulting book
        // is a partial step toward the target rather than a lopsided one.
        let gross: f64 = deltas.iter().map(|(_, _, d)| d.abs()).sum();
        let scale = match gross / equity {
            traded if traded > self.max_turnover && traded > 0.0 => self.max_turnover / traded,
            _ => 1.0,
        };

        deltas
            .into_iter()
            .map(|(s, current, delta)| Order::target_value(s, current + delta * scale))
            .collect()
    }
}

/// How often a weight strategy is asked for a fresh target.
///
/// Cadence is a cost decision, not a modelling one. If a signal's information coefficient is flat
/// out to twenty bars, rebalancing daily pays roughly twenty times the cost for the same
/// information — see [`crate::ic`].
#[derive(Debug, Clone)]
pub enum Cadence {
    /// Every bar.
    Always,
    /// Every `n` bars.
    Bars(usize),
    /// On the first bar of each calendar period, in `tz`.
    Calendar { period: Period, tz: String },
}

impl Cadence {
    pub fn parse(token: &str, tz: &str) -> Result<Self> {
        if token == "always" || token == "daily" {
            return Ok(Self::Always);
        }
        if let Some(n) = token.strip_prefix("bars:") {
            let n: usize = n
                .parse()
                .map_err(|_| anyhow::anyhow!("bars: needs a whole number, e.g. bars:20"))?;
            if n == 0 {
                bail!("a cadence of 0 bars is not a cadence");
            }
            return Ok(Self::Bars(n));
        }
        match Period::parse(token) {
            Some(period) => Ok(Self::Calendar {
                period,
                tz: tz.to_string(),
            }),
            None => bail!(
                "unknown cadence {token:?}; use always, bars:N, weekly, monthly, quarterly, or yearly"
            ),
        }
    }
}

/// Runs a [`WeightStrategy`] as a [`Strategy`]: ask for a target on cadence, hand it to the
/// rebalancer, submit what comes back.
pub struct WeightAdapter<S: WeightStrategy> {
    inner: S,
    rebalancer: Rebalancer,
    cadence: Cadence,
    zone: Option<TimeZone>,
    /// Bars seen since the last rebalance, for [`Cadence::Bars`].
    since: usize,
    /// Calendar period of the last rebalance, for [`Cadence::Calendar`].
    last_period: Option<(i16, i8)>,
    started: bool,
}

impl<S: WeightStrategy> WeightAdapter<S> {
    pub fn new(inner: S, rebalancer: Rebalancer, cadence: Cadence) -> Result<Self> {
        let zone = match &cadence {
            Cadence::Calendar { tz, .. } => {
                Some(TimeZone::get(tz).map_err(|_| anyhow::anyhow!("unknown timezone {tz:?}"))?)
            }
            _ => None,
        };
        Ok(Self {
            inner,
            rebalancer,
            cadence,
            zone,
            since: 0,
            last_period: None,
            started: false,
        })
    }

    /// Whether this bar is a rebalance point. The first bar the adapter sees always is — an
    /// account that waits for the next calendar boundary sits in cash for no reason.
    fn due(&mut self, ctx: &Ctx<'_>) -> bool {
        if !self.started {
            self.started = true;
            self.since = 0;
            if let (Cadence::Calendar { period, .. }, Some(zone)) = (&self.cadence, &self.zone) {
                self.last_period = period.boundary_key(ctx.time(), zone).ok();
            }
            return true;
        }
        match &self.cadence {
            Cadence::Always => true,
            Cadence::Bars(n) => {
                self.since += 1;
                if self.since >= *n {
                    self.since = 0;
                    true
                } else {
                    false
                }
            }
            Cadence::Calendar { period, .. } => {
                let Some(zone) = &self.zone else { return false };
                // An unreadable timestamp must not silently trigger a rebalance.
                let Ok(key) = period.boundary_key(ctx.time(), zone) else {
                    return false;
                };
                if self.last_period == Some(key) {
                    false
                } else {
                    self.last_period = Some(key);
                    true
                }
            }
        }
    }
}

impl<S: WeightStrategy> Strategy for WeightAdapter<S> {
    fn warmup(&self) -> usize {
        self.inner.warmup()
    }

    fn on_bar(&mut self, ctx: &Ctx<'_>) -> Vec<Order> {
        if !self.due(ctx) {
            return Vec::new();
        }
        let target = self.inner.target(ctx);
        self.rebalancer.orders(&target, ctx)
    }

    fn on_fill(&mut self, _fill: &Fill) {}
}

/// Equal weight across every symbol that has traded at least once.
///
/// Ship this as the comparison in every report. Naive 1/N beat a long list of optimizers
/// out-of-sample in DeMiguel, Garlappi & Uppal (2009), because estimating expected returns well
/// enough to improve on it is harder than it looks — an allocator that cannot beat it has not
/// earned its complexity.
pub struct EqualWeight;

impl WeightStrategy for EqualWeight {
    fn name(&self) -> String {
        "equal-weight".into()
    }

    fn target(&mut self, ctx: &Ctx<'_>) -> Weights {
        // Only symbols with a price take part; including one that has not started trading would
        // strand its share of the book in cash.
        let live: Vec<SymbolId> = ctx.ids().filter(|&s| ctx.mark(s).is_some()).collect();
        if live.is_empty() {
            return Weights::flat(ctx.len());
        }
        let each = 1.0 / live.len() as f64;
        let mut weights = vec![0.0; ctx.len()];
        for s in live {
            weights[s as usize] = each;
        }
        Weights::new(weights).unwrap_or_else(|_| Weights::flat(ctx.len()))
    }
}

/// A constant target mix, for a benchmark or a stated policy portfolio.
pub struct Fixed(pub Weights);

impl WeightStrategy for Fixed {
    fn name(&self) -> String {
        "fixed".into()
    }
    fn target(&mut self, _ctx: &Ctx<'_>) -> Weights {
        self.0.clone()
    }
}

/// Tilts a base allocation by a signal's cross-sectional ranking.
///
/// Each symbol's base weight is scaled by `1 + gain * tilt`, where `tilt` is the symbol's rank
/// among today's scores mapped to `[-1, 1]`, then clamped to `cap` and renormalized. Rank, not the
/// raw score, so a single extreme reading cannot take over the book — the same reason the IC is a
/// rank correlation.
pub struct SignalTilt {
    pub base: Weights,
    pub signal: Box<dyn Signal>,
    /// How hard to tilt. 0 reproduces `base` exactly.
    pub gain: f64,
    /// Maximum weight any one symbol may reach after tilting.
    pub cap: f64,
}

impl WeightStrategy for SignalTilt {
    fn name(&self) -> String {
        format!("signal-tilt:{}:{}", self.signal.name(), self.gain)
    }

    fn warmup(&self) -> usize {
        self.signal.warmup()
    }

    fn target(&mut self, ctx: &Ctx<'_>) -> Weights {
        // Score every symbol on its own history through today. `history` is clamped to `..=t`, so
        // this cannot see a future bar.
        //
        // This recomputes the whole column on each rebalance, which is quadratic in the run
        // length. Cheap at a monthly cadence and wasteful at `always`; signals do not yet share
        // the indicator [`FeatureCache`](crate::features::FeatureCache), which is the fix.
        let scored: Vec<(SymbolId, f64)> = ctx
            .ids()
            .filter_map(|s| {
                let bars = ctx.history(s);
                let score = *self.signal.compute(bars).last()?;
                score.filter(|v| v.is_finite()).map(|v| (s, v))
            })
            .collect();
        if scored.len() < 2 {
            return self.base.clone();
        }

        let mut order: Vec<usize> = (0..scored.len()).collect();
        order.sort_by(|&a, &b| scored[a].1.total_cmp(&scored[b].1));

        let last = (scored.len() - 1) as f64;
        let mut weights = vec![0.0; ctx.len()];
        for (rank, &idx) in order.iter().enumerate() {
            let (s, _) = scored[idx];
            // Rank mapped to [-1, 1]: worst gets -1, best gets +1.
            let tilt = 2.0 * (rank as f64 / last) - 1.0;
            let scaled = self.base.get(s) * (1.0 + self.gain * tilt);
            weights[s as usize] = scaled.clamp(0.0, self.cap);
        }
        Weights::normalized(weights)
            .map(|w| scale_to(w, self.base.invested()))
            .unwrap_or_else(|_| self.base.clone())
    }
}

/// Rescales normalized weights back to a chosen invested fraction, so a tilt cannot quietly change
/// how much of the account is deployed.
fn scale_to(weights: Weights, invested: f64) -> Weights {
    let scaled: Vec<f64> = weights.as_slice().iter().map(|w| w * invested).collect();
    Weights::new(scaled).unwrap_or(weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commission::{Commission, Slippage};
    use crate::engine::Backtest;
    use crate::execution::{Lot, SimExecution};
    use crate::features::FeatureCache;
    use crate::funding::FundingSchedule;
    use crate::model::{Bar, Fill};
    use crate::portfolio::Portfolio;
    use crate::universe::Panel;

    fn bars(closes: &[f64]) -> Vec<Bar> {
        closes
            .iter()
            .enumerate()
            .map(|(i, &c)| Bar {
                time: (i as u32 + 1) * 86_400,
                open: c,
                high: c,
                low: c,
                close: c,
                volume: 100,
                vwap: c,
                trades: 1,
            })
            .collect()
    }

    fn two_symbol_panel() -> Panel {
        // A drifts up, B drifts down: any rebalance has real work to do.
        let a: Vec<f64> = (0..40).map(|i| 100.0 + i as f64 * 2.0).collect();
        let b: Vec<f64> = (0..40).map(|i| 100.0 - i as f64 * 1.0).collect();
        Panel::from_series(vec!["A".into(), "B".into()], vec![bars(&a), bars(&b)]).unwrap()
    }

    /// One symbol races away while two barely move — so a band can be set that excludes the
    /// underweights and leaves only the overweight outside it.
    fn lopsided_panel() -> Panel {
        let a: Vec<f64> = (0..60).map(|i| 100.0 + i as f64 * 4.0).collect();
        let b: Vec<f64> = (0..60)
            .map(|i| 100.0 + (i as f64 * 0.3).sin() * 0.5)
            .collect();
        let c: Vec<f64> = (0..60)
            .map(|i| 100.0 + (i as f64 * 0.2).cos() * 0.5)
            .collect();
        Panel::from_series(
            vec!["A".into(), "B".into(), "C".into()],
            vec![bars(&a), bars(&b), bars(&c)],
        )
        .unwrap()
    }

    fn run_on(
        panel: &Panel,
        rebalancer: Rebalancer,
        cadence: Cadence,
        funding: FundingSchedule,
    ) -> crate::metrics::BacktestReport {
        let exec = SimExecution::new(Commission::None, Slippage::None).with_lot(Lot::Fractional);
        let adapter = WeightAdapter::new(EqualWeight, rebalancer, cadence).unwrap();
        Backtest::funded(funding, exec)
            .run(panel, &mut { adapter })
            .unwrap()
    }

    fn run(
        rebalancer: Rebalancer,
        cadence: Cadence,
        funding: FundingSchedule,
    ) -> crate::metrics::BacktestReport {
        run_on(&two_symbol_panel(), rebalancer, cadence, funding)
    }

    fn lump(amount: f64) -> FundingSchedule {
        FundingSchedule::Lump { amount }
    }

    #[test]
    fn weights_reject_leverage_and_shorts() {
        assert!(Weights::new(vec![0.5, 0.5]).is_ok());
        assert!(Weights::new(vec![0.6, 0.6]).is_err(), "sums past 1");
        assert!(Weights::new(vec![-0.1, 0.5]).is_err(), "negative weight");
        assert!(Weights::new(vec![f64::NAN]).is_err());
    }

    #[test]
    fn normalizing_nothing_stays_flat_rather_than_becoming_equal() {
        let flat = Weights::normalized(vec![0.0, 0.0]).unwrap();
        assert_eq!(flat.invested(), 0.0);
    }

    #[test]
    fn equal_weight_splits_across_the_symbols_that_have_prices() {
        let report = run(Rebalancer::default(), Cadence::Always, lump(10_000.0));
        let last = report.equity.last().unwrap();
        // Fully deployed: cash is a rounding remnant, not a parked half of the account.
        assert!(
            last.cash.abs() < 1.0,
            "expected to be fully invested, {} left in cash",
            last.cash
        );
    }

    /// The band's whole purpose. Correcting a basis point of drift every bar is a pure cost, and a
    /// backtest without a band will do exactly that.
    #[test]
    fn a_no_trade_band_cuts_turnover() {
        let tight = run(
            Rebalancer::new(0.0, 1.0, false),
            Cadence::Always,
            lump(10_000.0),
        );
        let banded = run(
            Rebalancer::new(0.05, 1.0, false),
            Cadence::Always,
            lump(10_000.0),
        );
        assert!(
            banded.metrics.turnover < tight.metrics.turnover,
            "banded {} should trade less than unbanded {}",
            banded.metrics.turnover,
            tight.metrics.turnover
        );
    }

    #[test]
    fn a_slower_cadence_trades_less_than_every_bar() {
        let daily = run(Rebalancer::default(), Cadence::Always, lump(10_000.0));
        let periodic = run(Rebalancer::default(), Cadence::Bars(10), lump(10_000.0));
        assert!(
            periodic.metrics.turnover < daily.metrics.turnover,
            "every-10-bars {} should trade less than every-bar {}",
            periodic.metrics.turnover,
            daily.metrics.turnover
        );
    }

    /// Documents the arithmetic that makes `cash_first` inert most of the time: for a target that
    /// sums to 1 with no band, `buys - sells = cash` by construction, so the rebalance is already
    /// self-funding and the flag cannot change an order. Asserting this stops the flag from being
    /// credited with savings it did not produce.
    #[test]
    fn cash_first_is_a_no_op_when_the_target_is_already_self_funding() {
        let drip = || FundingSchedule::Periodic {
            amount: 2_000.0,
            period: Period::Month,
            tz: "America/New_York".into(),
            start: None,
        };
        let plain = run(Rebalancer::new(0.0, 1.0, false), Cadence::Always, drip());
        let cash_first = run(Rebalancer::new(0.0, 1.0, true), Cadence::Always, drip());
        // Equal to rounding, not bit-identical: the identity is exact in arithmetic, and the
        // rebalancer reaches it by a different route in each path.
        assert!(
            (cash_first.metrics.turnover - plain.metrics.turnover).abs() < 1e-9,
            "with no band the two paths should agree: {} vs {}",
            cash_first.metrics.turnover,
            plain.metrics.turnover
        );
    }

    /// Where it does bite, tested on the rebalancer directly because the case is a specific one:
    /// an overweight outside the band, underweights inside it, and cash on hand. The plain path
    /// sells to fund nothing; `cash_first` declines.
    #[test]
    fn cash_first_declines_to_sell_an_overweight_into_idle_cash() {
        let panel = lopsided_panel();
        let feats = FeatureCache::new();
        let mut portfolio = Portfolio::new(0.0, panel.len());
        portfolio.deposit(6_000.0);
        // A is worth 4,000 of a 10,000 book against a 1/3 target: +6.7% over, outside a 5% band.
        // B and C are flat at zero against 1/3 — but they are excluded below, so what is left is
        // an overweight with nothing to fund.
        portfolio.apply(&Fill {
            symbol: 0,
            time: panel.times()[0],
            side: crate::model::Side::Long,
            qty: 40.0,
            price: 100.0,
            commission: 0.0,
        });
        let ctx = Ctx::new(&panel, 0, &feats, &portfolio);

        // Target A at 20% while it sits at 40%: a clear overweight, with B and C left at zero so
        // they generate no buy at all.
        let target = Weights::new(vec![0.20, 0.0, 0.0]).unwrap();
        let plain = Rebalancer::new(0.05, 1.0, false).orders(&target, &ctx);
        let thrifty = Rebalancer::new(0.05, 1.0, true).orders(&target, &ctx);

        assert_eq!(plain.len(), 1, "the plain path trims the overweight");
        assert!(
            thrifty.is_empty(),
            "cash-first should not sell to fund nothing, got {thrifty:?}"
        );
    }

    #[test]
    fn a_turnover_cap_limits_the_step_toward_the_target() {
        let uncapped = run(
            Rebalancer::new(0.0, 1.0, false),
            Cadence::Bars(10),
            lump(10_000.0),
        );
        let capped = run(
            Rebalancer::new(0.0, 0.02, false),
            Cadence::Bars(10),
            lump(10_000.0),
        );
        assert!(
            capped.metrics.turnover < uncapped.metrics.turnover,
            "capped {} should trade less than uncapped {}",
            capped.metrics.turnover,
            uncapped.metrics.turnover
        );
    }

    #[test]
    fn a_calendar_cadence_fires_once_per_period() {
        let monthly = Cadence::parse("monthly", "America/New_York").unwrap();
        let report = run(Rebalancer::new(0.0, 1.0, false), monthly, lump(10_000.0));
        // 40 daily bars spans two calendar months, so far fewer rebalances than bars.
        assert!(report.metrics.turnover.is_finite());
        assert!(report.trades.len() < 40);
    }

    #[test]
    fn cadence_specs_parse_and_nonsense_does_not() {
        assert!(matches!(
            Cadence::parse("bars:5", "UTC").unwrap(),
            Cadence::Bars(5)
        ));
        assert!(Cadence::parse("bars:0", "UTC").is_err());
        assert!(Cadence::parse("fortnightly", "UTC").is_err());
    }
}
