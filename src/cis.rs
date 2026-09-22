//! A cis-style trend-following strategy: buy strength, cut losses fast, let winners run.
//!
//! The shape of the payoff is the whole thesis. This rule is *designed* to lose most of the time —
//! a stop two ATRs below entry is hit often — and to make it back on the few positions that trend
//! far enough to be pyramided into and trailed for months. Judge it on
//! [`payoff`](crate::metrics::Metrics::payoff) and
//! [`expectancy`](crate::metrics::Metrics::expectancy), never on win rate alone.
//!
//! # Deliberately one piece
//!
//! This is written as a single struct rather than assembled from a screen / sizer / exit
//! vocabulary, and that is a choice rather than an omission. Those abstractions do not exist yet
//! because nothing has yet demanded their exact shape, and an interface extracted from zero
//! implementations is a guess. This is implementation one. When there is a second, the seams it
//! shares with this one will be visible, and *then* they are worth cutting.
//!
//! # The one bar of exposure
//!
//! An entry fills at a bar's open; its protective stop can only be placed by the decision taken at
//! that bar's *close*, resting from the bar after. So a new position is unprotected for exactly
//! one bar. That is not a bug to fix but a consequence of decide-on-close/fill-next-bar: nothing
//! can place a stop at a price it does not yet know. A live trader has the same gap and closes it
//! with a bracket order; simulating one here would quietly assume an intrabar fill sequence the
//! OHLC cannot support.

use mdfwob_core::analysis::Sma;

use crate::indicators::Atr;
use crate::model::{Fill, Order, OrderTag, SymbolId};
use crate::strategy::{Ctx, Strategy};

/// Marks the protective stop, so re-placing it each bar replaces rather than stacks, and
/// `on_fill` can recognize the position being taken away from it.
const STOP: OrderTag = 1;

/// Tunables. Defaults follow the classic formulation; [`Cis::parse`] exposes the four worth
/// sweeping.
#[derive(Debug, Clone, Copy)]
pub struct CisParams {
    /// Fraction of equity risked per position, measured to the initial stop.
    pub risk: f64,
    /// Initial stop distance, in ATRs below the entry.
    pub stop_atr: f64,
    /// Trailing stop distance, in ATRs below the highest close since entry.
    ///
    /// Wider than `stop_atr` on purpose. The initial stop asks "was I wrong about this entry";
    /// the trail asks "has this trend ended", and a trend routinely breathes further than an
    /// entry is allowed to go against you.
    pub trail_atr: f64,
    /// Share of the universe eligible to enter, by momentum rank. `0.1` is the top decile.
    pub top: f64,
    /// Rank band a held position must stay inside; outside it, the position is exited even while
    /// its stop is intact. `0.5` keeps anything in the better half.
    pub hold_top: f64,
    pub atr_period: usize,
    pub momentum_period: usize,
    pub fast_ma: usize,
    pub slow_ma: usize,
    /// Cap on one position's value, as a fraction of equity.
    pub max_position: f64,
    /// Cap on total invested value, as a fraction of equity.
    pub max_exposure: f64,
    /// Profit, in ATRs *at entry*, between pyramid steps.
    pub pyramid_atr: f64,
    /// How many times a position may be added to.
    pub pyramid_levels: usize,
    /// Size of each add, as a fraction of the initial position.
    pub pyramid_fraction: f64,
    /// Minimum price to be tradable — a liquidity floor.
    pub min_price: f64,
    /// Minimum daily dollar volume to be tradable.
    pub min_dollar_volume: f64,
}

impl Default for CisParams {
    fn default() -> Self {
        Self {
            risk: 0.01,
            stop_atr: 2.0,
            trail_atr: 3.0,
            top: 0.10,
            hold_top: 0.50,
            atr_period: 20,
            momentum_period: 20,
            fast_ma: 50,
            slow_ma: 200,
            max_position: 0.10,
            max_exposure: 1.00,
            pyramid_atr: 1.0,
            pyramid_levels: 2,
            pyramid_fraction: 0.5,
            min_price: 5.0,
            min_dollar_volume: 1_000_000.0,
        }
    }
}

/// Shares of a `price` name that `budget` can pay for at today's close.
///
/// Only an upper bound on intent — the order that carries it is cash-sized, so the engine caps it
/// at the cash that actually exists when it fills. See [`Cis::entry_order`].
fn affordable(budget: f64, price: f64) -> f64 {
    (budget / price).max(0.0)
}

/// What the strategy remembers about a position it opened.
///
/// `entry` is kept here rather than read back from the portfolio deliberately. A pyramided
/// position's `avg_price` blends every add, so measuring profit against it would move the
/// pyramid thresholds up under their own success — each add making the next one easier to reach.
/// The ladder is measured from the original entry, which is what the rule says.
#[derive(Debug, Clone, Copy)]
struct Held {
    entry: f64,
    atr_at_entry: f64,
    initial_qty: f64,
    /// Highest close seen since entry; the trail hangs off this.
    highest: f64,
    /// Current stop level. Moves up only.
    stop: f64,
    level: usize,
}

/// The strategy. `benchmark`, when set, is read for the regime filter and never traded.
pub struct Cis {
    pub params: CisParams,
    benchmark: Option<SymbolId>,
    held: Vec<Option<Held>>,
}

impl Cis {
    pub fn new(params: CisParams, benchmark: Option<SymbolId>) -> Self {
        Self {
            params,
            benchmark,
            held: Vec::new(),
        }
    }

    /// Parses `cis` or `cis:RISK,STOP_ATR,TRAIL_ATR,TOP`, each trailing field optional.
    ///
    /// Positional and comma-separated to match `sma-cross:FAST,SLOW`, and because that is the only
    /// form `--sweep`'s brace expansion can grid: `cis:0.01,{1.5,2,2.5},3,0.1`.
    pub fn parse(params: &str) -> anyhow::Result<CisParams> {
        let mut out = CisParams::default();
        let fields: [(&str, &mut f64); 4] = [
            ("risk", &mut out.risk),
            ("stop_atr", &mut out.stop_atr),
            ("trail_atr", &mut out.trail_atr),
            ("top", &mut out.top),
        ];
        let given: Vec<&str> = match params.trim() {
            "" => Vec::new(),
            text => text.split(',').map(str::trim).collect(),
        };
        if given.len() > fields.len() {
            anyhow::bail!(
                "cis takes at most 4 parameters (RISK,STOP_ATR,TRAIL_ATR,TOP), got {}",
                given.len()
            );
        }
        for (text, (name, slot)) in given.iter().zip(fields) {
            *slot = text
                .parse()
                .map_err(|_| anyhow::anyhow!("cis {name} must be a number, got {text:?}"))?;
            if *slot <= 0.0 {
                anyhow::bail!("cis {name} must be positive, got {slot}");
            }
        }
        if out.risk > 1.0 {
            anyhow::bail!("cis risk is a fraction of equity; {} is not one", out.risk);
        }
        if out.top > 1.0 {
            anyhow::bail!(
                "cis top is a fraction of the universe; {} is not one",
                out.top
            );
        }
        Ok(out)
    }

    /// An order to buy `qty` shares of `s`, expressed as the cash it costs at `price`.
    ///
    /// Cash-sized rather than share-sized, and the distinction matters at exactly one moment. The
    /// quantity is derived from a risk budget against this bar's close, but the order fills at the
    /// next bar's open — so on a gap up, `qty` shares cost more than the account holds.
    /// `Size::Shares` is deliberately not clamped by the engine and would simply overdraw, which
    /// is an interest-free margin loan that flatters every result after it. A cash-sized order is
    /// capped at the cash that exists, buying slightly fewer shares than intended on a gap.
    ///
    /// That errs toward under-risking, which is the right direction: the stop sits a fixed ATR
    /// distance away, so fewer shares means the position risks a little less than the 1% it asked
    /// for, never more. `on_fill` then re-anchors the state to what was actually bought.
    fn entry_order(s: SymbolId, qty: f64, price: f64) -> Order {
        Order::buy_notional(s, qty * price)
    }

    fn atr(&self, ctx: &Ctx<'_>, s: SymbolId) -> Option<f64> {
        ctx.indicator(
            s,
            Atr {
                period: self.params.atr_period,
            },
        )
        .filter(|v| *v > 0.0)
    }

    /// Is the broad market above its long moving average? `true` when no benchmark was given —
    /// an absent filter permits rather than forbids, so a single-symbol run still trades.
    fn regime_allows_entries(&self, ctx: &Ctx<'_>) -> bool {
        let Some(bench) = self.benchmark else {
            return true;
        };
        match (
            ctx.mark(bench),
            ctx.indicator(
                bench,
                Sma {
                    period: self.params.slow_ma,
                },
            ),
        ) {
            (Some(price), Some(ma)) => price >= ma,
            // Not yet warm: no opinion, and no new risk on the basis of one.
            _ => false,
        }
    }

    /// Symbols that pass the liquidity floor and are not the benchmark.
    fn tradable(&self, ctx: &Ctx<'_>) -> Vec<SymbolId> {
        ctx.ids()
            .filter(|s| Some(*s) != self.benchmark)
            .filter(|s| match ctx.bar(*s) {
                Some(bar) => {
                    bar.close >= self.params.min_price
                        && bar.close * bar.volume as f64 >= self.params.min_dollar_volume
                }
                None => false,
            })
            .collect()
    }

    /// Trailing momentum over `momentum_period` bars.
    fn momentum(&self, ctx: &Ctx<'_>, s: SymbolId) -> Option<f64> {
        let history = ctx.history(s);
        let n = self.params.momentum_period;
        if history.len() <= n {
            return None;
        }
        let past = history[history.len() - 1 - n].close;
        (past > 0.0).then(|| history[history.len() - 1].close / past - 1.0)
    }

    /// The tradable universe ordered by momentum, strongest first. The cross-section, computed
    /// inline because there is no cross-sectional primitive yet to compute it with.
    fn ranked(&self, ctx: &Ctx<'_>) -> Vec<(SymbolId, f64)> {
        let mut scored: Vec<(SymbolId, f64)> = self
            .tradable(ctx)
            .into_iter()
            .filter_map(|s| Some((s, self.momentum(ctx, s)?)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored
    }

    /// Is this symbol's own trend intact: above the fast MA, fast MA above the slow one.
    fn trend_ok(&self, ctx: &Ctx<'_>, s: SymbolId) -> bool {
        let fast = ctx.sma(s, self.params.fast_ma);
        let slow = ctx.sma(s, self.params.slow_ma);
        match (ctx.mark(s), fast, slow) {
            (Some(price), Some(fast), Some(slow)) => price > fast && fast > slow,
            _ => false,
        }
    }
}

impl Strategy for Cis {
    fn warmup(&self) -> usize {
        // The slow MA is the longest input; the others are warm well before it.
        self.params.slow_ma + 1
    }

    fn on_bar(&mut self, ctx: &Ctx<'_>) -> Vec<Order> {
        self.held.resize(ctx.len(), None);
        let mut orders = Vec::new();
        let equity = ctx.equity();
        if equity <= 0.0 || !equity.is_finite() {
            return orders;
        }

        // Cash and exposure are consumed as orders are *placed*, not as they fill. Checking each
        // candidate against the same opening balance would let a dozen entries on one bar each
        // pass a check the book as a whole cannot honour, and `Size::Shares` is not clamped to
        // cash — the overdraft would be real, silent leverage.
        let mut budget = ctx.cash();
        let mut exposure: f64 = ctx
            .ids()
            .filter_map(|s| Some(ctx.position(s).qty * ctx.mark(s)?))
            .sum();

        let ranked = self.ranked(ctx);
        let rank_of: std::collections::HashMap<SymbolId, usize> = ranked
            .iter()
            .enumerate()
            .map(|(i, (s, _))| (*s, i))
            .collect();
        let universe = ranked.len();

        // --- manage what is already open, before considering anything new -------------------
        //
        // Exits first: they free both capital and exposure headroom for the entries below, and
        // doing it in the other order would decline an entry on the strength of a position this
        // same bar is about to close.
        for s in ctx.ids() {
            let qty = ctx.position(s).qty;
            let Some(state) = self.held[s as usize] else {
                // A long with no state is a position this strategy is not protecting: it has no
                // stop and will never be exited, and it blocks the name from being entered again.
                // Close it rather than adopt it — adopting would invent an entry price and a stop
                // out of nothing, and quietly paper over whatever produced the orphan.
                if qty > 0.0 {
                    orders.push(Order::sell(s, qty).tagged(STOP));
                }
                continue;
            };
            if qty <= 0.0 {
                // Stopped out by a resting order; nothing left to manage.
                self.held[s as usize] = None;
                continue;
            }
            let Some(price) = ctx.mark(s) else { continue };

            // Trend invalidation: below the fast MA, the reason for holding is gone. Checked
            // before the stop is re-placed so it wins outright rather than racing it.
            let broken = ctx.sma(s, self.params.fast_ma).is_some_and(|ma| price < ma);
            // Rank decay: out of the leading group *and* no longer going up on its own.
            //
            // Both halves, not either. Rank alone fires constantly — in a 30-name universe
            // something drops out of the better half most weeks — and cutting a position that is
            // still trending is precisely how a rule of this shape destroys itself: the payoff
            // ratio it lives on comes from the few positions held for months.
            let faded = rank_of
                .get(&s)
                .is_none_or(|r| *r as f64 >= universe as f64 * self.params.hold_top)
                && self.momentum(ctx, s).is_none_or(|m| m <= 0.0);
            if broken || faded {
                // Tagged, so this exit *replaces* the resting stop rather than racing it. An
                // untagged sell would leave the stop resting forever with nothing left to
                // protect, and `Size::Shares` is deliberately not clamped to the position — so it
                // would eventually fire into a flat book and open a short the rule never asked
                // for. The exit is the stop's successor, which is exactly what a tag expresses.
                orders.push(Order::sell(s, qty).tagged(STOP));
                self.held[s as usize] = None;
                continue;
            }

            let mut state = state;
            state.highest = state.highest.max(price);
            if let Some(atr) = self.atr(ctx, s) {
                // Ratchet: the trail may raise the stop, never lower it.
                state.stop = state.stop.max(state.highest - self.params.trail_atr * atr);
            }
            orders.push(Order::stop(s, crate::model::Side::Short, qty, state.stop).tagged(STOP));

            // Pyramid: add only into profit, measured from the *original* entry, and only in
            // whole ATR-at-entry steps. Never averaging down is the rule this enforces.
            let profit = price - state.entry;
            let next_step = (state.level + 1) as f64 * self.params.pyramid_atr * state.atr_at_entry;
            if state.level < self.params.pyramid_levels && profit > 0.0 && profit >= next_step {
                let room = (self.params.max_position * equity - qty * price).max(0.0);
                let add = (state.initial_qty * self.params.pyramid_fraction)
                    .min(room / price)
                    .min(affordable(budget, price))
                    .floor();
                let value = add * price;
                if add >= 1.0 && exposure + value <= self.params.max_exposure * equity {
                    orders.push(Self::entry_order(s, add, price));
                    budget -= value;
                    exposure += value;
                    state.level += 1;
                }
            }
            self.held[s as usize] = Some(state);
        }

        // --- new positions -------------------------------------------------------------------
        if !self.regime_allows_entries(ctx) {
            return orders;
        }
        let cutoff = ((universe as f64 * self.params.top).ceil() as usize).max(1);
        for (s, _) in ranked.iter().take(cutoff) {
            let s = *s;
            if self.held[s as usize].is_some() || ctx.position(s).qty != 0.0 {
                continue;
            }
            if !self.trend_ok(ctx, s) {
                continue;
            }
            let (Some(price), Some(atr)) = (ctx.mark(s), self.atr(ctx, s)) else {
                continue;
            };

            // Size from risk, not from conviction: the distance to the stop decides how many
            // shares one unit of risk buys, so a volatile name is held in smaller size and every
            // position loses about the same amount when it is wrong.
            let risk_per_share = self.params.stop_atr * atr;
            let by_risk = self.params.risk * equity / risk_per_share;
            let by_cap = self.params.max_position * equity / price;
            let qty = by_risk.min(by_cap).min(affordable(budget, price)).floor();
            if qty < 1.0 {
                continue;
            }
            let value = qty * price;
            if exposure + value > self.params.max_exposure * equity {
                continue;
            }

            orders.push(Self::entry_order(s, qty, price));
            budget -= value;
            exposure += value;
            // `entry` and `atr_at_entry` are provisional: this bar's close stands in until
            // `on_fill` learns the price it actually got.
            self.held[s as usize] = Some(Held {
                entry: price,
                atr_at_entry: atr,
                initial_qty: qty,
                highest: price,
                stop: price - risk_per_share,
                level: 0,
            });
        }

        orders
    }

    fn on_fill(&mut self, fill: &Fill) {
        if fill.tag == Some(STOP) {
            // Deliberately *not* cleared here, even though this is the stop firing.
            //
            // A fill says how many shares moved, not whether any are left. A stop placed for the
            // position as it stood last bar sells exactly that many — and if a pyramid add filled
            // on the same bar, the rest of the position survives it. Forgetting the position on
            // the strength of a stop fill orphaned those shares: unmanaged, unstopped, and
            // blocking re-entry for the rest of the run, because a name already held is skipped.
            //
            // `on_bar` owns this decision instead, where the actual position can be read.
            return;
        }
        // An entry filled at a price the decision could not know. Re-anchor to what was actually
        // paid, so the stop and the pyramid ladder measure from the real entry rather than from
        // the close that prompted it — a gap open would otherwise misplace both.
        // `initial_qty` is re-anchored too: a cash-sized order buys what the cash covered, which
        // on a gap is not what was asked for, and the pyramid steps are fractions of it.
        if let Some(state) = &mut self.held[fill.symbol as usize]
            && state.level == 0
            && fill.side == crate::model::Side::Long
        {
            let risk_per_share = state.entry - state.stop;
            state.initial_qty = fill.qty;
            state.entry = fill.price;
            state.highest = fill.price;
            state.stop = fill.price - risk_per_share;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_defaults_then_overrides_left_to_right() {
        let d = Cis::parse("").unwrap();
        assert_eq!(d.risk, 0.01);
        assert_eq!(d.stop_atr, 2.0);

        let p = Cis::parse("0.02,1.5").unwrap();
        assert_eq!(p.risk, 0.02);
        assert_eq!(p.stop_atr, 1.5);
        assert_eq!(p.trail_atr, 3.0, "untouched fields keep their default");

        let full = Cis::parse("0.005,2.5,4,0.2").unwrap();
        assert_eq!(
            (full.risk, full.stop_atr, full.trail_atr, full.top),
            (0.005, 2.5, 4.0, 0.2)
        );
    }

    #[test]
    fn parse_rejects_what_cannot_be_a_fraction_or_a_size() {
        assert!(Cis::parse("0.01,2,3,0.1,9").is_err(), "too many fields");
        assert!(Cis::parse("nope").is_err());
        assert!(Cis::parse("0").is_err(), "risk must be positive");
        assert!(Cis::parse("1.5").is_err(), "risk is a fraction of equity");
        assert!(
            Cis::parse("0.01,2,3,1.5").is_err(),
            "top is a fraction of the universe"
        );
    }

    #[test]
    fn risk_sizing_holds_a_volatile_name_in_smaller_size() {
        // Two names at the same price, one twice as volatile. One unit of risk must buy half as
        // many shares of the volatile one, so that both lose the same amount at their stops.
        let params = CisParams::default();
        // A $10 name, so the 10%-of-equity position cap (1000 shares) stays clear of both
        // risk-derived sizes. Picked deliberately: at $50 the cap binds on *both* and the test
        // passes while measuring nothing.
        let (equity, price) = (100_000.0, 10.0);
        let size = |atr: f64| {
            let risk_per_share = params.stop_atr * atr;
            let by_risk = params.risk * equity / risk_per_share;
            assert!(
                by_risk < params.max_position * equity / price,
                "the position cap must not bind, or this measures the cap"
            );
            by_risk
        };
        let calm = size(1.0);
        let wild = size(2.0);
        assert!(
            (calm - 2.0 * wild).abs() < 1e-9,
            "calm {calm} should be twice wild {wild}"
        );
        // And both risk exactly 1% of equity when stopped.
        assert!((calm * params.stop_atr * 1.0 - 1_000.0).abs() < 1e-9);
        assert!((wild * params.stop_atr * 2.0 - 1_000.0).abs() < 1e-9);
    }

    use crate::commission::{Commission, Slippage};
    use crate::engine::Backtest;
    use crate::execution::SimExecution;
    use crate::model::Bar;
    use crate::universe::Panel;

    /// Short lookbacks, so a test panel need not be 200 bars long to get past warm-up.
    fn quick() -> CisParams {
        CisParams {
            atr_period: 3,
            momentum_period: 2,
            fast_ma: 3,
            slow_ma: 5,
            min_dollar_volume: 0.0,
            min_price: 0.0,
            ..CisParams::default()
        }
    }

    fn ohlc(time: u32, open: f64, high: f64, low: f64, close: f64) -> Bar {
        Bar {
            time,
            open,
            high,
            low,
            close,
            volume: 1_000_000,
            vwap: close,
            trades: 100,
        }
    }

    /// A steady climb, one deep wick that takes out any stop, then a climb again.
    ///
    /// The wick is the shape that exposed both bugs: it fires the resting stop on a bar where the
    /// position may also have just been added to.
    fn wick_panel() -> Panel {
        let mut bars = Vec::new();
        let mut price = 100.0;
        for i in 0..60u32 {
            // Climb, then one violent low at bar 25 deep enough to take out any stop, then a
            // sustained decline. The decline is the part that matters: it exits the position only
            // if something is still managing what the stop left behind.
            if i < 30 {
                price += 2.0;
            } else {
                price *= 0.93;
            }
            let low = if i == 25 { price * 0.5 } else { price - 1.0 };
            bars.push(ohlc(86_400 * (i + 1), price - 1.0, price + 1.0, low, price));
        }
        Panel::from_series(vec!["T".into()], vec![bars]).unwrap()
    }

    fn run(panel: &Panel, params: CisParams) -> crate::metrics::BacktestReport {
        let exec = SimExecution::new(Commission::None, Slippage::None);
        Backtest::new(100_000.0, exec)
            .run(panel, &mut Cis::new(params, None))
            .unwrap()
    }

    /// The orphan bug: a stop fill was taken as proof the position was gone.
    ///
    /// It sells only the shares it was placed for, so a pyramid add that filled on the same bar
    /// survives it. Forgetting the position then left those shares unmanaged *and* unstopped, and
    /// because a name already held is skipped for entry, the strategy never touched that symbol
    /// again — a 10-year run made 9 trades and then sat on 7 orphaned shares.
    #[test]
    fn a_stop_that_sells_part_of_a_position_does_not_orphan_the_rest() {
        let mut cis = Cis::new(quick(), None);
        cis.held = vec![Some(Held {
            entry: 100.0,
            atr_at_entry: 2.0,
            initial_qty: 100.0,
            highest: 110.0,
            stop: 96.0,
            level: 1, // already pyramided, so the position is larger than the stop covers
        })];

        // The stop fires for the 100 shares it was placed against. A pyramid add that filled on
        // the same bar is not covered by it and is still held.
        cis.on_fill(&Fill {
            symbol: 0,
            time: 86_400,
            side: crate::model::Side::Short,
            qty: 100.0,
            price: 96.0,
            commission: 0.0,
            tag: Some(STOP),
        });

        assert!(
            cis.held[0].is_some(),
            "a stop fill is not proof the position is gone -- it says how many shares moved, \
             not how many are left. `on_bar` clears the state after reading the real position."
        );
    }

    /// Whatever the wick does, a long-only rule cannot end up owing shares.
    #[test]
    fn no_path_through_the_wick_opens_a_short() {
        for stop_atr in [0.5, 1.0, 2.0, 5.0] {
            let params = CisParams {
                stop_atr,
                ..quick()
            };
            let report = run(&wick_panel(), params);
            for point in &report.equity {
                assert!(
                    point.position >= 0.0,
                    "short position {} at {} with stop_atr {stop_atr}",
                    point.position,
                    point.time
                );
            }
            for trade in &report.trades {
                assert_eq!(
                    trade.side,
                    crate::model::Side::Long,
                    "a short round trip appeared with stop_atr {stop_atr}"
                );
            }
        }
    }

    /// Cash is committed as orders are *placed*, so several entries on one bar cannot each spend
    /// the same balance. Without it, a wide universe overdraws into silent leverage.
    #[test]
    fn simultaneous_entries_share_one_cash_budget() {
        let names: Vec<String> = (0..20).map(|i| format!("S{i}")).collect();
        let series: Vec<Vec<Bar>> = (0..20)
            .map(|i| {
                let mut bars = Vec::new();
                let mut price = 50.0 + i as f64;
                for t in 0..40u32 {
                    price *= 1.02;
                    bars.push(ohlc(
                        86_400 * (t + 1),
                        price - 0.5,
                        price + 0.5,
                        price - 0.6,
                        price,
                    ));
                }
                bars
            })
            .collect();
        let panel = Panel::from_series(names, series).unwrap();

        // Every name eligible at once, and each allowed a fifth of equity: without a shared
        // budget the book would try to buy 20 x 20% = 400% of itself on one bar.
        let params = CisParams {
            top: 1.0,
            max_position: 0.2,
            risk: 0.5,
            ..quick()
        };
        let report = run(&panel, params);
        for point in &report.equity {
            assert!(
                point.cash >= -1e-6,
                "cash went to {} at {}: entries overdrew",
                point.cash,
                point.time
            );
        }
    }
}
