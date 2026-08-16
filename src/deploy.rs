//! Deployment: *how fast do I get to the mix I want*.
//!
//! This is the third axis, and the one most often smuggled into a "strategy". Buying the whole
//! book on day one, averaging in over a year, and waiting for a signal before committing are three
//! different decisions about deployment — not three different views on what to own. Tangling them
//! together is what makes a backtest impossible to attribute: our earlier work found a "strategy"
//! up 20% that turned out to be an allocation accident, and the same confusion hides a deployment
//! accident just as easily.
//!
//! Keeping it separate makes **allocation × deployment × funding** three axes that can be varied
//! one at a time. A [`Deployed`] wrapper scales any [`WeightStrategy`]'s target without changing
//! its shape: the mix is the inner strategy's opinion, the pace is this one's.

use anyhow::{Result, bail};

use crate::alloc::{WeightStrategy, Weights};
use crate::signal::{Signal, parse_signal};
use crate::strategy::Ctx;

/// How quickly capital is committed to the target mix.
pub enum DeploymentPolicy {
    /// Commit fully as soon as there is a target. The default, and the right baseline.
    Immediate,
    /// Ramp linearly from nothing to fully invested over `bars`, from the first bar of the run.
    ///
    /// Dollar-cost averaging into a *position* rather than from a salary. Worth measuring against
    /// [`Immediate`](DeploymentPolicy::Immediate) rather than assumed: averaging in reduces the
    /// variance of the entry price and, in a market that drifts up, reliably costs return. Which
    /// of those matters is a question about the investor, not about the market.
    Linear { bars: usize },
    /// Hold cash until a symbol's own signal reaches `threshold`, then hold it fully.
    ///
    /// Gating is **per symbol**: each name is judged on its own score, so one laggard does not
    /// keep the whole book in cash. The test is `score >= threshold`; to gate on the *low* side
    /// (an oversold entry, say) invert the signal with a `-` prefix — `-rsi:14` with a threshold
    /// of `-30` deploys when RSI drops below 30.
    Gated {
        signal: Box<dyn Signal>,
        threshold: f64,
    },
}

impl DeploymentPolicy {
    /// Parses `immediate`, `linear:BARS`, or `gated:SIGNAL:THRESHOLD`.
    pub fn parse(spec: &str) -> Result<Self> {
        let (kind, arg) = spec.split_once(':').unwrap_or((spec, ""));
        match kind {
            "immediate" => Ok(Self::Immediate),
            "linear" => {
                let bars: usize = arg
                    .parse()
                    .map_err(|_| anyhow::anyhow!("linear needs a bar count, e.g. linear:250"))?;
                if bars == 0 {
                    bail!("linear:0 deploys instantly; say `immediate` if that is what you mean");
                }
                Ok(Self::Linear { bars })
            }
            "gated" => {
                // The signal spec contains its own colon (`rsi:14`), so split the threshold off
                // the end rather than the signal off the front.
                let (signal, threshold) = arg.rsplit_once(':').ok_or_else(|| {
                    anyhow::anyhow!("gated needs SIGNAL:THRESHOLD, e.g. gated:-rsi:14:-30")
                })?;
                Ok(Self::Gated {
                    signal: parse_signal(signal)?,
                    threshold: threshold.parse().map_err(|_| {
                        anyhow::anyhow!("gated threshold {threshold:?} is not a number")
                    })?,
                })
            }
            other => bail!(
                "unknown deployment {other:?}; use immediate, linear:BARS, or gated:SIGNAL:THRESHOLD"
            ),
        }
    }

    /// The fraction of `symbol`'s target weight to actually hold on this bar, in `[0, 1]`.
    fn fraction(&self, ctx: &Ctx<'_>, symbol: crate::model::SymbolId) -> f64 {
        match self {
            Self::Immediate => 1.0,
            Self::Linear { bars } => ((ctx.index() + 1) as f64 / *bars as f64).min(1.0),
            Self::Gated { signal, threshold } => {
                let bars = ctx.history(symbol);
                // No score yet is not permission to buy: an ungated warm-up would deploy the whole
                // book on the exact bars the gate was meant to sit out.
                match signal.compute(bars).last().copied().flatten() {
                    Some(score) if score >= *threshold => 1.0,
                    _ => 0.0,
                }
            }
        }
    }
}

/// Wraps a [`WeightStrategy`] so its target is scaled by a [`DeploymentPolicy`].
///
/// The undeployed remainder is cash, which falls out of the weights invariant for free: scaling
/// down a set that sums to at most 1 can only ever leave more cash, never leverage.
pub struct Deployed<S: WeightStrategy> {
    pub inner: S,
    pub policy: DeploymentPolicy,
}

impl<S: WeightStrategy> Deployed<S> {
    pub fn new(inner: S, policy: DeploymentPolicy) -> Self {
        Self { inner, policy }
    }
}

impl<S: WeightStrategy> WeightStrategy for Deployed<S> {
    fn name(&self) -> String {
        let pace = match &self.policy {
            DeploymentPolicy::Immediate => "immediate".to_string(),
            DeploymentPolicy::Linear { bars } => format!("linear:{bars}"),
            DeploymentPolicy::Gated { signal, threshold } => {
                format!("gated:{}:{}", signal.name(), threshold)
            }
        };
        format!("{}/{pace}", self.inner.name())
    }

    fn warmup(&self) -> usize {
        let gate = match &self.policy {
            DeploymentPolicy::Gated { signal, .. } => signal.warmup(),
            _ => 0,
        };
        self.inner.warmup().max(gate)
    }

    fn target(&mut self, ctx: &Ctx<'_>) -> Weights {
        let target = self.inner.target(ctx);
        let scaled: Vec<f64> = target
            .as_slice()
            .iter()
            .enumerate()
            .map(|(s, w)| w * self.policy.fraction(ctx, s as crate::model::SymbolId))
            .collect();
        Weights::new(scaled).unwrap_or(target)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alloc::EqualWeight;
    use crate::features::FeatureCache;
    use crate::model::Bar;
    use crate::portfolio::Portfolio;
    use crate::universe::Panel;

    fn panel() -> Panel {
        let series = |slope: f64| -> Vec<Bar> {
            (0..30)
                .map(|i| {
                    let c = 100.0 + i as f64 * slope;
                    Bar {
                        time: (i as u32 + 1) * 86_400,
                        open: c,
                        high: c,
                        low: c,
                        close: c,
                        volume: 100,
                        vwap: c,
                        trades: 1,
                    }
                })
                .collect()
        };
        Panel::from_series(
            vec!["A".into(), "B".into()],
            vec![series(1.0), series(-0.5)],
        )
        .unwrap()
    }

    /// The invested fraction a policy produces at bar `t`.
    fn invested_at(policy: DeploymentPolicy, t: usize) -> f64 {
        let panel = panel();
        let feats = FeatureCache::new();
        let portfolio = Portfolio::new(10_000.0, panel.len());
        let ctx = Ctx::new(&panel, t, &feats, &portfolio);
        Deployed::new(EqualWeight, policy).target(&ctx).invested()
    }

    #[test]
    fn immediate_is_fully_invested_from_the_first_bar() {
        assert!((invested_at(DeploymentPolicy::Immediate, 0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn linear_ramps_in_and_then_stops_at_fully_invested() {
        let policy = || DeploymentPolicy::Linear { bars: 10 };
        assert!((invested_at(policy(), 0) - 0.1).abs() < 1e-12);
        assert!((invested_at(policy(), 4) - 0.5).abs() < 1e-12);
        assert!((invested_at(policy(), 9) - 1.0).abs() < 1e-12);
        // Past the ramp it must clamp, not keep growing into leverage.
        assert!((invested_at(policy(), 20) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_gate_holds_cash_until_its_signal_clears_the_threshold() {
        // `mom:5` on a rising series is positive, on a falling one negative. A threshold of zero
        // therefore deploys A and not B — the per-symbol behaviour, not an all-or-nothing switch.
        let policy = DeploymentPolicy::Gated {
            signal: parse_signal("mom:5").unwrap(),
            threshold: 0.0,
        };
        let panel = panel();
        let feats = FeatureCache::new();
        let portfolio = Portfolio::new(10_000.0, panel.len());
        let ctx = Ctx::new(&panel, 20, &feats, &portfolio);
        let target = Deployed::new(EqualWeight, policy).target(&ctx);
        assert!(target.get(0) > 0.0, "the riser should be deployed");
        assert_eq!(target.get(1), 0.0, "the faller should still be in cash");
    }

    /// During warm-up a gate has no score, and "no score" must mean cash. Treating it as
    /// permission would deploy the whole book on exactly the bars the gate exists to sit out.
    #[test]
    fn a_gate_stays_in_cash_while_its_signal_is_warming_up() {
        let policy = DeploymentPolicy::Gated {
            signal: parse_signal("mom:5").unwrap(),
            threshold: -1.0,
        };
        assert_eq!(invested_at(policy, 0), 0.0);
    }

    #[test]
    fn deployment_specs_parse_and_nonsense_does_not() {
        assert!(matches!(
            DeploymentPolicy::parse("linear:250").unwrap(),
            DeploymentPolicy::Linear { bars: 250 }
        ));
        // The signal spec carries its own colon, so the threshold splits off the end.
        assert!(matches!(
            DeploymentPolicy::parse("gated:-rsi:14:-30").unwrap(),
            DeploymentPolicy::Gated { threshold, .. } if threshold == -30.0
        ));
        assert!(DeploymentPolicy::parse("linear:0").is_err());
        assert!(DeploymentPolicy::parse("someday").is_err());
        assert!(DeploymentPolicy::parse("gated:rsi:14").is_err());
    }
}
