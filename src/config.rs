//! Experiments as data: a whole run described by a TOML file instead of a command line.
//!
//! A command line is fine for one question and hopeless as a record. Once a result is worth
//! keeping, what produced it has to be reproducible — every symbol, window, cost, and parameter,
//! in one file that can be diffed, reviewed, and committed next to the finding it produced.
//!
//! `deny_unknown_fields` throughout. A typo'd key must fail loudly rather than silently reverting
//! to a default: `band = 0.02` misspelled `bands` would otherwise rebalance on every tick of drift
//! and quietly report a different strategy than the one written down.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

/// A complete experiment.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Experiment {
    pub data: DataConfig,
    pub period: PeriodConfig,
    pub strategy: StrategyConfig,
    pub portfolio: PortfolioConfig,
    pub funding: FundingConfig,
    pub costs: CostsConfig,
    /// Recorded for provenance. The engine is deterministic and does not consume it today; it
    /// exists so a future stochastic component cannot be added without the seed being on file.
    pub seed: Option<u64>,
}

/// Which bars to read.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DataConfig {
    /// Directory holding the `.fwob` files.
    pub root: PathBuf,
    /// Symbols to load, resolved as `<root>/<symbol>.fwob`.
    pub symbols: Vec<String>,
    /// Bar interval; required when the sources are tick files.
    pub interval: Option<String>,
    pub use_rth: bool,
    pub tz: String,
    /// `raw` | `split-only` | `total-return`.
    pub adjust: String,
    /// TOML file holding an `[actions]` table.
    pub actions: Option<PathBuf>,
}

impl Default for DataConfig {
    fn default() -> Self {
        Self {
            root: PathBuf::from("."),
            symbols: Vec::new(),
            interval: Some("1d".into()),
            // Extended by default, as in mdfwob; `use_rth = true` narrows to regular hours.
            use_rth: false,
            tz: mdfwob_core::analysis::config::DEFAULT_TZ.into(),
            // Never default to raw: unadjusted prices turn a 4:1 split into a -75% day, and a
            // silent default is exactly how that gets mistaken for a crash.
            adjust: "split-only".into(),
            actions: None,
        }
    }
}

/// Train and test windows, as `["YYYY-MM-DD", "YYYY-MM-DD"]`.
///
/// Keeping the holdout in the config rather than on the command line is the point: it is written
/// down once, before the search starts, where changing it later shows up in a diff.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PeriodConfig {
    pub train: Option<[String; 2]>,
    pub test: Option<[String; 2]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StrategyConfig {
    /// A strategy spec exactly as the CLI takes it, e.g. `sma-cross:20,50`, `equal-weight`,
    /// `signal-tilt:-dist:20:0.5`.
    pub kind: String,
    /// How fast capital is committed: `immediate`, `linear:BARS`, `gated:SIGNAL:THRESHOLD`.
    pub deploy: String,
    /// Symbol read as the market regime and never traded, e.g. `"SPY"`.
    ///
    /// It must be one of the `[data] symbols`, since the panel is what supplies its bars — it is
    /// excluded from trading rather than loaded separately, so its calendar is the same one every
    /// tradable name is aligned to.
    pub benchmark: Option<String>,
}

impl Default for StrategyConfig {
    fn default() -> Self {
        Self {
            kind: "buy-hold".into(),
            deploy: "immediate".into(),
            benchmark: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PortfolioConfig {
    /// `always` | `bars:N` | `weekly` | `monthly` | `quarterly` | `yearly`.
    pub rebalance: String,
    pub band: f64,
    pub max_turnover: f64,
    pub cash_first: bool,
}

impl Default for PortfolioConfig {
    fn default() -> Self {
        Self {
            rebalance: "monthly".into(),
            band: 0.02,
            max_turnover: 1.0,
            cash_first: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FundingConfig {
    /// Lump sum on the first bar.
    pub capital: f64,
    /// Recurring contribution; needs `every`.
    pub deposit: f64,
    /// `weekly` | `monthly` | `quarterly` | `yearly`.
    pub every: Option<String>,
}

impl Default for FundingConfig {
    fn default() -> Self {
        Self {
            capital: 100_000.0,
            deposit: 0.0,
            every: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CostsConfig {
    /// `none` | `per-share:X` | `per-trade:X` | `percent:X` | `bounded:PER_SHARE,MIN,MAX_PCT`.
    pub commission: String,
    /// `none` | `bps:X` | `per-share:X`.
    pub slippage: String,
    /// Allow fractional shares. Whole shares is what a venue actually trades.
    pub fractional: bool,
}

impl Default for CostsConfig {
    fn default() -> Self {
        Self {
            commission: "none".into(),
            slippage: "none".into(),
            fractional: false,
        }
    }
}

impl Experiment {
    pub fn load(path: &std::path::Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading experiment {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("parsing experiment {}", path.display()))
    }

    pub fn parse(text: &str) -> Result<Self> {
        let experiment: Self = toml::from_str(text)?;
        experiment.validate()?;
        Ok(experiment)
    }

    fn validate(&self) -> Result<()> {
        if self.data.symbols.is_empty() {
            bail!("[data] symbols is empty; nothing to run");
        }
        if self.funding.deposit != 0.0 && self.funding.every.is_none() {
            bail!("[funding] deposit needs `every` to say how often it lands");
        }
        if self.funding.every.is_some() && self.funding.deposit == 0.0 {
            bail!("[funding] every without a non-zero deposit contributes nothing");
        }
        if self.funding.capital == 0.0 && self.funding.deposit == 0.0 {
            bail!("[funding] the run has no funding; set capital or deposit");
        }
        if !(0.0..=1.0).contains(&self.portfolio.band) {
            bail!("[portfolio] band must be a fraction between 0 and 1");
        }
        if !(0.0..=1.0).contains(&self.portfolio.max_turnover) {
            bail!("[portfolio] max_turnover must be a fraction between 0 and 1");
        }
        Ok(())
    }

    /// Paths to load, as `<root>/<symbol>.fwob`.
    pub fn paths(&self) -> Vec<PathBuf> {
        self.data
            .symbols
            .iter()
            .map(|s| self.data.root.join(format!("{s}.fwob")))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL: &str = r#"
        [data]
        root = "/archive"
        symbols = ["MSFT", "AAPL"]
    "#;

    #[test]
    fn a_minimal_experiment_fills_in_sensible_defaults() {
        let experiment = Experiment::parse(MINIMAL).unwrap();
        assert_eq!(experiment.data.symbols, ["MSFT", "AAPL"]);
        assert_eq!(
            experiment.data.adjust, "split-only",
            "raw is never a default"
        );
        assert_eq!(experiment.portfolio.rebalance, "monthly");
        assert_eq!(experiment.funding.capital, 100_000.0);
        assert_eq!(experiment.paths().len(), 2);
    }

    /// The reason for `deny_unknown_fields`: a misspelled key that silently reverted to its
    /// default would report a different strategy than the one written down.
    #[test]
    fn a_misspelled_key_is_an_error_rather_than_a_default() {
        let text = r#"
            [data]
            root = "/archive"
            symbols = ["MSFT"]
            [portfolio]
            bands = 0.05
        "#;
        let error = Experiment::parse(text).unwrap_err().to_string();
        assert!(error.contains("bands"), "{error}");
    }

    #[test]
    fn an_unfunded_or_half_specified_run_is_refused() {
        let unfunded = format!("{MINIMAL}\n[funding]\ncapital = 0.0\n");
        assert!(Experiment::parse(&unfunded).is_err());

        let dangling = format!("{MINIMAL}\n[funding]\ndeposit = 500.0\n");
        let error = Experiment::parse(&dangling).unwrap_err().to_string();
        assert!(error.contains("every"), "{error}");

        let empty = "[data]\nsymbols = []\n";
        assert!(Experiment::parse(empty).is_err());
    }

    #[test]
    fn out_of_range_fractions_are_refused() {
        let text = format!("{MINIMAL}\n[portfolio]\nband = 1.5\n");
        assert!(Experiment::parse(&text).is_err());
    }

    /// The example config ships in the repo, so it must actually parse — a broken example is
    /// worse than none, because it is the first thing anyone copies.
    #[test]
    fn the_shipped_example_parses() {
        let text = include_str!("../experiment.example.toml");
        let experiment = Experiment::parse(text).expect("the shipped example must parse");
        assert!(!experiment.data.symbols.is_empty());
    }
}
