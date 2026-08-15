//! Parameter sweeps: brace-expansion of strategy parameters into a cartesian
//! grid, and the metric used to rank the runs.

use anyhow::{Result, bail};

use crate::metrics::Metrics;

/// The metric a sweep ranks runs by. `score` is defined so higher is always better.
#[derive(Debug, Clone, Copy)]
pub enum SweepMetric {
    Sharpe,
    Sortino,
    Calmar,
    /// Time-weighted return — the right default for *comparing* strategies.
    Twr,
    /// Money-weighted return. Ranking by this rewards a rule for happening to buy near a
    /// contribution date, so it is offered but is not the default.
    Irr,
    Return,
    Drawdown,
}

impl SweepMetric {
    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "sharpe" => Self::Sharpe,
            "sortino" => Self::Sortino,
            "calmar" => Self::Calmar,
            "twr" => Self::Twr,
            "irr" => Self::Irr,
            "return" => Self::Return,
            "drawdown" => Self::Drawdown,
            other => bail!(
                "unknown metric {other:?}; use sharpe | sortino | calmar | twr | irr | return | drawdown"
            ),
        })
    }

    /// A rank key where **higher is better** (drawdown is negated, since less is better).
    pub fn score(self, metrics: &Metrics) -> f64 {
        match self {
            Self::Sharpe => metrics.sharpe,
            Self::Sortino => metrics.sortino,
            Self::Calmar => metrics.calmar,
            Self::Twr => metrics.twr,
            Self::Irr => metrics.irr,
            Self::Return => metrics.total_return,
            Self::Drawdown => -metrics.max_drawdown,
        }
    }
}

/// Expands a positional-parameter string into every cartesian combination:
/// `"{10,20,50},{100,200}"` → 6 combos, `"20,50"` → the single combo `[["20","50"]]`.
pub fn expand_params(params: &str) -> Result<Vec<Vec<String>>> {
    let slots = split_slots(params)?;
    let mut combos: Vec<Vec<String>> = vec![Vec::new()];
    for slot in &slots {
        let mut next = Vec::with_capacity(combos.len() * slot.len());
        for combo in &combos {
            for option in slot {
                let mut extended = combo.clone();
                extended.push(option.clone());
                next.push(extended);
            }
        }
        combos = next;
    }
    Ok(combos)
}

/// Splits parameters on top-level commas (commas inside `{...}` stay together), returning the
/// option list for each positional slot.
fn split_slots(params: &str) -> Result<Vec<Vec<String>>> {
    let mut slots = Vec::new();
    let mut depth = 0i32;
    let mut current = String::new();
    for ch in params.chars() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth < 0 {
                    bail!("unbalanced braces in {params:?}");
                }
            }
            ',' if depth == 0 => {
                slots.push(parse_slot(&current)?);
                current.clear();
                continue;
            }
            _ => {}
        }
        current.push(ch);
    }
    if depth != 0 {
        bail!("unbalanced braces in {params:?}");
    }
    if !current.trim().is_empty() {
        slots.push(parse_slot(&current)?);
    }
    Ok(slots)
}

/// A single slot is either a literal (`"20"`) or a brace set (`"{10,20,50}"`).
fn parse_slot(slot: &str) -> Result<Vec<String>> {
    let slot = slot.trim();
    if let Some(inner) = slot.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
        let options: Vec<String> = inner
            .split(',')
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .collect();
        if options.is_empty() {
            bail!("empty brace set in {slot:?}");
        }
        Ok(options)
    } else {
        Ok(vec![slot.to_string()])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_cartesian_product() {
        let combos = expand_params("{10,20,50},{100,200}").unwrap();
        assert_eq!(combos.len(), 6);
        assert!(combos.contains(&vec!["10".to_string(), "100".to_string()]));
        assert!(combos.contains(&vec!["50".to_string(), "200".to_string()]));
    }

    #[test]
    fn literal_params_are_a_single_combo() {
        assert_eq!(
            expand_params("20,50").unwrap(),
            vec![vec!["20".to_string(), "50".to_string()]]
        );
    }

    #[test]
    fn one_brace_set_one_literal() {
        let combos = expand_params("{2,3,4},10").unwrap();
        assert_eq!(combos.len(), 3);
        assert!(combos.contains(&vec!["3".to_string(), "10".to_string()]));
    }

    #[test]
    fn rejects_unbalanced_braces() {
        assert!(expand_params("{10,20").is_err());
    }
}
