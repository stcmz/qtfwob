//! An append-only record of every run, so multiple testing can be accounted for.
//!
//! This exists for one reason: **you cannot discount a result for multiple testing if you did not
//! count the tests.** A sweep of 200 parameter pairs will hand back a best cell with a flattering
//! Sharpe whether or not any edge exists, and the only defence is knowing that 200 hypotheses were
//! burned to find it. So every run appends — including each cell of a sweep, which is where the
//! trials actually accumulate.
//!
//! Append-only JSONL, one record per line. No rewriting, no compaction: a registry you can edit is
//! a registry that can lose an inconvenient trial, and the count is the whole point.

use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::metrics::Metrics;

/// One run: what was asked, what data answered it, and what came out.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunRecord {
    pub run_id: String,
    /// Hash of the experiment config, so identical questions collapse to one identity.
    pub config_hash: String,
    /// Repository state the run was produced by. Empty when not in a git checkout.
    pub git_sha: String,
    /// Symbols, interval, adjustment, and the actual first/last bar times — the data's identity.
    /// Two runs with the same `config_hash` but different fingerprints are not comparable.
    pub data_fingerprint: String,
    /// Grouping key for trial counting: every cell of one sweep shares a family.
    pub family: String,
    pub timestamp: u32,
    pub params: std::collections::BTreeMap<String, String>,
    pub metrics: Metrics,
}

/// Appends a record. Creates the file and any parent directories.
pub fn append(dir: &Path, record: &RunRecord) -> Result<()> {
    std::fs::create_dir_all(dir)
        .with_context(|| format!("creating registry directory {}", dir.display()))?;
    let path = dir.join("runs.jsonl");
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .with_context(|| format!("opening registry {}", path.display()))?;
    let line = serde_json::to_string(record).context("serializing run record")?;
    writeln!(file, "{line}").with_context(|| format!("appending to {}", path.display()))?;
    Ok(())
}

/// Every record in the registry, oldest first.
pub fn read(dir: &Path) -> Result<Vec<RunRecord>> {
    let path = dir.join("runs.jsonl");
    if !path.exists() {
        return Ok(Vec::new());
    }
    let file = std::fs::File::open(&path)
        .with_context(|| format!("opening registry {}", path.display()))?;
    let mut out = Vec::new();
    for (i, line) in BufReader::new(file).lines().enumerate() {
        let line = line.with_context(|| format!("reading {} line {}", path.display(), i + 1))?;
        if line.trim().is_empty() {
            continue;
        }
        out.push(
            serde_json::from_str(&line)
                .with_context(|| format!("parsing {} line {}", path.display(), i + 1))?,
        );
    }
    Ok(out)
}

/// How many runs of `family` have been recorded — the trial count a deflated Sharpe needs.
pub fn trials(dir: &Path, family: &str) -> Result<usize> {
    Ok(read(dir)?
        .iter()
        .filter(|record| record.family == family)
        .count())
}

/// A stable 64-bit hash rendered as hex, for config and data identity.
///
/// Not cryptographic — this identifies, it does not authenticate. FxHash-style mixing over bytes,
/// written out rather than pulled in so the hash does not change when a dependency does; a
/// registry whose identities shift under `cargo update` cannot group anything.
pub fn hash(text: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.as_bytes() {
        h ^= u64::from(*byte);
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    format!("{h:016x}")
}

/// The current repository's commit, or an empty string outside a checkout.
///
/// Empty rather than an error: a run is still worth recording when provenance is unavailable, and
/// a fabricated sha would be worse than an absent one.
pub fn git_sha(dir: &Path) -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(dir)
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(family: &str, run_id: &str) -> RunRecord {
        RunRecord {
            run_id: run_id.into(),
            config_hash: hash("config"),
            git_sha: String::new(),
            data_fingerprint: hash("MSFT|1d|split-only"),
            family: family.into(),
            timestamp: 1_700_000_000,
            params: Default::default(),
            metrics: Metrics::default(),
        }
    }

    #[test]
    fn records_round_trip_through_the_registry() {
        let dir = tempfile::tempdir().unwrap();
        append(dir.path(), &record("sma-cross", "a")).unwrap();
        append(dir.path(), &record("sma-cross", "b")).unwrap();

        let back = read(dir.path()).unwrap();
        assert_eq!(back.len(), 2);
        assert_eq!(back[0].run_id, "a");
        assert_eq!(back[1].data_fingerprint, record("x", "y").data_fingerprint);
    }

    /// The count is the point: a sweep of many cells must register as many trials, because that is
    /// what a deflated Sharpe has to discount by.
    #[test]
    fn every_cell_of_a_sweep_counts_as_a_trial() {
        let dir = tempfile::tempdir().unwrap();
        for i in 0..12 {
            append(dir.path(), &record("sma-cross", &format!("cell-{i}"))).unwrap();
        }
        append(dir.path(), &record("buy-hold", "other")).unwrap();

        assert_eq!(trials(dir.path(), "sma-cross").unwrap(), 12);
        assert_eq!(trials(dir.path(), "buy-hold").unwrap(), 1);
        assert_eq!(trials(dir.path(), "never-run").unwrap(), 0);
    }

    #[test]
    fn an_absent_registry_reads_as_empty_rather_than_failing() {
        let dir = tempfile::tempdir().unwrap();
        assert!(read(&dir.path().join("nothing-here")).unwrap().is_empty());
        assert_eq!(trials(&dir.path().join("nothing-here"), "any").unwrap(), 0);
    }

    #[test]
    fn hashing_is_stable_and_discriminating() {
        assert_eq!(hash("same"), hash("same"));
        assert_ne!(hash("same"), hash("different"));
        assert_eq!(hash("same").len(), 16);
    }
}
