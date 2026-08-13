//! qtfwob — an event-driven backtesting / trading engine on the fwob toolchain.
//!
//! Consumes market data and indicators from [`mdfwob_core`] and persists run
//! artifacts as FWOB files via [`fwob`]. The engine is a library first; the
//! `qtfwob` CLI is a thin shell over it.
//!
//! Pipeline: a [`strategy`] decides on each closed [`model::Bar`], its
//! [`model::Order`]s are matched by an [`execution`] model into fills, a
//! [`portfolio`] books cash/positions/PnL, and [`metrics`] summarize the
//! resulting equity curve — all driven by the [`engine`] event loop.

pub mod cli;
pub mod commission;
pub mod engine;
pub mod execution;
pub mod features;
pub mod feed;
pub mod metrics;
pub mod model;
pub mod persist;
pub mod portfolio;
pub mod report;
pub mod strategy;
pub mod sweep;
pub mod universe;
