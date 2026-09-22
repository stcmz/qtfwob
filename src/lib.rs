//! qtfwob — an event-driven backtesting / trading engine on the fwob toolchain.
//!
//! Consumes market data and indicators from [`mdfwob_core`] and persists run
//! artifacts as FWOB files via [`fwob`]. The engine is a library first; the
//! `qtfwob` CLI is a thin shell over it.
//!
//! Pipeline: a [`funding`] schedule decides when the investor's cash arrives, a
//! [`strategy`] decides on each closed [`model::Bar`], its [`model::Order`]s are
//! matched by an [`execution`] model into fills, a [`portfolio`] books
//! cash/positions/PnL, and [`metrics`] summarize the resulting equity curve —
//! all driven by the [`engine`] event loop.
//!
//! Alongside it sits a cheaper question: [`signal`] scores a bar without trading
//! it, and [`ic`] measures whether that score's ordering predicts the return that
//! follows — an edge check that costs no assumptions about capital or costs.

pub mod alloc;
pub mod cis;
pub mod cli;
pub mod commission;
pub mod config;
pub mod deploy;
pub mod engine;
pub mod execution;
pub mod features;
pub mod feed;
pub mod funding;
pub mod ic;
pub mod indicators;
pub mod metrics;
pub mod model;
pub mod persist;
pub mod portfolio;
pub mod registry;
pub mod report;
pub mod signal;
pub mod strategy;
pub mod sweep;
pub mod universe;
pub mod validate;
