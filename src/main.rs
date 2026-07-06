use anyhow::Result;
use clap::Parser;
use tracing::error;
use tracing_subscriber::{EnvFilter, fmt};

fn main() -> Result<()> {
    fmt()
        .with_env_filter(EnvFilter::from_default_env().add_directive("qtfwob=info".parse()?))
        .init();

    if let Err(error) = qtfwob::cli::Cli::parse().run() {
        error!(error = format!("{error:#}"), "qtfwob exited with an error");
        std::process::exit(1);
    }
    Ok(())
}
