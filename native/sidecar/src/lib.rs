//! Stdio sidecar serving word completions to front ends that cannot load the
//! native addon (Claude Code's mod runtime). See `docs/design.md` for the
//! protocol.

pub mod client;
pub mod engine;
pub mod frame;
pub mod protocol;
pub mod reply;
pub mod rss;
pub mod server;
pub mod session;

pub use server::serve;
