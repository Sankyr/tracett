//! Layer 4: 3-zone search machine, `BACK`/`BAN`/`WIT` compaction, and external `KernelBackend` pool.

pub mod backend;
pub mod ban;
mod lean_dispatch;
pub mod machine;
