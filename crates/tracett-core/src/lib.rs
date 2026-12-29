//! TraceTT v1.0-alpha Track-A Rust Verification Kernel, Track-B Lean 4 Backend & 3-Zone Search Machine.
//!
//! Organized into 4 internal architectural layers inside a single crate:
//! - [`syntax`]: Frozen v11 252-token wire codec, surface AST, LL(2) parser, canonical printer, and logit mask.
//! - [`track_a`]: Rust Track-A core IR, bidirectional elaborator, and fuel-bounded NbE / `decide`.
//! - [`oracles`]: Shared classical counterexample fuzzer (`O_FUZZ`) and Z3 SMT solver (`O_SMT`).
//! - [`runtime`]: 3-zone search machine, `BACK`/`BAN`/`WIT` compaction, and `KernelBackend` / Lean 4 worker pool.

pub mod oracles;
pub mod runtime;
pub mod syntax;
pub mod track_a;

// Compatibility re-exports preserving top-level module paths for `tracett-py`, tests, and `diff_fuzz`.
pub use oracles::{fuzz, smt};
pub use runtime::{backend, ban, machine};
pub use syntax::{ast, mask, parser, printer, vocab};
pub use track_a::{check, core_term, eval};
