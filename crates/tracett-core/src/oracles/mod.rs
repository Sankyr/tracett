//! Layer 3: Shared classical oracles (`O_FUZZ` counterexample fuzzer and `O_SMT` Z3 bridge).

pub mod fuzz;
pub mod smt;
pub mod smt_cert;

pub use smt_cert::{encode_lean_bv_certificate, export_smt_and_lean_certificate, TrackACertificate};
