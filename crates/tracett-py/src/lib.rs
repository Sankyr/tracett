//! PyO3 / maturin bindings (`tracett_core`) exposing the TraceTT v1.0-alpha
//! Rust Track-A kernel, 3-zone machine, tokenizer, and LL(2) logit mask to Python.

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use ::tracett_core::backend::BackendKind;
use ::tracett_core::machine::{MachineConfig, SearchMachine, WitPolicy};
use ::tracett_core::mask::compute_logit_mask;
use ::tracett_core::printer::{reply_to_string, reply_tokens};
use ::tracett_core::vocab::{
    bytes_to_tokens, detokenize, tokenize, tokens_to_bytes, USED_VOCAB_SIZE, VOCAB_SIZE,
};

#[pyclass(name = "Session")]
pub struct PySession {
    inner: SearchMachine,
}

#[pymethods]
impl PySession {
    #[new]
    #[pyo3(signature = (non_mutating_cap=8, max_turns=128, smt_timeout_ms=5000, fuzz_seed=0x5452414345545431, backend="track_a", wit_policy="all", ban_blocking=true))]
    fn new(
        py: Python<'_>,
        non_mutating_cap: usize,
        max_turns: usize,
        smt_timeout_ms: u32,
        fuzz_seed: u64,
        backend: &str,
        wit_policy: &str,
        ban_blocking: bool,
    ) -> PyResult<Self> {
        let backend_kind = match backend {
            "track_a" => BackendKind::TrackA,
            "lean" => BackendKind::Lean,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown backend `{}` (expected 'track_a' or 'lean')",
                    other
                )));
            }
        };
        let parsed_wit_policy = if wit_policy == "all" {
            WitPolicy::All
        } else if wit_policy == "none" {
            WitPolicy::None
        } else if let Some(rest) = wit_policy.strip_prefix("latest_") {
            let k = rest.parse::<usize>().map_err(|_| {
                PyValueError::new_err(format!(
                    "invalid wit_policy `{}` (expected 'all', 'none', or 'latest_<k>')",
                    wit_policy
                ))
            })?;
            WitPolicy::Latest(k)
        } else {
            return Err(PyValueError::new_err(format!(
                "unknown wit_policy `{}` (expected 'all', 'none', or 'latest_<k>')",
                wit_policy
            )));
        };
        let cfg = MachineConfig {
            backend: backend_kind,
            wit_policy: parsed_wit_policy,
            non_mutating_cap,
            max_turns,
            smt_timeout_ms,
            fuzz_seed,
            ban_blocking,
        };
        let inner = py
            .detach(|| SearchMachine::try_new(cfg))
            .map_err(PyRuntimeError::new_err)?;
        Ok(Self { inner })
    }

    /// Execute a command given as text and return the canonical reply string.
    fn step_str(&mut self, py: Python<'_>, cmd: &str) -> String {
        let inner = &mut self.inner;
        py.detach(|| {
            let reply = inner.step_str(cmd);
            reply_to_string(&reply)
        })
    }

    /// Execute a command given as 1-byte token IDs and return `(reply_token_ids, reply_text)`.
    fn step_tokens(&mut self, py: Python<'_>, token_ids: Vec<u8>) -> PyResult<(Vec<u8>, String)> {
        let toks = bytes_to_tokens(&token_ids)
            .ok_or_else(|| PyValueError::new_err("invalid token ID (>= 252)"))?;
        let inner = &mut self.inner;
        let rep_toks = py.detach(|| {
            let reply = inner.step_tokens(&toks);
            reply_tokens(&reply)
        });
        Ok((tokens_to_bytes(&rep_toks), detokenize(&rep_toks)))
    }

    /// Return the live 3-zone snapshot as 1-byte token IDs (`<BOS> Z1 <Z2> Z2 <Z3> Z3 [<EOS>]`).
    fn snapshot_tokens(&self) -> Vec<u8> {
        tokens_to_bytes(&self.inner.snapshot_tokens())
    }

    /// Return the live 3-zone snapshot as readable text.
    fn snapshot_text(&self) -> String {
        self.inner.snapshot_text()
    }

    /// Compute the 256-entry boolean logit mask for the next command token.
    fn logit_mask(&self, prefix_token_ids: Vec<u8>) -> PyResult<Vec<bool>> {
        let toks = bytes_to_tokens(&prefix_token_ids)
            .ok_or_else(|| PyValueError::new_err("invalid token ID in prefix"))?;
        Ok(compute_logit_mask(&self.inner, &toks).to_vec())
    }

    #[getter]
    fn terminated(&self) -> bool {
        self.inner.terminated
    }

    #[getter]
    fn succeeded(&self) -> bool {
        self.inner.succeeded
    }

    #[getter]
    fn total_turns(&self) -> usize {
        self.inner.total_turns
    }

    #[getter]
    fn tracked_axiom_count(&self) -> usize {
        self.inner.tracked_axiom_count()
    }

    #[getter]
    fn backend(&self) -> &'static str {
        match self.inner.backend_kind {
            BackendKind::TrackA => "track_a",
            BackendKind::Lean => "lean",
        }
    }

    #[getter]
    fn wit_policy(&self) -> String {
        match self.inner.config.wit_policy {
            WitPolicy::All => "all".to_string(),
            WitPolicy::None => "none".to_string(),
            WitPolicy::Latest(k) => format!("latest_{}", k),
        }
    }

    #[getter]
    fn focus(&self) -> Option<usize> {
        self.inner.state.focus
    }

    /// Export canonical SMT-LIB2 scripts for surviving Track-A `O_SMT` obligations.
    fn export_smt_scripts(&self) -> Vec<String> {
        self.inner.export_smt_scripts()
    }

    /// Export standalone Lean 4 `bv_decide` / `omega` / `grind` certificate modules
    /// for surviving Track-A `O_SMT` obligations.
    fn export_lean_bv_certificates(&self) -> Vec<String> {
        self.inner.export_lean_bv_certificates()
    }

    /// Export a kernel-checked Lean 4 proof module + transitive axiom list after `QED`.
    fn export_lean_proof(&mut self, py: Python<'_>) -> PyResult<(Vec<String>, String)> {
        let inner = &mut self.inner;
        let exported = py
            .detach(|| inner.export_lean_proof())
            .map_err(PyRuntimeError::new_err)?;
        Ok((exported.axioms, exported.lean_code))
    }
}

#[pyfunction]
fn py_tokenize(text: &str) -> PyResult<Vec<u8>> {
    let toks = tokenize(text).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(tokens_to_bytes(&toks))
}

#[pyfunction]
fn py_detokenize(token_ids: Vec<u8>) -> PyResult<String> {
    let toks = bytes_to_tokens(&token_ids)
        .ok_or_else(|| PyValueError::new_err("invalid token ID (>= 252)"))?;
    Ok(detokenize(&toks))
}

#[pymodule]
fn tracett_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("VOCAB_SIZE", VOCAB_SIZE)?;
    m.add("USED_VOCAB_SIZE", USED_VOCAB_SIZE)?;
    m.add_class::<PySession>()?;
    m.add_function(wrap_pyfunction!(py_tokenize, m)?)?;
    m.add_function(wrap_pyfunction!(py_detokenize, m)?)?;
    Ok(())
}
