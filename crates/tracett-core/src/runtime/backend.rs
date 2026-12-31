//! Pluggable kernel backend abstraction (`TrackA` native Rust vs. `Lean` 4 `MetaM` IPC).
//!
//! Uses TraceTT v11's canonical text format over a sharded pool of persistent
//! line-oriented stdio subprocesses (`tracett-lean`) so zero extra Rust crates are
//! required, single-session tests lazily spawn just 1 worker, and concurrent rollouts
//! scale cleanly across 4–8 warm Lean processes.

use crate::ast::Reply;
use crate::parser::parse_reply_tokens;
use crate::vocab::tokenize;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackendKind {
    #[default]
    TrackA,
    Lean,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendStepMeta {
    pub focus: Option<usize>,
    pub next_hole: usize,
    pub ctx_len: usize,
    pub succeeded: bool,
    pub tracked_axioms: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendStepResult {
    pub meta: BackendStepMeta,
    pub reply: Reply,
}

/// Snapshot of the focused Lean hole exported for Rust's verified `O_SMT`/`O_FUZZ` bridge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeanGoalData {
    pub hole_id: usize,
    pub is_prop: bool,
    /// `(lemma_id, type_v11, optional_def_v11)` in definition order.
    pub lemmas: Vec<(usize, String, Option<String>)>,
    /// Context types `$0..$(d-1)` in canonical v11 text.
    pub ctx_types: Vec<String>,
    /// Active hole goal type in canonical v11 text.
    pub goal: String,
}

/// Kernel-checked Lean 4 proof module + transitive axiom list exported after `QED`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportedLeanProof {
    pub axioms: Vec<String>,
    pub lean_code: String,
}

/// Trait implemented by external/pluggable verification kernels (e.g., Lean 4 `MetaM`).
pub trait KernelBackend: Send + Sync + std::fmt::Debug {
    fn kind(&self) -> BackendKind;
    fn save_mark(&mut self, mark_id: usize) -> Result<(), String>;
    fn restore_mark(&mut self, mark_id: usize) -> Result<BackendStepMeta, String>;
    fn step_cmd_str(&mut self, cmd_str: &str) -> Result<BackendStepResult, String>;
    fn query_goal(&mut self) -> Result<LeanGoalData, String>;
    fn accept_oracle(&mut self, hole_id: usize) -> Result<BackendStepResult, String>;
    fn accept_oracle_lemma(&mut self, lemma_id: usize, prop_str: &str) -> Result<BackendStepResult, String>;
    fn export_proof(&mut self) -> Result<ExportedLeanProof, String>;
}

struct LeanWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl LeanWorker {
    fn spawn() -> Result<Self, String> {
        let (bin_path, lean_dir) = locate_tracett_lean()?;
        let mut cmd = Command::new(&bin_path);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());

        if let Some(ref ldir) = lean_dir {
            let build_lib = ldir.join(".lake").join("build").join("lib").join("lean");
            let mut lean_paths = Vec::new();
            if build_lib.exists() {
                lean_paths.push(build_lib.to_string_lossy().into_owned());
            }
            if let Ok(existing) = std::env::var("LEAN_PATH") {
                if !existing.is_empty() {
                    lean_paths.push(existing);
                }
            }
            if !lean_paths.is_empty() {
                cmd.env("LEAN_PATH", lean_paths.join(":"));
            }

            if std::env::var("LEAN_SYSROOT").is_err() {
                if let Some(sysroot) = detect_elan_sysroot(ldir) {
                    cmd.env("LEAN_SYSROOT", &sysroot);
                    let bin_dir = sysroot.join("bin");
                    if bin_dir.exists() {
                        let cur_path = std::env::var("PATH").unwrap_or_default();
                        let new_path = if cur_path.is_empty() {
                            bin_dir.to_string_lossy().into_owned()
                        } else {
                            format!("{}:{}", bin_dir.to_string_lossy(), cur_path)
                        };
                        cmd.env("PATH", new_path);
                    }
                }
            }
        }

        let mut child = cmd.spawn().map_err(|e| {
            format!(
                "failed to spawn Lean backend `{}`: {} (run `cd lean && lake build` first)",
                bin_path.display(),
                e
            )
        })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "failed to open stdin for tracett-lean".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "failed to open stdout for tracett-lean".to_string())?;

        Ok(Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        })
    }

    fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn rpc(&mut self, line: &str) -> Result<String, String> {
        writeln!(self.stdin, "{}", line)
            .map_err(|e| format!("failed writing RPC to tracett-lean: {}", e))?;
        self.stdin
            .flush()
            .map_err(|e| format!("failed flushing RPC to tracett-lean: {}", e))?;
        let mut resp = String::new();
        let n = self
            .stdout
            .read_line(&mut resp)
            .map_err(|e| format!("failed reading RPC reply from tracett-lean: {}", e))?;
        if n == 0 {
            return Err("tracett-lean exited unexpectedly (EOF on stdout)".to_string());
        }
        Ok(resp.trim_end_matches(&['\r', '\n'][..]).to_string())
    }
}

fn locate_tracett_lean() -> Result<(PathBuf, Option<PathBuf>), String> {
    if let Ok(explicit) = std::env::var("TRACETT_LEAN_BIN") {
        let p = PathBuf::from(explicit);
        if p.exists() {
            let lean_dir = p
                .parent()
                .and_then(|d| d.parent())
                .and_then(|d| d.parent())
                .and_then(|d| d.parent())
                .map(|d| d.to_path_buf());
            return Ok((p, lean_dir));
        }
        return Err(format!("TRACETT_LEAN_BIN points to missing file: {}", p.display()));
    }

    let mut search_roots = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        search_roots.push(cwd);
    }
    search_roots.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")));

    for root in search_roots {
        let mut cur: Option<&Path> = Some(root.as_path());
        while let Some(dir) = cur {
            let lean_dir = dir.join("lean");
            let candidate = lean_dir.join(".lake/build/bin/tracett-lean");
            if candidate.exists() {
                return Ok((candidate, Some(lean_dir)));
            }
            cur = dir.parent();
        }
    }

    Err(
        "could not locate `lean/.lake/build/bin/tracett-lean`; build it via `cd lean && lake build` or set TRACETT_LEAN_BIN"
            .to_string(),
    )
}

fn detect_elan_sysroot(lean_dir: &Path) -> Option<PathBuf> {
    let home = std::env::var("HOME").ok().map(PathBuf::from)?;
    let toolchains_dir = home.join(".elan").join("toolchains");
    if !toolchains_dir.exists() {
        return None;
    }
    let tc_file = lean_dir.join("lean-toolchain");
    if let Ok(raw) = std::fs::read_to_string(&tc_file) {
        let tc = raw.trim();
        let mangled = tc.replace('/', "--").replace(':', "---");
        let candidate = toolchains_dir.join(&mangled);
        if candidate.exists() {
            return Some(candidate);
        }
    }
    if let Ok(entries) = std::fs::read_dir(&toolchains_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() && p.join("lib").join("lean").exists() {
                return Some(p);
            }
        }
    }
    None
}

const DEFAULT_LEAN_POOL_SIZE: usize = 4;

fn lean_pool() -> &'static Vec<Mutex<Option<LeanWorker>>> {
    static LEAN_POOL: OnceLock<Vec<Mutex<Option<LeanWorker>>>> = OnceLock::new();
    LEAN_POOL.get_or_init(|| {
        let size = std::env::var("TRACETT_LEAN_WORKERS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|n| n.clamp(1, 16))
            .unwrap_or(DEFAULT_LEAN_POOL_SIZE);
        (0..size).map(|_| Mutex::new(None)).collect()
    })
}

static NEXT_LEAN_SID: AtomicUsize = AtomicUsize::new(1);

fn with_lean_worker<T, F>(worker_idx: usize, f: F) -> Result<T, String>
where
    F: FnOnce(&mut LeanWorker) -> Result<T, String>,
{
    let pool = lean_pool();
    let slot = &pool[worker_idx % pool.len()];
    let mut guard = slot
        .lock()
        .map_err(|_| "Lean worker mutex poisoned".to_string())?;
    let need_spawn = match guard.as_mut() {
        Some(w) => !w.is_alive(),
        None => true,
    };
    if need_spawn {
        *guard = Some(LeanWorker::spawn()?);
    }
    let worker = guard.as_mut().unwrap();
    let res = f(worker);
    if res.is_err() && !worker.is_alive() {
        *guard = None;
    }
    res
}

fn parse_meta_header(header: &str) -> Result<BackendStepMeta, String> {
    let parts: Vec<&str> = header.split_whitespace().collect();
    if parts.len() != 6 || parts[0] != "META" {
        return Err(format!("malformed Lean META header: `{}`", header));
    }
    let focus = if parts[1] == "none" {
        None
    } else {
        Some(
            parts[1]
                .parse::<usize>()
                .map_err(|e| format!("invalid focus `{}`: {}", parts[1], e))?,
        )
    };
    let next_hole = parts[2]
        .parse::<usize>()
        .map_err(|e| format!("invalid next_hole `{}`: {}", parts[2], e))?;
    let ctx_len = parts[3]
        .parse::<usize>()
        .map_err(|e| format!("invalid ctx_len `{}`: {}", parts[3], e))?;
    let succeeded = match parts[4] {
        "0" => false,
        "1" => true,
        other => return Err(format!("invalid succeeded flag `{}`", other)),
    };
    let tracked_axioms = parts[5]
        .parse::<usize>()
        .map_err(|e| format!("invalid tracked_axioms `{}`: {}", parts[5], e))?;
    Ok(BackendStepMeta {
        focus,
        next_hole,
        ctx_len,
        succeeded,
        tracked_axioms,
    })
}

fn parse_meta_and_reply(line: &str) -> Result<BackendStepResult, String> {
    let (header, reply_str) = line
        .split_once('\t')
        .ok_or_else(|| format!("malformed Lean RPC response (missing tab): `{}`", line))?;
    let meta = parse_meta_header(header)?;
    let toks = tokenize(reply_str)
        .map_err(|e| format!("Lean reply tokenization failed for `{}`: {}", reply_str, e))?;
    let reply = parse_reply_tokens(&toks)
        .map_err(|e| format!("Lean reply parse failed for `{}`: {:?}", reply_str, e))?;
    Ok(BackendStepResult { meta, reply })
}

fn parse_goal_data(line: &str) -> Result<LeanGoalData, String> {
    let fields: Vec<&str> = line.split('\t').collect();
    if fields.len() < 6 || fields[0] != "GOALDATA" {
        return Err(format!("malformed Lean GOALDATA response: `{}`", line));
    }
    let hole_id = fields[1]
        .parse::<usize>()
        .map_err(|e| format!("invalid hole_id `{}`: {}", fields[1], e))?;
    let is_prop = fields[2] == "1";
    let n_lemmas = fields[3]
        .parse::<usize>()
        .map_err(|e| format!("invalid n_lemmas `{}`: {}", fields[3], e))?;
    let mut pos = 4;
    if pos + n_lemmas >= fields.len() {
        return Err("truncated GOALDATA lemmas".to_string());
    }
    let mut lemmas = Vec::with_capacity(n_lemmas);
    for _ in 0..n_lemmas {
        let entry = fields[pos];
        pos += 1;
        let mut parts = entry.splitn(3, '|');
        let lid = parts
            .next()
            .ok_or("missing lemma id")?
            .parse::<usize>()
            .map_err(|e| format!("invalid lemma id: {}", e))?;
        let ty = parts.next().ok_or("missing lemma ty")?.to_string();
        let val_raw = parts.next().ok_or("missing lemma val")?;
        let val = if val_raw == "_" {
            None
        } else {
            Some(val_raw.to_string())
        };
        lemmas.push((lid, ty, val));
    }
    let n_ctx = fields[pos]
        .parse::<usize>()
        .map_err(|e| format!("invalid n_ctx `{}`: {}", fields[pos], e))?;
    pos += 1;
    if pos + n_ctx + 1 != fields.len() {
        return Err(format!(
            "GOALDATA field count mismatch (expected {}, got {})",
            pos + n_ctx + 1,
            fields.len()
        ));
    }
    let mut ctx_types = Vec::with_capacity(n_ctx);
    for _ in 0..n_ctx {
        ctx_types.push(fields[pos].to_string());
        pos += 1;
    }
    let goal = fields[pos].to_string();
    Ok(LeanGoalData {
        hole_id,
        is_prop,
        lemmas,
        ctx_types,
        goal,
    })
}

/// Persistent Lean 4 `MetaM` session backed by a slot in the warm `LeanWorkerPool`.
#[derive(Debug)]
pub struct LeanBackend {
    sid: usize,
    worker_idx: usize,
}

impl LeanBackend {
    pub fn new() -> Result<Self, String> {
        let sid = NEXT_LEAN_SID.fetch_add(1, Ordering::Relaxed);
        let pool_len = lean_pool().len();
        let worker_idx = (sid - 1) % pool_len;
        let resp = with_lean_worker(worker_idx, |w| w.rpc(&format!("NEW {}", sid)))?;
        if resp != "OK" {
            return Err(format!("Lean NEW {} failed: {}", sid, resp));
        }
        Ok(Self { sid, worker_idx })
    }
}

impl Drop for LeanBackend {
    fn drop(&mut self) {
        let sid = self.sid;
        let pool = lean_pool();
        if let Ok(mut guard) = pool[self.worker_idx % pool.len()].lock() {
            if let Some(w) = guard.as_mut() {
                if w.is_alive() {
                    let _ = w.rpc(&format!("DROP {}", sid));
                }
            }
        }
    }
}

impl KernelBackend for LeanBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Lean
    }

    fn save_mark(&mut self, mark_id: usize) -> Result<(), String> {
        let sid = self.sid;
        let resp = with_lean_worker(self.worker_idx, |w| {
            w.rpc(&format!("SAVE {} {}", sid, mark_id))
        })?;
        if resp == "OK" {
            Ok(())
        } else {
            Err(format!("Lean SAVE {} {} failed: {}", sid, mark_id, resp))
        }
    }

    fn restore_mark(&mut self, mark_id: usize) -> Result<BackendStepMeta, String> {
        let sid = self.sid;
        let resp = with_lean_worker(self.worker_idx, |w| {
            w.rpc(&format!("RESTORE {} {}", sid, mark_id))
        })?;
        let parsed = parse_meta_and_reply(&resp)?;
        Ok(parsed.meta)
    }

    fn step_cmd_str(&mut self, cmd_str: &str) -> Result<BackendStepResult, String> {
        let sid = self.sid;
        let resp = with_lean_worker(self.worker_idx, |w| {
            w.rpc(&format!("STEP {} {}", sid, cmd_str))
        })?;
        parse_meta_and_reply(&resp)
    }

    fn query_goal(&mut self) -> Result<LeanGoalData, String> {
        let sid = self.sid;
        let resp = with_lean_worker(self.worker_idx, |w| {
            w.rpc(&format!("QUERY_GOAL {}", sid))
        })?;
        parse_goal_data(&resp)
    }

    fn accept_oracle(&mut self, hole_id: usize) -> Result<BackendStepResult, String> {
        let sid = self.sid;
        let resp = with_lean_worker(self.worker_idx, |w| {
            w.rpc(&format!("ACCEPT_ORACLE {} {}", sid, hole_id))
        })?;
        parse_meta_and_reply(&resp)
    }

    fn accept_oracle_lemma(&mut self, lemma_id: usize, prop_str: &str) -> Result<BackendStepResult, String> {
        let sid = self.sid;
        let resp = with_lean_worker(self.worker_idx, |w| {
            w.rpc(&format!("ACCEPT_ORACLE_LEMMA {} {} {}", sid, lemma_id, prop_str))
        })?;
        parse_meta_and_reply(&resp)
    }

    fn export_proof(&mut self) -> Result<ExportedLeanProof, String> {
        let sid = self.sid;
        let resp = with_lean_worker(self.worker_idx, |w| {
            w.rpc(&format!("EXPORT_PROOF {}", sid))
        })?;
        let parts: Vec<&str> = resp.splitn(3, '\t').collect();
        if parts.len() != 3 || parts[0] != "PROOF" {
            return Err(format!("Lean EXPORT_PROOF failed: {}", resp));
        }
        let axioms = if parts[1].is_empty() {
            Vec::new()
        } else {
            parts[1].split(',').map(|s| s.to_string()).collect()
        };
        let lean_code = unescape_rpc_string(parts[2]);
        Ok(ExportedLeanProof { axioms, lean_code })
    }
}

fn unescape_rpc_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}
