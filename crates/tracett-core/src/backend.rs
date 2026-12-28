//! Pluggable kernel backend abstraction (`TrackA` native Rust vs. `Lean` 4 `MetaM` IPC).
//!
//! Uses TraceTT v11's canonical text format over a persistent line-oriented stdio
//! subprocess (`tracett-lean`) so zero extra Rust crates are required and all 3-zone
//! `BACK`/`BAN`/`WIT` logic and 256-token LL(2) masking remain unified in `tracett-core`.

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

/// Trait implemented by external/pluggable verification kernels (e.g., Lean 4 `MetaM`).
pub trait KernelBackend: Send + Sync + std::fmt::Debug {
    fn kind(&self) -> BackendKind;
    fn save_mark(&mut self, mark_id: usize) -> Result<(), String>;
    fn restore_mark(&mut self, mark_id: usize) -> Result<BackendStepMeta, String>;
    fn step_cmd_str(&mut self, cmd_str: &str) -> Result<BackendStepResult, String>;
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
        // Elan maps `leanprover/lean4:v4.37.1` -> `leanprover--lean4---v4.37.1`
        let mangled = tc.replace('/', "--").replace(':', "---");
        let candidate = toolchains_dir.join(&mangled);
        if candidate.exists() {
            return Some(candidate);
        }
    }
    // Fallback: pick first lean4 toolchain directory under ~/.elan/toolchains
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

static LEAN_WORKER: OnceLock<Mutex<Option<LeanWorker>>> = OnceLock::new();
static NEXT_LEAN_SID: AtomicUsize = AtomicUsize::new(1);

fn with_lean_worker<T, F>(f: F) -> Result<T, String>
where
    F: FnOnce(&mut LeanWorker) -> Result<T, String>,
{
    let lock = LEAN_WORKER.get_or_init(|| Mutex::new(None));
    let mut guard = lock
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

/// Persistent Lean 4 `MetaM` session backed by the shared warm `tracett-lean` worker process.
#[derive(Debug)]
pub struct LeanBackend {
    sid: usize,
}

impl LeanBackend {
    pub fn new() -> Result<Self, String> {
        let sid = NEXT_LEAN_SID.fetch_add(1, Ordering::Relaxed);
        let resp = with_lean_worker(|w| w.rpc(&format!("NEW {}", sid)))?;
        if resp != "OK" {
            return Err(format!("Lean NEW {} failed: {}", sid, resp));
        }
        Ok(Self { sid })
    }
}

impl Drop for LeanBackend {
    fn drop(&mut self) {
        let sid = self.sid;
        if let Some(lock) = LEAN_WORKER.get() {
            if let Ok(mut guard) = lock.lock() {
                if let Some(w) = guard.as_mut() {
                    if w.is_alive() {
                        let _ = w.rpc(&format!("DROP {}", sid));
                    }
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
        let resp = with_lean_worker(|w| w.rpc(&format!("SAVE {} {}", sid, mark_id)))?;
        if resp == "OK" {
            Ok(())
        } else {
            Err(format!("Lean SAVE {} {} failed: {}", sid, mark_id, resp))
        }
    }

    fn restore_mark(&mut self, mark_id: usize) -> Result<BackendStepMeta, String> {
        let sid = self.sid;
        let resp = with_lean_worker(|w| w.rpc(&format!("RESTORE {} {}", sid, mark_id)))?;
        let parsed = parse_meta_and_reply(&resp)?;
        Ok(parsed.meta)
    }

    fn step_cmd_str(&mut self, cmd_str: &str) -> Result<BackendStepResult, String> {
        let sid = self.sid;
        let resp = with_lean_worker(|w| w.rpc(&format!("STEP {} {}", sid, cmd_str)))?;
        parse_meta_and_reply(&resp)
    }
}
