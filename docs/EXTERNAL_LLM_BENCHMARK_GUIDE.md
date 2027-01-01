# TraceTT External LLM Benchmark Guide

> **What is this?** A self-contained guide for benchmarking locally hosted or API-served LLMs (e.g., **DeepSeek v4.1 Flash**, **Mistral Nemochonk Nano**, **Muse Glimmer 1.5**, **Qwen**, **Llama**) on **TraceTT** — an interactive formal verification environment backed by a Rust BitVec/Z3 superoptimizer (**Track A**) and a Lean 4 MetaM theorem prover (**Track B**).
>
> **How it works:** On every problem, [`experiments/run_external_llm_bench.py`](../experiments/run_external_llm_bench.py) drives your LLM in a strict **1-command-per-turn** loop against the live TraceTT kernel. The kernel verifies every command mechanically and replies with exact proof state, counterexamples (`WIT [...]`), or rollback tombstones (`BAN ...`). All scoring is 100% deterministic and formally verified (`QED` + strict `0`-axiom audit on all `89` pure Lean theorems).

---

## Quick Decision: Option A (Zero Setup) vs. Option B (Run Locally)

- **Option A — Easiest (0 setup on your machine):** Expose your LLM server over Tailscale / LAN / SSH tunnel (e.g., `ssh -R 8080:127.0.0.1:8080 ...`), and let the project owner run `experiments/run_external_llm_bench.py` (or the interactive Workbench's **External LLM API** mode) against your endpoint URL.
- **Option B — Run Everything Locally on Your Machine:** Follow Steps 1–4 below (~5–10 minutes one-time setup on Linux / WSL2 / macOS). TraceTT itself uses **0 GPU memory** (your LLM server owns the GPU; TraceTT only needs CPU Python + Rust + Z3 + Lean 4).

---

## Step 1: Install System Prerequisites (Linux / WSL2)

TraceTT's verifiers require **Rust** (Track-A kernel), **Z3** (Track-A SMT solver), and **Lean 4** (Track-B MetaM kernel).

```bash
# 1. Z3 SMT solver + basic build tools (Ubuntu / Debian / WSL2)
sudo apt-get update && sudo apt-get install -y z3 build-essential pkg-config curl git

# 2. Rust toolchain (rustup)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"

# 3. Lean 4 version manager (elan) — automatically reads `lean/lean-toolchain`
curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh -s -- -y
export PATH="$HOME/.elan/bin:$PATH"
```

---

## Step 2: Clone & Build TraceTT (~3–5 min)

```bash
git clone https://github.com/Sankyr/tracett/tree/main TraceTT
cd TraceTT

# 1. Create a lightweight CPU-only Python venv (Python >= 3.11)
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip maturin
# CPU-only PyTorch is only needed for package imports (no GPU memory used)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2. Build & install the Rust <-> Python kernel bindings (`tracett_core`)
maturin develop --release --manifest-path crates/tracett-py/Cargo.toml

# 3. Build the Lean 4 MetaM verification server (`lean/.lake/build/bin/tracett-lean`)
(cd lean && lake build)
```

### Sanity Check (~2 seconds)
Confirm both verification kernels respond cleanly before pointing an LLM at them:

```bash
.venv/bin/python -c '
import tracett_core
s_a = tracett_core.Session(backend="track_a")
s_b = tracett_core.Session(backend="lean")
print("Track A OK:", s_a.step_str("GOAL ?0 : Top"), "| Track B OK:", s_b.step_str("GOAL ?0 : Top"))
'
```

Expected output: `Track A OK: OK | Track B OK: OK`.

---

## Step 3: Start Your Local LLM Server & Discover Model IDs

The benchmark script and interactive Workbench work with **any OpenAI-compatible server** (`/v1/chat/completions`: `llama-server`, `vLLM`, `SGLang`, `LM Studio`, or Ollama's `/v1`) as well as **Ollama's native `/api/chat`**.

> [!TIP]
> **Recommended endpoint:** Use `--api openai` (e.g., `http://127.0.0.1:8080/v1` or `http://127.0.0.1:11434/v1`) unless you specifically want Ollama's native `"think": true/false` toggle. (When using `--api ollama`, the client also automatically retries without `"think"` if a model rejects it with HTTP 400.)

List the exact model IDs served by your endpoint:

```bash
.venv/bin/python experiments/run_external_llm_bench.py \
  --api auto \
  --base-url http://127.0.0.1:8080/v1 \
  --list-models
```

---

## Step 4: Run the Benchmark Suite

[`experiments/run_external_llm_bench.py`](../experiments/run_external_llm_bench.py) supports **resumable incremental checkpointing** (saves after every single problem, so `Ctrl+C` + re-running resumes cleanly), automatically strips `<think>...</think>`, `[THINK]...[/THINK]`, and `<thought>...</thought>` blocks, and covers 5 suites:

1. `spec9` — **9 Spec Worked Examples** (Track A + Track B pre-flight smoke, ~1–2 min)
2. `souper52` — **52 real LLVM InstCombine / Hacker's Delight BV targets** (Track A)
3. `lean105` — **105 Lean 4 theorems** across `Prop`, `Bool`, `Int`, `List`, `Nat`, `StateSpace.Inv`, `miniF2F.Algebra` (Track B, strict `0`-axiom audit on all `89` pure theorems)
4. `ablation40` — **Matched `3-Zone` vs. `Flat-CoT` ablation** (`20` Lean + `20` Souper, tests whether TraceTT's mechanical rollback truncation helps your model vs. raw chronological chat history)
5. `souper520_hard60` *(optional bonus)* — **60 stratified hard LLVM/Souper targets** (`20` each of `cost_ge3_bithacks_ite`, `c_let_dag_sharing`, `cross_width_zext_sext_trunc`)

### 1. Pre-Flight Smoke (`spec9`)
Always start here (~1–2 min) to verify the model formats commands cleanly:

```bash
.venv/bin/python experiments/run_external_llm_bench.py \
  --api openai \
  --base-url http://127.0.0.1:8080/v1 \
  --model "<MODEL_ID>" \
  --suites spec9 \
  --max-tokens 256 \
  --out results_smoke.json
```

> [!WARNING]
> **If the model is a reasoning / thinking model** (outputs `<think>...</think>`, `[THINK]...[/THINK]`, or `reasoning_content` by default):
> - Pass `--think --max-tokens 2048` (or `4096`)! With `--max-tokens 256`, thinking models burn their token budget inside reasoning and emit empty commands (`INVALID_EMPTY_CMD`).
> - If you see `E_TERM=100%` or `INVALID_EMPTY_CMD` in the `spec9` output, raise `--max-tokens` first.

### 2. Full Recommended Run (per Model)
Run one model at a time (resumes automatically if interrupted):

```bash
# Example: DeepSeek v4.1 Flash
.venv/bin/python experiments/run_external_llm_bench.py \
  --api openai \
  --base-url http://127.0.0.1:8080/v1 \
  --model "<DEEPSEEK_MODEL_ID>" \
  --suites spec9,souper52,lean105,ablation40 \
  --max-tokens 256 \
  --out results_deepseek_v41_flash.json

# Example: Mistral Nemochonk Nano (use --think --max-tokens 2048 if it reasons by default)
.venv/bin/python experiments/run_external_llm_bench.py \
  --api openai \
  --base-url http://127.0.0.1:8080/v1 \
  --model "<MISTRAL_MODEL_ID>" \
  --suites spec9,souper52,lean105,ablation40 \
  --max-tokens 256 \
  --out results_mistral_nemochonk_nano.json

# Example: Muse Glimmer 1.5
.venv/bin/python experiments/run_external_llm_bench.py \
  --api openai \
  --base-url http://127.0.0.1:8080/v1 \
  --model "<MUSE_MODEL_ID>" \
  --suites spec9,souper52,lean105,ablation40 \
  --max-tokens 256 \
  --out results_muse_glimmer_15.json
```

*(If running on Ollama native with a thinking toggle, swap `--api openai --base-url http://127.0.0.1:8080/v1` for `--api ollama --base-url http://127.0.0.1:11434` and toggle `--think` on/off.)*

### 3. Optional Bonus Slice (`Souper 520` Hard Tiers, `n = 60`)
On whichever model looks strongest on `souper52`, add `--suites souper520_hard60` pointing to the same `--out` JSON file:

```bash
.venv/bin/python experiments/run_external_llm_bench.py \
  --api openai \
  --base-url http://127.0.0.1:8080/v1 \
  --model "<BEST_MODEL_ID>" \
  --suites souper520_hard60 \
  --max-tokens 256 \
  --out results_best_model.json
```

---

## Optional: Connecting External LLMs to the Interactive Workbench

You can also inspect and step through individual problems live with your external LLM in the browser UI — complete with live 3-Zone snapshots, `WIT` counterexample evaluation, and `BACK`/`BAN` truncation flashes:

### 1. Launch the Workbench
```bash
.venv/bin/python -m tracett_lm.workbench --host 127.0.0.1 --port 8765
```
Then open `http://127.0.0.1:8765` in your browser. *(If you previously loaded a local `.pt` checkpoint on GPU, click **Unload** first so your external LLM server has the full GPU VRAM.)*

### 2. Connect Your Endpoint & Auto-Populate Models
In the **🤖 Model Assistant** bar:
1. Switch the source toggle from **Local `.pt`** to **External LLM API**.
2. Choose your protocol and enter the server URL:
   - **OpenAI-compatible (`llama-server`, `vLLM`, `SGLang`, `LM Studio`, Ollama `/v1`):** select **API: Auto** or **OpenAI `/v1`** and enter e.g. `http://127.0.0.1:8080/v1` (or a remote Tailscale/SSH-tunneled URL) plus an optional API key.
   - **Ollama native:** select **Ollama** (auto-fills `http://127.0.0.1:11434`; if `ollama serve` reports `address already in use`, Ollama is already running as a background service).
3. Click **⟳ Fetch Models** — the Workbench queries `/v1/models` or `/api/tags` and auto-populates the model dropdown (you can also type a custom model ID manually in the adjacent box).

### 3. Configure & Run Step-by-Step
- **Memory mode:** Toggle **Memory: 3-Zone** (live truncated 3-Zone kernel snapshot) vs. **Memory: Flat CoT** (untruncated chronological chat history).
- **Thinking models:** Check **think** (automatically bumps `max_tok` from `256` to `2048` and renders returned `thinking` / `reasoning_content` right below the controls).
- **Run:** Pick any Track-A or Track-B problem from the **Problem** picker (e.g., `Spec Worked Examples`, `Souper BV Targets (52)`, or `Extended Transfer (105)`) and click:
  - **✨ Suggest Next Step** — previews the extracted command in the composer without stepping the kernel.
  - **▶ Step with Model** — sends 1 turn and executes the extracted command against the live kernel.
  - **⚡ Auto-Solve** — loops up to 16 turns until `QED` or termination (click **■ Stop** anytime).

> [!NOTE]
> External chat APIs run an **unmasked** 1-command-per-turn loop — features requiring direct access to TraceTT's 256-token logits/hidden states (`mask.rs` logit masking during decoding, next-token probability overlay, `ProcessValueHead` `V(s)`, and neural Test-Time Search) apply to **Local `.pt`** checkpoints only. Non-neural **Classical Solver** / **Uniform Mask Random Search** still work regardless.

---

## Step 5: What to Send Back & Reference Baselines

Send back the generated `results_*.json` file(s) along with:
1. Exact model quantization & runtime (e.g., `Q4_K_M` via `llama-server` / `vLLM` / `Ollama`),
2. GPU model & VRAM used,
3. Whether thinking mode was on or off.

### Reference Anchors (for Sanity-Checking Your Output)

| Suite | `Qwen3.5-4B` (local, nt) | `Qwen3.5-9B` (local, nt) | TraceTT `10.87M` Looped Flagship (Arm B) |
| :--- | :---: | :---: | :---: |
| **`souper_52_3zone`** | `1/52` (`1.9%`) | `4/52` (`7.7%`) | **`29–30/52` (`57.7%`)** |
| **`lean_105_3zone`** *(0-ax pure)* | `21/105` (`20.0%`) | `25/105` (`23.8%`) | **`80/105` (`76.2%`)** |
| **`ablation_lean_20` (3-Zone vs Flat)** | — | `7/20` (`35%`) vs `1/20` (`5%`) | — |
| **`souper520_hard_60`** *(3 hard tiers)* | — | — | `~32%` avg (`64%` bithacks, `20%` `c_let`, `0%` cross-width) |

---

## Troubleshooting

- **`tracett-lean exited unexpectedly` / Lean not found:** Make sure `~/.elan/bin` is on your `PATH` and you ran `(cd lean && lake build)` from the repo root.
- **`z3` errors on Track A:** Confirm `which z3` works (`sudo apt-get install z3` on Ubuntu/Debian or `brew install z3` on macOS).
- **HTTP 400 with Ollama:** Switch to `--api openai --base-url http://127.0.0.1:11434/v1` (or rely on the built-in retry-without-`think` fallback).
- **Lots of `INVALID_EMPTY_CMD` / `E_TERM=100%`:** The model is likely emitting reasoning tokens and hitting `--max-tokens 256` before writing the TraceTT command — re-run with `--think --max-tokens 2048` (or `4096`).
