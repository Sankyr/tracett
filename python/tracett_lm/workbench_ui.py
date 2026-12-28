"""Self-contained HTML/CSS/JS UI for the TraceTT Language Workbench (zero CDN dependencies)."""

from __future__ import annotations

_HTML = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>TraceTT v11 — Interactive Language Workbench</title>
  <style>
    :root, [data-theme="dark"] {
      --background: #0b0f17;
      --foreground: #e6edf7;
      --card: #121826;
      --content: #0e1420;
      --border: #243047;
      --card-border: #1c2638;
      --primary: #6366f1;
      --primary-hover: #7c7ff6;
      --primary-foreground: #ffffff;
      --secondary: #1e293b;
      --secondary-foreground: #cbd5e1;
      --muted-foreground: #8b9bb4;
      --code-foreground: #c7d9f8;
      --success: #34d399;
      --warning: #fbbf24;
      --error: #f87171;
      --accent-soft: rgba(99, 102, 241, 0.14);
    }
    [data-theme="light"] {
      --background: #f4f6fb;
      --foreground: #0f172a;
      --card: #ffffff;
      --content: #f8fafc;
      --border: #cbd5e1;
      --card-border: #e2e8f0;
      --primary: #4f46e5;
      --primary-hover: #4338ca;
      --primary-foreground: #ffffff;
      --secondary: #e2e8f0;
      --secondary-foreground: #1e293b;
      --muted-foreground: #64748b;
      --code-foreground: #1e293b;
      --success: #059669;
      --warning: #d97706;
      --error: #dc2626;
      --accent-soft: rgba(79, 70, 229, 0.10);
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 0;
      background: var(--background);
      color: var(--foreground);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      font-size: 13px;
      line-height: 1.45;
      -webkit-font-smoothing: antialiased;
    }
    code, pre, .mono {
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    }
    .container {
      max-width: 1400px;
      margin: 0 auto;
      padding: 14px 18px 28px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
    }
    .card-hdr {
      padding: 9px 14px;
      background: var(--content);
      border-bottom: 1px solid var(--card-border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
    }
    .card-body { padding: 12px 14px; }
    .row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .between { justify-content: space-between; }
    .muted { color: var(--muted-foreground); }
    .text-xs { font-size: 12px; }
    .text-2xs { font-size: 11px; }
    .fw-600 { font-weight: 600; }
    .fw-700 { font-weight: 700; }

    .badge {
      display: inline-flex;
      align-items: center;
      padding: 2px 8px;
      border-radius: 6px;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.02em;
    }
    .badge-primary { background: var(--primary); color: var(--primary-foreground); }
    .badge-lean { background: rgba(52, 211, 153, 0.16); border: 1px solid var(--success); color: var(--success); }
    .badge-rust { background: var(--accent-soft); border: 1px solid var(--primary); color: var(--primary); }
    .badge-sec { background: var(--secondary); color: var(--secondary-foreground); }
    .badge-ok { border: 1px solid var(--success); color: var(--success); background: rgba(52, 211, 153, 0.14); }
    .badge-err { border: 1px solid var(--error); color: var(--error); background: transparent; }
    .badge-pri-out { border: 1px solid var(--primary); color: var(--primary); background: transparent; }
    .warn-banner {
      display: none;
      margin-top: 8px;
      padding: 6px 10px;
      border-radius: 7px;
      border: 1px solid var(--warning);
      background: rgba(251, 191, 36, 0.10);
      color: var(--warning);
      font-size: 11px;
    }
    .pill {
      padding: 2px 10px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--content);
      font-size: 11px;
      font-weight: 600;
    }

    button, select, input[type="text"], textarea {
      font: inherit;
      color: var(--foreground);
      background: var(--content);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 5px 10px;
      outline: none;
      transition: border-color 0.15s ease, background 0.15s ease, opacity 0.15s ease;
    }
    select:focus, input[type="text"]:focus, textarea:focus { border-color: var(--primary); }
    button { cursor: pointer; font-weight: 500; font-size: 12px; }
    button:hover:not(:disabled) { border-color: var(--primary); }
    button:disabled { opacity: 0.42; cursor: not-allowed; }
    .btn-primary {
      background: var(--primary);
      border-color: var(--primary);
      color: var(--primary-foreground);
      font-weight: 600;
    }
    .btn-primary:hover:not(:disabled) { background: var(--primary-hover); }
    .btn-danger { border-color: var(--error); color: var(--error); }
    .btn-success { border-color: var(--success); color: var(--success); }
    .btn-sm { padding: 3px 8px; font-size: 11px; border-radius: 6px; }

    .seg-group {
      display: inline-flex;
      background: var(--content);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 2px;
      gap: 2px;
    }
    .seg-btn {
      border: none;
      background: transparent;
      color: var(--muted-foreground);
      padding: 4px 10px;
      border-radius: 6px;
      font-size: 11px;
      font-weight: 600;
    }
    .seg-btn.active {
      background: var(--primary);
      color: var(--primary-foreground);
    }

    .grid-main {
      display: grid;
      grid-template-columns: 7fr 5fr;
      gap: 14px;
      align-items: start;
    }
    @media (max-width: 1024px) {
      .grid-main { grid-template-columns: 1fr; }
    }
    .col-stack { display: flex; flex-direction: column; gap: 12px; min-width: 0; }

    .entry-box {
      padding: 9px 11px;
      border-radius: 8px;
      background: var(--content);
      border: 1px solid var(--card-border);
      overflow-x: auto;
    }
    .entry-box + .entry-box { margin-top: 8px; }
    .entry-ban { border-color: var(--error); }
    .code-line {
      color: var(--code-foreground);
      word-break: break-word;
      font-size: 12px;
    }
    .human-line {
      color: var(--muted-foreground);
      margin-top: 4px;
      padding-left: 8px;
      border-left: 2px solid var(--border);
      font-size: 12px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    .reply-row {
      margin-top: 6px;
      padding-top: 6px;
      border-top: 1px solid var(--card-border);
      display: flex;
      align-items: baseline;
      gap: 8px;
      flex-wrap: wrap;
    }
    .ok-txt { color: var(--success); }
    .fail-txt { color: var(--error); }
    .warn-txt { color: var(--warning); }

    .zone-flash { animation: flashBorder 0.65s ease-out; }
    @keyframes flashBorder {
      0% { box-shadow: 0 0 0 3px var(--warning); }
      100% { box-shadow: 0 0 0 0 transparent; }
    }
    .ban-pop { animation: popIn 0.35s ease-out; }
    @keyframes popIn {
      0% { transform: scale(0.96); opacity: 0.3; }
      100% { transform: scale(1); opacity: 1; }
    }

    .wit-grid {
      margin-top: 8px;
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }
    .wit-cell {
      padding: 7px 9px;
      border-radius: 7px;
      background: var(--card);
      border: 1px solid var(--card-border);
    }

    .palette-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(290px, 1fr));
      gap: 10px;
    }
    .pal-group {
      padding: 9px 10px;
      border-radius: 8px;
      background: var(--content);
      border: 1px solid var(--card-border);
      display: flex;
      flex-direction: column;
      gap: 7px;
    }
    .pal-chips { display: flex; flex-wrap: wrap; gap: 4px; }
    .tok-chip {
      padding: 2px 7px;
      border-radius: 5px;
      font-size: 11px;
      border: 1px solid var(--card-border);
      background: transparent;
      color: var(--muted-foreground);
      opacity: 0.28;
      cursor: not-allowed;
      transition: transform 0.08s ease, opacity 0.12s ease, border-color 0.12s ease;
    }
    .tok-chip.legal {
      opacity: 1;
      cursor: pointer;
      background: var(--card);
      color: var(--foreground);
      border-color: var(--primary);
      font-weight: 600;
      box-shadow: 0 0 0 1px var(--accent-soft);
    }
    .tok-chip.legal:hover { transform: translateY(-1px); background: var(--accent-soft); }

    .divider { border-top: 1px solid var(--card-border); margin: 10px 0; }
    .banner {
      padding: 8px 12px;
      border-radius: 8px;
      background: var(--content);
      border: 1px solid var(--card-border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
    }
    .modal-backdrop {
      position: fixed; inset: 0; background: rgba(0,0,0,0.65);
      display: none; align-items: center; justify-content: center; z-index: 50; padding: 16px;
    }
    .modal-backdrop.open { display: flex; }
    .modal {
      width: 100%; max-width: 680px; background: var(--card);
      border: 1px solid var(--border); border-radius: 12px; overflow: hidden;
    }
    .check-lbl { display: inline-flex; align-items: center; gap: 5px; font-size: 12px; cursor: pointer; }
    .err-toast {
      display: none;
      padding: 8px 12px;
      border-radius: 8px;
      border: 1px solid var(--error);
      background: rgba(248, 113, 113, 0.12);
      color: var(--error);
      font-size: 12px;
    }
  </style>
</head>
<body>
  <div class="container">

    <!-- Error Toast -->
    <div id="err-toast" class="err-toast"></div>

    <!-- TOP HEADER: Title, Problem Picker, View Modes, & Session Status -->
    <header class="card">
      <div class="card-body" style="display:flex; flex-direction:column; gap:10px;">
        <div class="row between">
          <div class="row">
            <span class="badge badge-primary mono">TraceTT v11</span>
            <span id="hdr-backend-badge" class="badge badge-rust mono" title="Active verification kernel">Rust Track-A</span>
            <span class="fw-700" style="font-size:15px;">Interactive Language Workbench</span>
            <span id="hdr-problem-title" class="muted text-xs">Loading…</span>
          </div>
          <div class="row">
            <div class="seg-group" role="group" aria-label="View mode">
              <button id="mode-both" class="seg-btn active">Split</button>
              <button id="mode-raw" class="seg-btn">Raw v11</button>
              <button id="mode-bytes" class="seg-btn">Wire u8</button>
            </div>
            <button id="btn-theme" class="btn-sm" title="Toggle dark/light theme">☀ / ☾</button>
          </div>
        </div>

        <!-- Problem Picker Row -->
        <div class="row between" style="padding-top:9px; border-top:1px solid var(--card-border);">
          <div class="row">
            <label class="text-xs muted fw-600">Problem:</label>
            <select id="sel-source" style="min-width:165px;">
              <option value="spec">Spec Worked Examples (9)</option>
              <option value="sft_v1">Track A: Frozen ID Eval (sft_v1)</option>
              <option value="sft_v2_ood">Track A: Frozen OOD Eval (sft_v2)</option>
              <option value="track_b_id">Track B (Lean 4): Frozen ID Eval (500)</option>
              <option value="track_b_ood">Track B (Lean 4): Frozen OOD Eval (180)</option>
              <option value="lean_init_30">Track B (Lean 4): Init.Core / Init.Data (30)</option>
            </select>
            <select id="sel-family" style="display:none; min-width:160px;"></select>
            <select id="sel-problem" style="min-width:250px; max-width:360px;"></select>
            <select id="sel-backend" title="Active kernel backend (auto-selected by preset; overrideable)">
              <option value="track_a">Track A (Rust)</option>
              <option value="lean">Track B (Lean 4)</option>
            </select>
            <button id="btn-random" title="Pick a random problem matching active source/family">🎲 Random</button>
            <button id="btn-custom">✎ Custom Setup</button>
            <button id="btn-reset">↺ Reset</button>
          </div>

          <div class="row mono text-xs muted">
            <span>Turns: <strong id="turn-num" style="color:var(--foreground);">0</strong></span>
            <span>Snapshot: <strong id="snap-toks" style="color:var(--foreground);">0</strong> tok</span>
            <span>Axioms: <strong id="axiom-cnt" style="color:var(--foreground);">0</strong></span>
            <span id="status-badge" class="pill">OPEN</span>
          </div>
        </div>

        <!-- Walkthrough / Narration Strip -->
        <div id="narration-bar" class="banner text-xs">
          <div id="narration-left" style="flex:1; min-width:200px;"></div>
          <div id="hint-actions" class="row" style="display:none;">
            <button id="btn-fill-hint" class="btn-sm">Fill Next Hint</button>
            <button id="btn-run-hint" class="btn-sm btn-primary">Run Next Hint →</button>
          </div>
        </div>
      </div>
    </header>

    <!-- MODEL ASSISTANT CONTROL BAR -->
    <section class="card">
      <div class="card-hdr">
        <div class="row">
          <span class="fw-600 text-xs">🤖 Model Assistant</span>
          <span id="model-tags" class="row"></span>
        </div>
        <span id="model-status" class="mono text-2xs muted">No checkpoint loaded</span>
      </div>
      <div class="card-body">
        <div class="row between">
          <div class="row">
            <select id="sel-ckpt" style="min-width:265px;"></select>
            <select id="sel-device" title="Inference device">
              <option value="cpu" selected>CPU</option>
              <option value="cuda" id="opt-cuda">GPU (CUDA)</option>
            </select>
            <label class="check-lbl" title="Strip WIT [...] clauses from prompt">
              <input type="checkbox" id="chk-strip-wit" /> strip_wit
            </label>
            <label class="check-lbl" title="Use flat chronological CoT prompt">
              <input type="checkbox" id="chk-flat-cot" /> flat_cot
            </label>
            <label class="row text-xs muted" style="gap:5px;">
              <span>T=<strong id="temp-val" class="mono" style="color:var(--foreground);">0.00</strong></span>
              <input type="range" id="rng-temp" min="0" max="1.4" step="0.05" value="0" style="width:92px;" />
            </label>
          </div>

          <div class="row">
            <button id="btn-suggest">✨ Suggest Next Step</button>
            <button id="btn-model-step" class="btn-primary">▶ Step with Model</button>
            <button id="btn-autosolve" class="btn-success">⚡ Auto-Solve</button>
            <button id="btn-stop-auto" class="btn-danger" style="display:none;">■ Stop</button>
            <button id="btn-unload" class="btn-sm muted" title="Unload checkpoint and free VRAM">Unload</button>
          </div>
        </div>
        <div class="row between" style="margin-top:9px; padding-top:9px; border-top:1px solid var(--card-border);">
          <div class="row">
            <span class="text-xs muted fw-600">Search:</span>
            <select id="sel-search-strategy" style="min-width:230px;" title="Test-time compute search strategy (Phase 6.2)">
              <option value="bfs_tree" selected>Arm C: BFS-Tree (Verifier-Pruned)</option>
              <option value="best_of_n">Arm A: Best-of-N (Parallel)</option>
              <option value="ban_escalation">Arm B: BAN Escalation</option>
            </select>
            <select id="sel-search-budget" title="Maximum verifier kernel steps">
              <option value="16">Budget: 16 steps</option>
              <option value="64" selected>Budget: 64 steps</option>
              <option value="256">Budget: 256 steps</option>
            </select>
            <select id="sel-search-wit" title="WIT witness retention policy during search">
              <option value="latest_1" selected>WIT: latest_1</option>
              <option value="all">WIT: all</option>
              <option value="none">WIT: none</option>
            </select>
            <button id="btn-run-search" class="btn-primary" title="Run multi-step search and replay winning proof into the live session">🔍 Run Search</button>
          </div>
          <div id="search-result-bar" class="row mono text-2xs muted" style="display:none;"></div>
        </div>
        <div id="model-backend-warn" class="warn-banner">
          ⚠ Active session uses <strong>Track B (Lean 4 MetaM)</strong>, but the selected checkpoint was trained on <strong>Track A (Rust BV synthesis)</strong>. Logit masking still enforces Track-B grammar, though predictions will reflect Track-A priors.
        </div>
      </div>
    </section>

    <!-- MAIN 2-COLUMN WORKBENCH GRID -->
    <div class="grid-main">

      <!-- LEFT COLUMN (7 cols): 3-Zone Transactional Memory -->
      <section class="col-stack">
        <!-- ZONE 1 -->
        <div class="card">
          <div class="card-hdr">
            <div class="row">
              <span class="badge badge-sec mono">ZONE 1</span>
              <span class="fw-600 text-xs">Problem Spec</span>
              <span class="muted text-2xs">(Pinned · Immutable)</span>
            </div>
            <span class="mono text-2xs muted">&lt;BOS&gt; …</span>
          </div>
          <div id="zone1-body" class="card-body"></div>
        </div>

        <!-- ZONE 2 -->
        <div id="zone2-card" class="card">
          <div class="card-hdr">
            <div class="row">
              <span class="badge badge-err mono">ZONE 2</span>
              <span class="fw-600 text-xs">BAN Graveyard &amp; Proved Lemmas</span>
              <span class="muted text-2xs">(Append-only across BACK)</span>
            </div>
            <span class="mono text-2xs muted">&lt;Z2&gt;</span>
          </div>
          <div id="zone2-body" class="card-body"></div>
        </div>

        <!-- ZONE 3 -->
        <div id="zone3-card" class="card">
          <div class="card-hdr">
            <div class="row">
              <span class="badge badge-pri-out mono">ZONE 3</span>
              <span class="fw-600 text-xs">Active Branch Stack</span>
              <span class="muted text-2xs">(Truncated on BACK!)</span>
            </div>
            <span class="mono text-2xs muted">&lt;Z3&gt;</span>
          </div>
          <div id="zone3-body" class="card-body"></div>
        </div>
      </section>

      <!-- RIGHT COLUMN (5 cols): Proof Tree + Scope Decoder + Oracle Inspector -->
      <aside class="col-stack">
        <div class="card">
          <div class="card-hdr">
            <span class="fw-600 text-xs">Proof Tree &amp; Active Focus</span>
            <span class="mono text-2xs muted">DFS pre-order</span>
          </div>
          <div id="proof-tree" class="card-body"></div>
        </div>

        <div class="card">
          <div class="card-hdr">
            <span class="fw-600 text-xs">Live Scope &amp; Sigil Decoder</span>
            <span class="mono text-2xs muted">L / @ / ? / ^ / $</span>
          </div>
          <div id="scope-table" class="card-body"></div>
        </div>

        <div class="card">
          <div class="card-hdr">
            <span class="fw-600 text-xs">Kernel &amp; Oracle Inspector</span>
            <span id="oracle-hdr-sub" class="mono text-2xs muted">EVAL · O_FUZZ · O_SMT</span>
          </div>
          <div id="oracle-panel" class="card-body"></div>
        </div>
      </aside>
    </div>

    <!-- BOTTOM PANEL: Free-Text Command Composer + Live 252-Token LL(2) Logit-Mask Palette -->
    <section class="card">
      <div class="card-hdr">
        <div class="row">
          <span class="fw-600 text-xs">LL(2) + Scope Logit-Mask Composer</span>
          <span class="muted text-2xs">Type TraceTT v11 directly or click glowing legal tokens driven live by <code class="mono">session.logit_mask()</code></span>
        </div>
        <div class="row">
          <label class="check-lbl text-xs muted">
            <input type="checkbox" id="chk-legal-only" /> Legal tokens only
          </label>
          <button id="comp-undo" class="btn-sm">⌫ Undo Token</button>
          <button id="comp-clear" class="btn-sm muted">Clear</button>
          <button id="comp-exec" class="btn-sm btn-primary">↵ Execute Command</button>
        </div>
      </div>
      <div class="card-body" style="display:flex; flex-direction:column; gap:10px;">
        <div class="row" style="align-items:stretch;">
          <input id="comp-input" type="text" class="mono" style="flex:1; min-width:260px;"
                 placeholder="Type a TraceTT command (e.g. STEP @0 : ... , TRY ?0 := ... , CALL ?1 := O_SMT, BACK @0, QED) or click tokens below…" />
          <span id="comp-mask-count" class="pill mono" style="display:inline-flex; align-items:center;">0 legal / 252</span>
        </div>
        <div id="comp-preview" class="human-line" style="display:none; margin-top:0;"></div>
        <div id="comp-palette" class="palette-grid"></div>
      </div>
    </section>

  </div>

  <!-- Custom Problem Modal -->
  <div id="custom-modal" class="modal-backdrop">
    <div class="modal">
      <div class="card-hdr">
        <span class="fw-600 text-xs">Custom Problem Setup (LEARN / GOAL commands, one per line)</span>
        <button id="btn-custom-close" class="btn-sm">✕</button>
      </div>
      <div class="card-body" style="display:flex; flex-direction:column; gap:10px;">
        <div class="row between">
          <div class="row">
            <label class="text-xs muted fw-600">Backend:</label>
            <select id="custom-backend">
              <option value="track_a">Track A (Rust Kernel)</option>
              <option value="lean">Track B (Lean 4 MetaM)</option>
            </select>
          </div>
          <div class="row">
            <button id="btn-tpl-track-a" class="btn-sm">Track-A BV8 Template</button>
            <button id="btn-tpl-track-b" class="btn-sm">Track-B Lean 4 Template</button>
          </div>
        </div>
        <textarea id="custom-textarea" rows="5" class="mono" style="width:100%; resize:vertical;">LEARN L0 : (-> BV8 BV8) := (lam BV8 (add (add ^0 (bv BV8 N5)) (bv BV8 N3)))
GOAL ?0 : (sig (Code BV8 BV8) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N2)))</textarea>
        <div class="row between">
          <span id="custom-hint" class="text-2xs muted">Commands are verified immediately by the selected kernel backend.</span>
          <div class="row">
            <button id="btn-custom-cancel">Cancel</button>
            <button id="btn-custom-load" class="btn-primary">Load into Kernel</button>
          </div>
        </div>
      </div>
    </div>
  </div>

  <script>
    let CATALOG = null;
    let STATE = null;
    let VIEW_MODE = "both"; // "both" | "raw" | "bytes"
    let COMP_TOKENS = [];
    let LEGAL_SET = new Set();
    let AUTO_STOP = false;
    let BUSY = false;

    const $ = (id) => document.getElementById(id);

    function esc(s) {
      return String(s ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function showError(msg) {
      const el = $("err-toast");
      if (!msg) { el.style.display = "none"; return; }
      el.textContent = "Error: " + msg;
      el.style.display = "block";
      setTimeout(() => { if (el.textContent.includes(msg)) el.style.display = "none"; }, 7000);
    }

    async function api(url, method = "GET", body = null) {
      const opts = { method, headers: {} };
      if (body !== null) {
        opts.headers["Content-Type"] = "application/json";
        opts.body = JSON.stringify(body);
      }
      const res = await fetch(url, opts);
      const data = await res.json();
      if (!res.ok || data.error) {
        throw new Error(data.error || `HTTP ${res.status}`);
      }
      return data;
    }

    function formatBytes(arr) {
      if (!arr || !arr.length) return "[]";
      if (arr.length <= 28) return "[" + arr.join(", ") + "]";
      return "[" + arr.slice(0, 24).join(", ") + ", … (" + arr.length + " bytes)]";
    }

    function renderCodeBlock(item) {
      if (VIEW_MODE === "bytes") {
        return `<div class="code-line mono">${esc(formatBytes(item.bytes))}</div>`;
      }
      if (VIEW_MODE === "raw") {
        return `<div class="code-line mono">${esc(item.cmd)}</div>`;
      }
      return `
        <div class="code-line mono">${esc(item.cmd)}</div>
        ${item.human ? `<div class="human-line">${esc(item.human)}</div>` : ""}
      `;
    }

    function setBusy(flag) {
      BUSY = flag;
      ["btn-suggest", "btn-model-step", "btn-autosolve", "btn-run-search", "comp-exec", "btn-run-hint", "btn-reset", "btn-random"].forEach(id => {
        const el = $(id);
        if (el) el.disabled = flag;
      });
    }

    function renderState() {
      if (!STATE) return;
      const s = STATE;
      const isLean = s.backend === "lean";
      const hdrBadge = $("hdr-backend-badge");
      hdrBadge.textContent = isLean ? "Lean 4 MetaM" : "Rust Track-A";
      hdrBadge.className = "badge mono " + (isLean ? "badge-lean" : "badge-rust");
      if ($("sel-backend").value !== s.backend) {
        $("sel-backend").value = s.backend;
      }
      $("oracle-hdr-sub").textContent = isLean ? "Lean 4 MetaM · decide · O_SMT" : "EVAL · O_FUZZ · O_SMT";
      $("comp-input").placeholder = isLean
        ? "Type a Track-B command (e.g. INTRO, IND $0, UNFOLD L0, RW $2, TRY ?2 := refl, CALL ?4 := O_SMT, BACK ?1, QED) or click tokens below…"
        : "Type a TraceTT command (e.g. STEP @0 : ... , TRY ?0 := ... , CALL ?1 := O_SMT, BACK @0, QED) or click tokens below…";
      updateModelBackendWarning();

      $("hdr-problem-title").textContent = s.problem.title || "";
      $("turn-num").textContent = s.turn;
      $("snap-toks").textContent = s.snapshot.total_tokens;
      $("axiom-cnt").textContent = s.tracked_axiom_count;

      const badge = $("status-badge");
      let stText = "OPEN";
      let stColor = "var(--foreground)";
      let stBorder = "var(--border)";
      if (s.succeeded) {
        stText = "QED VERIFIED ✓";
        stColor = "var(--success)";
        stBorder = "var(--success)";
      } else if (s.terminated) {
        stText = "TERMINATED";
        stColor = "var(--error)";
        stBorder = "var(--error)";
      } else if (s.last_event && s.last_event.flash_z3) {
        stText = s.focus !== null ? `BACK → FOCUS ?${s.focus}` : "ROLLED BACK";
        stColor = "var(--warning)";
        stBorder = "var(--warning)";
      } else if (s.last_event && s.last_event.kind === "fail") {
        stText = s.focus !== null ? `FAIL (?${s.focus})` : "FAIL";
        stColor = "var(--error)";
        stBorder = "var(--error)";
      } else if (s.focus !== null) {
        stText = `FOCUS (?${s.focus})`;
        stColor = "var(--primary)";
        stBorder = "var(--primary)";
      } else {
        stText = "READY FOR QED";
        stColor = "var(--success)";
        stBorder = "var(--success)";
      }
      badge.textContent = stText;
      badge.style.color = stColor;
      badge.style.borderColor = stBorder;

      // Narration & Walkthrough Hint Strip
      const narLeft = $("narration-left");
      const hintActions = $("hint-actions");
      if (s.next_hint && !s.succeeded) {
        narLeft.innerHTML = `<span class="badge badge-sec mono" style="margin-right:6px;">HINT ${s.next_hint.index + 1}/${s.next_hint.total}</span><span>${esc(s.next_hint.hint)}</span>`;
        hintActions.style.display = "flex";
      } else {
        narLeft.innerHTML = `<span class="muted">${esc(s.problem.description || "")}</span>`;
        hintActions.style.display = "none";
      }

      // Zone 1
      const z1 = s.snapshot.zone1 || [];
      $("zone1-body").innerHTML = z1.length
        ? z1.map(item => `<div class="entry-box">${renderCodeBlock(item)}</div>`).join("")
        : `<div class="muted text-xs" style="font-style:italic;">No Zone 1 setup commands loaded.</div>`;

      // Zone 2
      const z2 = s.snapshot.zone2 || [];
      const popZ2 = Boolean(s.last_event && s.last_event.pop_z2);
      $("zone2-body").innerHTML = z2.length
        ? z2.map((item, idx) => `
            <div class="entry-box ${item.kind === "ban" ? "entry-ban" : ""} ${popZ2 && idx === z2.length - 1 ? "ban-pop" : ""}">
              ${renderCodeBlock(item)}
            </div>
          `).join("")
        : `<div class="muted text-xs" style="font-style:italic;">Empty — no BAN tombstones or mid-branch lemmas yet.</div>`;

      // Zone 3
      const z3Card = $("zone3-card");
      z3Card.classList.remove("zone-flash");
      if (s.last_event && s.last_event.flash_z3) {
        void z3Card.offsetWidth;
        z3Card.classList.add("zone-flash");
      }
      const z3 = s.snapshot.zone3 || [];
      if (!z3.length) {
        $("zone3-body").innerHTML = `<div class="muted text-xs" style="font-style:italic;">${
          s.last_event && s.last_event.flash_z3
            ? "⚡ Truncated cleanly by BACK! Failed attempts removed from Zone 3."
            : "Empty — waiting for your first command (or click Suggest / Step with Model)."
        }</div>`;
      } else {
        $("zone3-body").innerHTML = z3.map((item, i) => `
          <div class="entry-box ${item.kind === "ban" ? "entry-ban" : ""}">
            <div class="row between" style="align-items:flex-start; flex-wrap:nowrap;">
              <div style="flex:1; min-width:0;">${renderCodeBlock(item)}</div>
              <span class="mono text-2xs muted">#${i + 1}</span>
            </div>
            ${item.reply ? `
              <div class="reply-row">
                <span class="text-2xs muted">Kernel →</span>
                <span class="mono text-xs fw-600 ${item.reply_kind === "fail" ? "fail-txt" : item.reply_kind === "ban" ? "warn-txt" : "ok-txt"}">${
                  VIEW_MODE === "bytes" ? esc(formatBytes(item.reply_bytes)) : esc(item.reply)
                }</span>
                ${VIEW_MODE === "both" && item.reply_human && item.reply_human !== item.reply
                  ? `<span class="text-2xs muted">(${esc(item.reply_human)})</span>` : ""}
              </div>
            ` : ""}
          </div>
        `).join("");
      }

      // Proof Tree
      const holes = s.holes || [];
      $("proof-tree").innerHTML = holes.length
        ? holes.map(h => `
            <div class="entry-box" style="border-color:${h.focus ? "var(--primary)" : "var(--card-border)"}; opacity:${h.focus ? 1 : 0.85};">
              <div class="row between" style="margin-bottom:4px;">
                <div class="row">
                  <span class="mono fw-700">${esc(h.id)}</span>
                  ${h.focus ? `<span class="badge badge-primary">FOCUS</span>` : ""}
                </div>
                <span class="mono text-2xs fw-700 ${h.status === "solved" ? "ok-txt" : "warn-txt"}">${esc(h.status.toUpperCase())}</span>
              </div>
              <div class="code-line mono">${esc(h.goal)}</div>
              <div class="human-line">${esc(h.human)}</div>
            </div>
          `).join("")
        : `<div class="muted text-xs">No open goals.</div>`;

      // Scope & Sigil Decoder
      const scope = s.scope || [];
      $("scope-table").innerHTML = scope.length
        ? scope.map(sc => `
            <div class="entry-box" style="display:flex; justify-content:space-between; gap:10px; align-items:flex-start;">
              <div class="row" style="flex-shrink:0;">
                <span class="badge badge-sec mono">${esc(sc.sigil)}</span>
                <span class="text-2xs muted">${esc(sc.kind)}</span>
              </div>
              <div style="text-align:right; min-width:0;">
                <div class="mono text-2xs" style="color:var(--code-foreground); word-break:break-word;">${esc(sc.type)}</div>
                <div class="text-2xs muted">${esc(sc.desc)}</div>
              </div>
            </div>
          `).join("")
        : `<div class="muted text-xs">Empty scope.</div>`;

      // Kernel & Oracle Inspector (with live WIT evaluator!)
      const ev = s.last_event || {};
      const bColor = ev.kind === "ok" ? "var(--success)" : ev.kind === "fail" ? "var(--error)" : ev.kind === "warn" ? "var(--warning)" : "var(--card-border)";
      let witHtml = "";
      if (ev.wit_eval) {
        const w = ev.wit_eval;
        witHtml = `
          <div class="wit-grid">
            <div class="wit-cell">
              <div class="text-2xs muted">Counterexample Input (${esc(w.wit_var)})</div>
              <div class="mono text-xs fw-600" style="color:var(--warning); margin-top:2px;">${esc(w.wit_human)}</div>
              <div class="mono text-2xs muted">${esc(w.wit_raw)}</div>
            </div>
            <div class="wit-cell">
              <div class="text-2xs muted">Spec L0(${esc(w.wit_var)}) vs. run(${esc(w.cand_slot)})</div>
              <div class="mono text-xs" style="margin-top:2px;">
                <span class="ok-txt">L0 = ${esc(w.spec_human ?? "—")}</span>
                ${w.cand_human !== null ? `<br/><span class="${w.mismatch ? "fail-txt" : "ok-txt"}">run(${esc(w.cand_slot)}) = ${esc(w.cand_human)}</span>` : ""}
              </div>
            </div>
          </div>
        `;
      }
      $("oracle-panel").innerHTML = `
        <div class="entry-box" style="border-color:${bColor};">
          <div class="fw-600 text-xs" style="color:${ev.kind === "init" ? "var(--foreground)" : bColor}; margin-bottom:4px;">${esc(ev.title || "Ready")}</div>
          <div class="text-xs muted" style="word-break:break-word;">${esc(ev.detail || "")}</div>
          ${ev.reply && ev.reply !== ev.detail ? `<div class="mono text-2xs" style="margin-top:6px; color:var(--code-foreground); word-break:break-word;">${esc(ev.reply)}</div>` : ""}
          ${witHtml}
        </div>
      `;

      // Loaded model status
      if (s.loaded_model && s.loaded_model.name) {
        $("model-status").textContent = `Loaded: ${s.loaded_model.name} on ${s.loaded_model.device.toUpperCase()}`;
      } else {
        $("model-status").textContent = "No checkpoint loaded (loads lazily on first suggest/step)";
      }
    }

    // =========================================================================
    // Live 252-Token LL(2) Logit-Mask Palette & Composer
    // =========================================================================
    async function refreshMaskFromTokens(toks) {
      try {
        const res = await api("/api/session/mask", "POST", { tokens: toks });
        COMP_TOKENS = res.prefix_tokens;
        LEGAL_SET = new Set(res.legal_ids);
        $("comp-input").value = res.prefix_text;
        $("comp-mask-count").textContent = `${res.legal_count} legal / 252`;
        renderPalette();
        await refreshPreview(res.prefix_text);
      } catch (e) {
        showError(e.message);
      }
    }

    async function refreshMaskFromText(text) {
      try {
        const res = await api("/api/session/mask", "POST", { text });
        if (res.lex_error) {
          LEGAL_SET = new Set();
          $("comp-mask-count").textContent = `lexing… (${res.lex_error})`;
          renderPalette();
          return;
        }
        COMP_TOKENS = res.prefix_tokens;
        LEGAL_SET = new Set(res.legal_ids);
        $("comp-mask-count").textContent = `${res.legal_count} legal / 252`;
        renderPalette();
        await refreshPreview(text);
      } catch (e) {
        showError(e.message);
      }
    }

    async function refreshPreview(cmdText) {
      const prev = $("comp-preview");
      if (!cmdText || !cmdText.trim()) {
        prev.style.display = "none";
        return;
      }
      try {
        const r = await api("/api/pretty", "POST", { cmd: cmdText });
        prev.textContent = "≈ " + r.human;
        prev.style.display = "block";
      } catch (_) {
        prev.style.display = "none";
      }
    }

    function renderPalette() {
      if (!CATALOG) return;
      const legalOnly = $("chk-legal-only").checked;
      const vocab = CATALOG.vocab;
      const groups = CATALOG.palette_groups;

      $("comp-palette").innerHTML = groups.map(g => {
        const ids = legalOnly ? g.ids.filter(id => LEGAL_SET.has(id)) : g.ids;
        if (legalOnly && !ids.length) return "";
        const chips = ids.map(id => {
          const ok = LEGAL_SET.has(id);
          const rawLabel = vocab[id].text === "\n" ? "↵ NL" : vocab[id].text;
          return `<button data-id="${id}" ${ok ? "" : "disabled"} class="tok-chip mono ${ok ? "legal" : ""}" title="u8 ID ${id}">${esc(rawLabel)}</button>`;
        }).join("");
        return `
          <div class="pal-group">
            <div class="row between">
              <span class="text-2xs fw-600 muted">${esc(g.title)}</span>
              <span class="mono text-2xs muted">${g.ids.filter(id => LEGAL_SET.has(id)).length}/${g.ids.length}</span>
            </div>
            <div class="pal-chips">${chips}</div>
          </div>
        `;
      }).join("");

      $("comp-palette").querySelectorAll("button.legal").forEach(btn => {
        btn.addEventListener("click", async () => {
          const id = Number(btn.dataset.id);
          if (id === 14) {
            await executeComposer();
          } else {
            await refreshMaskFromTokens([...COMP_TOKENS, id]);
          }
        });
      });
    }

    async function executeComposer() {
      const text = $("comp-input").value.trim();
      if (!text) return;
      showError("");
      try {
        STATE = await api("/api/session/step", "POST", { cmd: text });
        renderState();
        COMP_TOKENS = [];
        $("comp-input").value = "";
        await refreshMaskFromTokens([]);
      } catch (e) {
        showError(e.message);
      }
    }

    // =========================================================================
    // Problem Picker Wiring
    // =========================================================================
    async function populateProblemList() {
      const src = $("sel-source").value;
      const famSel = $("sel-family");
      const probSel = $("sel-problem");

      if (src === "spec") {
        famSel.style.display = "none";
        probSel.innerHTML = CATALOG.worked_examples.map(ex => {
          const bTag = ex.backend === "lean" ? "[Lean 4]" : "[Track A]";
          return `<option value="${esc(ex.id)}">${bTag} ${esc(ex.title)}</option>`;
        }).join("");
        return;
      }

      const ds = CATALOG.datasets[src];
      famSel.style.display = "inline-block";
      const prevFam = famSel.dataset.src === src ? famSel.value : "";
      famSel.dataset.src = src;
      famSel.innerHTML = `<option value="">All families (${ds.count})</option>` +
        ds.families.map(f => `<option value="${esc(f)}">${esc(f)}</option>`).join("");
      if (prevFam && ds.families.includes(prevFam)) famSel.value = prevFam;

      const family = famSel.value;
      const data = await api(`/api/problems?source=${encodeURIComponent(src)}&family=${encodeURIComponent(family)}&limit=120`);
      probSel.innerHTML = data.items.map(it =>
        `<option value="${esc(it.id)}">${esc(it.id)} — ${esc(it.preview.slice(0, 56))}</option>`
      ).join("");
    }

    async function loadSelectedProblem(randomPick = false, backendOverride = null) {
      showError("");
      const src = $("sel-source").value;
      const fam = src === "spec" ? null : ($("sel-family").value || null);
      const pid = $("sel-problem").value;
      try {
        const payload = {
          source: src,
          id: pid,
          family: fam,
          random: randomPick,
        };
        if (backendOverride) {
          payload.backend = backendOverride;
        }
        STATE = await api("/api/problem/load", "POST", payload);
        clearSearchBanner();
        if (randomPick && STATE.problem && STATE.problem.id) {
          const opt = Array.from($("sel-problem").options).find(o => o.value === STATE.problem.id);
          if (opt) $("sel-problem").value = STATE.problem.id;
        }
        renderState();
        await refreshMaskFromTokens([]);
      } catch (e) {
        showError(e.message);
        if (STATE) $("sel-backend").value = STATE.backend;
      }
    }

    function updateModelBackendWarning() {
      const warnEl = $("model-backend-warn");
      if (!warnEl || !CATALOG || !STATE) return;
      const ckptName = $("sel-ckpt").value;
      const meta = (CATALOG.checkpoints || []).find(c => c.name === ckptName);
      const ckptBackend = meta ? (meta.backend || "track_a") : "track_a";
      if (!meta || ckptBackend === "joint_ab" || ckptBackend === STATE.backend) {
        warnEl.style.display = "none";
        return;
      }
      if (STATE.backend === "lean" && ckptBackend === "track_a") {
        warnEl.innerHTML =
          "⚠ Active session uses <strong>Track B (Lean 4 MetaM)</strong>, but the selected checkpoint was trained on <strong>Track A (Rust BV synthesis)</strong>. Logit masking still enforces Track-B grammar, though predictions will reflect Track-A priors.";
      } else {
        warnEl.innerHTML =
          "⚠ Active session uses <strong>Track A (Rust BV synthesis)</strong>, but the selected checkpoint was trained on <strong>Track B (Lean 4 MetaM)</strong>. Logit masking still enforces Track-A grammar, though predictions will reflect Track-B priors.";
      }
      warnEl.style.display = "block";
    }

    // =========================================================================
    // Model Assistant Wiring
    // =========================================================================
    function syncCheckpointDefaults() {
      const ckptName = $("sel-ckpt").value;
      const meta = (CATALOG.checkpoints || []).find(c => c.name === ckptName);
      const tagsEl = $("model-tags");
      if (!meta) {
        tagsEl.innerHTML = "";
        return;
      }
      $("chk-strip-wit").checked = Boolean(meta.default_strip_wit);
      $("chk-flat-cot").checked = Boolean(meta.default_flat_cot);
      if ($("sel-search-wit")) {
        $("sel-search-wit").value = meta.default_strip_wit ? "none" : "latest_1";
      }
      const extra = meta.val_loss !== null ? [`val ${meta.val_loss}`] : meta.grpo_step !== null ? [`step ${meta.grpo_step}`] : [];
      tagsEl.innerHTML = [...meta.tags, ...extra].map(t => `<span class="badge badge-sec mono">${esc(t)}</span>`).join("");
      updateModelBackendWarning();
    }

    function getModelParams() {
      return {
        checkpoint: $("sel-ckpt").value,
        device: $("sel-device").value,
        temperature: parseFloat($("rng-temp").value),
        strip_wit: $("chk-strip-wit").checked,
        flat_cot: $("chk-flat-cot").checked,
      };
    }

    async function doModelSuggest() {
      showError("");
      setBusy(true);
      try {
        const res = await api("/api/model/suggest", "POST", getModelParams());
        STATE = res.state;
        renderState();
        const sug = res.suggestion;
        $("comp-input").value = sug.cmd;
        await refreshMaskFromTokens(sug.tokens);
        $("model-status").textContent = `Suggested (${sug.elapsed_ms} ms on ${sug.device.toUpperCase()}, ${sug.prompt_tokens} prompt tok)`;
      } catch (e) {
        showError(e.message);
      } finally {
        setBusy(false);
      }
    }

    async function doModelStep() {
      showError("");
      setBusy(true);
      try {
        const res = await api("/api/model/step", "POST", getModelParams());
        STATE = res.state;
        renderState();
        await refreshMaskFromTokens([]);
        if (res.suggestion) {
          $("model-status").textContent = `Stepped (${res.suggestion.elapsed_ms} ms on ${res.suggestion.device.toUpperCase()})`;
        }
      } catch (e) {
        showError(e.message);
      } finally {
        setBusy(false);
      }
    }

    async function doAutoSolve() {
      showError("");
      AUTO_STOP = false;
      setBusy(true);
      $("btn-stop-auto").style.display = "inline-block";
      try {
        for (let step = 0; step < 16; step++) {
          if (AUTO_STOP || !STATE || STATE.terminated || STATE.succeeded) break;
          const res = await api("/api/model/step", "POST", getModelParams());
          STATE = res.state;
          renderState();
          await refreshMaskFromTokens([]);
          if (res.suggestion) {
            $("model-status").textContent = `Auto-solving… turn ${STATE.turn} (${res.suggestion.elapsed_ms} ms on ${res.suggestion.device.toUpperCase()})`;
          }
          await new Promise(r => setTimeout(r, 80));
        }
      } catch (e) {
        showError(e.message);
      } finally {
        $("btn-stop-auto").style.display = "none";
        setBusy(false);
      }
    }

    function clearSearchBanner() {
      const bar = $("search-result-bar");
      if (bar) {
        bar.style.display = "none";
        bar.innerHTML = "";
      }
    }

    async function doModelSearch() {
      showError("");
      const ckpt = $("sel-ckpt").value;
      if (!ckpt) {
        showError("Select a checkpoint first");
        return;
      }
      const strategy = $("sel-search-strategy").value;
      const budget = parseInt($("sel-search-budget").value, 10) || 64;
      const witPolicy = $("sel-search-wit").value || "latest_1";
      const device = $("sel-device").value;
      setBusy(true);
      $("model-status").textContent = `Running ${strategy} (budget=${budget} on ${device.toUpperCase()})…`;
      const bar = $("search-result-bar");
      if (bar) {
        bar.style.display = "flex";
        bar.innerHTML = `<span class="badge badge-primary mono">SEARCHING…</span><span>${esc(strategy)} · budget ${budget}</span>`;
      }
      try {
        const res = await api("/api/model/search", "POST", {
          checkpoint: ckpt,
          strategy: strategy,
          budget: budget,
          device: device,
          wit_policy: witPolicy,
          strip_wit: $("chk-strip-wit").checked,
        });
        STATE = res.state;
        renderState();
        await refreshMaskFromTokens([]);
        const sr = res.search || {};
        const extras = [];
        if (sr.attempt_solved !== null && sr.attempt_solved !== undefined) {
          extras.push(`attempt #${sr.attempt_solved}`);
        }
        if (sr.ban_escalations !== null && sr.ban_escalations !== undefined) {
          extras.push(`BANs ${sr.ban_escalations}`);
        }
        if (sr.nodes_expanded !== null && sr.nodes_expanded !== undefined) {
          extras.push(`expanded ${sr.nodes_expanded}, pruned ${sr.pruned_fails || 0}`);
        }
        if (sr.passed) {
          const summary = `Solved via ${sr.strategy} in ${sr.steps_to_solve}/${sr.budget} steps (${sr.elapsed_s}s, ${sr.replayed_turns} turns replayed)`;
          $("model-status").textContent = summary;
          if (bar) {
            bar.style.display = "flex";
            bar.innerHTML =
              `<span class="badge badge-ok mono">QED FOUND</span>` +
              `<span>${esc(sr.steps_to_solve)}/${esc(sr.budget)} steps · ${esc(sr.elapsed_s)}s` +
              (extras.length ? ` · ${esc(extras.join(" · "))}` : "") +
              `</span>`;
          }
        } else {
          const summary = `Unsolved via ${sr.strategy} after ${sr.total_steps}/${sr.budget} steps (${sr.elapsed_s}s)`;
          $("model-status").textContent = summary;
          if (bar) {
            bar.style.display = "flex";
            bar.innerHTML =
              `<span class="badge badge-err mono">UNSOLVED</span>` +
              `<span>${esc(sr.total_steps)}/${esc(sr.budget)} steps · ${esc(sr.elapsed_s)}s` +
              (extras.length ? ` · ${esc(extras.join(" · "))}` : "") +
              `</span>`;
          }
        }
      } catch (e) {
        clearSearchBanner();
        showError(e.message);
      } finally {
        setBusy(false);
      }
    }

    // =========================================================================
    // Bootstrap
    // =========================================================================
    async function init() {
      try {
        CATALOG = await api("/api/catalog");
        STATE = await api("/api/state");

        // CUDA toggle
        if (!CATALOG.cuda_available) {
          $("opt-cuda").disabled = true;
          $("opt-cuda").textContent = "GPU (unavailable)";
        } else {
          $("opt-cuda").textContent = `GPU (${CATALOG.cuda_name || "CUDA"})`;
        }

        // Checkpoints dropdown
        const ckpts = CATALOG.checkpoints || [];
        if (ckpts.length) {
          $("sel-ckpt").innerHTML = ckpts.map(c =>
            `<option value="${esc(c.name)}">${esc(c.name)} [${esc(c.tags.join(", "))}]</option>`
          ).join("");
          // Prefer joint flagship if present, else Track-A flagship
          const pref =
            ckpts.find(c => c.name === "grpo_joint_ab_plain_12l_256d.pt") ||
            ckpts.find(c => c.name === "grpo_v3_ood_curriculum.pt") ||
            ckpts.find(c => c.name === "sft_v2_12l_256d.pt") ||
            ckpts[0];
          $("sel-ckpt").value = pref.name;
          syncCheckpointDefaults();
        } else {
          $("sel-ckpt").innerHTML = `<option value="">No checkpoints found in checkpoints/</option>`;
        }

        await populateProblemList();
        renderState();
        await refreshMaskFromTokens([]);
      } catch (e) {
        showError("Initialization failed: " + e.message);
      }
    }

    // Event bindings
    ["both", "raw", "bytes"].forEach(m => {
      $("mode-" + m).addEventListener("click", () => {
        VIEW_MODE = m;
        ["both", "raw", "bytes"].forEach(x => $("mode-" + x).classList.toggle("active", x === m));
        renderState();
      });
    });

    $("btn-theme").addEventListener("click", () => {
      const root = document.documentElement;
      root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    });

    $("sel-source").addEventListener("change", async () => {
      await populateProblemList();
      await loadSelectedProblem(false);
    });
    $("sel-family").addEventListener("change", async () => {
      await populateProblemList();
      await loadSelectedProblem(false);
    });
    $("sel-problem").addEventListener("change", () => loadSelectedProblem(false));
    $("sel-backend").addEventListener("change", async () => {
      const targetBackend = $("sel-backend").value;
      if (STATE && STATE.problem && STATE.problem.id === "custom") {
        try {
          STATE = await api("/api/problem/load", "POST", {
            source: "custom",
            setup_cmds: STATE.problem.setup_cmds,
            title: STATE.problem.title,
            backend: targetBackend,
          });
          renderState();
          await refreshMaskFromTokens([]);
        } catch (e) {
          showError(e.message);
          $("sel-backend").value = STATE.backend;
        }
      } else {
        await loadSelectedProblem(false, targetBackend);
      }
    });
    $("btn-random").addEventListener("click", () => loadSelectedProblem(true));
    $("btn-reset").addEventListener("click", async () => {
      STATE = await api("/api/session/reset", "POST", {});
      clearSearchBanner();
      renderState();
      await refreshMaskFromTokens([]);
    });

    $("btn-fill-hint").addEventListener("click", async () => {
      if (STATE && STATE.next_hint) {
        $("comp-input").value = STATE.next_hint.cmd;
        await refreshMaskFromText(STATE.next_hint.cmd);
      }
    });
    $("btn-run-hint").addEventListener("click", async () => {
      if (STATE && STATE.next_hint) {
        $("comp-input").value = STATE.next_hint.cmd;
        await executeComposer();
      }
    });

    // Custom problem modal
    const closeModal = () => $("custom-modal").classList.remove("open");
    $("btn-custom").addEventListener("click", () => {
      if (STATE) $("custom-backend").value = STATE.backend || "track_a";
      $("custom-modal").classList.add("open");
    });
    $("btn-custom-close").addEventListener("click", closeModal);
    $("btn-custom-cancel").addEventListener("click", closeModal);
    $("btn-tpl-track-a").addEventListener("click", () => {
      $("custom-backend").value = "track_a";
      $("custom-textarea").value =
        "LEARN L0 : (-> BV8 BV8) := (lam BV8 (add (add ^0 (bv BV8 N5)) (bv BV8 N3)))\n" +
        "GOAL ?0 : (sig (Code BV8 BV8) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N2)))";
    });
    $("btn-tpl-track-b").addEventListener("click", () => {
      $("custom-backend").value = "lean";
      $("custom-textarea").value =
        "LEARN L0 : (-> Nat Nat) := (lam Nat (add ^0 N0))\n" +
        "GOAL ?0 : (pi Nat (Eq _ (L0 ^0) ^0))";
    });
    $("btn-custom-load").addEventListener("click", async () => {
      const lines = $("custom-textarea").value.split("\n").map(s => s.trim()).filter(Boolean);
      const chosenBackend = $("custom-backend").value;
      try {
        STATE = await api("/api/problem/load", "POST", {
          source: "custom",
          setup_cmds: lines,
          title: "Custom Problem",
          backend: chosenBackend,
        });
        closeModal();
        renderState();
        await refreshMaskFromTokens([]);
      } catch (e) {
        showError(e.message);
      }
    });

    // Model Assistant controls
    $("sel-ckpt").addEventListener("change", syncCheckpointDefaults);
    $("rng-temp").addEventListener("input", () => {
      $("temp-val").textContent = parseFloat($("rng-temp").value).toFixed(2);
    });
    $("btn-suggest").addEventListener("click", doModelSuggest);
    $("btn-model-step").addEventListener("click", doModelStep);
    $("btn-autosolve").addEventListener("click", doAutoSolve);
    $("btn-run-search").addEventListener("click", doModelSearch);
    $("btn-stop-auto").addEventListener("click", () => { AUTO_STOP = true; });
    $("btn-unload").addEventListener("click", async () => {
      STATE = await api("/api/model/unload", "POST", {});
      renderState();
    });

    // Composer events
    let debounceTimer = null;
    $("comp-input").addEventListener("input", () => {
      clearTimeout(debounceTimer);
      debounceTimer = setTimeout(() => refreshMaskFromText($("comp-input").value), 120);
    });
    $("comp-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); executeComposer(); }
    });
    $("comp-exec").addEventListener("click", executeComposer);
    $("comp-undo").addEventListener("click", () => {
      if (COMP_TOKENS.length) refreshMaskFromTokens(COMP_TOKENS.slice(0, -1));
    });
    $("comp-clear").addEventListener("click", () => {
      $("comp-input").value = "";
      refreshMaskFromTokens([]);
    });
    $("chk-legal-only").addEventListener("change", renderPalette);

    init();
  </script>
</body>
</html>
"""


def render_workbench_html() -> str:
    return _HTML
