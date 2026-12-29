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
