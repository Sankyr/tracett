let CATALOG = null;
let STATE = null;
let VIEW_MODE = "both"; // "both" | "raw" | "bytes"
let COMP_TOKENS = [];
let LEGAL_SET = new Set();
let NEXT_PROBS = {}; // { "<token_id>": prob }
let LAST_EXPORT = null;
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

function getSessionConfigParams() {
  const maxTurns = parseInt($("inp-max-turns").value, 10);
  const smtMs = parseInt($("inp-smt-ms").value, 10);
  const nonMut = parseInt($("inp-nonmut-cap").value, 10);
  const banBlocking = $("chk-ban-blocking") ? $("chk-ban-blocking").checked : true;
  return {
    wit_policy: $("sel-wit-policy").value || "latest_1",
    max_turns: Number.isFinite(maxTurns) ? maxTurns : 128,
    smt_timeout_ms: Number.isFinite(smtMs) ? smtMs : 5000,
    non_mutating_cap: Number.isFinite(nonMut) ? nonMut : 8,
    ban_blocking: banBlocking,
  };
}

function setBusy(flag) {
  BUSY = flag;
  [
    "btn-suggest", "btn-model-step", "btn-autosolve", "btn-run-search",
    "comp-exec", "btn-run-hint", "btn-reset", "btn-random",
    "btn-seed-fail", "btn-apply-kernel-cfg",
  ].forEach(id => {
    const el = $(id);
    if (el) el.disabled = flag;
  });
  if (!flag && STATE) {
    $("btn-undo-turn").disabled = STATE.turn <= 0;
    $("btn-sft-modal").disabled = !STATE.succeeded;
  } else if (flag) {
    $("btn-undo-turn").disabled = true;
    $("btn-sft-modal").disabled = true;
  }
}

function renderAxiomAudit(s) {
  const tag = $("axiom-audit-tag");
  if (!tag) return;
  const audit = s.axiom_audit || "track_a";
  if (s.backend !== "lean") {
    tag.style.display = "none";
    return;
  }
  tag.style.display = "inline-flex";
  if (audit === "pure_0ax") {
    tag.textContent = "pure 0-ax ✓";
    tag.className = "badge badge-ok mono";
    tag.title = "Strict zero-axiom pure Lean theorem verified with 0 tracked oracle axioms.";
  } else if (audit === "pure_violated") {
    tag.textContent = "⚠ pure axiom!";
    tag.className = "badge badge-err mono";
    tag.title = "Pure Lean theorem used an oracle axiom (violates strict 0-axiom audit).";
  } else if (audit === "pure_pending") {
    tag.textContent = "pure 0-ax req";
    tag.className = "badge badge-sec mono";
    tag.title = "Pure Lean theorem family: must finish with 0 tracked oracle axioms.";
  } else {
    tag.textContent = "hybrid O_SMT";
    tag.className = "badge badge-warn mono";
    tag.title = "Hybrid Lean family (StateSpace.Inv / miniF2F.Algebra): oracle axioms permitted.";
  }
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
  if (s.wit_policy && $("sel-wit-policy").value !== s.wit_policy) {
    $("sel-wit-policy").value = s.wit_policy;
  }
  if (s.session_config) {
    $("inp-max-turns").value = s.session_config.max_turns ?? 128;
    $("inp-smt-ms").value = s.session_config.smt_timeout_ms ?? 5000;
    $("inp-nonmut-cap").value = s.session_config.non_mutating_cap ?? 8;
    if ($("chk-ban-blocking") && s.session_config.ban_blocking !== undefined) {
      $("chk-ban-blocking").checked = Boolean(s.session_config.ban_blocking);
    }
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
  renderAxiomAudit(s);

  if (!BUSY) {
    $("btn-undo-turn").disabled = s.turn <= 0;
    $("btn-sft-modal").disabled = !s.succeeded;
  }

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
// Live 252-Token LL(2) Logit-Mask Palette, Probabilities, & Composer
// =========================================================================
async function refreshNextProbs(tokens) {
  const strip = $("comp-prob-strip");
  const showOverlay = $("chk-prob-overlay") && $("chk-prob-overlay").checked;
  if (!showOverlay || !STATE || !STATE.loaded_model || !STATE.loaded_model.name || STATE.terminated) {
    NEXT_PROBS = {};
    if (strip) strip.style.display = "none";
    return;
  }
  try {
    const meta = getSelectedCkptMeta();
    const probBody = {
      tokens: tokens,
      temperature: parseFloat($("rng-temp").value) || 0.0,
      use_mask: $("chk-use-mask").checked,
      strip_wit: $("chk-strip-wit").checked,
      flat_cot: $("chk-flat-cot").checked,
      top_k: 8,
    };
    if (meta && meta.is_looped && $("sel-num-loops")) {
      probBody.num_loops = parseInt($("sel-num-loops").value, 10);
    }
    const res = await api("/api/model/next_probs", "POST", probBody);
    if (!res.loaded) {
      NEXT_PROBS = {};
      strip.style.display = "none";
      return;
    }
    NEXT_PROBS = res.probs || {};
    const topItems = (res.top_k || []).slice(0, 6);
    if (topItems.length) {
      const pills = topItems.map(it => {
        const lbl = it.text === "\n" ? "↵ NL" : it.text;
        return `<span class="prob-pill"><span>${esc(lbl)}</span><strong>${(it.prob * 100).toFixed(1)}%</strong></span>`;
      }).join("");
      const maskLbl = res.use_mask ? "masked" : "unmasked";
      strip.innerHTML = `<span class="fw-600">Next-tok (${esc(maskLbl)}, H=${res.entropy_bits.toFixed(2)}b):</span>${pills}`;
      strip.style.display = "flex";
    } else {
      strip.style.display = "none";
    }
  } catch (_) {
    NEXT_PROBS = {};
    if (strip) strip.style.display = "none";
  }
}

async function refreshMaskFromTokens(toks) {
  try {
    const res = await api("/api/session/mask", "POST", { tokens: toks });
    COMP_TOKENS = res.prefix_tokens;
    LEGAL_SET = new Set(res.legal_ids);
    $("comp-input").value = res.prefix_text;
    $("comp-mask-count").textContent = `${res.legal_count} legal / 252`;
    await refreshNextProbs(COMP_TOKENS);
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
      NEXT_PROBS = {};
      $("comp-mask-count").textContent = `lexing… (${res.lex_error})`;
      if ($("comp-prob-strip")) $("comp-prob-strip").style.display = "none";
      renderPalette();
      return;
    }
    COMP_TOKENS = res.prefix_tokens;
    LEGAL_SET = new Set(res.legal_ids);
    $("comp-mask-count").textContent = `${res.legal_count} legal / 252`;
    await refreshNextProbs(COMP_TOKENS);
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
  const showProbs = $("chk-prob-overlay") && $("chk-prob-overlay").checked;
  const vocab = CATALOG.vocab;
  const groups = CATALOG.palette_groups;

  $("comp-palette").innerHTML = groups.map(g => {
    const ids = legalOnly ? g.ids.filter(id => LEGAL_SET.has(id)) : g.ids;
    if (legalOnly && !ids.length) return "";
    const chips = ids.map(id => {
      const ok = LEGAL_SET.has(id);
      const rawLabel = vocab[id].text === "\n" ? "↵ NL" : vocab[id].text;
      const p = showProbs ? (NEXT_PROBS[String(id)] || 0) : 0;
      const probTag = ok && p >= 0.01 ? `<span class="tok-prob">${Math.round(p * 100)}%</span>` : "";
      const hiCls = ok && p >= 0.15 ? "high-prob" : "";
      const title = p > 0 ? `u8 ID ${id} · p=${(p * 100).toFixed(1)}%` : `u8 ID ${id}`;
      return `<button data-id="${id}" ${ok ? "" : "disabled"} class="tok-chip mono ${ok ? "legal" : ""} ${hiCls}" title="${esc(title)}">${esc(rawLabel)}${probTag}</button>`;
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
    await refreshSnapshotValue(false);
  } catch (e) {
    showError(e.message);
  }
}

// =========================================================================
// Problem Picker Wiring (Datasets + Spec + Procedural Generators)
// =========================================================================
function isProceduralSource(src) {
  return Boolean(CATALOG && CATALOG.procedural_sources && CATALOG.procedural_sources[src]);
}

async function populateProblemList() {
  const src = $("sel-source").value;
  const famSel = $("sel-family");
  const probSel = $("sel-problem");

  if (src === "spec") {
    famSel.style.display = "none";
    probSel.style.display = "inline-block";
    probSel.innerHTML = CATALOG.worked_examples.map(ex => {
      const bTag = ex.backend === "lean" ? "[Lean 4]" : "[Track A]";
      return `<option value="${esc(ex.id)}">${bTag} ${esc(ex.title)}</option>`;
    }).join("");
    return;
  }

  if (isProceduralSource(src)) {
    const pspec = CATALOG.procedural_sources[src];
    famSel.style.display = "inline-block";
    const prevFam = famSel.dataset.src === src ? famSel.value : "";
    famSel.dataset.src = src;
    famSel.innerHTML = `<option value="">Random template (${pspec.families.length})</option>` +
      pspec.families.map(f => `<option value="${esc(f)}">${esc(f)}</option>`).join("");
    if (prevFam && pspec.families.includes(prevFam)) famSel.value = prevFam;
    probSel.style.display = "none";
    return;
  }

  probSel.style.display = "inline-block";
  const ds = CATALOG.datasets[src];
  famSel.style.display = "inline-block";
  const prevFam = famSel.dataset.src === src ? famSel.value : "";
  famSel.dataset.src = src;
  famSel.innerHTML = `<option value="">All families (${ds.count})</option>` +
    ds.families.map(f => `<option value="${esc(f)}">${esc(f)}</option>`).join("");
  if (prevFam && ds.families.includes(prevFam)) famSel.value = prevFam;

  const family = famSel.value;
  const data = await api(`/api/problems?source=${encodeURIComponent(src)}&family=${encodeURIComponent(family)}&limit=140`);
  probSel.innerHTML = data.items.map(it =>
    `<option value="${esc(it.id)}">${esc(it.id)} — ${esc(it.preview.slice(0, 56))}</option>`
  ).join("");
}

async function loadSelectedProblem(randomPick = false, backendOverride = null) {
  showError("");
  const src = $("sel-source").value;
  const fam = src === "spec" ? null : ($("sel-family").value || null);
  const pid = isProceduralSource(src) ? null : $("sel-problem").value;
  try {
    const payload = {
      source: src,
      id: pid,
      family: fam,
      random: randomPick || isProceduralSource(src),
      ...getSessionConfigParams(),
    };
    if (backendOverride) {
      payload.backend = backendOverride;
    }
    STATE = await api("/api/problem/load", "POST", payload);
    clearSearchBanner();
    if (randomPick && !isProceduralSource(src) && STATE.problem && STATE.problem.id) {
      const opt = Array.from($("sel-problem").options).find(o => o.value === STATE.problem.id);
      if (opt) $("sel-problem").value = STATE.problem.id;
    }
    renderState();
    await refreshMaskFromTokens([]);
    await refreshSnapshotValue(false);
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
      "⚠ Active session uses <strong>Track A (Rust BV synthesis)</strong>, but the selected checkpoint was trained on <strong>Track B (Lean 4 MetaM)</strong>. Logit masking still enforces Track-A grammar, though predictions will reflect Track-A priors.";
  }
  warnEl.style.display = "block";
}

// =========================================================================
// Model Assistant & Value Head Wiring
// =========================================================================
function getSelectedCkptMeta() {
  if (!CATALOG) return null;
  const ckptName = $("sel-ckpt").value;
  return (CATALOG.checkpoints || []).find(c => c.name === ckptName) || null;
}

function renderValueMeter(valData) {
  const pill = $("value-meter-pill");
  if (!pill) return;
  if (!valData || !valData.loaded || valData.value === null || valData.value === undefined) {
    pill.style.display = "none";
    pill.innerHTML = "";
    return;
  }
  const pct = Math.max(0, Math.min(100, valData.value * 100));
  const barColor = pct >= 65 ? "var(--success)" : pct >= 35 ? "var(--warning)" : "var(--error)";
  pill.style.display = "inline-flex";
  pill.innerHTML =
    `<span>V(s)=${valData.value.toFixed(3)}</span>` +
    `<span class="value-bar"><span class="value-bar-fill" style="width:${pct.toFixed(1)}%; background:${barColor};"></span></span>`;
  pill.title = `P(QED | snapshot) = ${pct.toFixed(1)}% (${valData.value_head}${valData.has_jepa ? ", JEPA" : ""}, ${valData.elapsed_ms} ms)`;
}

async function refreshSnapshotValue(forceLoad = false) {
  const vhSel = $("sel-value-head");
  const vhName = vhSel ? vhSel.value : "";
  if (!vhName) {
    renderValueMeter(null);
    return;
  }
  const ckpt = $("sel-ckpt").value;
  if (!ckpt) {
    renderValueMeter(null);
    return;
  }
  if (!forceLoad && (!STATE || !STATE.loaded_model || !STATE.loaded_model.name)) {
    return;
  }
  try {
    const meta = getSelectedCkptMeta();
    const payload = {
      checkpoint: ckpt,
      value_head: vhName,
      device: $("sel-device").value,
      strip_wit: $("chk-strip-wit").checked,
      flat_cot: $("chk-flat-cot").checked,
    };
    if (meta && meta.is_looped && $("sel-num-loops")) {
      payload.num_loops = parseInt($("sel-num-loops").value, 10);
    }
    const res = await api("/api/model/value", "POST", payload);
    renderValueMeter(res);
  } catch (e) {
    renderValueMeter(null);
    if (forceLoad) showError(e.message);
  }
}

function syncCheckpointDefaults() {
  const meta = getSelectedCkptMeta();
  const tagsEl = $("model-tags");
  const loopedEl = $("looped-controls");
  if (!meta) {
    tagsEl.innerHTML = "";
    if (loopedEl) loopedEl.style.display = "none";
    return;
  }
  $("chk-strip-wit").checked = Boolean(meta.default_strip_wit);
  $("chk-flat-cot").checked = Boolean(meta.default_flat_cot);
  if ($("sel-search-wit")) {
    $("sel-search-wit").value = meta.default_wit_policy || (meta.default_strip_wit ? "none" : "latest_1");
  }
  if (loopedEl) {
    if (meta.is_looped) {
      loopedEl.style.display = "inline-flex";
      const defR = String(meta.num_loops || 4);
      if (Array.from($("sel-num-loops").options).some(o => o.value === defR)) {
        $("sel-num-loops").value = defR;
      }
      if ($("inp-search-loops")) $("inp-search-loops").placeholder = "2 (auto)";
      if ($("inp-search-post-ban-loops")) $("inp-search-post-ban-loops").placeholder = "6 (auto)";
    } else {
      loopedEl.style.display = "none";
      if ($("inp-search-loops")) $("inp-search-loops").placeholder = "off";
      if ($("inp-search-post-ban-loops")) $("inp-search-post-ban-loops").placeholder = "off";
    }
  }
  const extra = meta.val_loss !== null ? [`val ${meta.val_loss}`] : meta.grpo_step !== null ? [`step ${meta.grpo_step}`] : [];
  tagsEl.innerHTML = [...meta.tags, ...extra].map(t => `<span class="badge badge-sec mono">${esc(t)}</span>`).join("");
  updateModelBackendWarning();
}

function getModelParams() {
  const meta = getSelectedCkptMeta();
  const topP = parseFloat($("inp-top-p").value);
  const pbtRaw = $("inp-post-ban-temp").value.trim();
  const seedRaw = $("inp-model-seed").value.trim();
  const maxCmd = parseInt($("inp-search-max-cmd").value, 10);
  const out = {
    checkpoint: $("sel-ckpt").value,
    device: $("sel-device").value,
    temperature: parseFloat($("rng-temp").value),
    top_p: Number.isFinite(topP) ? topP : 0.95,
    use_mask: $("chk-use-mask").checked,
    strip_wit: $("chk-strip-wit").checked,
    flat_cot: $("chk-flat-cot").checked,
    max_cmd_tokens: Number.isFinite(maxCmd) ? maxCmd : 140,
  };
  if (meta && meta.is_looped) {
    if ($("sel-num-loops")) out.num_loops = parseInt($("sel-num-loops").value, 10);
    if ($("sel-kv-cache")) out.kv_cache_mode = $("sel-kv-cache").value || "auto";
  }
  if (pbtRaw !== "" && Number.isFinite(parseFloat(pbtRaw))) {
    out.post_ban_temperature = parseFloat(pbtRaw);
  }
  if (seedRaw !== "" && Number.isFinite(parseInt(seedRaw, 10))) {
    out.seed = parseInt(seedRaw, 10);
  }
  return out;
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
    const maskTag = sug.use_mask ? "masked" : "unmasked";
    const tempTag = sug.effective_temperature !== undefined ? `, T=${sug.effective_temperature.toFixed(2)}` : "";
    $("model-status").textContent = `Suggested (${sug.elapsed_ms} ms on ${sug.device.toUpperCase()}, ${sug.prompt_tokens} prompt tok, ${maskTag}${tempTag})`;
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
    await refreshSnapshotValue(false);
    if (res.suggestion) {
      $("model-status").textContent = `Stepped (${res.suggestion.elapsed_ms} ms on ${res.suggestion.device.toUpperCase()}, ${res.suggestion.use_mask ? "masked" : "unmasked"})`;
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
  const strategy = $("sel-search-strategy").value;
  const isNonNeural = strategy === "classical_solver" || strategy === "random_mask";
  const ckpt = $("sel-ckpt").value;
  if (!isNonNeural && !ckpt) {
    showError("Select a checkpoint first");
    return;
  }
  const vhName = $("sel-value-head") ? $("sel-value-head").value : "";
  if (strategy === "ban_mcts" && !vhName) {
    showError("Arm D (BAN-PUCT) requires selecting a ProcessValueHead checkpoint.");
    return;
  }
  const budget = parseInt($("sel-search-budget").value, 10) || 64;
  const witPolicy = $("sel-search-wit").value || "latest_1";
  const device = $("sel-device").value;
  const branchFactor = parseInt($("inp-search-bf").value, 10) || 4;
  const maxTurns = parseInt($("inp-search-max-turns").value, 10) || 16;
  const maxCmdTokens = parseInt($("inp-search-max-cmd").value, 10) || 140;
  const restartBudget = parseInt($("inp-search-restart-budget").value, 10) || 48;
  const cPuct = parseFloat($("inp-search-cpuct").value) || 1.25;
  const seedRaw = $("inp-search-seed").value.trim();
  const sLoopsRaw = $("inp-search-loops") ? $("inp-search-loops").value.trim() : "";
  const pbLoopsRaw = $("inp-search-post-ban-loops") ? $("inp-search-post-ban-loops").value.trim() : "";
  const meta = getSelectedCkptMeta();

  const payload = {
    checkpoint: isNonNeural ? null : ckpt,
    strategy: strategy,
    budget: budget,
    device: device,
    wit_policy: witPolicy,
    strip_wit: $("chk-strip-wit").checked,
    branch_factor: branchFactor,
    max_turns: maxTurns,
    max_cmd_tokens: maxCmdTokens,
    restart_budget: restartBudget,
    c_puct: cPuct,
  };
  if (vhName) payload.value_head = vhName;
  if (!isNonNeural && meta && meta.is_looped) {
    if (sLoopsRaw !== "" && Number.isFinite(parseInt(sLoopsRaw, 10))) {
      payload.num_loops = parseInt(sLoopsRaw, 10);
    }
    if (pbLoopsRaw !== "" && Number.isFinite(parseInt(pbLoopsRaw, 10))) {
      payload.num_loops_post_ban = parseInt(pbLoopsRaw, 10);
    }
    if ($("sel-kv-cache")) {
      payload.kv_cache_mode = $("sel-kv-cache").value || "auto";
    }
  }
  if (seedRaw !== "" && Number.isFinite(parseInt(seedRaw, 10))) {
    payload.seed = parseInt(seedRaw, 10);
  }

  setBusy(true);
  const runTarget = isNonNeural ? "CPU" : device.toUpperCase();
  $("model-status").textContent = `Running ${strategy} (budget=${budget} on ${runTarget})…`;
  const bar = $("search-result-bar");
  if (bar) {
    bar.style.display = "flex";
    bar.innerHTML = `<span class="badge badge-primary mono">SEARCHING…</span><span>${esc(strategy)} · budget ${budget}</span>`;
  }
  try {
    const res = await api("/api/model/search", "POST", payload);
    STATE = res.state;
    renderState();
    await refreshMaskFromTokens([]);
    await refreshSnapshotValue(false);
    const sr = res.search || {};
    const extras = [];
    if (sr.attempt_solved !== null && sr.attempt_solved !== undefined) {
      extras.push(`attempt #${sr.attempt_solved}`);
    }
    if (sr.ban_escalations !== null && sr.ban_escalations !== undefined) {
      extras.push(`BANs ${sr.ban_escalations}`);
    }
    if (sr.restarts !== null && sr.restarts !== undefined) {
      extras.push(`restarts ${sr.restarts}`);
    }
    if (sr.nodes_expanded !== null && sr.nodes_expanded !== undefined) {
      extras.push(`expanded ${sr.nodes_expanded}, pruned ${sr.pruned_fails || 0}`);
    }
    if (sr.num_loops) {
      const rStr = sr.num_loops_post_ban ? `R=${sr.num_loops}→${sr.num_loops_post_ban}` : `R=${sr.num_loops}`;
      extras.push(sr.kv_cache_mode ? `${rStr} (${sr.kv_cache_mode})` : rStr);
    }
    if (sr.dup_ban_count) {
      extras.push(`dup_ban ${sr.dup_ban_count}`);
    }
    if (sr.e_term_rate !== undefined && sr.e_term_rate > 0) {
      extras.push(`E_TERM ${(sr.e_term_rate * 100).toFixed(1)}%`);
    }
    if (sr.total_tracked_axioms !== undefined && sr.total_tracked_axioms > 0) {
      extras.push(`axioms ${sr.total_tracked_axioms}`);
    }

    const telemBadges = [];
    if (sr.solved_used_learn) telemBadges.push(`<span class="badge badge-lean mono" title="Surviving Zone-2 mid-branch LEARN lemma">LEARN ✓</span>`);
    if (sr.solved_used_eval) telemBadges.push(`<span class="badge badge-rust mono" title="Solved trajectory executed EVAL">EVAL ✓</span>`);
    if (sr.solved_used_wit_probe) telemBadges.push(`<span class="badge badge-warn mono" title="Solved trajectory probed WIT counterexample via EVAL">WIT-PROBE ✓</span>`);
    const badgeHtml = telemBadges.join("");

    if (sr.passed) {
      const summary = `Solved via ${sr.strategy} in ${sr.steps_to_solve}/${sr.budget} steps (${sr.elapsed_s}s, ${sr.replayed_turns} turns replayed)`;
      $("model-status").textContent = summary;
      if (bar) {
        bar.style.display = "flex";
        bar.innerHTML =
          `<span class="badge badge-ok mono">QED FOUND</span>${badgeHtml}` +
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
// Export Trace & SFT Loss-Mask Modals
// =========================================================================
async function openExportModal() {
  showError("");
  try {
    LAST_EXPORT = await api("/api/session/export");
    $("export-meta").innerHTML =
      `<span>id=<strong>${esc(LAST_EXPORT.problem_id)}</strong></span>` +
      `<span>backend=<strong>${esc(LAST_EXPORT.backend)}</strong></span>` +
      `<span>wit=<strong>${esc(LAST_EXPORT.wit_policy)}</strong></span>` +
      `<span>turns=<strong>${LAST_EXPORT.solver_cmds.length}</strong></span>` +
      `<span>qed=<strong>${LAST_EXPORT.succeeded}</strong></span>`;
    $("export-textarea").value = LAST_EXPORT.canonical_text;
    $("export-copy-status").textContent = "";
    $("export-modal").classList.add("open");
  } catch (e) {
    showError(e.message);
  }
}

async function openSftModal() {
  showError("");
  try {
    const data = await api("/api/session/sft_segments");
    $("sft-summary-badge").textContent =
      `${data.num_segments} seg(s) · ${data.supervised_tokens}/${data.total_tokens} supervised (${((100 * data.supervised_tokens) / Math.max(1, data.total_tokens)).toFixed(1)}%)`;
    $("sft-segments-body").innerHTML = data.segments.map(seg => {
      const toksHtml = seg.tokens.map(t => {
        const lbl = t.text === "\n" ? "↵" : t.text;
        const cls = t.weight > 0 ? "sft-tok-sup" : "sft-tok-mask";
        return `<span class="sft-tok ${cls} mono" title="id=${t.id}, weight=${t.weight}">${esc(lbl)}</span>`;
      }).join("");
      return `
        <div class="sft-seg-box">
          <div class="row between text-2xs muted mono">
            <strong>Segment #${seg.index + 1}</strong>
            <span>${seg.supervised_tokens} / ${seg.num_tokens} supervised tokens</span>
          </div>
          <div class="sft-tok-wrap">${toksHtml}</div>
        </div>
      `;
    }).join("");
    $("sft-modal").classList.add("open");
  } catch (e) {
    showError(e.message);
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

    // Default search strategy & max_cmd_tokens from catalog
    if (CATALOG.default_search_strategy) {
      $("sel-search-strategy").value = CATALOG.default_search_strategy;
    }
    if (CATALOG.default_max_cmd_tokens) {
      $("inp-search-max-cmd").value = CATALOG.default_max_cmd_tokens;
    }

    // Checkpoints dropdown
    const ckpts = CATALOG.checkpoints || [];
    if (ckpts.length) {
      $("sel-ckpt").innerHTML = ckpts.map(c =>
        `<option value="${esc(c.name)}">${esc(c.name)} [${esc(c.tags.join(", "))}]</option>`
      ).join("");
      // Prefer newest v3 looped flagship, then v2 joint / Track-A flagships
      const pref =
        ckpts.find(c => c.name === "grpo_joint_ab_v3_self_looped_10m.pt") ||
        ckpts.find(c => c.name === "grpo_joint_ab_v2_plain_16l_384d.pt") ||
        ckpts.find(c => c.name === "grpo_joint_ab_v2_plain_12l_256d.pt") ||
        ckpts.find(c => c.name === "grpo_joint_ab_plain_12l_256d.pt") ||
        ckpts.find(c => c.name === "grpo_v3_ood_curriculum.pt") ||
        ckpts.find(c => c.name === "sft_v2_12l_256d.pt") ||
        ckpts[0];
      $("sel-ckpt").value = pref.name;
      syncCheckpointDefaults();
    } else {
      $("sel-ckpt").innerHTML = `<option value="">No checkpoints found in checkpoints/</option>`;
    }

    // Value Heads dropdown
    const vhs = CATALOG.value_heads || [];
    if ($("sel-value-head")) {
      $("sel-value-head").innerHTML =
        `<option value="">None (off)</option>` +
        vhs.map(v => `<option value="${esc(v.name)}">${esc(v.name)} [${esc((v.tags || []).join(", "))}]</option>`).join("");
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
        ...getSessionConfigParams(),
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

// Session WitPolicy, Kernel Config, Seeder, Undo, Reset, Export, SFT Mask
$("sel-wit-policy").addEventListener("change", async () => {
  showError("");
  try {
    STATE = await api("/api/session/reset", "POST", getSessionConfigParams());
    clearSearchBanner();
    renderState();
    await refreshMaskFromTokens([]);
  } catch (e) {
    showError(e.message);
  }
});
$("btn-kernel-cfg").addEventListener("click", () => {
  const p = $("kernel-cfg-panel");
  p.style.display = p.style.display === "none" ? "block" : "none";
});
$("btn-apply-kernel-cfg").addEventListener("click", async () => {
  showError("");
  try {
    STATE = await api("/api/session/reset", "POST", getSessionConfigParams());
    clearSearchBanner();
    renderState();
    await refreshMaskFromTokens([]);
  } catch (e) {
    showError(e.message);
  }
});
$("btn-seed-fail").addEventListener("click", async () => {
  showError("");
  const kFail = parseInt($("sel-seed-kfail").value, 10) || 0;
  setBusy(true);
  try {
    const res = await api("/api/problem/seed_failures", "POST", { k_fail: kFail });
    STATE = res.state;
    clearSearchBanner();
    renderState();
    await refreshMaskFromTokens([]);
  } catch (e) {
    showError(e.message);
  } finally {
    setBusy(false);
  }
});
$("btn-undo-turn").addEventListener("click", async () => {
  showError("");
  try {
    STATE = await api("/api/session/undo", "POST", {});
    renderState();
    await refreshMaskFromTokens([]);
  } catch (e) {
    showError(e.message);
  }
});
$("btn-reset").addEventListener("click", async () => {
  showError("");
  STATE = await api("/api/session/reset", "POST", getSessionConfigParams());
  clearSearchBanner();
  renderState();
  await refreshMaskFromTokens([]);
});
$("btn-export-trace").addEventListener("click", openExportModal);
$("btn-export-close").addEventListener("click", () => $("export-modal").classList.remove("open"));
$("btn-export-copy").addEventListener("click", async () => {
  const txt = $("export-textarea").value;
  try {
    await navigator.clipboard.writeText(txt);
    $("export-copy-status").textContent = "Copied to clipboard ✓";
  } catch (_) {
    $("export-textarea").select();
    document.execCommand("copy");
    $("export-copy-status").textContent = "Selected & copied ✓";
  }
});
$("btn-export-download").addEventListener("click", () => {
  if (!LAST_EXPORT) return;
  const blob = new Blob([JSON.stringify(LAST_EXPORT, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `tracett_trace_${(LAST_EXPORT.problem_id || "session").replace(/[^a-zA-Z0-9._-]/g, "_")}.json`;
  a.click();
  URL.revokeObjectURL(url);
});

$("btn-sft-modal").addEventListener("click", openSftModal);
$("btn-sft-close").addEventListener("click", () => $("sft-modal").classList.remove("open"));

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
      ...getSessionConfigParams(),
    });
    closeModal();
    clearSearchBanner();
    renderState();
    await refreshMaskFromTokens([]);
  } catch (e) {
    showError(e.message);
  }
});

// Model Assistant controls
$("sel-ckpt").addEventListener("change", () => {
  syncCheckpointDefaults();
  renderValueMeter(null);
});
if ($("sel-num-loops")) {
  $("sel-num-loops").addEventListener("change", () => {
    refreshMaskFromTokens(COMP_TOKENS);
    refreshSnapshotValue(false);
  });
}
if ($("sel-value-head")) {
  $("sel-value-head").addEventListener("change", () => {
    const hasVh = Boolean($("sel-value-head").value);
    if ($("btn-score-value")) $("btn-score-value").style.display = hasVh ? "inline-block" : "none";
    if (!hasVh) {
      renderValueMeter(null);
    } else {
      refreshSnapshotValue(false);
    }
  });
}
if ($("btn-score-value")) {
  $("btn-score-value").addEventListener("click", () => refreshSnapshotValue(true));
}
$("rng-temp").addEventListener("input", () => {
  $("temp-val").textContent = parseFloat($("rng-temp").value).toFixed(2);
  refreshMaskFromTokens(COMP_TOKENS);
});
$("chk-use-mask").addEventListener("change", () => refreshMaskFromTokens(COMP_TOKENS));
$("chk-strip-wit").addEventListener("change", () => refreshMaskFromTokens(COMP_TOKENS));
$("chk-flat-cot").addEventListener("change", () => refreshMaskFromTokens(COMP_TOKENS));
$("btn-suggest").addEventListener("click", doModelSuggest);
$("btn-model-step").addEventListener("click", doModelStep);
$("btn-autosolve").addEventListener("click", doAutoSolve);
$("btn-search-cfg").addEventListener("click", () => {
  const p = $("search-cfg-panel");
  p.style.display = p.style.display === "none" ? "block" : "none";
});
$("btn-run-search").addEventListener("click", doModelSearch);
$("btn-stop-auto").addEventListener("click", () => { AUTO_STOP = true; });
$("btn-unload").addEventListener("click", async () => {
  STATE = await api("/api/model/unload", "POST", {});
  NEXT_PROBS = {};
  renderValueMeter(null);
  if ($("comp-prob-strip")) $("comp-prob-strip").style.display = "none";
  renderState();
  renderPalette();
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
$("chk-prob-overlay").addEventListener("change", () => refreshMaskFromTokens(COMP_TOKENS));

init();
