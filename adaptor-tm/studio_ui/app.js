/* Adaptor Studio v5.3 — Glass-Box Workbench Client */

const state = {
  callerRoles: new Set(["eng", "ops"]),
  expandedDocs: new Set(),
  turns: [],
  selectedTurnIdx: -1,
  memoryEpoch: 0,
  busy: false,
  stats: null,
};

const el = (id) => document.getElementById(id);

function showToast(msg) {
  const t = el("toast");
  t.textContent = msg;
  t.classList.add("visible");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => t.classList.remove("visible"), 3200);
}

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function getCallerRoleString() {
  if (state.callerRoles.has("admin")) return "admin";
  if (state.callerRoles.size === 0 || state.callerRoles.has("public")) return "public";
  return Array.from(state.callerRoles).join(",");
}

function syncRoleButtons() {
  document.querySelectorAll("#callerRoles .role-chip").forEach((btn) => {
    const r = btn.dataset.role;
    btn.classList.toggle("active", state.callerRoles.has(r));
  });
}

async function apiGet(url) {
  const resp = await fetch(url);
  const data = await resp.json();
  if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
  return data;
}

async function apiPost(url, body) {
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  const data = await resp.json();
  if (!resp.ok || data.ok === false) throw new Error(data.error || `HTTP ${resp.status}`);
  return data;
}

function renderState(data) {
  if (!data || !data.stats) return;
  const st = data.stats;
  state.stats = st;

  el("modelName").textContent = st.model_id;
  el("modelSha").textContent = `SHA-256 ${st.model_sha256.slice(0, 12)} · FROZEN`;
  el("modelDevice").textContent = `${st.device} · ${st.dtype}`;
  el("sessionTag").textContent = `Session #${st.session_id}`;

  el("mChunks").textContent = `${st.chunks_active} / ${st.chunks_active + st.chunks_retracted}`;
  el("mSlots").textContent = `${st.c99_active_slots} (${st.c99_lsh_active ? "LSH" : "SCAN"})`;
  el("mHotKv").textContent = `${st.hot_kv_mib.toFixed(1)} / ${st.max_kv_mib.toFixed(0)} MiB`;
  el("mHitRate").textContent = (st.hot_kv_hits + st.cold_kv_misses) > 0
    ? `${st.cache_hit_pct.toFixed(0)}% (${st.hot_kv_hits}/${st.hot_kv_hits + st.cold_kv_misses})`
    : "—";

  renderDocuments(data.documents || []);
  renderVetoLog(data.veto_log || []);
}

function renderDocuments(docs) {
  el("docCountLabel").textContent = `${docs.length} doc${docs.length === 1 ? "" : "s"}`;
  const container = el("docList");
  if (!docs.length) {
    container.innerHTML = `<div class="empty-note">No documents indexed yet. Drop a PDF/Markdown file or click <strong>Load Sample Docs</strong>.</div>`;
    return;
  }

  container.innerHTML = docs.map((d) => {
    const isExp = state.expandedDocs.has(d.doc_id);
    const isRet = d.status !== "ACTIVE" || d.n_active === 0;
    const aclBadge = d.acl_label === "PUBLIC"
      ? `<span class="state-badge badge-neutral">PUBLIC</span>`
      : `<span class="state-badge badge-lazy">${escapeHtml(d.acl_label)}</span>`;
    const hotBadge = d.n_hot_kv > 0
      ? `<span class="state-badge badge-open">${d.n_hot_kv} HOT_KV</span>`
      : "";
    const retBadge = d.n_retracted > 0
      ? `<span class="state-badge badge-retract">${d.n_retracted} RETRACTED</span>`
      : "";

    const chunksHtml = (d.chunks || []).map((ch) => {
      const cRet = ch.status !== "ACTIVE";
      const hotTag = ch.in_hot_kv
        ? `<span class="state-badge badge-open">HOT_KV</span>`
        : `<span class="state-badge badge-neutral">COLD</span>`;
      const supTag = ch.superseded_by
        ? `<span class="state-badge badge-retract">→ ep#${ch.superseded_by}</span>`
        : "";
      const retractBtn = !cRet
        ? `<button type="button" class="mini-btn" data-retract-ep="${ch.episode_id}">Retract</button>`
        : "";
      return `
        <div class="chunk-row ${cRet ? "retracted" : ""}">
          <div class="chunk-top">
            <span>ep#${ch.episode_id} · p.${ch.page_num}${ch.section ? " §" + escapeHtml(ch.section) : ""} · s${ch.session_id}</span>
            <span>${hotTag} ${supTag} ${retractBtn}</span>
          </div>
          <div>${escapeHtml(ch.preview)}</div>
        </div>`;
    }).join("");

    return `
      <div class="doc-item ${isExp ? "expanded" : ""} ${isRet ? "retracted" : ""}" data-doc-id="${d.doc_id}">
        <div class="doc-header" data-toggle-doc="${d.doc_id}">
          <div>
            <div class="doc-title">${escapeHtml(d.title)}</div>
            <div class="doc-meta">
              ${aclBadge}
              <span>T${d.tenant_id}</span>
              <span>${d.n_active}/${d.n_chunks} active</span>
              ${hotBadge}
              ${retBadge}
            </div>
          </div>
          ${!isRet ? `<button type="button" class="mini-btn" data-retract-doc="${d.doc_id}">Retract</button>` : ""}
        </div>
        <div class="doc-chunks">${chunksHtml}</div>
      </div>`;
  }).join("");
}

function renderVetoLog(log) {
  el("vetoCountLabel").textContent = String(log.length);
  const box = el("vetoList");
  if (!log.length) {
    box.innerHTML = `<div class="empty-note">No retractions yet. Use <strong>Update Fact (VetoTM)</strong> to supersede an earlier claim.</div>`;
    return;
  }
  box.innerHTML = log.slice().reverse().map((ev) => `
    <div class="veto-row">
      <div class="veto-top">
        <span>ep#${ev.old_episode_id} ${ev.new_episode_id ? `→ ep#${ev.new_episode_id}` : "(manual)"}</span>
        <span>${escapeHtml(ev.time)} · s${ev.session_id}</span>
      </div>
      <div><strong>${escapeHtml(ev.old_title)}</strong>${ev.old_section ? " §" + escapeHtml(ev.old_section) : ""}: ${escapeHtml(ev.old_preview)}</div>
    </div>
  `).join("");
}

function renderInspector(turn) {
  if (!turn) return;
  const open = !!turn.gate_open;
  const badge = el("inspGateBadge");
  badge.textContent = open ? "GATE OPEN" : "SILENT (+0.0000)";
  badge.className = `state-badge ${open ? "badge-open" : "badge-silent"}`;

  el("inspectorTiming").textContent = `${turn.c99_query_us.toFixed(1)} µs C99 · ${turn.ttft_ms.toFixed(0)} ms TTFT`;
  el("inspPopVal").textContent = `${turn.top1_pop} / 64`;
  el("inspThreshLabel").textContent = `open ≥ ${turn.open_pop} · peak ≥ ${turn.peak_floor}`;

  const pct = Math.min(100, Math.round((turn.top1_pop / 64) * 100));
  const tickPct = Math.min(100, (turn.open_pop / 64) * 100);
  const bar = el("inspPopBar");
  bar.style.width = `${pct}%`;
  bar.className = `meter-fill ${open ? "open" : ""}`;
  el("inspPopTick").style.left = `${tickPct.toFixed(1)}%`;

  el("inspPeak").textContent = String(turn.peak);
  el("inspMargin").textContent = String(turn.margin);
  el("inspC99Us").textContent = `${turn.c99_query_us.toFixed(1)} µs`;
  el("inspTtft").textContent = `${turn.ttft_ms.toFixed(1)} ms`;
  el("inspKvToks").textContent = open ? `${turn.mounted_kv_toks} tok` : "0 tok";
  el("inspCaller").textContent = `T${turn.caller.tenant_id} · ${turn.caller.role_label}`;

  const stemsBox = el("inspStems");
  const stems = turn.query_stems || [];
  stemsBox.innerHTML = stems.length
    ? stems.map((s) => `<span class="stem-pill">${escapeHtml(s)}</span>`).join("")
    : `<span class="mono-subtle">(no content stems)</span>`;

  const candBox = el("inspCandidates");
  const cands = turn.candidates || [];
  if (!cands.length) {
    candBox.innerHTML = `<div class="empty-note">Zero active authorized candidates passed the 0-FP C99 ACL &amp; min_pop filter.</div>`;
    return;
  }
  candBox.innerHTML = cands.map((c, idx) => {
    const wp = Math.min(100, Math.round((c.pop / 64) * 100));
    const sec = c.section ? ` §${escapeHtml(c.section)}` : "";
    const statusPill = c.mounted
      ? `<span class="state-badge badge-open">MOUNTED</span>`
      : `<span class="state-badge badge-neutral">CAND</span>`;
    const cachePill = c.cache_state === "HOT_KV"
      ? `<span class="state-badge badge-open">HOT_KV</span>`
      : `<span class="state-badge badge-neutral">COLD</span>`;
    return `
      <div class="cand-row ${c.mounted ? "mounted" : ""}">
        <div class="cand-top">
          <span>#${idx + 1} ep#${c.episode_id} · <strong>${c.pop}/64</strong></span>
          <span>${statusPill} ${cachePill}</span>
        </div>
        <div class="cand-bar"><div style="width:${wp}%"></div></div>
        <div class="mono-subtle">${escapeHtml(c.title)}, p.${c.page_num}${sec} · ${escapeHtml(c.acl_label)}</div>
        <div class="cand-quote">${escapeHtml(c.quote)}</div>
      </div>`;
  }).join("");
}

function appendTurnToFeed(turn, idx) {
  const welcome = el("welcomePanel");
  if (welcome) welcome.remove();
  const feed = el("chatFeed");

  const uDiv = document.createElement("div");
  uDiv.className = "msg-user";
  uDiv.textContent = turn.question;
  feed.appendChild(uDiv);

  const aDiv = document.createElement("article");
  aDiv.className = "msg-assistant";
  aDiv.dataset.turnIdx = String(idx);

  const gateBadge = turn.gate_open
    ? `<span class="state-badge badge-open">GateTM: OPEN</span>`
    : `<span class="state-badge badge-silent">GateTM: SILENT (+0.0000)</span>`;

  const cacheBadge = !turn.gate_open
    ? ""
    : turn.cache_misses > 0
      ? `<span class="state-badge badge-lazy">LAZY_KV → HOT_KV</span>`
      : `<span class="state-badge badge-open">HOT_KV HIT</span>`;

  const citesHtml = (turn.citations || []).length
    ? `<div class="cite-strip">${turn.citations.map((c, ci) => {
        const sec = c.section ? ` §${escapeHtml(c.section)}` : "";
        return `<button type="button" class="cite-chip" data-cite-idx="${ci}">[${escapeHtml(c.title)}, p.${c.page_num}${sec}] · pop=${c.pop}</button>`;
      }).join("")}</div><div class="cite-quote-drawer"></div>`
    : "";

  const baseHtml = turn.base_answer !== null && turn.base_answer !== undefined
    ? `<div class="base-compare-box">
         <div class="base-compare-label">Unassisted Frozen Base (${turn.base_ttft_ms} ms TTFT)</div>
         <div>${escapeHtml(turn.base_answer)}</div>
       </div>`
    : "";

  aDiv.innerHTML = `
    <div class="msg-answer">${escapeHtml(turn.answer)}</div>
    ${baseHtml}
    ${citesHtml}
    <div class="trace-strip">
      <div class="trace-left">
        ${gateBadge}
        ${cacheBadge}
        <span>pop=${turn.top1_pop}/64 · pk=${turn.peak} · m=${turn.margin}</span>
      </div>
      <div class="trace-right">
        <span>C99 ${turn.c99_query_us.toFixed(1)} µs</span>
        <span>·</span>
        <span>TTFT ${turn.ttft_ms.toFixed(0)} ms</span>
        ${turn.gate_open ? `<span>·</span><span>${turn.mounted_kv_toks} KV tok</span>` : ""}
      </div>
    </div>`;

  aDiv.addEventListener("click", (ev) => {
    const citeBtn = ev.target.closest(".cite-chip");
    if (citeBtn) {
      ev.stopPropagation();
      const ci = Number(citeBtn.dataset.citeIdx);
      const c = turn.citations[ci];
      const drawer = aDiv.querySelector(".cite-quote-drawer");
      if (drawer && c) {
        const already = drawer.dataset.activeIdx === String(ci) && drawer.classList.contains("open");
        if (already) {
          drawer.classList.remove("open");
        } else {
          drawer.dataset.activeIdx = String(ci);
          drawer.innerHTML = `<strong>${escapeHtml(c.title)} (p.${c.page_num}${c.section ? " §" + escapeHtml(c.section) : ""}, ep#${c.episode_id}, ${escapeHtml(c.cache_source)})</strong><br>${escapeHtml(c.quote)}`;
          drawer.classList.add("open");
        }
      }
    }
    selectTurn(idx);
  });

  feed.appendChild(aDiv);
  selectTurn(idx);
  feed.scrollTop = feed.scrollHeight;
}

function selectTurn(idx) {
  state.selectedTurnIdx = idx;
  document.querySelectorAll(".msg-assistant").forEach((node) => {
    node.classList.toggle("selected", Number(node.dataset.turnIdx) === idx);
  });
  if (state.turns[idx]) {
    renderInspector(state.turns[idx]);
  }
}

async function sendQuestion(text) {
  const q = String(text || "").trim();
  if (!q || state.busy) return;
  state.busy = true;
  el("sendBtn").disabled = true;
  el("sendBtn").textContent = "Running…";

  try {
    const curTenant = Number(el("tenantInput").value || 1);
    const curRole = getCallerRoleString();
    const curEpoch = state.memoryEpoch;
    const history = state.turns
      .filter((t) => t._epoch === curEpoch && t._tenant === curTenant && t._role === curRole)
      .slice(-3)
      .map((t) => [t.question, t.answer]);
    const res = await apiPost("/api/chat", {
      question: q,
      tenant_id: curTenant,
      role_mask: curRole,
      respect_gate: el("gateToggle").checked,
      compare_base: el("compareBaseToggle").checked,
      max_episodes: 2,
      max_new_tokens: 112,
      history,
    });
    res._epoch = curEpoch;
    res._tenant = curTenant;
    res._role = curRole;
    const idx = state.turns.length;
    state.turns.push(res);
    appendTurnToFeed(res, idx);
    if (res.state) renderState(res.state);
  } catch (err) {
    showToast(`Query error: ${err.message}`);
  } finally {
    state.busy = false;
    el("sendBtn").disabled = false;
    el("sendBtn").textContent = "Send";
  }
}

async function handleFileList(files) {
  if (!files || !files.length) return;
  const tid = Number(el("tenantInput").value || 1);
  const acl = el("uploadRoleSelect").value || "public";
  for (const file of files) {
    try {
      showToast(`Indexing ${file.name}…`);
      const buf = await file.arrayBuffer();
      let bin = "";
      const bytes = new Uint8Array(buf);
      const chunkSz = 0x8000;
      for (let i = 0; i < bytes.length; i += chunkSz) {
        bin += String.fromCharCode(...bytes.subarray(i, i + chunkSz));
      }
      const res = await apiPost("/api/upload", {
        filename: file.name,
        content_b64: btoa(bin),
        tenant_id: tid,
        acl_mask: acl,
        replace_existing: true,
      });
      if (res.state) renderState(res.state);
      const r = res.result || {};
      if (r.ok) {
        showToast(`Indexed ${r.title}: ${r.chunks_ingested} chunks (${r.parser}, ${r.elapsed_ms} ms)`);
      } else {
        showToast(`Ingest warning: ${r.error || "no text extracted"}`);
      }
    } catch (err) {
      showToast(`Upload failed (${file.name}): ${err.message}`);
    }
  }
}

async function submitMemory(mode) {
  const txt = el("memoryInput").value.trim();
  if (!txt || state.busy) return;
  state.busy = true;
  try {
    const res = await apiPost("/api/memory", {
      text: txt,
      mode,
      tenant_id: Number(el("tenantInput").value || 1),
      acl_mask: el("uploadRoleSelect").value || "public",
    });
    el("memoryInput").value = "";
    if (res.state) renderState(res.state);
    const nRet = (res.retracted_episodes || []).length;
    if (nRet > 0 || mode === "update") {
      state.memoryEpoch += 1;
    }
    if (nRet > 0) {
      showToast(`VetoTM auto-retracted ${nRet} contradicted earlier episode(s)! Stored ep#${res.episode_id}.`);
    } else {
      showToast(`Stored ep#${res.episode_id} (session #${res.session_id}).`);
    }
  } catch (err) {
    showToast(`Memory error: ${err.message}`);
  } finally {
    state.busy = false;
  }
}

function bindEvents() {
  // Caller Role ACL chips
  el("callerRoles").addEventListener("click", (ev) => {
    const btn = ev.target.closest(".role-chip");
    if (!btn) return;
    const role = btn.dataset.role;
    if (role === "public") {
      state.callerRoles = new Set(["public"]);
    } else if (role === "admin") {
      state.callerRoles = new Set(["admin"]);
    } else {
      state.callerRoles.delete("public");
      state.callerRoles.delete("admin");
      if (state.callerRoles.has(role)) {
        state.callerRoles.delete(role);
      } else {
        state.callerRoles.add(role);
      }
      if (state.callerRoles.size === 0) state.callerRoles.add("public");
    }
    syncRoleButtons();
    showToast(`Active C99 Caller ACL → ${getCallerRoleString().toUpperCase()}`);
  });

  // Dropzone & file input
  const dz = el("dropzone");
  const fi = el("fileInput");
  dz.addEventListener("click", () => fi.click());
  dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") fi.click(); });
  fi.addEventListener("change", () => { handleFileList(fi.files); fi.value = ""; });
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("drag-over"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("drag-over"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("drag-over");
    handleFileList(e.dataTransfer.files);
  });

  // Load Sample Docs
  el("loadSampleBtn").addEventListener("click", async () => {
    try {
      showToast("Loading 4 sample docs (PUBLIC, ENG+OPS, FINANCE)…");
      const res = await apiPost("/api/load-sample", {});
      if (res.state) renderState(res.state);
      showToast("Loaded sample workspace! Try asking about Project Apollo or Project Solstice.");
    } catch (err) {
      showToast(`Sample load failed: ${err.message}`);
    }
  });

  // Pre-fill demo contradiction update
  el("demoUpdateBtn").addEventListener("click", () => {
    el("memoryInput").value = "December update: engineering switched Project Apollo's primary analytical datastore over to SQLite for edge simplicity.";
    el("memoryInput").focus();
  });

  el("rememberBtn").addEventListener("click", () => submitMemory("remember"));
  el("updateFactBtn").addEventListener("click", () => submitMemory("update"));

  // Save Snapshot
  el("saveSnapshotBtn").addEventListener("click", async () => {
    try {
      const res = await apiPost("/api/save", {});
      showToast(`Saved 0-FP .adt1 index + ${res.saved.hot_episodes} hot INT8 KV episodes.`);
    } catch (err) {
      showToast(err.message);
    }
  });

  // Document list expand / retract delegation
  el("docList").addEventListener("click", async (ev) => {
    const retDoc = ev.target.closest("[data-retract-doc]");
    if (retDoc) {
      ev.stopPropagation();
      const did = Number(retDoc.dataset.retractDoc);
      const res = await apiPost("/api/retract", { doc_id: did });
      state.memoryEpoch += 1;
      if (res.state) renderState(res.state);
      showToast(`Retracted doc #${did} (${res.retracted_slots} C99 slots deactivated).`);
      return;
    }
    const retEp = ev.target.closest("[data-retract-ep]");
    if (retEp) {
      ev.stopPropagation();
      const eid = Number(retEp.dataset.retractEp);
      const res = await apiPost("/api/retract", { episode_id: eid });
      state.memoryEpoch += 1;
      if (res.state) renderState(res.state);
      showToast(`Retracted ep#${eid} in 0-FP C99.`);
      return;
    }
    const hdr = ev.target.closest("[data-toggle-doc]");
    if (hdr) {
      const did = Number(hdr.dataset.toggleDoc);
      if (state.expandedDocs.has(did)) state.expandedDocs.delete(did);
      else state.expandedDocs.add(did);
      hdr.closest(".doc-item").classList.toggle("expanded", state.expandedDocs.has(did));
    }
  });

  // Starter prompt buttons
  el("chatFeed").addEventListener("click", (ev) => {
    const stBtn = ev.target.closest(".starter-btn");
    if (stBtn && stBtn.dataset.prompt) {
      sendQuestion(stBtn.dataset.prompt);
    }
  });

  // Chat submit
  el("chatForm").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const val = el("chatInput").value;
    el("chatInput").value = "";
    sendQuestion(val);
  });

  el("chatInput").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      const val = el("chatInput").value;
      el("chatInput").value = "";
      sendQuestion(val);
    }
  });

  el("clearChatBtn").addEventListener("click", () => {
    state.turns = [];
    state.selectedTurnIdx = -1;
    el("chatFeed").innerHTML = `<div class="welcome-panel" id="welcomePanel"><div class="welcome-lead">Chat cleared. Your persistent <code>.adlib</code> library and 0-FP C99 index remain active.</div></div>`;
  });
}

async function init() {
  syncRoleButtons();
  bindEvents();
  try {
    const data = await apiGet("/api/state");
    renderState(data);
  } catch (err) {
    showToast(`Failed to connect to Adaptor Studio backend: ${err.message}`);
  }
}

init();
