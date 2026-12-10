/**
 * RAG & Agentic RAG Inspector — Minimalist monochrome terminal client.
 */

const state = {
  mode: "stream", // "stream" | "standard" | "agent"
  documents: [],
  selectedDocIds: new Set(),
  pollTimer: null,
  activeController: null,
};

const el = {
  llmPill: document.getElementById("llm-pill"),
  embedPill: document.getElementById("embed-pill"),
  healthBtn: document.getElementById("health-btn"),
  healthDot: document.getElementById("health-dot"),
  healthText: document.getElementById("health-text"),

  docSummary: document.getElementById("doc-summary"),
  refreshDocsBtn: document.getElementById("refresh-docs-btn"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("file-input"),
  uploadLimitHint: document.getElementById("upload-limit-hint"),
  uploadFeedback: document.getElementById("upload-feedback"),
  scopeLabel: document.getElementById("scope-label"),
  scopeClearBtn: document.getElementById("scope-clear-btn"),
  documentList: document.getElementById("document-list"),

  modeButtons: document.querySelectorAll(".mode-btn"),
  queryForm: document.getElementById("query-form"),
  searchMode: document.getElementById("search-mode"),
  topK: document.getElementById("top-k"),
  maxRetriesControl: document.getElementById("max-retries-control"),
  maxRetries: document.getElementById("max-retries"),
  useCache: document.getElementById("use-cache"),
  questionInput: document.getElementById("question-input"),
  askBtn: document.getElementById("ask-btn"),
  cancelBtn: document.getElementById("cancel-btn"),
  presetChips: document.querySelectorAll(".preset-btn"),

  queryError: document.getElementById("query-error"),
  resultPlaceholder: document.getElementById("result-placeholder"),
  resultContainer: document.getElementById("result-container"),
  answerBadges: document.getElementById("answer-badges"),
  answerMetrics: document.getElementById("answer-metrics"),
  answerBody: document.getElementById("answer-body"),

  tracePanel: document.getElementById("trace-panel"),
  traceSummary: document.getElementById("trace-summary"),
  traceFlow: document.getElementById("trace-flow"),
  traceQueries: document.getElementById("trace-queries"),
  traceSteps: document.getElementById("trace-steps"),

  citationsCount: document.getElementById("citations-count"),
  citationsList: document.getElementById("citations-list"),
};

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatMs(ms) {
  if (ms === null || ms === undefined || Number.isNaN(ms)) return "—";
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)}s`;
  return `${Math.round(ms)}ms`;
}

function extractErrorMessage(payload, fallback) {
  if (!payload) return fallback;
  const detail = payload.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail) && detail.length > 0) {
    return detail.map((item) => item.msg || JSON.stringify(item)).join("; ");
  }
  if (detail && typeof detail === "object") {
    if (detail.message) return detail.message;
    return JSON.stringify(detail);
  }
  return fallback;
}

function showNotice(target, message, strong = false) {
  target.textContent = message;
  target.className = strong ? "notice notice-strong" : "notice";
  target.classList.remove("hidden");
}

function hideNotice(target) {
  target.classList.add("hidden");
  target.textContent = "";
}

function asciiBar(value, maxValue, width = 10) {
  const ratio = maxValue > 0 ? Math.max(0, Math.min(1, value / maxValue)) : 0;
  const filled = Math.max(1, Math.round(ratio * width));
  const empty = Math.max(0, width - filled);
  return `<span class="step-bar">${"█".repeat(filled)}<span class="step-bar-dim">${"░".repeat(empty)}</span></span>`;
}

// ---------------------------------------------------------------------------
// Header: /health and /ui/info
// ---------------------------------------------------------------------------

async function loadRuntimeInfo() {
  try {
    const res = await fetch("/ui/info");
    if (!res.ok) return;
    const info = await res.json();
    el.llmPill.textContent = `${info.llm_provider}/${info.llm_model}`;
    el.embedPill.textContent = info.embedding_model;
    el.maxRetries.value = String(info.agent_max_retries ?? 2);
    el.useCache.checked = Boolean(info.semantic_cache_enabled);
    el.uploadLimitHint.textContent = `drop file or click · max ${info.max_upload_mb}MB`;
  } catch {
    el.llmPill.textContent = "llm unavailable";
  }
}

async function checkHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    const ok = res.ok && data.status === "ok";
    el.healthDot.className = `dot ${ok ? "dot-ok" : "dot-error"}`;
    el.healthText.textContent = `Postgres ${data.postgres.toUpperCase()} · Redis ${data.redis.toUpperCase()}`;
  } catch {
    el.healthDot.className = "dot dot-error";
    el.healthText.textContent = "API unreachable";
  }
}

// ---------------------------------------------------------------------------
// Left Column: Documents, Upload, Polling, Delete, Scope
// ---------------------------------------------------------------------------

function statusTagClass(status) {
  if (status === "READY") return "tag-hi";
  return "";
}

function updateScopeBar() {
  const readyIds = new Set(
    state.documents.filter((d) => d.status === "READY").map((d) => d.id),
  );
  for (const id of [...state.selectedDocIds]) {
    if (!readyIds.has(id)) state.selectedDocIds.delete(id);
  }

  const count = state.selectedDocIds.size;
  if (count === 0) {
    el.scopeLabel.textContent = `scope: all READY (${readyIds.size})`;
    el.scopeClearBtn.classList.add("hidden");
  } else {
    el.scopeLabel.textContent = `scope: ${count} selected`;
    el.scopeClearBtn.classList.remove("hidden");
  }
}

function renderDocuments() {
  const docs = state.documents;
  const readyCount = docs.filter((d) => d.status === "READY").length;
  const activeCount = docs.filter((d) => d.status === "PENDING" || d.status === "PROCESSING").length;

  el.docSummary.textContent =
    activeCount > 0 ? `${readyCount}/${docs.length} (${activeCount} indexing)` : `${readyCount}/${docs.length} ready`;

  updateScopeBar();

  if (docs.length === 0) {
    el.documentList.innerHTML = '<div class="empty-msg">No documents indexed yet.</div>';
    return;
  }

  el.documentList.innerHTML = docs
    .map((doc) => {
      const isReady = doc.status === "READY";
      const isChecked = state.selectedDocIds.has(doc.id);
      const chunksLabel =
        doc.chunk_count !== null && doc.chunk_count !== undefined
          ? `${doc.chunk_count} chunks`
          : "—";

      return `
        <div
          class="doc-card ${isReady ? "selectable" : ""} ${isChecked ? "selected" : ""}"
          data-doc-id="${escapeHtml(doc.id)}"
          title="${isReady ? "Click card to toggle retrieval scope" : "Wait until READY to select"}"
        >
          <div class="doc-card-top">
            <label class="doc-select-label">
              <input
                type="checkbox"
                class="doc-checkbox"
                data-doc-id="${escapeHtml(doc.id)}"
                ${isChecked ? "checked" : ""}
                ${isReady ? "" : "disabled"}
              />
              <span class="doc-name">${escapeHtml(doc.filename)}</span>
            </label>
            <button
              type="button"
              class="doc-delete-btn"
              data-doc-id="${escapeHtml(doc.id)}"
              data-filename="${escapeHtml(doc.filename)}"
              title="Delete document"
              aria-label="Delete ${escapeHtml(doc.filename)}"
            >[x]</button>
          </div>
          <div class="doc-meta">
            <span class="tag ${statusTagClass(doc.status)}">${escapeHtml(doc.status)}</span>
            <span>${escapeHtml(chunksLabel)}</span>
          </div>
          ${doc.error_message ? `<div class="doc-error">${escapeHtml(doc.error_message)}</div>` : ""}
        </div>
      `;
    })
    .join("");
}

function syncPolling() {
  const hasActive = state.documents.some(
    (d) => d.status === "PENDING" || d.status === "PROCESSING",
  );
  if (hasActive && !state.pollTimer) {
    state.pollTimer = window.setInterval(pollActiveDocuments, 1500);
  } else if (!hasActive && state.pollTimer) {
    window.clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

async function pollActiveDocuments() {
  const activeDocs = state.documents.filter(
    (d) => d.status === "PENDING" || d.status === "PROCESSING",
  );
  if (activeDocs.length === 0) {
    syncPolling();
    return;
  }

  let changed = false;
  await Promise.all(
    activeDocs.map(async (doc) => {
      try {
        const res = await fetch(`/documents/${encodeURIComponent(doc.id)}/status`);
        if (!res.ok) return;
        const latest = await res.json();
        if (
          latest.status !== doc.status ||
          latest.chunk_count !== doc.chunk_count ||
          latest.error_message !== doc.error_message
        ) {
          doc.status = latest.status;
          doc.chunk_count = latest.chunk_count;
          doc.error_message = latest.error_message;
          changed = true;
        }
      } catch {
        // Keep polling on transient failures.
      }
    }),
  );

  if (changed) {
    renderDocuments();
  }
  syncPolling();
}

async function fetchDocuments() {
  try {
    const res = await fetch("/documents");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.documents = Array.isArray(data.items) ? data.items : [];
    renderDocuments();
    syncPolling();
  } catch (err) {
    el.docSummary.textContent = `err: ${err.message}`;
  }
}

async function uploadFile(file) {
  if (!file) return;
  showNotice(el.uploadFeedback, `uploading ${file.name}...`);

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch("/documents", { method: "POST", body: formData });
    const body = await res.json().catch(() => null);

    if (res.status === 202) {
      showNotice(el.uploadFeedback, `202 accepted: ${body.filename} (PENDING)`);
      await fetchDocuments();
      return;
    }

    if (res.status === 409) {
      const statusText = body?.detail?.status ? ` (${body.detail.status})` : "";
      showNotice(el.uploadFeedback, `409 duplicate SHA-256${statusText}`, true);
      await fetchDocuments();
      return;
    }

    showNotice(
      el.uploadFeedback,
      extractErrorMessage(body, `upload failed (HTTP ${res.status})`),
      true,
    );
  } catch (err) {
    showNotice(el.uploadFeedback, `upload failed: ${err.message}`, true);
  } finally {
    el.fileInput.value = "";
  }
}

async function deleteDocument(docId, filename) {
  try {
    const res = await fetch(`/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
    if (!res.ok && res.status !== 204) {
      const body = await res.json().catch(() => null);
      showNotice(
        el.uploadFeedback,
        extractErrorMessage(body, `delete failed (HTTP ${res.status})`),
        true,
      );
      return;
    }
    state.selectedDocIds.delete(docId);
    showNotice(el.uploadFeedback, `deleted ${filename} · cache invalidated`);
    await fetchDocuments();
  } catch (err) {
    showNotice(el.uploadFeedback, `delete failed: ${err.message}`, true);
  }
}

// ---------------------------------------------------------------------------
// Rendering: Answer, Citations, LangGraph Trace
// ---------------------------------------------------------------------------

function buildCacheTag(cacheStatus, similarity) {
  if (!cacheStatus) return "";
  const upper = String(cacheStatus).toUpperCase();
  if (upper === "HIT") {
    const simText =
      similarity !== null && similarity !== undefined && !Number.isNaN(Number(similarity))
        ? ` · ${Number(similarity).toFixed(3)}`
        : "";
    return `<span class="tag tag-hi">[X-Cache: HIT${simText}]</span>`;
  }
  return `<span class="tag">[X-Cache: ${escapeHtml(upper)}]</span>`;
}

function renderAnswerHeader({ grounded, streaming, cacheStatus, cacheSimilarity, mode, latencyMs, ttftMs }) {
  const tags = [];
  if (streaming) {
    tags.push('<span class="tag tag-hi">[Streaming]</span>');
  } else if (grounded) {
    tags.push('<span class="tag tag-solid">[Grounded]</span>');
  } else {
    tags.push('<span class="tag">[Abstained]</span>');
  }

  const modeLabel =
    mode === "stream" ? "/ask/stream" : mode === "agent" ? "/ask/agent" : "/ask";
  tags.push(`<span class="tag">[${modeLabel}]</span>`);

  const cacheTag = buildCacheTag(cacheStatus, cacheSimilarity);
  if (cacheTag) tags.push(cacheTag);

  el.answerBadges.innerHTML = tags.join("");

  const metrics = [];
  if (ttftMs !== null && ttftMs !== undefined) {
    metrics.push(`<span>TTFT <strong>${formatMs(ttftMs)}</strong></span>`);
  }
  if (latencyMs !== null && latencyMs !== undefined) {
    metrics.push(`<span><strong>${formatMs(latencyMs)}</strong></span>`);
  }
  el.answerMetrics.innerHTML = metrics.join("");
}

function renderAnswerBody(text, citations, { streaming = false } = {}) {
  const validIndices = new Set((citations || []).map((c) => Number(c.index)));
  const escaped = escapeHtml(text || "");

  const withChips = escaped.replace(/\[(\d+)\]/g, (match, num) => {
    const idx = Number(num);
    if (!validIndices.has(idx)) return match;
    return `<button type="button" class="cite-chip" data-cite="${idx}" title="Jump to citation [${idx}]">[${idx}]</button>`;
  });

  el.answerBody.innerHTML = streaming
    ? `${withChips}<span class="stream-cursor" aria-hidden="true"></span>`
    : withChips;
}

function renderCitations(citations, searchMode) {
  const items = citations || [];
  el.citationsCount.textContent = String(items.length);

  if (items.length === 0) {
    el.citationsList.innerHTML = '<div class="empty-msg">No passages cited.</div>';
    return;
  }

  const primaryLabel =
    searchMode === "vector" ? "Cos" : searchMode === "fts" ? "FTS" : "RRF";

  el.citationsList.innerHTML = items
    .map((cite) => {
      const pageLabel =
        cite.page !== null && cite.page !== undefined ? ` · p.${cite.page}` : "";
      const scores = [
        `<span>${primaryLabel} <strong>${Number(cite.score).toFixed(4)}</strong></span>`,
      ];
      if (cite.vector_score !== null && cite.vector_score !== undefined) {
        scores.push(`<span>Vec <strong>${Number(cite.vector_score).toFixed(3)}</strong></span>`);
      }
      if (cite.fts_score !== null && cite.fts_score !== undefined) {
        scores.push(`<span>FTS <strong>${Number(cite.fts_score).toFixed(3)}</strong></span>`);
      }

      return `
        <div class="citation-card" id="citation-card-${Number(cite.index)}">
          <div class="citation-top">
            <div class="citation-source">
              <span class="tag tag-hi">[${Number(cite.index)}]</span>
              <span>${escapeHtml(cite.filename)}${escapeHtml(pageLabel)}</span>
              <span class="meta-text">#${Number(cite.chunk_index)}</span>
            </div>
            <div class="citation-scores">${scores.join(" · ")}</div>
          </div>
          <blockquote class="citation-excerpt">${escapeHtml(cite.excerpt)}</blockquote>
        </div>
      `;
    })
    .join("");
}

function renderAgentTrace(trace) {
  if (!trace) {
    el.tracePanel.classList.add("hidden");
    return;
  }

  el.tracePanel.classList.remove("hidden");
  const abstainPart = trace.abstained
    ? ` · abstain=${trace.abstain_reason || "no_evidence"}`
    : "";
  el.traceSummary.textContent =
    `${trace.attempts} attempts · ${trace.rewrites_performed} rewrites · ${formatMs(trace.total_latency_ms)}${abstainPart}`;

  const nodes = trace.visited_nodes || [];
  el.traceFlow.innerHTML = nodes
    .map((node, idx) => {
      const cls = node === "grounded_generator" ? "tag tag-solid" : "tag tag-hi";
      const tag = `<span class="${cls}">${escapeHtml(node)}</span>`;
      return idx < nodes.length - 1 ? `${tag}<span class="trace-arrow">&rarr;</span>` : tag;
    })
    .join("");

  const queries = trace.queries_tried || [];
  if (queries.length > 0) {
    el.traceQueries.innerHTML = `
      <p class="trace-subtitle">Queries tried</p>
      <ol class="query-history">
        ${queries
          .map(
            (q, idx) => `
              <li>
                <span class="query-step-tag">${idx === 0 ? "[orig]" : `[rw#${idx}]`}</span>
                <span>${escapeHtml(q)}</span>
              </li>
            `,
          )
          .join("")}
      </ol>
    `;
  } else {
    el.traceQueries.innerHTML = "";
  }

  const steps = trace.step_latencies || [];
  const maxLatency = Math.max(1, ...steps.map((s) => Number(s.latency_ms) || 0));
  if (steps.length > 0) {
    el.traceSteps.innerHTML = `
      <p class="trace-subtitle">Step latencies</p>
      ${steps
        .map((step) => {
          const ms = Number(step.latency_ms) || 0;
          const attemptSuffix = step.attempt > 0 ? `#${step.attempt}` : "";
          return `
            <div class="step-row">
              <span class="step-node">${escapeHtml(step.node)}${escapeHtml(attemptSuffix)}</span>
              <span class="step-ms">${formatMs(ms)}</span>
              ${asciiBar(ms, maxLatency, 10)}
              <span class="step-detail">${escapeHtml(step.detail || "")}</span>
            </div>
          `;
        })
        .join("")}
    `;
  } else {
    el.traceSteps.innerHTML = "";
  }
}

// ---------------------------------------------------------------------------
// Query Execution (/ask, /ask/stream SSE, /ask/agent)
// ---------------------------------------------------------------------------

function setRunning(running) {
  el.askBtn.disabled = running;
  el.askBtn.textContent = running ? "..." : "Run";
  el.cancelBtn.classList.toggle("hidden", !running);
}

function buildPayload() {
  const payload = {
    question: el.questionInput.value.trim(),
    top_k: Math.max(1, Math.min(20, Number.parseInt(el.topK.value, 10) || 5)),
    search_mode: el.searchMode.value,
    use_cache: el.useCache.checked,
  };
  if (state.selectedDocIds.size > 0) {
    payload.document_ids = [...state.selectedDocIds];
  }
  if (state.mode === "agent") {
    payload.max_retries = Math.max(0, Math.min(5, Number.parseInt(el.maxRetries.value, 10) || 0));
  }
  return payload;
}

async function runStandardOrAgent(endpoint, payload, signal) {
  const startedAt = performance.now();
  const res = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });

  const body = await res.json().catch(() => null);
  if (!res.ok) {
    throw new Error(extractErrorMessage(body, `Request failed (HTTP ${res.status})`));
  }

  const latencyMs = performance.now() - startedAt;
  const cacheStatus = res.headers.get("x-cache");
  const cacheSimilarity = res.headers.get("x-cache-similarity");

  renderAnswerHeader({
    grounded: Boolean(body.grounded),
    streaming: false,
    cacheStatus,
    cacheSimilarity,
    mode: state.mode,
    latencyMs,
  });
  renderAnswerBody(body.answer, body.citations, { streaming: false });
  renderCitations(body.citations, payload.search_mode);
  renderAgentTrace(body.agent_trace || null);
}

function parseSseFrames(rawChunk, carryBuffer) {
  const combined = (carryBuffer + rawChunk).replace(/\r\n/g, "\n");
  const parts = combined.split("\n\n");
  const remainder = parts.pop() ?? "";
  const events = [];

  for (const frame of parts) {
    if (!frame.trim()) continue;
    let eventName = "message";
    const dataLines = [];
    for (const line of frame.split("\n")) {
      if (line.startsWith("event:")) {
        eventName = line.slice("event:".length).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice("data:".length).trimStart());
      }
    }
    if (dataLines.length > 0) {
      events.push({ event: eventName, data: dataLines.join("\n") });
    }
  }

  return { events, remainder };
}

async function runStreamQuery(payload, signal) {
  const startedAt = performance.now();
  let ttftMs = null;
  let accumulatedText = "";
  let cacheStatus = null;
  let cacheSimilarity = null;
  let receivedDone = false;

  const res = await fetch("/ask/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });

  if (!res.ok) {
    const errBody = await res.json().catch(() => null);
    throw new Error(extractErrorMessage(errBody, `Stream failed (HTTP ${res.status})`));
  }

  cacheStatus = res.headers.get("x-cache");
  cacheSimilarity = res.headers.get("x-cache-similarity");

  renderAgentTrace(null);
  renderCitations([], payload.search_mode);
  renderAnswerHeader({
    grounded: false,
    streaming: true,
    cacheStatus,
    cacheSimilarity,
    mode: "stream",
    latencyMs: null,
    ttftMs: null,
  });
  renderAnswerBody("", [], { streaming: true });

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const handleEvent = ({ event, data }) => {
    let parsed;
    try {
      parsed = JSON.parse(data);
    } catch {
      return;
    }

    if (event === "metadata") {
      if (parsed.cache_hit) {
        cacheStatus = "HIT";
        cacheSimilarity = parsed.cache_similarity;
      }
      renderAnswerHeader({
        grounded: false,
        streaming: true,
        cacheStatus,
        cacheSimilarity,
        mode: "stream",
        latencyMs: null,
        ttftMs,
      });
    } else if (event === "token") {
      if (ttftMs === null) {
        ttftMs = performance.now() - startedAt;
      }
      accumulatedText += parsed.delta || "";
      renderAnswerHeader({
        grounded: false,
        streaming: true,
        cacheStatus,
        cacheSimilarity,
        mode: "stream",
        latencyMs: performance.now() - startedAt,
        ttftMs,
      });
      renderAnswerBody(accumulatedText, [], { streaming: true });
    } else if (event === "done") {
      receivedDone = true;
      const totalMs = performance.now() - startedAt;
      if (parsed.cache_hit) {
        cacheStatus = "HIT";
        cacheSimilarity = parsed.cache_similarity;
      }
      renderAnswerHeader({
        grounded: Boolean(parsed.grounded),
        streaming: false,
        cacheStatus,
        cacheSimilarity,
        mode: "stream",
        latencyMs: totalMs,
        ttftMs,
      });
      renderAnswerBody(parsed.answer, parsed.citations, { streaming: false });
      renderCitations(parsed.citations, payload.search_mode);
    } else if (event === "error") {
      throw new Error(parsed.detail || "Stream error occurred");
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (value) {
      const chunkText = decoder.decode(value, { stream: !done });
      const { events, remainder } = parseSseFrames(chunkText, buffer);
      buffer = remainder;
      for (const evt of events) {
        handleEvent(evt);
      }
    }
    if (done) {
      const tail = decoder.decode();
      if (tail || buffer.trim()) {
        const { events } = parseSseFrames(`${tail}\n\n`, buffer);
        for (const evt of events) {
          handleEvent(evt);
        }
      }
      break;
    }
  }

  if (!receivedDone) {
    renderAnswerHeader({
      grounded: false,
      streaming: false,
      cacheStatus,
      cacheSimilarity,
      mode: "stream",
      latencyMs: performance.now() - startedAt,
      ttftMs,
    });
    renderAnswerBody(accumulatedText || "(stream ended early)", [], { streaming: false });
  }
}

async function handleQuerySubmit(event) {
  event.preventDefault();
  const payload = buildPayload();
  if (!payload.question) return;

  if (state.activeController) {
    state.activeController.abort();
  }
  const controller = new AbortController();
  state.activeController = controller;

  hideNotice(el.queryError);
  el.resultPlaceholder.classList.add("hidden");
  el.resultContainer.classList.remove("hidden");
  setRunning(true);

  if (state.mode !== "stream") {
    renderAgentTrace(null);
    renderCitations([], payload.search_mode);
    renderAnswerHeader({
      grounded: false,
      streaming: true,
      cacheStatus: null,
      cacheSimilarity: null,
      mode: state.mode,
      latencyMs: null,
    });
    renderAnswerBody(
      state.mode === "agent"
        ? "running langgraph agent (retrieve -> grade -> rewrite/generate)..."
        : "retrieving context and generating grounded answer...",
      [],
      { streaming: true },
    );
  }

  try {
    if (state.mode === "stream") {
      await runStreamQuery(payload, controller.signal);
    } else if (state.mode === "agent") {
      await runStandardOrAgent("/ask/agent", payload, controller.signal);
    } else {
      await runStandardOrAgent("/ask", payload, controller.signal);
    }
  } catch (err) {
    if (err.name === "AbortError") {
      showNotice(el.queryError, "request aborted.");
    } else {
      showNotice(el.queryError, err.message || "unexpected error while querying API.", true);
    }
  } finally {
    if (state.activeController === controller) {
      state.activeController = null;
      setRunning(false);
    }
  }
}

// ---------------------------------------------------------------------------
// Event Wiring & Keyboard Shortcuts
// ---------------------------------------------------------------------------

function setMode(mode) {
  state.mode = mode;
  for (const btn of el.modeButtons) {
    const active = btn.dataset.mode === mode;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  }
  el.maxRetriesControl.classList.toggle("hidden", mode !== "agent");
}

el.modeButtons.forEach((btn) => {
  btn.addEventListener("click", () => setMode(btn.dataset.mode));
});

el.healthBtn.addEventListener("click", checkHealth);
el.refreshDocsBtn.addEventListener("click", fetchDocuments);

el.scopeClearBtn.addEventListener("click", () => {
  state.selectedDocIds.clear();
  renderDocuments();
});

el.dropzone.addEventListener("click", () => el.fileInput.click());
el.dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    el.fileInput.click();
  }
});
el.fileInput.addEventListener("change", () => {
  if (el.fileInput.files && el.fileInput.files[0]) {
    uploadFile(el.fileInput.files[0]);
  }
});
el.dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  el.dropzone.classList.add("dragover");
});
el.dropzone.addEventListener("dragleave", () => el.dropzone.classList.remove("dragover"));
el.dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  el.dropzone.classList.remove("dragover");
  const file = e.dataTransfer?.files?.[0];
  if (file) uploadFile(file);
});

el.documentList.addEventListener("change", (e) => {
  const checkbox = e.target.closest(".doc-checkbox");
  if (!checkbox) return;
  const docId = checkbox.dataset.docId;
  if (checkbox.checked) {
    state.selectedDocIds.add(docId);
  } else {
    state.selectedDocIds.delete(docId);
  }
  renderDocuments();
});

el.documentList.addEventListener("click", (e) => {
  const deleteBtn = e.target.closest(".doc-delete-btn");
  if (deleteBtn) {
    const { docId, filename } = deleteBtn.dataset;
    if (window.confirm(`Delete "${filename}" and its indexed chunks?`)) {
      deleteDocument(docId, filename);
    }
    return;
  }

  // Native label/checkbox clicks are already handled by the `change` listener.
  if (e.target.closest(".doc-select-label")) return;

  const card = e.target.closest(".doc-card.selectable");
  if (!card) return;

  const docId = card.dataset.docId;
  if (state.selectedDocIds.has(docId)) {
    state.selectedDocIds.delete(docId);
  } else {
    state.selectedDocIds.add(docId);
  }
  renderDocuments();
});

el.queryForm.addEventListener("submit", handleQuerySubmit);
el.cancelBtn.addEventListener("click", () => {
  if (state.activeController) state.activeController.abort();
});
el.questionInput.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    el.queryForm.requestSubmit();
  }
});

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && state.activeController) {
    state.activeController.abort();
    return;
  }
  if (e.altKey && e.key === "1") {
    e.preventDefault();
    setMode("stream");
  } else if (e.altKey && e.key === "2") {
    e.preventDefault();
    setMode("standard");
  } else if (e.altKey && e.key === "3") {
    e.preventDefault();
    setMode("agent");
  }
});

el.presetChips.forEach((chip) => {
  chip.addEventListener("click", () => {
    if (chip.dataset.modeHint) {
      setMode(chip.dataset.modeHint);
    }
    el.questionInput.value = chip.dataset.q || "";
    el.questionInput.focus();
  });
});

el.answerBody.addEventListener("click", (e) => {
  const chip = e.target.closest(".cite-chip");
  if (!chip) return;
  const card = document.getElementById(`citation-card-${chip.dataset.cite}`);
  if (!card) return;
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  card.classList.remove("pulse");
  void card.offsetWidth;
  card.classList.add("pulse");
  window.setTimeout(() => card.classList.remove("pulse"), 1400);
});

// Initial bootstrap
setMode("stream");
loadRuntimeInfo();
checkHealth();
fetchDocuments();
