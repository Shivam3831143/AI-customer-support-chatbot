/* Frontend controller for AI Customer Support Chatbot (MongoDB + Vector Store + 4-Role RBAC) */

const PROJECT_ID = "ai-support-chatbot";

const DEMO_CREDENTIALS = {
  admin: { email: "admin@supportai.local", password: "Admin@123" },
  operator: { email: "operator@supportai.local", password: "Operator@123" },
  analyst: { email: "analyst@supportai.local", password: "Analyst@123" },
  customer: { email: "customer@supportai.local", password: "Customer@123" },
};

const MODULE_META = {
  chat_interface: {
    endpoint: "/api/chat-interface",
    title: "Chat Interface Dashboard",
    subtitle: "Interactive session logs, PII scrubbing checks, and validation controls",
  },
  nlp_pipeline: {
    endpoint: "/api/nlp-pipeline",
    title: "NLP Pipeline Dashboard",
    subtitle: "Keyword extraction, entity recognition, sentiment, and PII masking metrics",
  },
  intent_classifier: {
    endpoint: "/api/intent-classifier",
    title: "Intent Classifier Dashboard",
    subtitle: "Scikit-learn TF-IDF classifier predictions, threshold, and accuracy benchmark",
  },
  action_server: {
    endpoint: "/api/action-server",
    title: "Action Server Dashboard",
    subtitle: "Automated order lookups, refunds, password resets, and KB-backed responses",
  },
  handover_system: {
    endpoint: "/api/handover-system",
    title: "Handover System Dashboard",
    subtitle: "Human escalation queue, priority triage, and agent resolution tracking",
  },
};

const state = {
  token: localStorage.getItem("supportai_token") || "",
  user: null,
  activeView: "chat",
  activeSessionId: null,
  sessions: [],
};

const $ = (id) => document.getElementById(id);

function setLoading(on) {
  $("global-loader").classList.toggle("hidden", !on);
}

function toast(message, type = "info") {
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  $("toast-container").appendChild(el);
  setTimeout(() => el.remove(), 4000);
}

async function api(path, options = {}) {
  setLoading(true);
  try {
    const isFormData = options.body instanceof FormData;
    const headers = isFormData
      ? { ...(options.headers || {}) }
      : { "Content-Type": "application/json", ...(options.headers || {}) };
    if (state.token) {
      headers.Authorization = `Bearer ${state.token}`;
    }
    const res = await fetch(path, { ...options, headers });
    const data = await res.json().catch(() => ({}));
    if (res.status === 401) {
      logoutLocal();
      throw new Error(data.detail || "Session expired. Please sign in again.");
    }
    if (!res.ok) {
      throw new Error(data.error || data.detail || `Request failed (${res.status})`);
    }
    return data;
  } finally {
    setLoading(false);
  }
}

function logoutLocal() {
  state.token = "";
  state.user = null;
  localStorage.removeItem("supportai_token");
  $("app-shell").classList.add("hidden");
  $("auth-screen").classList.remove("hidden");
}

async function signIn(email, password) {
  const data = await api("/api/auth/login", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });
  state.token = data.access_token;
  state.user = data.user;
  localStorage.setItem("supportai_token", state.token);
  enterWorkspace();
  toast(`Signed in as ${data.user.name} (${data.user.role})`, "success");
}

function enterWorkspace() {
  $("auth-screen").classList.add("hidden");
  $("app-shell").classList.remove("hidden");
  $("user-name").textContent = state.user.name;
  $("user-role-badge").textContent = state.user.role;
  $("user-avatar").textContent = state.user.name.slice(0, 1).toUpperCase();

  const role = state.user.role;
  const isStaff = role === "admin" || role === "operator" || role === "analyst";
  const canWriteOps = role === "admin" || role === "operator";
  const canWriteChat = role !== "analyst";

  document.querySelectorAll(".staff-only").forEach((el) => {
    el.classList.toggle("hidden", !isStaff);
  });
  document.querySelectorAll(".operator-write-only").forEach((el) => {
    el.classList.toggle("hidden", !canWriteOps);
  });
  document.querySelectorAll(".write-chat-only, .upload-allowed-only").forEach((el) => {
    el.classList.toggle("hidden", !canWriteChat);
  });

  switchView(role === "analyst" ? "analytics" : "chat");
}

function switchView(view) {
  state.activeView = view;
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === view);
  });

  $("view-chat").classList.toggle("hidden", view !== "chat");
  $("view-documents").classList.toggle("hidden", view !== "documents");
  $("view-analytics").classList.toggle("hidden", view !== "analytics");
  $("view-module").classList.toggle(
    "hidden",
    view === "chat" || view === "documents" || view === "analytics"
  );

  if (view === "chat") {
    $("view-title").textContent = "Live Chat Assistant";
    $("view-subtitle").textContent = "Real-time NLU support with PII scrubbing, Vector KB & handover routing";
    loadChatSessions();
  } else if (view === "documents") {
    $("view-title").textContent = "Knowledge Base & Documents";
    $("view-subtitle").textContent = "PDF/DOCX/TXT ingestion with PII masking & Vector Store semantic search";
    loadDocumentsView();
  } else if (view === "analytics") {
    $("view-title").textContent = "Analytics & Compliance Audit";
    $("view-subtitle").textContent = "Real-time KPIs, intent breakdown, and immutable compliance audit trail";
    loadAnalyticsView();
  } else if (MODULE_META[view]) {
    $("view-title").textContent = MODULE_META[view].title;
    $("view-subtitle").textContent = MODULE_META[view].subtitle;
    renderModuleSpecialPanel(view);
    loadModuleRecords(view);
  }
}

// ---- Chat Workspace ----
async function loadChatSessions() {
  try {
    const data = await api("/api/chat/sessions");
    state.sessions = data.sessions || [];
    const list = $("session-list");
    list.innerHTML = "";
    if (!state.sessions.length) {
      list.innerHTML = `<div class="muted">No conversations yet.</div>`;
      return;
    }
    if (!state.activeSessionId || !state.sessions.some((s) => s.session_id === state.activeSessionId)) {
      state.activeSessionId = state.sessions[0].session_id;
    }
    for (const s of state.sessions) {
      const btn = document.createElement("button");
      btn.className = `session-item ${s.session_id === state.activeSessionId ? "active" : ""}`;
      btn.innerHTML = `
        <div class="session-item-title">${escapeHtml(s.title)}</div>
        <div class="session-item-meta">${escapeHtml(s.status)} • ${escapeHtml(s.last_intent || "new")}</div>
      `;
      btn.onclick = () => {
        state.activeSessionId = s.session_id;
        loadChatSessions();
        loadSessionMessages(s.session_id);
      };
      list.appendChild(btn);
    }
    loadSessionMessages(state.activeSessionId);
  } catch (err) {
    toast(err.message, "error");
  }
}

async function loadSessionMessages(sessionId) {
  if (!sessionId) return;
  try {
    const data = await api(`/api/chat/sessions/${sessionId}/messages`);
    $("active-session-title").textContent = data.session.title;
    const pill = $("active-session-status");
    pill.textContent = data.session.status;
    pill.className = `status-pill status-${data.session.status}`;

    const box = $("chat-messages");
    box.innerHTML = "";
    if (!data.messages.length) {
      box.innerHTML = `<div class="empty-state">Session ready. Type a customer query below!</div>`;
      return;
    }
    for (const m of data.messages) {
      const div = document.createElement("div");
      div.className = `msg-bubble ${m.sender === "user" ? "msg-user" : "msg-assistant"}`;
      const meta = m.sender === "user"
        ? `Intent: ${m.intent || "-"} (${Math.round((m.confidence || 0) * 100)}%) • ${m.latency_ms || 0}ms${m.pii_redacted ? ` • ${m.pii_redacted} PII masked` : ""}`
        : `Handled by: ${m.metadata?.handled_by || "assistant"}`;
      div.innerHTML = `<div>${escapeHtml(m.content)}</div><div class="msg-meta">${escapeHtml(meta)}</div>`;
      box.appendChild(div);
    }
    box.scrollTop = box.scrollHeight;
  } catch (err) {
    toast(err.message, "error");
  }
}

function renderTrace(trace) {
  const nlp = trace.nlp_pipeline;
  const clf = trace.intent_classifier;
  const kbList = (trace.kb_matches || []).map((m) => `${m.title} (${m.score})`).join(", ") || "none";
  const routeBox = trace.handover_record
    ? `Escalated to Handover Ticket <b>${escapeHtml(trace.handover_record.handover_system_id)}</b> (Priority: ${escapeHtml(trace.handover_record.details.priority)})`
    : `Fulfilled by Action Server: <b>${escapeHtml(trace.action_record?.details?.action_name || "none")}</b>`;

  $("pipeline-trace").innerHTML = `
    <div class="trace-box">
      <h4>1. PII Scrubbing &amp; NLP</h4>
      <div><b>Scrubbed:</b> ${escapeHtml(nlp.scrubbed_text)}</div>
      <div><b>PII Masked:</b> ${nlp.pii_redacted_total}</div>
      <div><b>Keywords:</b> ${escapeHtml((nlp.keywords || []).join(", ") || "none")}</div>
      <div><b>Sentiment:</b> ${escapeHtml(nlp.sentiment)}</div>
    </div>
    <div class="trace-box">
      <h4>2. Intent Classifier (${escapeHtml(clf.model)})</h4>
      <div><b>Intent:</b> ${escapeHtml(clf.predicted_intent)}</div>
      <div><b>Confidence:</b> ${(clf.confidence * 100).toFixed(1)}% (Threshold ${(clf.threshold * 100).toFixed(0)}%)</div>
      <div><b>Total Latency:</b> ${trace.total_latency_ms} ms (&lt; 1500 ms limit)</div>
    </div>
    <div class="trace-box">
      <h4>3. Vector KB &amp; Routing</h4>
      <div><b>KB Hits:</b> ${escapeHtml(kbList)}</div>
      <div>${routeBox}</div>
    </div>
  `;
}

// ---- Documents & Vector Store ----
async function loadDocumentsView() {
  const isStaff = ["admin", "operator", "analyst"].includes(state.user?.role);
  if (!isStaff) {
    $("vector-stats-badge").textContent = "Vector Store ready for semantic search";
    return;
  }
  try {
    const data = await api("/api/documents");
    const st = data.vector_stats;
    $("vector-stats-badge").textContent = `${st.total_documents} docs • ${st.total_chunks} chunks (${st.encoder})`;
    $("doc-count-label").textContent = `${data.count} uploaded documents`;

    const tbody = $("doc-table-body");
    tbody.innerHTML = "";
    for (const d of data.documents || []) {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${escapeHtml(d.title)}</td>
        <td><code>${escapeHtml(d.filename)}</code></td>
        <td>${d.chunk_count}</td>
        <td>${d.pii_redacted}</td>
        <td>${escapeHtml(d.uploaded_by)}</td>
        <td>${escapeHtml(d.createdAt.slice(0, 19).replace("T", " "))}</td>
      `;
      tbody.appendChild(tr);
    }
  } catch (err) {
    toast(err.message, "error");
  }
}

// ---- Module Dashboards ----
function renderModuleSpecialPanel(moduleKey) {
  const panel = $("module-special-panel");
  panel.innerHTML = "";
  if (!["admin", "operator"].includes(state.user?.role)) return;

  if (moduleKey === "nlp_pipeline") {
    panel.innerHTML = `
      <div class="card special-row">
        <input id="nlp-test-input" type="text" placeholder="Test NLP & PII scrubbing (e.g. Email bob@test.com on ORD-1042)" />
        <button class="btn btn-primary" id="nlp-run-btn">Run NLP Pipeline</button>
      </div>`;
    $("nlp-run-btn").onclick = async () => {
      const text = $("nlp-test-input").value.trim();
      if (!text) return toast("Enter sample text first.", "error");
      try {
        const res = await api("/api/nlp-pipeline", {
          method: "POST",
          body: JSON.stringify({ action: "analyze", data: { text }, projectId: PROJECT_ID }),
        });
        toast(`${res.message} (${res.result.latency_ms}ms, PII masked: ${res.result.pii_redacted_total})`, "success");
        loadModuleRecords(moduleKey);
      } catch (err) { toast(err.message, "error"); }
    };
  } else if (moduleKey === "intent_classifier") {
    panel.innerHTML = `
      <div class="card special-row">
        <input id="clf-test-input" type="text" placeholder="Test query for Intent Classifier..." />
        <button class="btn btn-primary" id="clf-run-btn">Classify Intent</button>
        <button class="btn btn-outline" id="clf-eval-btn">Run Accuracy Benchmark</button>
      </div>`;
    $("clf-run-btn").onclick = async () => {
      const text = $("clf-test-input").value.trim();
      if (!text) return toast("Enter a query to classify.", "error");
      try {
        const res = await api("/api/intent-classifier", {
          method: "POST",
          body: JSON.stringify({ action: "classify", data: { text }, projectId: PROJECT_ID }),
        });
        toast(`Predicted: ${res.result.predicted_intent} (${(res.result.confidence * 100).toFixed(1)}%)`, "success");
        loadModuleRecords(moduleKey);
      } catch (err) { toast(err.message, "error"); }
    };
    $("clf-eval-btn").onclick = async () => {
      try {
        const res = await api("/api/intent-classifier", {
          method: "POST",
          body: JSON.stringify({ action: "evaluate_model", data: {}, projectId: PROJECT_ID }),
        });
        const b = res.result;
        toast(`Benchmark Accuracy: ${(b.accuracy * 100).toFixed(1)}% (${b.correct}/${b.samples}), Avg Latency: ${b.avg_latency_ms}ms`, "success");
        loadModuleRecords(moduleKey);
      } catch (err) { toast(err.message, "error"); }
    };
  } else if (moduleKey === "action_server") {
    panel.innerHTML = `
      <div class="card special-row">
        <input id="act-order-id" type="text" placeholder="Order ID (e.g. ORD-1042, ORD-3091)" value="ORD-1042" />
        <button class="btn btn-primary" id="act-lookup-btn">Lookup Order</button>
        <button class="btn btn-outline" id="act-refund-btn">Issue Refund</button>
      </div>`;
    $("act-lookup-btn").onclick = async () => {
      try {
        const res = await api("/api/action-server", {
          method: "POST",
          body: JSON.stringify({ action: "lookup_order_status", data: { order_id: $("act-order-id").value }, projectId: PROJECT_ID }),
        });
        toast(res.record.details.result, "success");
        loadModuleRecords(moduleKey);
      } catch (err) { toast(err.message, "error"); }
    };
    $("act-refund-btn").onclick = async () => {
      try {
        const res = await api("/api/action-server", {
          method: "POST",
          body: JSON.stringify({ action: "issue_refund", data: { order_id: $("act-order-id").value }, projectId: PROJECT_ID }),
        });
        toast(res.record.details.result, "success");
        loadModuleRecords(moduleKey);
      } catch (err) { toast(err.message, "error"); }
    };
  } else if (moduleKey === "handover_system") {
    panel.innerHTML = `
      <div class="card special-row">
        <input id="ho-reason" type="text" placeholder="Escalation reason..." />
        <select id="ho-priority">
          <option value="medium">Medium Priority</option>
          <option value="high">High Priority</option>
          <option value="critical">Critical Priority</option>
        </select>
        <button class="btn btn-primary" id="ho-escalate-btn">Create Escalation</button>
      </div>`;
    $("ho-escalate-btn").onclick = async () => {
      const reason = $("ho-reason").value.trim() || "Operator escalated ticket";
      try {
        const res = await api("/api/handover-system", {
          method: "POST",
          body: JSON.stringify({
            action: "escalate",
            data: { reason, priority: $("ho-priority").value },
            projectId: PROJECT_ID,
          }),
        });
        toast(res.message, "success");
        loadModuleRecords(moduleKey);
      } catch (err) { toast(err.message, "error"); }
    };
  }
}

async function loadModuleRecords(moduleKey) {
  const meta = MODULE_META[moduleKey];
  if (!meta) return;
  const search = encodeURIComponent($("mod-search").value.trim());
  const statusVal = encodeURIComponent($("mod-status-filter").value);
  const [sortBy, sortDir] = $("mod-sort").value.split(":");

  try {
    const data = await api(
      `${meta.endpoint}?search=${search}&status=${statusVal}&sort_by=${sortBy}&sort_dir=${sortDir}`
    );
    const records = data.records || [];
    $("module-record-count").textContent = `${records.length} records`;

    const counts = { total: records.length, active: 0, pending: 0, completed: 0 };
    records.forEach((r) => {
      if (counts[r.status] !== undefined) counts[r.status] += 1;
    });
    $("module-summary-cards").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Total Records</div><div class="kpi-value">${counts.total}</div></div>
      <div class="kpi-card"><div class="kpi-label">Active</div><div class="kpi-value">${counts.active}</div></div>
      <div class="kpi-card"><div class="kpi-label">Pending</div><div class="kpi-value">${counts.pending}</div></div>
      <div class="kpi-card"><div class="kpi-label">Completed</div><div class="kpi-value">${counts.completed}</div></div>
    `;

    const canWriteOps = ["admin", "operator"].includes(state.user?.role);
    const canDelete = state.user?.role === "admin";
    const tbody = $("module-table-body");
    tbody.innerHTML = "";
    for (const r of records) {
      const tr = document.createElement("tr");
      const canResolve = canWriteOps && moduleKey === "handover_system" && r.status !== "completed";
      tr.innerHTML = `
        <td><code>${escapeHtml(r.id)}</code></td>
        <td><span class="status-pill status-${escapeHtml(r.status)}">${escapeHtml(r.status)}</span></td>
        <td class="json-preview">${escapeHtml(JSON.stringify(r.details))}</td>
        <td>${escapeHtml(r.createdAt.slice(0, 19).replace("T", " "))}</td>
        <td>
          ${canResolve ? `<button class="btn btn-primary btn-sm" data-resolve="${escapeHtml(r.id)}">Resolve</button>` : ""}
          ${canDelete ? `<button class="btn btn-outline btn-sm" data-delete="${escapeHtml(r.id)}">Delete</button>` : ""}
        </td>
      `;
      tbody.appendChild(tr);
    }

    tbody.querySelectorAll("[data-resolve]").forEach((btn) => {
      btn.onclick = async () => {
        try {
          const res = await api(meta.endpoint, {
            method: "POST",
            body: JSON.stringify({ action: "resolve", data: { id: btn.dataset.resolve }, projectId: PROJECT_ID }),
          });
          toast(res.message, "success");
          loadModuleRecords(moduleKey);
        } catch (err) { toast(err.message, "error"); }
      };
    });

    tbody.querySelectorAll("[data-delete]").forEach((btn) => {
      btn.onclick = async () => {
        try {
          const res = await api(meta.endpoint, {
            method: "POST",
            body: JSON.stringify({ action: "delete", data: { id: btn.dataset.delete }, projectId: PROJECT_ID }),
          });
          toast(res.message, "success");
          loadModuleRecords(moduleKey);
        } catch (err) { toast(err.message, "error"); }
      };
    });
  } catch (err) {
    toast(err.message, "error");
  }
}

// ---- Analytics & Compliance Audit ----
async function loadAnalyticsView() {
  try {
    const modFilter = encodeURIComponent($("audit-module-filter").value);
    const [analyticsData, auditData] = await Promise.all([
      api("/api/analytics"),
      api(`/api/audit-logs?module=${modFilter}&limit=50`),
    ]);
    const k = analyticsData.live_kpis;
    $("analytics-kpis").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">DB / Vector</div><div class="kpi-value" style="font-size:1.05rem;">${escapeHtml(k.db_backend)} • ${k.vector_store.total_chunks} chunks</div></div>
      <div class="kpi-card"><div class="kpi-label">Total Sessions</div><div class="kpi-value">${k.total_sessions}</div></div>
      <div class="kpi-card"><div class="kpi-label">Automation Rate</div><div class="kpi-value">${(k.automation_resolution_rate * 100).toFixed(1)}%</div></div>
      <div class="kpi-card"><div class="kpi-label">Avg Latency</div><div class="kpi-value">${k.avg_inference_latency_ms} ms</div></div>
      <div class="kpi-card"><div class="kpi-label">PII Masked</div><div class="kpi-value">${k.pii_redacted_total}</div></div>
      <div class="kpi-card"><div class="kpi-label">Audit Events</div><div class="kpi-value">${k.audit_log_count}</div></div>
    `;

    renderBars("intent-chart", k.intent_distribution);
    renderBars("collection-chart", k.collection_counts);

    const tbody = $("audit-table-body");
    tbody.innerHTML = "";
    for (const log of auditData.logs || []) {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${escapeHtml(log.createdAt.slice(0, 19).replace("T", " "))}</td>
        <td><code>${escapeHtml(log.actor_id)}</code></td>
        <td>${escapeHtml(log.actor_role)}</td>
        <td>${escapeHtml(log.module)}</td>
        <td>${escapeHtml(log.action)}</td>
        <td><span class="status-pill status-${log.outcome === "success" ? "completed" : "pending"}">${escapeHtml(log.outcome)}</span></td>
      `;
      tbody.appendChild(tr);
    }
  } catch (err) {
    toast(err.message, "error");
  }
}

function renderBars(containerId, countsObj) {
  const el = $(containerId);
  const entries = Object.entries(countsObj || {});
  if (!entries.length) {
    el.innerHTML = `<div class="muted">No data recorded yet.</div>`;
    return;
  }
  const maxVal = Math.max(...entries.map(([, v]) => v), 1);
  el.innerHTML = entries
    .map(([label, val]) => {
      const pct = Math.round((val / maxVal) * 100);
      return `
        <div class="bar-row">
          <span>${escapeHtml(label)}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
          <span>${val}</span>
        </div>`;
    })
    .join("");
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// ---- Event Bindings ----
$("login-form").onsubmit = async (e) => {
  e.preventDefault();
  try {
    await signIn($("login-email").value.trim(), $("login-password").value);
  } catch (err) {
    toast(err.message, "error");
  }
};

document.querySelectorAll("[data-demo-role]").forEach((btn) => {
  btn.onclick = async () => {
    const creds = DEMO_CREDENTIALS[btn.dataset.demoRole];
    $("login-email").value = creds.email;
    $("login-password").value = creds.password;
    try {
      await signIn(creds.email, creds.password);
    } catch (err) {
      toast(err.message, "error");
    }
  };
});

$("logout-btn").onclick = async () => {
  try {
    await api("/api/auth/logout", { method: "POST" });
  } catch (_) {}
  logoutLocal();
};

document.querySelectorAll(".nav-item").forEach((btn) => {
  btn.onclick = () => switchView(btn.dataset.view);
});

$("refresh-btn").onclick = () => switchView(state.activeView);

$("new-chat-btn").onclick = async () => {
  try {
    const res = await api("/api/chat/sessions", {
      method: "POST",
      body: JSON.stringify({ title: "Support Conversation", projectId: PROJECT_ID }),
    });
    state.activeSessionId = res.session.session_id;
    await loadChatSessions();
    toast("New chat session created", "success");
  } catch (err) {
    toast(err.message, "error");
  }
};

document.querySelectorAll(".chip-btn").forEach((btn) => {
  btn.onclick = () => {
    $("chat-input").value = btn.dataset.prompt;
    $("chat-input").focus();
  };
});

$("chat-form").onsubmit = async (e) => {
  e.preventDefault();
  const message = $("chat-input").value.trim();
  if (!message) return;
  $("chat-input").value = "";
  $("chat-send-btn").disabled = true;
  try {
    const res = await api("/api/chat/message", {
      method: "POST",
      body: JSON.stringify({
        message,
        session_id: state.activeSessionId,
        projectId: PROJECT_ID,
      }),
    });
    state.activeSessionId = res.session_id;
    renderTrace(res.pipeline_trace);
    await loadChatSessions();
  } catch (err) {
    toast(err.message, "error");
  } finally {
    $("chat-send-btn").disabled = false;
  }
};

$("doc-upload-form").onsubmit = async (e) => {
  e.preventDefault();
  const fileInput = $("doc-file");
  if (!fileInput.files.length) return toast("Please choose a file.", "error");
  const formData = new FormData();
  formData.append("file", fileInput.files[0]);
  formData.append("title", $("doc-title").value.trim());
  try {
    const res = await api("/api/documents/upload", { method: "POST", body: formData });
    toast(res.message, "success");
    $("doc-title").value = "";
    fileInput.value = "";
    loadDocumentsView();
  } catch (err) {
    toast(err.message, "error");
  }
};

$("doc-search-form").onsubmit = async (e) => {
  e.preventDefault();
  const query = $("doc-search-query").value.trim();
  if (!query) return;
  try {
    const res = await api("/api/documents/search", {
      method: "POST",
      body: JSON.stringify({ query, top_k: 4 }),
    });
    const box = $("doc-search-results");
    if (!res.matches.length) {
      box.innerHTML = `<p class="muted">No matching chunks found in Vector Store.</p>`;
      return;
    }
    box.innerHTML = res.matches
      .map(
        (m) => `
      <div class="trace-box">
        <h4>${escapeHtml(m.title)} (Score: ${m.score})</h4>
        <div>${escapeHtml(m.text)}</div>
      </div>`
      )
      .join("");
  } catch (err) {
    toast(err.message, "error");
  }
};

$("mod-search").oninput = () => loadModuleRecords(state.activeView);
$("mod-status-filter").onchange = () => loadModuleRecords(state.activeView);
$("mod-sort").onchange = () => loadModuleRecords(state.activeView);
$("mod-execute-btn").onclick = async () => {
  const meta = MODULE_META[state.activeView];
  if (!meta) return;
  try {
    const res = await api(meta.endpoint, {
      method: "POST",
      body: JSON.stringify({ action: "execute", data: {}, projectId: PROJECT_ID }),
    });
    toast(res.message, "success");
    loadModuleRecords(state.activeView);
  } catch (err) {
    toast(err.message, "error");
  }
};

$("snapshot-kpi-btn").onclick = async () => {
  try {
    const res = await api("/api/analytics", {
      method: "POST",
      body: JSON.stringify({ action: "compute_kpis", data: {}, projectId: PROJECT_ID }),
    });
    toast(res.message, "success");
    loadAnalyticsView();
  } catch (err) {
    toast(err.message, "error");
  }
};

$("audit-module-filter").onchange = () => loadAnalyticsView();

(async function bootstrap() {
  if (!state.token) return;
  try {
    const res = await api("/api/auth/me");
    state.user = res.user;
    enterWorkspace();
  } catch (_) {
    logoutLocal();
  }
})();
