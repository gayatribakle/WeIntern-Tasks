(() => {
  const messagesEl = document.getElementById("chat-messages");
  const quickRepliesEl = document.getElementById("quick-replies");
  const statusBannerEl = document.getElementById("status-banner");
  const chatForm = document.getElementById("chat-form");
  const chatInput = document.getElementById("chat-input");
  const btnSend = document.getElementById("btn-send");
  const sendLabel = document.getElementById("send-label");

  const sessionPill = document.getElementById("session-pill");
  const ctxTopicEl = document.getElementById("ctx-topic");
  const ctxTurnsEl = document.getElementById("ctx-turns");
  const ctxFallbacksEl = document.getElementById("ctx-fallbacks");
  const ctxEngineEl = document.getElementById("ctx-engine");
  const ctxSourceEl = document.getElementById("ctx-source");
  const predIntentEl = document.getElementById("pred-intent");
  const predConfEl = document.getElementById("pred-conf");
  const predBarEl = document.getElementById("pred-bar");
  const predCandidatesEl = document.getElementById("pred-candidates");
  const entitiesListEl = document.getElementById("entities-list");
  const logFilenameEl = document.getElementById("log-filename");

  const btnReset = document.getElementById("btn-reset");
  const btnExport = document.getElementById("btn-export");
  const btnIntents = document.getElementById("btn-intents");
  const btnCloseModal = document.getElementById("btn-close-modal");
  const intentsModal = document.getElementById("intents-modal");
  const intentsFilter = document.getElementById("intents-filter");
  const intentsListEl = document.getElementById("intents-list");

  const btnModel = document.getElementById("btn-model");
  const modelModal = document.getElementById("model-modal");
  const btnCloseModel = document.getElementById("btn-close-model");
  const modelForm = document.getElementById("model-form");
  const modelFeedback = document.getElementById("model-feedback");
  const cfgMode = document.getElementById("cfg-mode");
  const cfgProvider = document.getElementById("cfg-provider");
  const cfgModel = document.getElementById("cfg-model");
  const cfgApiKey = document.getElementById("cfg-apikey");
  const cfgKeyStatus = document.getElementById("cfg-key-status");
  const cfgBaseUrl = document.getElementById("cfg-baseurl");

  const inspectorPane = document.getElementById("inspector-pane");
  const btnInspectorToggle = document.getElementById("btn-inspector-toggle");
  const btnInspectorClose = document.getElementById("btn-inspector-close");

  let sessionId = localStorage.getItem("pulsedesk_session_id") || "";
  let cachedIntents = null;
  let isSending = false;

  const DEFAULT_MODELS = {
    gemini: "gemini-2.5-flash",
    openai: "gpt-4o-mini",
    anthropic: "claude-3-5-sonnet-latest",
    none: ""
  };

  function escapeHtml(raw) {
    return String(raw)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatRichText(text) {
    const blocks = [];
    let safe = escapeHtml(text).replace(/```([a-zA-Z0-9_-]*)\n?([\s\S]*?)```/g, (_, _lang, code) => {
      const token = `__CODE_BLOCK_${blocks.length}__`;
      blocks.push(`<pre><code>${code.trim()}</code></pre>`);
      return token;
    });
    safe = safe.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    safe = safe.replace(/`([^`]+)`/g, "<code>$1</code>");
    safe = safe.replace(/\n/g, "<br>");
    blocks.forEach((html, idx) => {
      safe = safe.replace(`__CODE_BLOCK_${idx}__`, html);
    });
    return safe;
  }

  function showBanner(message) {
    if (!message) {
      statusBannerEl.textContent = "";
      statusBannerEl.classList.add("hidden");
      return;
    }
    statusBannerEl.textContent = message;
    statusBannerEl.classList.remove("hidden");
  }

  function setSendingState(sending) {
    isSending = sending;
    btnSend.disabled = sending;
    chatInput.disabled = sending;
    sendLabel.textContent = sending ? "Sending..." : "Send";
  }

  function appendMessage(role, text, meta = null) {
    const wrapper = document.createElement("div");
    wrapper.className = `msg ${role === "user" ? "msg-user" : "msg-bot"}`;
    if (meta && meta.is_fallback) {
      wrapper.classList.add("is-fallback");
    }

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.innerHTML = formatRichText(text);
    wrapper.appendChild(bubble);

    if (meta && meta.intent) {
      const metaRow = document.createElement("div");
      metaRow.className = "msg-meta";

      const intentSpan = document.createElement("span");
      intentSpan.className = "intent-name";
      intentSpan.textContent = meta.intent;
      metaRow.appendChild(intentSpan);

      if (typeof meta.confidence === "number") {
        const confSpan = document.createElement("span");
        confSpan.textContent = `${Math.round(meta.confidence * 100)}%`;
        metaRow.appendChild(confSpan);
      }

      if (meta.response_source) {
        const srcSpan = document.createElement("span");
        srcSpan.textContent = meta.response_source;
        metaRow.appendChild(srcSpan);
      }

      if (meta.turn) {
        const turnSpan = document.createElement("span");
        turnSpan.textContent = `Turn ${meta.turn}`;
        metaRow.appendChild(turnSpan);
      }

      wrapper.appendChild(metaRow);
    }

    messagesEl.appendChild(wrapper);
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function renderQuickReplies(replies) {
    quickRepliesEl.innerHTML = "";
    (replies || []).forEach((label) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "suggestion-btn";
      btn.textContent = label;
      btn.addEventListener("click", () => sendMessage(label));
      quickRepliesEl.appendChild(btn);
    });
  }

  function updateInspector(data) {
    if (data.session_id) {
      sessionId = data.session_id;
      localStorage.setItem("pulsedesk_session_id", sessionId);
      sessionPill.textContent = sessionId;
    }

    const ctxState = data.context_state || {};
    ctxTopicEl.textContent = ctxState.active_context || "none";
    ctxTurnsEl.textContent = String(ctxState.turn_count ?? 0);
    ctxFallbacksEl.textContent = String(ctxState.consecutive_fallbacks ?? 0);

    if (data.mode) {
      ctxEngineEl.textContent = data.mode;
    }
    if (data.response_source) {
      ctxSourceEl.textContent = data.response_source;
      ctxSourceEl.title = data.response_source;
    }

    if (data.intent) {
      const pct = Math.round((data.confidence || 0) * 100);
      predIntentEl.textContent = data.intent;
      predConfEl.textContent = `${pct}%`;
      predBarEl.style.width = `${pct}%`;
      predBarEl.classList.toggle("is-fallback", Boolean(data.is_fallback));
    }

    if (Array.isArray(data.top_candidates) && data.top_candidates.length > 0) {
      predCandidatesEl.innerHTML = "";
      data.top_candidates.forEach(([tag, score]) => {
        const row = document.createElement("div");
        row.className = "table-row";
        row.innerHTML = `<span class="key mono">${escapeHtml(tag)}</span><span class="val">${Math.round(score * 100)}%</span>`;
        predCandidatesEl.appendChild(row);
      });
    }

    const entities = ctxState.entities || {};
    const keys = Object.keys(entities);
    if (keys.length === 0) {
      entitiesListEl.innerHTML = '<p class="empty-note">None captured.</p>';
    } else {
      entitiesListEl.innerHTML = "";
      keys.forEach((key) => {
        const row = document.createElement("div");
        row.className = "table-row";
        row.innerHTML = `<span class="key">${escapeHtml(key)}</span><span class="val">${escapeHtml(entities[key])}</span>`;
        entitiesListEl.appendChild(row);
      });
    }

    if (data.log_file) {
      logFilenameEl.textContent = data.log_file;
      logFilenameEl.title = `logs/${data.log_file}`;
    }
  }

  function showWelcome() {
    messagesEl.innerHTML = "";
    appendMessage(
      "bot",
      "Hi! I'm **Nova**, a general-purpose AI chatbot. Ask me a question, test multi-turn memory, solve quick math, or connect a Language Model in **Model** settings for open-ended conversation."
    );
    renderQuickReplies([
      "What can you do?",
      "What time is it?",
      "Calculate 24 * 15",
      "Tell me a joke"
    ]);
  }

  async function sendMessage(text) {
    if (isSending) return;
    const trimmed = text.trim();
    if (!trimmed) {
      showBanner("Please enter a message before sending.");
      chatInput.focus();
      return;
    }

    showBanner("");
    appendMessage("user", trimmed);
    chatInput.value = "";
    renderQuickReplies([]);
    setSendingState(true);

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: trimmed, session_id: sessionId || null })
      });
      const data = await res.json();
      if (!res.ok) {
        showBanner(data.error || "Unable to process message.");
        return;
      }

      if (data.llm_error) {
        showBanner(`LLM fallback used local knowledge (${data.llm_error}).`);
      }

      appendMessage("bot", data.reply, {
        intent: data.intent,
        confidence: data.confidence,
        is_fallback: data.is_fallback,
        response_source: data.response_source,
        turn: data.turn
      });
      renderQuickReplies(data.quick_replies || []);
      updateInspector(data);
    } catch {
      showBanner("Unable to reach the local server. Check that app.py is running.");
    } finally {
      setSendingState(false);
      chatInput.focus();
    }
  }

  async function loadExistingSession() {
    if (!sessionId) {
      showWelcome();
      await refreshLlmStatusBadge();
      return;
    }
    try {
      const res = await fetch(`/api/history?session_id=${encodeURIComponent(sessionId)}`);
      const data = await res.json();
      if (res.ok && Array.isArray(data.history) && data.history.length > 0) {
        messagesEl.innerHTML = "";
        data.history.forEach((turn) => {
          appendMessage("user", turn.user_message);
          appendMessage("bot", turn.bot_reply, {
            intent: turn.intent,
            confidence: turn.confidence,
            is_fallback: turn.is_fallback,
            turn: turn.turn
          });
        });
        const lastTurn = data.history[data.history.length - 1];
        predCandidatesEl.innerHTML = "";
        updateInspector({
          session_id: data.session_id,
          context_state: data.context_state,
          intent: lastTurn.intent || data.context_state.last_intent || "restored",
          confidence: lastTurn.confidence,
          mode: data.mode,
          log_file: `${data.session_id}.log`
        });
      } else {
        showWelcome();
        updateInspector({
          session_id: data.session_id,
          context_state: data.context_state,
          mode: data.mode
        });
      }
      if (data.llm) {
        applyLlmBadge(data.mode, data.llm);
      }
    } catch {
      showWelcome();
    }
  }

  function applyLlmBadge(mode, llm) {
    if (llm && llm.ready && mode !== "local") {
      ctxEngineEl.textContent = `${mode} (${llm.provider})`;
    } else {
      ctxEngineEl.textContent = `${mode || "hybrid"} (offline)`;
    }
  }

  async function refreshLlmStatusBadge() {
    try {
      const res = await fetch("/api/llm/status");
      if (!res.ok) return;
      const data = await res.json();
      applyLlmBadge(data.mode, data);
    } catch {
      // ignore on boot
    }
  }

  async function resetSession() {
    showBanner("");
    try {
      const res = await fetch("/api/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId || null })
      });
      const data = await res.json();
      sessionId = data.session_id;
      localStorage.setItem("pulsedesk_session_id", sessionId);
      predIntentEl.textContent = "—";
      predConfEl.textContent = "0%";
      predBarEl.style.width = "0%";
      predBarEl.classList.remove("is-fallback");
      predCandidatesEl.innerHTML = '<p class="empty-note">Awaiting first message.</p>';
      ctxSourceEl.textContent = "—";
      logFilenameEl.textContent = "—";
      updateInspector({
        session_id: sessionId,
        context_state: data.context_state,
        mode: data.mode
      });
      showWelcome();
    } catch {
      showBanner("Failed to reset session.");
    }
  }

  async function exportHistory() {
    if (!sessionId) {
      showBanner("Start a conversation before exporting a log.");
      return;
    }
    try {
      const res = await fetch(`/api/history?session_id=${encodeURIComponent(sessionId)}`);
      const data = await res.json();
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `${sessionId}_transcript.json`;
      link.click();
      URL.revokeObjectURL(url);
    } catch {
      showBanner("Unable to export session history.");
    }
  }

  function renderIntentsList(filterTerm = "") {
    if (!cachedIntents) return;
    const query = filterTerm.trim().toLowerCase();
    intentsListEl.innerHTML = "";

    const filtered = cachedIntents.filter((item) => {
      if (!query) return true;
      return (
        item.tag.toLowerCase().includes(query) ||
        item.description.toLowerCase().includes(query) ||
        (item.patterns || []).some((p) => p.toLowerCase().includes(query))
      );
    });

    if (filtered.length === 0) {
      intentsListEl.innerHTML = '<div class="intent-item"><p class="empty-note">No matching intents.</p></div>';
      return;
    }

    filtered.forEach((item) => {
      const row = document.createElement("div");
      row.className = "intent-item";

      const head = document.createElement("div");
      head.className = "intent-item-head";

      const tagEl = document.createElement("span");
      tagEl.className = "intent-item-tag";
      tagEl.textContent = item.tag;
      head.appendChild(tagEl);

      if (item.context_filter && item.context_filter.length > 0) {
        const ctxEl = document.createElement("span");
        ctxEl.className = "intent-item-ctx";
        ctxEl.textContent = `requires context: ${item.context_filter.join(", ")}`;
        head.appendChild(ctxEl);
      }

      const desc = document.createElement("p");
      desc.className = "intent-item-desc";
      desc.textContent = item.description;

      const triggers = document.createElement("div");
      triggers.className = "intent-triggers";
      (item.patterns || []).slice(0, 4).forEach((sample) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "trigger-btn";
        btn.textContent = sample;
        btn.addEventListener("click", () => {
          closeModal();
          sendMessage(sample);
        });
        triggers.appendChild(btn);
      });

      row.appendChild(head);
      row.appendChild(desc);
      row.appendChild(triggers);
      intentsListEl.appendChild(row);
    });
  }

  async function openModal() {
    intentsModal.classList.remove("hidden");
    intentsFilter.value = "";
    if (!cachedIntents) {
      intentsListEl.innerHTML = '<div class="intent-item"><p class="empty-note">Loading intents...</p></div>';
      try {
        const res = await fetch("/api/intents");
        const data = await res.json();
        cachedIntents = data.intents || [];
      } catch {
        intentsListEl.innerHTML = '<div class="intent-item"><p class="empty-note">Failed to load intents.</p></div>';
        return;
      }
    }
    renderIntentsList("");
    intentsFilter.focus();
  }

  function closeModal() {
    intentsModal.classList.add("hidden");
  }

  async function openModelModal() {
    modelModal.classList.remove("hidden");
    modelFeedback.classList.add("hidden");
    modelFeedback.classList.remove("is-error");
    cfgApiKey.value = "";
    try {
      const res = await fetch("/api/llm/status");
      const data = await res.json();
      cfgMode.value = data.mode || "hybrid";
      cfgProvider.value = data.provider || "gemini";
      cfgModel.value = data.model || "";
      cfgBaseUrl.value = data.base_url || "";
      cfgKeyStatus.textContent = data.has_api_key
        ? "An API key is currently configured."
        : "No API key set (running offline with local NLP + intent engine).";
    } catch {
      cfgKeyStatus.textContent = "Unable to read model status.";
    }
  }

  function closeModelModal() {
    modelModal.classList.add("hidden");
  }

  async function saveModelConfig(e) {
    e.preventDefault();
    modelFeedback.classList.add("hidden");
    modelFeedback.classList.remove("is-error");

    const payload = {
      mode: cfgMode.value,
      provider: cfgProvider.value,
      model: cfgModel.value.trim() || null,
      base_url: cfgBaseUrl.value.trim()
    };
    if (cfgApiKey.value.trim()) {
      payload.api_key = cfgApiKey.value.trim();
    }

    try {
      const res = await fetch("/api/llm/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const data = await res.json();
      if (!res.ok) {
        modelFeedback.textContent = data.error || "Failed to update configuration.";
        modelFeedback.classList.add("is-error");
        modelFeedback.classList.remove("hidden");
        return;
      }
      applyLlmBadge(data.mode, data);
      cfgKeyStatus.textContent = data.has_api_key
        ? "An API key is currently configured."
        : "No API key set (running offline with local NLP + intent engine).";
      modelFeedback.textContent = data.ready
        ? `Active: ${data.mode} mode using ${data.provider}/${data.model}.`
        : `Active: ${data.mode} mode (offline NLP + intents).`;
      modelFeedback.classList.remove("hidden");
      cfgApiKey.value = "";
    } catch {
      modelFeedback.textContent = "Network error saving configuration.";
      modelFeedback.classList.add("is-error");
      modelFeedback.classList.remove("hidden");
    }
  }

  function toggleInspector(open) {
    inspectorPane.classList.toggle("is-open", open);
    btnInspectorToggle.setAttribute("aria-expanded", String(open));
  }

  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage(chatInput.value);
  });

  btnReset.addEventListener("click", resetSession);
  btnExport.addEventListener("click", exportHistory);
  btnIntents.addEventListener("click", openModal);
  btnCloseModal.addEventListener("click", closeModal);
  intentsFilter.addEventListener("input", (e) => renderIntentsList(e.target.value));
  intentsModal.addEventListener("click", (e) => {
    if (e.target === intentsModal) closeModal();
  });

  btnModel.addEventListener("click", openModelModal);
  btnCloseModel.addEventListener("click", closeModelModal);
  modelForm.addEventListener("submit", saveModelConfig);
  cfgProvider.addEventListener("change", () => {
    const def = DEFAULT_MODELS[cfgProvider.value];
    if (def !== undefined) cfgModel.value = def;
  });
  modelModal.addEventListener("click", (e) => {
    if (e.target === modelModal) closeModelModal();
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (!intentsModal.classList.contains("hidden")) closeModal();
      if (!modelModal.classList.contains("hidden")) closeModelModal();
    }
  });

  btnInspectorToggle.addEventListener("click", () => toggleInspector(true));
  btnInspectorClose.addEventListener("click", () => toggleInspector(false));

  loadExistingSession();
})();
