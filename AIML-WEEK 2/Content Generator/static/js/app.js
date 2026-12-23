/* ContentCraft AI — Client Controller */

(() => {
  "use strict";

  const state = {
    currentContent: "",
    currentTopic: "",
    currentContentType: "blog_post",
    currentTone: "professional",
    variationSeed: 0,
    viewMode: "preview", // "preview" | "edit"
    isBusy: false,
    history: [],
  };

  // DOM References
  const form = document.getElementById("generateForm");
  const contentTypeEl = document.getElementById("contentType");
  const contentTypeHintEl = document.getElementById("contentTypeHint");
  const toneSelectEl = document.getElementById("toneSelect");
  const toneHintEl = document.getElementById("toneHint");
  const lengthSelectEl = document.getElementById("lengthSelect");
  const topicInputEl = document.getElementById("topicInput");
  const topicCharCounterEl = document.getElementById("topicCharCounter");
  const audienceInputEl = document.getElementById("audienceInput");
  const keywordsInputEl = document.getElementById("keywordsInput");
  const providerSelectEl = document.getElementById("providerSelect");
  const modelInputEl = document.getElementById("modelInput");
  const apiKeyInputEl = document.getElementById("apiKeyInput");

  const generateBtn = document.getElementById("generateBtn");
  const generateBtnText = document.getElementById("generateBtnText");
  const generateSpinner = document.getElementById("generateSpinner");

  const alertBannerEl = document.getElementById("alertBanner");
  const metaBadgeEl = document.getElementById("generationMetaBadge");
  const emptyStateEl = document.getElementById("emptyState");
  const renderedOutputEl = document.getElementById("renderedOutput");
  const editableOutputEl = document.getElementById("editableOutput");

  const previewModeBtn = document.getElementById("previewModeBtn");
  const editModeBtn = document.getElementById("editModeBtn");
  const regenerateBtn = document.getElementById("regenerateBtn");
  const copyBtn = document.getElementById("copyBtn");
  const downloadBtn = document.getElementById("downloadBtn");

  const metricWordsEl = document.getElementById("metricWords");
  const metricCharsEl = document.getElementById("metricChars");
  const metricCharsNoSpacesEl = document.getElementById("metricCharsNoSpaces");
  const metricParagraphsEl = document.getElementById("metricParagraphs");
  const metricReadTimeEl = document.getElementById("metricReadTime");

  const refineForm = document.getElementById("refineForm");
  const refineInputEl = document.getElementById("refineInput");
  const refineBtn = document.getElementById("refineBtn");
  const refinePresetBtns = Array.from(document.querySelectorAll(".refine-preset-btn"));

  const promptInspectorEl = document.getElementById("promptInspector");
  const systemPromptPreviewEl = document.getElementById("systemPromptPreview");
  const userPromptPreviewEl = document.getElementById("userPromptPreview");

  const historySectionEl = document.getElementById("historySection");
  const historyListEl = document.getElementById("historyList");
  const clearHistoryBtn = document.getElementById("clearHistoryBtn");

  // --- Utilities ---

  function showAlert(message, type = "error") {
    alertBannerEl.textContent = message;
    alertBannerEl.className = `alert-banner ${type}`;
    alertBannerEl.hidden = false;
  }

  function clearAlert() {
    alertBannerEl.hidden = true;
    alertBannerEl.textContent = "";
  }

  function escapeHtml(raw) {
    return raw
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatInlineMarkdown(escapedLine) {
    return escapedLine
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/\*(.+?)\*/g, "<em>$1</em>")
      .replace(/`([^`]+)`/g, "<code>$1</code>");
  }

  function renderMarkdownSafely(text) {
    const lines = text.replace(/\r\n/g, "\n").split("\n");
    const htmlParts = [];
    let listType = null; // "ul" | "ol"

    const closeList = () => {
      if (listType) {
        htmlParts.push(`</${listType}>`);
        listType = null;
      }
    };

    for (const rawLine of lines) {
      const line = rawLine.trimEnd();
      const trimmed = line.trim();

      if (!trimmed) {
        closeList();
        continue;
      }

      if (trimmed === "---" || trimmed === "***") {
        closeList();
        htmlParts.push("<hr />");
        continue;
      }

      if (trimmed.startsWith("### ")) {
        closeList();
        htmlParts.push(`<h3>${formatInlineMarkdown(escapeHtml(trimmed.slice(4)))}</h3>`);
        continue;
      }

      if (trimmed.startsWith("## ")) {
        closeList();
        htmlParts.push(`<h2>${formatInlineMarkdown(escapeHtml(trimmed.slice(3)))}</h2>`);
        continue;
      }

      if (trimmed.startsWith("# ")) {
        closeList();
        htmlParts.push(`<h1>${formatInlineMarkdown(escapeHtml(trimmed.slice(2)))}</h1>`);
        continue;
      }

      const ulMatch = trimmed.match(/^[-*]\s+(.*)$/);
      if (ulMatch) {
        if (listType !== "ul") {
          closeList();
          listType = "ul";
          htmlParts.push("<ul>");
        }
        htmlParts.push(`<li>${formatInlineMarkdown(escapeHtml(ulMatch[1]))}</li>`);
        continue;
      }

      const olMatch = trimmed.match(/^\d+\.\s+(.*)$/);
      if (olMatch) {
        if (listType !== "ol") {
          closeList();
          listType = "ol";
          htmlParts.push("<ol>");
        }
        htmlParts.push(`<li>${formatInlineMarkdown(escapeHtml(olMatch[1]))}</li>`);
        continue;
      }

      closeList();
      htmlParts.push(`<p>${formatInlineMarkdown(escapeHtml(trimmed))}</p>`);
    }

    closeList();
    return htmlParts.join("\n");
  }

  function computeMetricsClient(text) {
    if (!text || !text.trim()) {
      return {
        word_count: 0,
        char_count: text ? text.length : 0,
        char_count_no_spaces: 0,
        paragraph_count: 0,
        reading_time_label: "0 sec read",
      };
    }

    const words = text.match(/\b[\w'-]+\b/g) || [];
    const wordCount = words.length;
    const charCount = text.length;
    const charNoSpaces = text.replace(/\s+/g, "").length;
    const paragraphs = text
      .trim()
      .split(/\n\s*\n/)
      .filter((p) => p.trim().length > 0).length;

    const seconds = wordCount > 0 ? Math.max(5, Math.ceil((wordCount / 200) * 60)) : 0;
    const readLabel =
      seconds === 0
        ? "0 sec read"
        : seconds < 60
        ? `${seconds} sec read`
        : `${Math.max(1, Math.round(seconds / 60))} min read`;

    return {
      word_count: wordCount,
      char_count: charCount,
      char_count_no_spaces: charNoSpaces,
      paragraph_count: paragraphs,
      reading_time_label: readLabel,
    };
  }

  function updateMetricsDisplay(metrics) {
    metricWordsEl.textContent = String(metrics.word_count ?? 0);
    metricCharsEl.textContent = String(metrics.char_count ?? 0);
    metricCharsNoSpacesEl.textContent = String(metrics.char_count_no_spaces ?? 0);
    metricParagraphsEl.textContent = String(metrics.paragraph_count ?? 0);
    metricReadTimeEl.textContent = metrics.reading_time_label ?? "0 sec read";
  }

  function setBusy(busy, label = "Generating...") {
    state.isBusy = busy;
    generateBtn.disabled = busy;
    generateSpinner.hidden = !busy;
    generateBtnText.textContent = busy ? label : "Generate Content";
    regenerateBtn.disabled = busy || !state.currentContent;
    refineBtn.disabled = busy || !state.currentContent;
    refinePresetBtns.forEach((btn) => {
      btn.disabled = busy || !state.currentContent;
    });
  }

  function setOutputContent(content, meta = null, promptData = null) {
    state.currentContent = content;
    const hasContent = Boolean(content && content.trim());

    emptyStateEl.hidden = hasContent;
    copyBtn.disabled = !hasContent;
    downloadBtn.disabled = !hasContent;
    regenerateBtn.disabled = !hasContent || state.isBusy;
    refineInputEl.disabled = !hasContent;
    refineBtn.disabled = !hasContent || state.isBusy;
    refinePresetBtns.forEach((btn) => {
      btn.disabled = !hasContent || state.isBusy;
    });

    editableOutputEl.value = content;
    renderedOutputEl.innerHTML = hasContent ? renderMarkdownSafely(content) : "";

    applyViewMode(state.viewMode);

    if (meta) {
      const modeText = meta.is_demo
        ? `Offline Demo • ${meta.model}`
        : `Live: ${meta.provider.toUpperCase()} • ${meta.model}`;
      metaBadgeEl.textContent = modeText;
      metaBadgeEl.className = `meta-badge ${meta.is_demo ? "demo" : "live"}`;
      metaBadgeEl.hidden = false;
    }

    if (promptData) {
      systemPromptPreviewEl.textContent = promptData.system || "";
      userPromptPreviewEl.textContent = promptData.user || "";
      promptInspectorEl.hidden = false;
    }
  }

  function applyViewMode(mode) {
    state.viewMode = mode;
    const hasContent = Boolean(state.currentContent && state.currentContent.trim());

    previewModeBtn.classList.toggle("active", mode === "preview");
    editModeBtn.classList.toggle("active", mode === "edit");

    if (!hasContent) {
      renderedOutputEl.hidden = true;
      editableOutputEl.hidden = true;
      return;
    }

    if (mode === "edit") {
      renderedOutputEl.hidden = true;
      editableOutputEl.hidden = false;
    } else {
      renderedOutputEl.innerHTML = renderMarkdownSafely(state.currentContent);
      renderedOutputEl.hidden = false;
      editableOutputEl.hidden = true;
    }
  }

  function addHistoryEntry(entry) {
    state.history.unshift(entry);
    if (state.history.length > 8) {
      state.history.pop();
    }
    renderHistory();
  }

  function renderHistory() {
    if (state.history.length === 0) {
      historySectionEl.hidden = true;
      historyListEl.innerHTML = "";
      return;
    }

    historySectionEl.hidden = false;
    historyListEl.innerHTML = "";

    state.history.forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "history-item";

      const titleSpan = document.createElement("span");
      titleSpan.className = "history-item-title";
      titleSpan.textContent = item.topic;

      const metaSpan = document.createElement("span");
      metaSpan.className = "history-item-meta";
      metaSpan.textContent = `${item.contentTypeLabel} • ${item.toneLabel} • ${item.metrics.word_count}w`;

      btn.appendChild(titleSpan);
      btn.appendChild(metaSpan);

      btn.addEventListener("click", () => {
        clearAlert();
        state.currentTopic = item.topic;
        state.currentContentType = item.contentType;
        state.currentTone = item.tone;
        setOutputContent(item.content, item.meta, item.prompt);
        updateMetricsDisplay(item.metrics);
      });

      historyListEl.appendChild(btn);
    });
  }

  // --- API Calls ---

  async function requestGeneration({ isRegenerate = false } = {}) {
    clearAlert();

    const topic = topicInputEl.value.trim();
    if (!topic) {
      showAlert("Please enter a topic or source prompt before generating content.");
      topicInputEl.focus();
      return;
    }
    if (topic.length < 3) {
      showAlert("Please enter at least 3 characters for the topic.");
      topicInputEl.focus();
      return;
    }

    if (isRegenerate) {
      state.variationSeed += 1;
    } else {
      state.variationSeed = 0;
    }

    const payload = {
      topic,
      content_type: contentTypeEl.value,
      tone: toneSelectEl.value,
      length: lengthSelectEl.value,
      audience: audienceInputEl.value.trim(),
      keywords: keywordsInputEl.value.trim(),
      provider: providerSelectEl.value,
      model: modelInputEl.value.trim(),
      api_key: apiKeyInputEl.value.trim(),
      variation_seed: state.variationSeed,
    };

    setBusy(true, isRegenerate ? "Regenerating..." : "Generating...");
    try {
      const response = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json();

      if (!response.ok) {
        showAlert(data.error || `Generation failed (HTTP ${response.status}).`);
        return;
      }

      state.currentTopic = topic;
      state.currentContentType = payload.content_type;
      state.currentTone = payload.tone;

      const meta = {
        provider: data.provider,
        model: data.model,
        is_demo: Boolean(data.is_demo),
      };

      setOutputContent(data.content, meta, data.prompt);
      updateMetricsDisplay(data.metrics);

      const ctLabel = contentTypeEl.options[contentTypeEl.selectedIndex].text;
      const toneLabel = toneSelectEl.options[toneSelectEl.selectedIndex].text;

      addHistoryEntry({
        topic,
        contentType: payload.content_type,
        contentTypeLabel: ctLabel,
        tone: payload.tone,
        toneLabel,
        content: data.content,
        metrics: data.metrics,
        meta,
        prompt: data.prompt,
      });
    } catch (err) {
      showAlert("Network error while contacting the server. Please verify the app is running.");
    } finally {
      setBusy(false);
    }
  }

  async function requestRefinement(instruction) {
    clearAlert();
    const cleanInstruction = (instruction || "").trim();
    if (!state.currentContent.trim()) {
      showAlert("Generate content first before refining.");
      return;
    }
    if (!cleanInstruction) {
      showAlert("Enter a refinement instruction or click a quick preset.");
      refineInputEl.focus();
      return;
    }

    const payload = {
      previous_content: state.currentContent,
      instruction: cleanInstruction,
      content_type: state.currentContentType,
      tone: state.currentTone,
      topic: state.currentTopic,
      provider: providerSelectEl.value,
      model: modelInputEl.value.trim(),
      api_key: apiKeyInputEl.value.trim(),
    };

    setBusy(true, "Refining...");
    try {
      const response = await fetch("/api/refine", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json();

      if (!response.ok) {
        showAlert(data.error || `Refinement failed (HTTP ${response.status}).`);
        return;
      }

      const meta = {
        provider: data.provider,
        model: data.model,
        is_demo: Boolean(data.is_demo),
      };

      setOutputContent(data.content, meta, data.prompt);
      updateMetricsDisplay(data.metrics);
      refineInputEl.value = "";
    } catch (err) {
      showAlert("Network error during refinement. Please try again.");
    } finally {
      setBusy(false);
    }
  }

  // --- Event Listeners ---

  contentTypeEl.addEventListener("change", () => {
    const opt = contentTypeEl.options[contentTypeEl.selectedIndex];
    contentTypeHintEl.textContent = opt.dataset.desc || "";
  });

  toneSelectEl.addEventListener("change", () => {
    const opt = toneSelectEl.options[toneSelectEl.selectedIndex];
    toneHintEl.textContent = opt.dataset.directive || "";
  });

  topicInputEl.addEventListener("input", () => {
    topicCharCounterEl.textContent = `${topicInputEl.value.length} / 6000`;
  });

  document.querySelectorAll(".sample-topic-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      contentTypeEl.value = btn.dataset.type;
      contentTypeEl.dispatchEvent(new Event("change"));
      toneSelectEl.value = btn.dataset.tone;
      toneSelectEl.dispatchEvent(new Event("change"));
      topicInputEl.value = btn.dataset.topic;
      topicInputEl.dispatchEvent(new Event("input"));
      clearAlert();
    });
  });

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    requestGeneration({ isRegenerate: false });
  });

  regenerateBtn.addEventListener("click", () => {
    requestGeneration({ isRegenerate: true });
  });

  refineForm.addEventListener("submit", (e) => {
    e.preventDefault();
    requestRefinement(refineInputEl.value);
  });

  refinePresetBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      requestRefinement(btn.dataset.instruction || btn.textContent);
    });
  });

  previewModeBtn.addEventListener("click", () => applyViewMode("preview"));
  editModeBtn.addEventListener("click", () => applyViewMode("edit"));

  editableOutputEl.addEventListener("input", () => {
    state.currentContent = editableOutputEl.value;
    updateMetricsDisplay(computeMetricsClient(state.currentContent));
  });

  copyBtn.addEventListener("click", async () => {
    if (!state.currentContent) return;
    try {
      await navigator.clipboard.writeText(state.currentContent);
    } catch {
      // Fallback for non-HTTPS contexts
      const temp = document.createElement("textarea");
      temp.value = state.currentContent;
      document.body.appendChild(temp);
      temp.select();
      document.execCommand("copy");
      document.body.removeChild(temp);
    }
    const original = copyBtn.textContent;
    copyBtn.textContent = "✓ Copied!";
    copyBtn.classList.add("btn-copied");
    setTimeout(() => {
      copyBtn.textContent = original;
      copyBtn.classList.remove("btn-copied");
    }, 1800);
  });

  downloadBtn.addEventListener("click", () => {
    if (!state.currentContent) return;
    const blob = new Blob([state.currentContent], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${state.currentContentType}_draft.md`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  });

  clearHistoryBtn.addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });
})();
