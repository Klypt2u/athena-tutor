/* Athena — chat client. Vanilla JS, no build step. */

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

// v3 discards answers written by the old, ungrounded policy.
const STORAGE_KEY = "athena.chat.v3";
const SESSION_KEY = "athena.session.v1";

function newSessionId() {
  if (window.crypto && window.crypto.randomUUID) return window.crypto.randomUUID();
  return `s-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

function loadSessionId() {
  try {
    const saved = localStorage.getItem(SESSION_KEY);
    if (saved) return saved;
    const created = newSessionId();
    localStorage.setItem(SESSION_KEY, created);
    return created;
  } catch {
    return newSessionId();
  }
}

function retireSession() {
  const old = state.session;
  state.session = newSessionId();
  try { localStorage.setItem(SESSION_KEY, state.session); } catch { /* blocked */ }
  // A cleared conversation should be gone from the server too, not just hidden.
  if (old) fetch(`/api/memory/${encodeURIComponent(old)}`, { method: "DELETE" }).catch(() => {});
}

const state = {
  messages: [],
  page: null,
  grade: "6",
  subject: "",
  persona: "warm",
  teach: false,
  streaming: false,
  session: loadSessionId(),
  screen: { stream: null, timer: null },
};

const PERSONA_INTRO = {
  warm: "Ask anything from grade 1 to grade 12 — or attach a page and I'll read it with you.",
  coach: "Give me the problem. We'll do one step at a time until you can do it alone.",
  straight: "Ask a question, attach a page, or share a window. Turn on Teach me for the method.",
};

/* ------------------------------------------------------------------ utils */

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[char]));
}

function toast(message, isError = false) {
  const node = document.createElement("div");
  node.className = "toast" + (isError ? " toast-error" : "");
  node.textContent = message;
  $("#toasts").appendChild(node);
  setTimeout(() => {
    node.style.transition = "opacity 220ms ease, transform 220ms ease";
    node.style.opacity = "0";
    node.style.transform = "translateY(6px)";
    setTimeout(() => node.remove(), 240);
  }, isError ? 4200 : 2400);
}

/* ------------------------------------------------------------- markdown */

function renderMarkdown(source) {
  const blocks = [];
  let text = String(source).replace(/```(\w*)\n?([\s\S]*?)```/g, (_match, _lang, code) => {
    blocks.push(`<pre class="code"><code>${escapeHtml(code.replace(/\n$/, ""))}</code></pre>`);
    return `\u0000B${blocks.length - 1}\u0000`;
  });

  text = escapeHtml(text);

  text = text
    .replace(/^#### (.*)$/gm, "<h4>$1</h4>")
    .replace(/^### (.*)$/gm, "<h3>$1</h3>")
    .replace(/^## (.*)$/gm, "<h2>$1</h2>")
    .replace(/^# (.*)$/gm, "<h1>$1</h1>")
    .replace(/^&gt; (.*)$/gm, "<blockquote>$1</blockquote>")
    .replace(/^---$/gm, "<hr />");

  text = text.replace(/`([^`\n]+)`/g, "<code>$1</code>");
  text = text.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
  text = text.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    (_m, label, href) => `<a href="${href}" target="_blank" rel="noreferrer noopener">${label}</a>`);

  // Lists: collect runs of "- " / "1. " lines into ul/ol.
  const lines = text.split("\n");
  const out = [];
  let listType = null;
  const closeList = () => { if (listType) { out.push(`</${listType}>`); listType = null; } };

  for (const line of lines) {
    const bullet = line.match(/^\s*[-*•]\s+(.*)$/);
    const numbered = line.match(/^\s*\d+[.)]\s+(.*)$/);
    if (bullet || numbered) {
      const wanted = bullet ? "ul" : "ol";
      if (listType !== wanted) { closeList(); out.push(`<${wanted}>`); listType = wanted; }
      out.push(`<li>${(bullet || numbered)[1]}</li>`);
    } else {
      closeList();
      out.push(line);
    }
  }
  closeList();

  return out
    .join("\n")
    .split(/\n{2,}/)
    .map((block) => {
      const trimmed = block.trim();
      if (!trimmed) return "";
      if (/^<(h\d|ul|ol|pre|blockquote|hr|li)/.test(trimmed)) return trimmed;
      if (/^\u0000B\d+\u0000$/.test(trimmed)) return trimmed;
      return `<p>${trimmed.replace(/\n/g, "<br />")}</p>`;
    })
    .join("\n")
    .replace(/\u0000B(\d+)\u0000/g, (_m, index) => blocks[Number(index)]);
}

/* -------------------------------------------------------------- rendering */

let lastEngineError = null;

function renderEngine(engine) {
  // The engine status panel was removed from the page, so a failed model load has no
  // place to show itself. Say it once, then keep quiet instead of toasting every poll.
  if (engine.state === "error" && engine.message !== lastEngineError) {
    lastEngineError = engine.message || "unknown error";
    toast(`Model failed to load — ${lastEngineError}`, true);
  } else if (engine.state === "ready") {
    lastEngineError = null;
  }

  const share = $("#share-btn");
  if (!share || !engine.capabilities) return;
  share.disabled = !engine.capabilities.screen;
  share.title = engine.capabilities.screen
    ? "Share a window; I'll read the text on it"
    : "Reading a shared window needs a local Windows app";
}

function renderPage() {
  const card = $("#page-card");
  const chip = $("#topbar-page");
  const badge = $("#page-state");

  if (!state.page) {
    card.classList.add("is-hidden");
    chip.classList.add("is-hidden");
    badge.textContent = "none";
    badge.className = "pill pill-quiet";
    return;
  }

  card.classList.remove("is-hidden");
  $("#page-title").textContent = state.page.title;
  $("#page-url").textContent = state.page.url;
  const origin =
    state.page.source === "tab"
      ? "from your tab"
      : state.page.source === "screen"
        ? "read from your screen"
        : "read from URL";
  $("#page-stats").textContent = `${state.page.words.toLocaleString()} words · ${origin}`;

  chip.classList.remove("is-hidden");
  chip.textContent = state.page.title;

  badge.textContent = "attached";
  badge.className = "pill pill-live";
}

function messageNode(message, index) {
  const wrapper = document.createElement("div");
  wrapper.className = "msg " + (message.role === "user" ? "msg-user" : "msg-assistant");
  wrapper.dataset.index = String(index);

  if (message.role === "user") {
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = message.content;
    wrapper.appendChild(bubble);
    return wrapper;
  }

  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.textContent = "A";

  const body = document.createElement("div");
  body.className = "msg-body";

  const role = document.createElement("div");
  role.className = "msg-role";
  role.textContent = message.error ? "Athena · error" : "Athena";

  const prose = document.createElement("div");
  prose.className = "prose";
  prose.innerHTML = renderMarkdown(message.content || "");

  body.append(role, prose);

  if (message.sources && message.sources.length) {
    const details = document.createElement("details");
    details.className = "sources";
    const summary = document.createElement("summary");
    const origin = message.sourceOrigin === "page" ? "from the page" : "from the reference";
    summary.textContent = `Grounded in ${message.sources.length} passage${message.sources.length > 1 ? "s" : ""} ${origin}`;
    details.appendChild(summary);
    for (const source of message.sources) {
      const p = document.createElement("p");
      p.textContent = source;
      details.appendChild(p);
    }
    body.appendChild(details);
  }

  if (!message.error) {
    const actions = document.createElement("div");
    actions.className = "msg-actions";
    const copy = document.createElement("button");
    copy.type = "button";
    copy.textContent = "Copy";
    copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(message.content || "");
        copy.textContent = "Copied";
        setTimeout(() => (copy.textContent = "Copy"), 1400);
      } catch {
        toast("Clipboard unavailable", true);
      }
    });
    actions.appendChild(copy);
    body.appendChild(actions);
  }

  wrapper.append(avatar, body);
  if (message.error) wrapper.classList.add("msg-error");
  return wrapper;
}

function renderThread() {
  const thread = $("#thread");
  const empty = $("#empty");
  if (state.messages.length === 0) {
    if (empty) empty.classList.remove("is-hidden");
    $$(".msg", thread).forEach((node) => node.remove());
    return;
  }
  if (empty) empty.classList.add("is-hidden");
  $$(".msg", thread).forEach((node) => node.remove());
  state.messages.forEach((message, index) => thread.appendChild(messageNode(message, index)));
  scrollToBottom();
}

function scrollToBottom() {
  const thread = $("#thread");
  thread.scrollTop = thread.scrollHeight;
}

/* ---------------------------------------------------------------- network */

async function refreshStatus() {
  try {
    const response = await fetch("/api/status");
    const engine = await response.json();
    renderEngine(engine);
    return engine.state === "ready";
  } catch {
    renderEngine({ state: "error", message: "Server unreachable" });
    return false;
  }
}

async function waitForModel() {
  let ready = await refreshStatus();
  let tries = 0;
  while (!ready && tries < 240) {
    await new Promise((resolve) => setTimeout(resolve, 1500));
    ready = await refreshStatus();
    tries += 1;
  }
  if (!ready) toast("Model is taking a while to load", true);
}

function setStreaming(value) {
  state.streaming = value;
  $("#send").disabled = value;
  $("#input").disabled = value;
}

async function sendToModel() {
  const assistant = { role: "assistant", content: "", sources: [] };
  state.messages.push(assistant);
  renderThread();
  const node = $(`.msg[data-index="${state.messages.length - 1}"] .prose`);
  if (node) node.innerHTML = '<div class="thinking"><span></span><span></span><span></span></div>';

  const payload = {
    messages: state.messages
      .slice(0, -1)
      .filter((message) => !message.error)
      .map(({ role, content }) => ({ role, content })),
    grade: state.grade,
    subject: state.subject,
    page_id: state.page ? state.page.id : null,
    persona: state.persona,
    teach: state.teach,
    session: state.session,
  };

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok || !response.body) {
      const detail = await response.json().catch(() => ({ detail: "Request failed" }));
      throw new Error(detail.detail || "Request failed");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let first = true;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        const line = frame.split("\n").find((part) => part.startsWith("data: "));
        if (!line) continue;
        let event;
        try { event = JSON.parse(line.slice(6)); } catch { continue; }

        if (event.meta) {
          if (event.meta.engine) renderEngine(event.meta.engine);
          if (event.meta.sources) {
            assistant.sources = event.meta.sources;
            assistant.sourceOrigin = event.meta.page ? "page" : "reference";
          }
        }
        if (event.delta) {
          if (first) { assistant.content = ""; first = false; }
          assistant.content += event.delta;
          if (node) {
            node.innerHTML = renderMarkdown(assistant.content) + '<span class="caret"></span>';
            scrollToBottom();
          }
        }
        if (event.error) throw new Error(event.error);
      }
    }

    if (!assistant.content) assistant.content = "_No output._";
  } catch (error) {
    assistant.error = true;
    // A stream can die after half the answer has arrived; keep what the student saw.
    const partial = (assistant.content || "").trim();
    assistant.content = partial
      ? `${partial}\n\n_(the connection stopped here: ${error.message})_`
      : `Something went wrong: ${error.message}`;
    toast(error.message, true);
  } finally {
    setStreaming(false);
    renderThread();
    persist();
  }
}

function submit(text) {
  const question = (text || "").trim();
  if (!question || state.streaming) return;
  state.messages.push({ role: "user", content: question });
  $("#input").value = "";
  autosize();
  renderThread();
  setStreaming(true);
  sendToModel();
}

/* ---------------------------------------------------------------- persona */

const PERSONA_LABEL = { warm: "Warm", coach: "Coach", straight: "Straight" };

function renderPersona() {
  $$("#persona-group button").forEach((button) => {
    button.classList.toggle("is-active", button.dataset.persona === state.persona);
  });
  const toggle = $("#teach-toggle");
  if (toggle) toggle.checked = state.teach;
  const intro = $("#empty-sub");
  if (intro) intro.textContent = PERSONA_INTRO[state.persona] || PERSONA_INTRO.warm;
  const chip = $("#voice-chip");
  if (chip) chip.textContent = PERSONA_LABEL[state.persona] || "Warm";
}

/* ---------------------------------------------------------------- drawer */

function setDrawer(open) {
  const sidebar = $("#sidebar");
  const backdrop = $("#sidebar-backdrop");
  const button = $("#menu-btn");
  if (!sidebar) return;
  sidebar.classList.toggle("is-open", open);
  // Only the narrow layout hides the sidebar. On a wide window it is always on
  // screen, so Escape or a resize must never make it inert.
  sidebar.inert = window.matchMedia("(max-width: 900px)").matches && !open;
  if (backdrop) backdrop.classList.toggle("is-hidden", !open);
  if (button) button.setAttribute("aria-expanded", String(open));
}

function openDrawer() {
  setDrawer(true);
}

function closeDrawer() {
  setDrawer(false);
}

/* ------------------------------------------------------------ screen share */

async function postFrame(image, title) {
  const body = title ? { image, title } : { image };
  const response = await fetch("/api/frame", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || "Could not read that image");
  state.page = data;
  renderPage();
  return data;
}

async function captureFrame() {
  const video = $("#screen-video");
  if (!state.screen.stream || !video.videoWidth) return;

  const scale = Math.min(1, 1600 / video.videoWidth);
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);

  let image;
  try {
    image = canvas.toDataURL("image/png");
  } catch {
    return;
  }

  const status = $("#screen-status");
  if (status) status.textContent = "Reading the screenshot…";

  try {
    const data = await postFrame(image);
    if (status) status.textContent = `${data.words.toLocaleString()} words on screen`;
  } catch (error) {
    if (status) status.textContent = error.message;
  }
}

async function startShare() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
    toast("This browser cannot share a window", true);
    return;
  }
  if (!window.isSecureContext) {
    toast("Screen capture needs 127.0.0.1 or https. Open the app at http://127.0.0.1:8000", true);
    return;
  }
  // Clicking Share again would open a second capture and orphan the first one.
  if (state.screen.stream) {
    toast("Already sharing — stop the current share first");
    return;
  }
  try {
    // A blocked capture can leave the promise pending forever, which looks exactly
    // like a dead button. Bound the wait and say what to do instead.
    const request = navigator.mediaDevices.getDisplayMedia({
      video: { frameRate: 4 },
      audio: false,
    });
    let timer;
    const timedOut = new Promise((_, reject) => {
      timer = setTimeout(
        () =>
          reject(
            Object.assign(
              new Error('No window was chosen. If no picker appeared, use "Use a screenshot instead".'),
              { name: "TimeoutError" }
            )
          ),
        20000
      );
    });

    let stream;
    try {
      stream = await Promise.race([request, timedOut]);
    } catch (error) {
      request
        .then((late) => late.getTracks().forEach((track) => track.stop()))
        .catch(() => {});
      throw error;
    } finally {
      clearTimeout(timer);
    }
    state.screen.stream = stream;

    const video = $("#screen-video");
    video.srcObject = stream;
    await video.play();
    video.style.display = "";
    $("#screen-strip").classList.remove("is-hidden");

    const track = stream.getVideoTracks()[0];
    if (track) track.addEventListener("ended", stopShare);

    await captureFrame();
    state.screen.timer = setInterval(captureFrame, 9000);
  } catch (error) {
    // A failure after the stream was handed over must not leave it live: the
    // guard above would then refuse every retry.
    if (state.screen.stream) {
      state.screen.stream.getTracks().forEach((track) => track.stop());
      state.screen.stream = null;
      const strip = $("#screen-strip");
      if (strip) strip.classList.add("is-hidden");
      const preview = $("#screen-video");
      if (preview) preview.srcObject = null;
    }
    const name = String(error.name);
    if (name === "NotAllowedError") {
      toast("Screen sharing was cancelled", true);
    } else if (name === "SecurityError" || name === "NotSupportedError") {
      toast("This browser is blocking screen capture. Open http://127.0.0.1:8000 in Chrome or Edge.", true);
    } else {
      toast(error.message || "Screen sharing failed", true);
    }
  }
}

function wireScreenshot() {
  const button = $("#shot-btn");
  const input = $("#shot-input");
  if (!button || !input) return;

  button.addEventListener("click", () => input.click());
  input.addEventListener("change", () => {
    const file = input.files && input.files[0];
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      toast("That file is not an image", true);
      input.value = "";
      return;
    }
    if (file.size > 6 * 1024 * 1024) {
      toast("That image is over 6 MB — take a smaller screenshot", true);
      input.value = "";
      return;
    }

    const strip = $("#screen-strip");
    const video = $("#screen-video");
    const status = $("#screen-status");
    if (strip) strip.classList.remove("is-hidden");
    // No capture stream here, so the preview box would just be black.
    if (video) video.style.display = "none";
    if (status) status.textContent = "Reading the image…";

    const reader = new FileReader();
    reader.onload = async () => {
      try {
        const data = await postFrame(reader.result, file.name);
        if (status) status.textContent = `${data.words.toLocaleString()} words read`;
        toast("Screenshot read — ask a question about it");
      } catch (error) {
        if (status) status.textContent = error.message;
        toast(error.message, true);
      } finally {
        input.value = "";
      }
    };
    reader.readAsDataURL(file);
  });
}

function stopShare() {
  if (state.screen.timer) clearInterval(state.screen.timer);
  state.screen.timer = null;
  if (state.screen.stream) {
    state.screen.stream.getTracks().forEach((track) => track.stop());
    state.screen.stream = null;
  }
  const strip = $("#screen-strip");
  if (strip) strip.classList.add("is-hidden");
  const video = $("#screen-video");
  if (video) video.srcObject = null;
  toast("Stopped sharing");
}

/* ------------------------------------------------------------------- page */

async function attachUrl(rawUrl) {
  const url = (rawUrl || "").trim();
  if (!url) return;
  toast("Reading page…");
  try {
    const response = await fetch("/api/page", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Could not read that page");
    state.page = data;
    renderPage();
    toast("Page attached");
  } catch (error) {
    toast(error.message, true);
  }
}

async function loadPageById(id) {
  try {
    const response = await fetch(`/api/page/${id}`);
    if (!response.ok) return;
    state.page = await response.json();
    renderPage();
    toast("Tab attached");
  } catch {
    /* expired context is harmless */
  }
}

/* -------------------------------------------------------------- persistence */

function persist() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({
      messages: state.messages.slice(-40).map((m) => ({
        role: m.role,
        content: m.content,
        sources: m.sources || [],
        sourceOrigin: m.sourceOrigin || "reference",
        error: Boolean(m.error),
      })),
      grade: state.grade,
      subject: state.subject,
      persona: state.persona,
      teach: state.teach,
    }));
  } catch {
    /* storage may be full or blocked */
  }
}

function restore() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const saved = JSON.parse(raw);
    if (Array.isArray(saved.messages)) state.messages = saved.messages;
    if (saved.grade) { state.grade = saved.grade; $("#grade").value = saved.grade; }
    if (typeof saved.subject === "string") { state.subject = saved.subject; $("#subject").value = saved.subject; }
    if (typeof saved.persona === "string") state.persona = saved.persona;
    if (typeof saved.teach === "boolean") state.teach = saved.teach;
  } catch {
    /* ignore corrupt state */
  }
}

/* ------------------------------------------------------------------- init */

function autosize() {
  const input = $("#input");
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 200) + "px";
}

function bind() {
  $("#composer").addEventListener("submit", (event) => {
    event.preventDefault();
    submit($("#input").value);
  });

  $("#input").addEventListener("input", autosize);
  $("#input").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submit($("#input").value);
    }
  });

  $("#url-form").addEventListener("submit", (event) => {
    event.preventDefault();
    attachUrl($("#url-input").value).then(() => { $("#url-input").value = ""; });
  });

  $("#attach-btn").addEventListener("click", () => {
    $("#url-input").focus();
  });

  $("#page-clear").addEventListener("click", () => {
    state.page = null;
    renderPage();
    toast("Page removed");
  });

  $("#clear-btn").addEventListener("click", () => {
    state.messages = [];
    state.page = null;
    retireSession();
    renderPage();
    renderThread();
    persist();
  });

  $("#new-chat").addEventListener("click", () => {
    state.messages = [];
    state.page = null;
    retireSession();
    renderPage();
    renderThread();
    persist();
    $("#input").focus();
  });

  $("#grade").addEventListener("change", (event) => {
    state.grade = event.target.value;
    persist();
  });

  $("#subject").addEventListener("change", (event) => {
    state.subject = event.target.value;
    persist();
  });

  $$(".suggestion").forEach((button) => {
    button.addEventListener("click", () => submit(button.dataset.q || button.textContent));
  });

  $$("#persona-group button").forEach((button) => {
    button.addEventListener("click", () => {
      state.persona = button.dataset.persona || "warm";
      renderPersona();
      persist();
    });
  });

  $("#teach-toggle").addEventListener("change", (event) => {
    state.teach = event.target.checked;
    persist();
    toast(state.teach ? "Teach me: on" : "Teach me: off");
  });

  $("#share-btn").addEventListener("click", startShare);
  $("#screen-stop").addEventListener("click", stopShare);

  const modal = $("#tab-modal");
  $("#tab-btn").addEventListener("click", () => modal.showModal());
  $("#modal-close").addEventListener("click", () => modal.close());
  $("#modal-ok").addEventListener("click", () => modal.close());
  $("#modal-paste").addEventListener("click", () => {
    modal.close();
    $("#url-input").focus();
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && modal.open) modal.close();
    if (event.key === "Escape") closeDrawer();
  });

  const menuButton = $("#menu-btn");
  if (menuButton) {
    menuButton.addEventListener("click", () => {
      const open = $("#sidebar").classList.contains("is-open");
      if (open) closeDrawer();
      else openDrawer();
    });
  }
  const backdropButton = $("#sidebar-backdrop");
  if (backdropButton) backdropButton.addEventListener("click", closeDrawer);
  const voiceChip = $("#voice-chip");
  if (voiceChip) voiceChip.addEventListener("click", openDrawer);
  wireScreenshot();

  // Growing the window back out must return the sidebar to the page.
  const narrow = window.matchMedia("(max-width: 900px)");
  narrow.addEventListener("change", () => {
    if (!narrow.matches) setDrawer(false);
  });
}

function init() {
  restore();
  bind();
  renderPersona();
  autosize();
  renderThread();
  renderPage();

  const params = new URLSearchParams(window.location.search);
  const pageId = params.get("page");
  if (pageId) loadPageById(pageId);

  waitForModel();
}

init();
