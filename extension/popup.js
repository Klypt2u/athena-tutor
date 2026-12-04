/* Athena tab sender: pick an open tab, scrape its text, hand it to the local server. */

const DEFAULT_SERVER = "http://127.0.0.1:8000";
let SERVER = DEFAULT_SERVER;

const note = document.getElementById("note");
const serverInput = document.getElementById("server");
const list = document.getElementById("tabs");
const search = document.getElementById("search");

let allTabs = [];

function say(message, isError = false) {
  note.textContent = message;
  note.className = isError ? "error" : "";
}

function readable(url) {
  if (!url) return false;
  return /^(https?|file):/i.test(url);
}

function hostOf(url) {
  try {
    return new URL(url).hostname.replace(/^www\./, "") || url;
  } catch {
    return url;
  }
}

function render() {
  const query = search.value.trim().toLowerCase();
  const tabs = allTabs.filter(
    (tab) => readable(tab.url) && (!query || `${tab.title} ${tab.url}`.toLowerCase().includes(query))
  );

  list.textContent = "";

  if (!tabs.length) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = allTabs.length
      ? "No tabs match that filter."
      : "No readable tabs. Open a web page first.";
    list.appendChild(empty);
    return;
  }

  for (const tab of tabs) {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";

    const icon = document.createElement("img");
    icon.className = "favicon";
    icon.alt = "";
    if (tab.favIconUrl) icon.src = tab.favIconUrl;

    const meta = document.createElement("span");
    meta.className = "meta";

    const title = document.createElement("span");
    title.className = "title";
    title.textContent = tab.title || tab.url;

    const host = document.createElement("span");
    host.className = "host";
    host.textContent = hostOf(tab.url);

    meta.append(title, host);
    button.append(icon, meta);
    button.addEventListener("click", () => sendTab(tab, button));
    item.appendChild(button);
    list.appendChild(item);
  }
}

async function sendTab(tab, button) {
  button.disabled = true;
  say("Reading the page…");
  try {
    const [scraped] = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: () => ({
        title: document.title,
        text: document.body ? document.body.innerText : "",
        url: location.href,
      }),
    });

    const payload = scraped?.result;
    if (!payload || !payload.text || payload.text.trim().length < 40) {
      throw new Error("That page had almost no text.");
    }

    const response = await fetch(`${SERVER}/api/tab`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        url: payload.url || tab.url,
        title: payload.title || tab.title,
        text: payload.text,
      }),
    });

    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "The server refused the page.");

    say("Attached. Opening Athena…");
    await chrome.tabs.create({ url: `${SERVER}/?page=${data.id}` });
    window.close();
  } catch (error) {
    const message = String(error.message || error);
    say(
      message.includes("Failed to fetch")
        ? `Nothing is running at ${SERVER}. Start that server, or change the Server field.`
        : message,
      true
    );
  } finally {
    button.disabled = false;
  }
}

async function sendUrl() {
  const input = document.getElementById("url");
  const url = input.value.trim();
  if (!url) return;
  const button = document.getElementById("url-send");
  button.disabled = true;
  say("Reading the page…");
  try {
    const response = await fetch(`${SERVER}/api/page`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Could not read that page.");
    await chrome.tabs.create({ url: `${SERVER}/?page=${data.id}` });
    window.close();
  } catch (error) {
    say(String(error.message || error), true);
  } finally {
    button.disabled = false;
  }
}

function normalizeServer(value) {
  const cleaned = String(value || "").trim().replace(/\/+$/, "");
  return /^https?:\/\//i.test(cleaned) ? cleaned : DEFAULT_SERVER;
}

// chrome.storage exists in the extension; opening popup.html as a plain file must
// not throw before the list renders.
const storage = globalThis.chrome && chrome.storage ? chrome.storage.local : null;

if (storage) {
  storage
    .get(["server"])
    .then(({ server }) => {
      SERVER = normalizeServer(server);
      serverInput.value = SERVER;
    })
    .catch(() => {
      serverInput.value = SERVER;
    });
} else {
  serverInput.value = SERVER;
}

serverInput.addEventListener("change", () => {
  SERVER = normalizeServer(serverInput.value);
  serverInput.value = SERVER;
  if (storage) storage.set({ server: SERVER });
  say(`Sending to ${SERVER}`);
});

search.addEventListener("input", render);
document.getElementById("url-send").addEventListener("click", sendUrl);
document.getElementById("url").addEventListener("keydown", (event) => {
  if (event.key === "Enter") sendUrl();
});

chrome.tabs.query({}).then((tabs) => {
  // Current window first, then everything else.
  allTabs = tabs.sort((a, b) => (b.active ? 1 : 0) - (a.active ? 1 : 0));
  render();
  search.focus();
});
