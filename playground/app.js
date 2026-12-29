const MAX_CODE = 30_000;
const MAX_OUTPUT = 65_536;
const LOAD_TIMEOUT = 60_000;
const CHECK_TIMEOUT = 10_000;
const DEFAULT_CODE = `from typing import reveal_type

def first[T](items: list[T]) -> T:
    return items[0]

reveal_type(first([1, 2, 3]))
`;

const code = document.querySelector("#code");
const run = document.querySelector("#run");
const stop = document.querySelector("#stop");
const share = document.querySelector("#share");
const status = document.querySelector("#status");
const diagnostics = document.querySelector("#diagnostics");
const output = document.querySelector("#output");
const shareStatus = document.querySelector("#share-status");
let active = null;

function loadCode() {
  const hash = location.hash.slice(1);
  if (!hash.startsWith("code=") || hash.length > MAX_CODE * 12 + 5) {
    return DEFAULT_CODE;
  }
  try {
    const shared = decodeURIComponent(hash.slice(5));
    if (shared.length <= MAX_CODE) return shared;
  } catch {
    // A malformed URL is not executable code.
  }
  return DEFAULT_CODE;
}

code.value = loadCode();
code.maxLength = MAX_CODE;
// Updating the URL only loads the editor. It never launches a worker.
window.addEventListener("hashchange", () => {
  code.value = loadCode();
});

function finish(task, message, details = "", runtimeOutput = "") {
  if (active !== task) return;
  clearTimeout(task.timer);
  task.worker?.terminate();
  active = null;
  status.textContent = message;
  diagnostics.textContent = details.slice(0, MAX_OUTPUT);
  output.textContent = runtimeOutput.slice(0, MAX_OUTPUT);
  run.disabled = false;
  stop.disabled = true;
}

async function check() {
  if (active || code.value.length > MAX_CODE) return;
  const snippet = code.value;
  const task = { worker: null, timer: null, started: false };
  active = task;
  run.disabled = true;
  stop.disabled = false;
  diagnostics.textContent = "";
  output.textContent = "";
  status.textContent = "Loading Python…";

  task.timer = setTimeout(
    () => finish(task, "Python failed to load within 60 seconds."),
    LOAD_TIMEOUT,
  );
  try {
    // Blob workers inherit this page's CSP. A normal worker script served by
    // GitHub Pages would need its own CSP response header.
    const response = await fetch(new URL("worker.js", location.href));
    if (!response.ok) throw new Error("Could not load worker.");
    const workerSource = await response.text();
    if (active !== task) return;
    const url = URL.createObjectURL(
      new Blob([workerSource], { type: "text/javascript" }),
    );
    try {
      task.worker = new Worker(url, { type: "module" });
    } finally {
      URL.revokeObjectURL(url);
    }
    task.worker.onmessage = ({ data }) => {
      if (active !== task || !data || typeof data !== "object") return;
      if (data.kind === "ready" && !task.started) {
        task.started = true;
        clearTimeout(task.timer);
        status.textContent = "Checking…";
        task.timer = setTimeout(
          () => finish(task, "Check timed out after 10 seconds."),
          CHECK_TIMEOUT,
        );
      } else if (data.kind === "result" && task.started) {
        if (
          !Number.isInteger(data.exitCode) ||
          typeof data.diagnostics !== "string" ||
          typeof data.output !== "string"
        ) {
          finish(task, "Invalid response from checker.");
          return;
        }
        const message =
          data.exitCode === 0
            ? "Finished (no diagnostics)."
            : "Finished with diagnostics or an error.";
        finish(task, message, data.diagnostics, data.output);
      } else if (data.kind === "error" && typeof data.message === "string") {
        finish(task, "Checker failed.", data.message);
      }
    };
    task.worker.onerror = (event) =>
      finish(task, "Checker failed.", event.message || "Worker error.");
    task.worker.postMessage({
      code: snippet,
      baseURL: new URL(".", location.href).href,
    });
  } catch (error) {
    finish(task, "Could not start checker.", String(error));
  }
}

run.addEventListener("click", check);
stop.addEventListener("click", () => {
  if (active) finish(active, "Stopped.");
});
code.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    check();
  }
});

share.addEventListener("click", async () => {
  const url = new URL(location.href);
  try {
    url.hash = "code=" + encodeURIComponent(code.value);
    // Don't navigate or trigger any execution; the fragment stays client-side.
    history.replaceState(null, "", url);
    await navigator.clipboard.writeText(url.href);
    shareStatus.textContent = "Link copied.";
  } catch {
    shareStatus.textContent = "Copy the link from the address bar.";
  }
});
