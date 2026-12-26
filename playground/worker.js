const MAX_OUTPUT = 65_536;

// Run each snippet in a newly created worker/interpreter. Capture printed text
// without passing it to a DOM sink; the parent terminates the worker on completion.
self.onmessage = async ({ data }) => {
  self.onmessage = null;
  try {
    const base = new URL(data.baseURL);
    const runtime = new URL("pyodide/", base);
    const { loadPyodide } = await import(new URL("pyodide.mjs", runtime).href);
    const py = await loadPyodide({ indexURL: runtime.href });
    const response = await fetch(new URL("packages.zip", base));
    if (!response.ok) throw new Error("Could not load checker packages.");
    py.unpackArchive(new Uint8Array(await response.arrayBuffer()), "zip", {
      extractDir: "/packages",
    });
    py.runPython(`import sys
sys.path.insert(0, "/packages")
from pycroscope.name_check_visitor import NameCheckVisitor`);
    let output = "";
    let diagnostics = "";
    const append = (old, next) =>
      (old + next.slice(0, Math.max(0, MAX_OUTPUT - old.length)) + "\n").slice(
        0,
        MAX_OUTPUT,
      );
    py.setStdout({ batched: (line) => (output = append(output, line)) });
    py.setStderr({
      batched: (line) => (diagnostics = append(diagnostics, line)),
    });
    py.globals.set("_playground_code", data.code);
    self.postMessage({ kind: "ready" });
    const exitCode = py.runPython(`sys.argv = [
    "pycroscope", "-c", _playground_code, "--output-format", "concise"
]
try:
    _playground_exit = NameCheckVisitor.main()
except SystemExit as exc:
    _playground_exit = exc.code
_playground_exit`);
    self.postMessage({ kind: "result", exitCode, diagnostics, output });
  } catch (error) {
    self.postMessage({
      kind: "error",
      message: String(error).slice(0, MAX_OUTPUT),
    });
  }
};
