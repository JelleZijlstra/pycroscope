import assert from "node:assert/strict";
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { join, extname } from "node:path";
import { test } from "node:test";
import { chromium } from "playwright";

const dist = fileURLToPath(new URL("dist/", import.meta.url));
const types = {
  ".html": "text/html",
  ".css": "text/css",
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".wasm": "application/wasm",
  ".zip": "application/zip",
  ".json": "application/json",
};

test("static playground runs snippets in fresh workers", async (t) => {
  // Serve under a path prefix, as on GitHub project Pages.
  const server = createServer(async (req, res) => {
    try {
      const path = new URL(req.url, "http://localhost").pathname;
      if (!path.startsWith("/pycroscope/")) throw new Error("Invalid path");
      const file = join(
        dist,
        path.slice("/pycroscope/".length) || "index.html",
      );
      if (!file.startsWith(dist)) throw new Error("Invalid file");
      const body = await readFile(file);
      res.writeHead(200, { "Content-Type": types[extname(file)] });
      res.end(body);
    } catch {
      res.writeHead(404);
      res.end();
    }
  });
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", resolve);
  });
  t.after(() => server.close());
  const browser = await chromium.launch({
    executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE || undefined,
  });
  t.after(() => browser.close());
  const context = await browser.newContext();
  const page = await context.newPage();
  page.on("pageerror", (error) => console.error(error));
  page.on("console", (message) => {
    if (message.type() === "error") console.error(message.text());
  });
  const base = `http://127.0.0.1:${server.address().port}/pycroscope/`;
  // A second localhost port is a different origin. It would allow CORS if
  // reached; the worker's inherited CSP should block the request altogether.
  let canaryRequests = 0;
  const canary = createServer((_req, res) => {
    canaryRequests++;
    res.writeHead(200, { "Access-Control-Allow-Origin": "*" });
    res.end("canary");
  });
  await new Promise((resolve, reject) => {
    canary.once("error", reject);
    canary.listen(0, "127.0.0.1", resolve);
  });
  t.after(() => canary.close());
  const shared = "from typing import reveal_type\nreveal_type(1)";
  await page.goto(base + "#code=" + encodeURIComponent(shared));
  assert.equal(await page.locator("#code").inputValue(), shared);
  assert.equal(await page.locator("#status").textContent(), "Ready to check.");
  assert.equal(page.workers().length, 0, "shared code must not run on load");
  const execute = async (snippet) => {
    await page.locator("#code").fill(snippet);
    await page.locator("#run").click();
    await page.locator("#run").waitFor({ state: "visible" });
    await page.waitForFunction(
      () => !document.querySelector("#run").disabled,
      null,
      { timeout: 80_000 },
    );
    return {
      status: await page.locator("#status").textContent(),
      diagnostics: await page.locator("#diagnostics").textContent(),
      output: await page.locator("#output").textContent(),
    };
  };
  let result = await execute(shared);
  assert.match(result.diagnostics, /Literal\[1\].*reveal_type/);
  result = await execute("x: int = 1\nprint('hello')");
  assert.equal(result.status, "Finished (no diagnostics).");
  assert.match(result.output, /hello/);
  assert.equal(result.diagnostics, "");
  result = await execute("x: int =");
  assert.match(result.diagnostics, /Failed to parse code/);
  result = await execute("def f(x: int) -> str:\n    return x");
  assert.match(result.diagnostics, /incompatible_return_value/);

  result = await execute(`import js
try:
    xhr = js.XMLHttpRequest.new()
    xhr.open("GET", "http://127.0.0.1:${canary.address().port}/", False)
    xhr.send()
except Exception:
    print("blocked")
else:
    print("not blocked")`);
  assert.equal(result.output.trim(), "blocked");
  assert.equal(canaryRequests, 0);

  await page.locator("#code").fill("while True:\n    pass");
  await page.locator("#run").click();
  await page.waitForFunction(
    () => document.querySelector("#status").textContent === "Checking…",
    null,
    { timeout: 80_000 },
  );
  await page.locator("#stop").click();
  assert.equal(await page.locator("#status").textContent(), "Stopped.");
  result = await execute("while True:\n    pass");
  assert.equal(result.status, "Check timed out after 10 seconds.");
  result = await execute("x: int = 1");
  assert.equal(result.status, "Finished (no diagnostics).");

  // Link serialization is lossless for non-ASCII text and does not execute.
  const unicode = "# 🐍\nprint('héllo')";
  await page.locator("#code").fill(unicode);
  await page.locator("#share").click();
  assert.equal(decodeURIComponent(new URL(page.url()).hash.slice(6)), unicode);
  await page.reload();
  assert.equal(await page.locator("#code").inputValue(), unicode);
  assert.equal(page.workers().length, 0);
});
