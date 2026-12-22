# pycroscope playground

A static, single-snippet playground using Python 3.14 via Pyodide. It runs the
same checker as the CLI, including code execution for runtime introspection.

## Build and test

From the repository root (with Node.js and uv installed):

```sh
npm --prefix playground ci
uv run --no-project --python 3.14 --with pip python playground/build.py
npm --prefix playground exec -- playwright install chromium
npm --prefix playground test
python -m http.server --directory playground/dist 8000
```

Open <http://localhost:8000>. The build bundles a wheel of this checkout and
pinned pure Python dependencies, plus the pinned Pyodide runtime, into
`playground/dist/`. No packages are fetched from PyPI at run time.
The temporary typeshed-client pin is the merged commit for
[typeshed-client #168](https://github.com/JelleZijlstra/typeshed_client/pull/168);
switch it to a released version containing the fix before deployment.

To test against an installed Chromium, set
`PLAYWRIGHT_CHROMIUM_EXECUTABLE=/path/to/chromium` when running the tests.

## Hosting and trust model

The contents of `dist/` can be served by a static host such as GitHub Pages,
including under a project path. This PR does not enable or deploy Pages.
Before enabling public hosting, use a **dedicated origin** that does not share
cookies, credentials, storage, or applications with other sites. Project
Pages belonging to one GitHub account normally share the same origin;
a dedicated hostname avoids that.

Pycroscope executes submitted snippets. The editor never runs shared code
automatically; users should only run code they trust. A fresh worker and Python
interpreter are used for each check, and Stop or the check timeout terminates
the worker. The blob worker inherits the page's restrictive CSP, with only local
static resources available via fetch. All checker and runtime output is text,
not HTML. Links encode source in a URL fragment, not a server-side database.

These measures limit interference with the UI and avoid sending source to a
checker backend. They are not a security audit or a guarantee against malicious
code: Pyodide exposes JavaScript APIs, and workers are not an isolation boundary
for an origin. Do not host this alongside authenticated or sensitive content.
Workers can still consume memory, and a snippet can manipulate its own
checker/report. Only built-in packages and the checker dependencies are bundled.

The first build is intentionally not connected to a Pages deployment workflow.
