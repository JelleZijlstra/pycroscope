"""Build the self-contained static playground in playground/dist."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

PLAYGROUND = Path(__file__).resolve().parent
ROOT = PLAYGROUND.parent

# TODO: replace this pin with the first release containing typeshed_client#168.
TYPESHED_CLIENT = (
    "typeshed-client @ git+https://github.com/JelleZijlstra/typeshed_client.git"
    "@851426634ca9bb6d4c9a417786d6d4801d827839"
)
TYPING_EXTENSIONS = "typing-extensions==4.16.0"
RUNTIME_FILES = (
    "pyodide.mjs",
    "pyodide.asm.mjs",
    "pyodide.asm.wasm",
    "pyodide-lock.json",
    "python_stdlib.zip",
)
STATIC_FILES = ("index.html", "style.css", "app.js", "worker.js")


def main() -> None:
    if sys.version_info[:2] != (3, 14):
        sys.exit("Build with Python 3.14 to match the Pyodide runtime.")
    runtime = PLAYGROUND / "node_modules/pyodide"
    if not runtime.is_dir():
        sys.exit("Run npm ci in playground first.")

    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        wheels = temp / "wheels"
        wheels.mkdir()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--wheel-dir",
                str(wheels),
                str(ROOT),
                TYPESHED_CLIENT,
                TYPING_EXTENSIONS,
            ],
            check=True,
        )
        output = temp / "dist"
        output.mkdir()
        (output / "pyodide").mkdir()
        for file in RUNTIME_FILES:
            shutil.copy2(runtime / file, output / "pyodide" / file)
        for file in STATIC_FILES:
            shutil.copy2(PLAYGROUND / file, output / file)

        # These pure Python wheels can be unpacked directly onto sys.path.
        # Reject other wheel layouts rather than silently omitting dependencies.
        seen = set()
        with ZipFile(output / "packages.zip", "w", ZIP_DEFLATED) as archive:
            files = sorted(wheels.glob("*.whl"))
            if len(files) != 3:
                raise RuntimeError(f"Expected three wheels, got {files}")
            for wheel in files:
                if not wheel.name.endswith("-none-any.whl"):
                    raise RuntimeError(f"Expected a pure Python wheel: {wheel.name}")
                with ZipFile(wheel) as package:
                    for item in package.infolist():
                        if item.is_dir():
                            continue
                        path = Path(item.filename)
                        if path.is_absolute() or ".." in path.parts:
                            raise RuntimeError(f"Invalid wheel path: {path}")
                        if path.parts[0].endswith(".data"):
                            raise RuntimeError(f"Unsupported wheel layout: {path}")
                        if item.filename in seen:
                            raise RuntimeError(f"Duplicate wheel entry: {path}")
                        seen.add(item.filename)
                        archive.writestr(item.filename, package.read(item))

        (output / ".nojekyll").touch()
        destination = PLAYGROUND / "dist"
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(output, destination)
        print(f"Built {destination}")


if __name__ == "__main__":
    main()
