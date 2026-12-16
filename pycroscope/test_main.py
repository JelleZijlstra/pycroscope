import subprocess
import sys

import pytest


@pytest.mark.skipif(sys.version_info < (3, 15), reason="Requires lazy imports")
@pytest.mark.parametrize("args", [[], ["--non-asynq-modules", "example"]])
def test_lazy_imports(args: list[str]) -> None:
    subprocess.run(
        [
            sys.executable,
            "-X",
            "lazy_imports=all",
            "-m",
            "pycroscope",
            *args,
            "-c",
            "x: int = 1",
        ],
        check=True,
    )
