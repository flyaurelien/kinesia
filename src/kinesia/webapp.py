"""``kinesia app``: the web app (UI and API) on http://127.0.0.1:4001.

The app starts ``kinesia`` itself for every analysis, with the Python that
runs this command.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from .paths import project_root

HOST = "127.0.0.1"
PORT = 4001


def web_root() -> Path:
    return project_root() / "web-viewer"


def npm() -> str:
    """The npm executable (``npm.cmd`` on Windows)."""
    path = shutil.which("npm")
    if path is None:
        raise RuntimeError("Node.js is required for the web app (https://nodejs.org): npm is not on PATH")
    return path


def install_node_modules() -> bool:
    """Install the web app's packages if they are not there; return whether it did."""
    if (web_root() / "node_modules").exists():
        return False
    subprocess.run([npm(), "install"], cwd=web_root(), check=True)
    return True


def app_environment() -> dict[str, str]:
    """The app's environment: where the checkout is and which Python runs ``kinesia``."""
    return {
        "KINESIA_PYTHON": sys.executable,
        **os.environ,
        "KINESIA_ROOT": str(project_root()),
        "PYTHONUTF8": "1",  # the app writes UTF-8 files; Python must read them so on Windows too
    }


def serve(port: int = PORT) -> int:
    """Run the web app until it is stopped; return its exit code."""
    try:
        install_node_modules()
        command = [npm(), "run", "dev", "--", "--hostname", HOST, "--port", str(port)]
        return subprocess.call(command, cwd=web_root(), env=app_environment())
    except RuntimeError as error:
        print(f"kinesia app: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
