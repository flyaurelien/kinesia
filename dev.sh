#!/usr/bin/env bash
# Kinesia: the web app (UI + API) on http://127.0.0.1:4001; the same as `uv run kinesia app`.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHONPATH=src exec uv run --no-sync python -m kinesia.cli app "$@"
