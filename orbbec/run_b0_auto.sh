#!/usr/bin/env bash
# baseline: no gdb; stack: timeout-only, once/frame, 60s cooldown, max 3/run.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
exec python3 "$HERE/b0_session.py" "${1:-baseline}"
