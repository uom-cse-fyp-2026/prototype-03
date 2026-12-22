#!/usr/bin/env bash
# One jobs.py worker owns the entire suite, including setup on a fresh VM.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$1" == setup || "$1" == all ]]; then
    /usr/bin/python3 tools/cpu_preflight.py
    bash scripts/setup_toolchain.sh
    # The launcher may have started with the system Python before setup.
    unset NM_PYTHON
    source ./env.sh
    "$NM_PYTHON" -m pip --version >/dev/null 2>&1 || "$NM_PYTHON" -m ensurepip
    "$NM_PYTHON" -m pip install --disable-pip-version-check matplotlib uv==0.9.18
    bash ./nm llm-build
else
    source ./env.sh
fi
exec "$NM_PYTHON" tools/anyprec_vm.py "$@"
