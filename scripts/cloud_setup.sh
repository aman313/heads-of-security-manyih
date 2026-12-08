#!/usr/bin/env bash
# CPU-only Codex Cloud preparation. Never sources .env or invokes Modal.
set -euo pipefail

cloud_repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$cloud_repo_root"

cloud_python="${CLOUD_SETUP_PYTHON:-python3.12}"
cloud_mode="${1:-install}"
if [[ "$cloud_mode" != "install" && "$cloud_mode" != "--verify-only" ]]; then
    printf '%s\n' 'Usage: bash scripts/cloud_setup.sh [--verify-only]' >&2
    exit 2
fi

if [[ "$cloud_mode" == "install" ]]; then
    "$cloud_python" -c 'import sys; assert sys.version_info >= (3, 12), "Python >=3.12 is required"'
    "$cloud_python" -m venv .venv
    .venv/bin/python -m pip install --disable-pip-version-check -r requirements-cloud.txt
fi

if [[ ! -x .venv/bin/python ]]; then
    printf '%s\n' 'Missing .venv/bin/python; run the install mode with Python >=3.12 first.' >&2
    exit 2
fi

.venv/bin/python -c 'import sys; assert sys.version_info >= (3, 12), "Python >=3.12 is required"'
.venv/bin/python -m pip check
.venv/bin/python -m unittest discover -s experiments/manyih -p 'test_*.py'
.venv/bin/python -m experiments.manyih.regrade
.venv/bin/python -m ruff check experiments
git diff --check
printf '%s\n' 'CPU setup verified. No credentials loaded, Modal app deployed, or GPU job submitted.'
