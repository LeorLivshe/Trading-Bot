#!/usr/bin/env bash
# Daily run for macOS / Linux. Schedule with cron (see README "Scheduling").
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
# shellcheck disable=SC1091
source .venv/bin/activate
python -m insider_bot run-daily "$@" >> "logs/$(date +%Y-%m-%d).log" 2>&1
