#!/usr/bin/env bash
set -euo pipefail

# Delegates to the updated box_head-centric interpretability pipeline
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/run_box_head_pipeline.sh" "$@"
