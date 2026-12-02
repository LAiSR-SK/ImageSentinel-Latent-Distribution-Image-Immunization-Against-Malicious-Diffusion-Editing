#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
manifest="${1:-pilot/manifest.json}"
revision_args=()
if [[ -n "${FLUX_REVISION:-}" ]]; then revision_args=(--revision "$FLUX_REVISION"); fi
python -m reviewlab generate --manifest "$manifest" --out runs/direct_comparison/flux --source flux --methods hmin,hmax,pca_minus,pca_plus --epsilon 8 16 "${revision_args[@]}"
python -m reviewlab edit --roots runs/direct_comparison/flux --out runs/direct_comparison/flux --target flux --precision nf4 --steps 28 --guidance 3.5 --seeds 0 1 2 "${revision_args[@]}"
python -m reviewlab metrics --roots runs/direct_comparison/flux --out runs/direct_comparison/flux
python -m reviewlab report --roots runs/direct_comparison/flux --out reports/direct_comparison/flux
