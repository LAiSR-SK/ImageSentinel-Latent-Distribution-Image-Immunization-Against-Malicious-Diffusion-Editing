#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
manifest="${1:-pilot/manifest.json}"
revision_args=()
if [[ -n "${FLUX_REVISION:-}" ]]; then revision_args=(--revision "$FLUX_REVISION"); fi
python -m reviewlab preflight
python -m reviewlab verify-sources
for epsilon in 8 16; do
  for method in hmin hmax pca_minus pca_plus; do
    python -m reviewlab generate --manifest "$manifest" --out runs/smoke/direct_flux --source flux --methods "$method" --epsilon "$epsilon" --steps 2 --limit 1 "${revision_args[@]}"
  done
done
python -m reviewlab edit --roots runs/smoke/direct_flux --out runs/smoke/direct_flux --target flux --precision nf4 --steps 2 --guidance 3.5 --seeds 0 "${revision_args[@]}"
python -m reviewlab metrics --roots runs/smoke/direct_flux --out runs/smoke/direct_flux
python -m reviewlab report --roots runs/smoke/direct_flux --out reports/smoke/direct_flux
