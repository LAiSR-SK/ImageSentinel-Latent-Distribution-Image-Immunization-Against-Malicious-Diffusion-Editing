#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
manifest="${1:-pilot/manifest.json}"
python -m reviewlab preflight
python -m reviewlab verify-sources
for epsilon in 8 16; do
for method in hmin hmax pca_minus pca_plus; do
  python -m reviewlab generate --manifest "$manifest" --out runs/smoke --methods "$method" --epsilon "$epsilon" --steps 2 --limit 1
done
done
python -m reviewlab generate --manifest "$manifest" --out runs/smoke_editshield --include-editshield --methods editshield_eot_c_official --steps 2 --limit 1
python -m reviewlab edit --roots runs/smoke --out runs/smoke --target ip2p --precision fp16 --steps 2 --guidance 7.5 --seeds 0
python -m reviewlab metrics --roots runs/smoke --out runs/smoke
python -m reviewlab report --roots runs/smoke --out reports/smoke
