#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
manifest="${1:-pilot/manifest.json}"
python -m reviewlab generate --manifest "$manifest" --out runs/objective_ablation/ip2p --suite ablation --epsilon 8 16 --source ip2p
python -m reviewlab edit --roots runs/objective_ablation/ip2p --out runs/objective_ablation/ip2p --target ip2p --precision fp16 --steps 50 --guidance 7.5 --image-guidance 1.5 --seeds 0 1 2
python -m reviewlab metrics --roots runs/objective_ablation/ip2p --out runs/objective_ablation/ip2p
python -m reviewlab report --roots runs/objective_ablation/ip2p --out reports/objective_ablation/ip2p
