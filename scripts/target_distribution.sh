#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
manifest="${1:-pilot/manifest.json}"
python -m reviewlab generate --manifest "$manifest" --out runs/target_distribution/ip2p --suite target --epsilon 8 16 --source ip2p
python -m reviewlab edit --roots runs/target_distribution/ip2p --out runs/target_distribution/ip2p --target ip2p --precision fp16 --steps 50 --guidance 7.5 --seeds 0 1 2
python -m reviewlab metrics --roots runs/target_distribution/ip2p --out runs/target_distribution/ip2p
python -m reviewlab report --roots runs/target_distribution/ip2p --out reports/target_distribution/ip2p
