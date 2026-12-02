#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Pass completed protection roots copied from machine 1, and/or imported existing images.
if [ "$#" -eq 0 ]; then echo 'Usage: bash scripts/machine2_transfer.sh runs/baseline/ip2p runs/existing'; exit 2; fi
python -m reviewlab edit --roots "$@" --out runs/transfer/to_flux --target flux --precision nf4 --steps 28 --guidance 3.5 --seeds 0 1 2
python -m reviewlab metrics --roots "$@" runs/transfer/to_flux --out runs/transfer/to_flux
python -m reviewlab report --roots "$@" runs/transfer/to_flux --out reports/transfer/to_flux
