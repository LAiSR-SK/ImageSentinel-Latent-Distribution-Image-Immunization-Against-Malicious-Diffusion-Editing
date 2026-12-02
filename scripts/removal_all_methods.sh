#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$#" -eq 0 ]; then echo 'Pass source protection roots: baseline, editshield, imported defenses'; exit 2; fi
python -m reviewlab remove --roots "$@" --out runs/removal/common/ip2p --device cpu --require-methods hmin hmax pca_minus pca_plus editshield_eot_c_official Diff-Protect DiffVax DiffusionGuard
python -m reviewlab edit --roots runs/removal/common/ip2p --out runs/removal/common/ip2p --target ip2p --precision fp16 --steps 50 --guidance 7.5 --seeds 0 1 2
python -m reviewlab metrics --roots runs/removal/common/ip2p --out runs/removal/common/ip2p
python -m reviewlab report --roots runs/removal/common/ip2p --out reports/removal/common/ip2p
