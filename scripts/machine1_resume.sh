#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
start="${1:-recovery}"
case "$start" in recovery|edit|metrics|report) ;; *) echo 'Usage: bash scripts/machine1_resume.sh [recovery|edit|metrics|report]'; exit 2;; esac
python - <<'PY'
from collections import Counter
from reviewlab.common import load_manifest
m,_=load_manifest('prepared_study/manifest.json');counts=Counter(r['category'] for r in m['images'])
if counts!={'human':70,'animal':15,'object':15}:raise SystemExit('Expected frozen 70 human / 15 animal / 15 object cohort; do not reselect images.')
print('Verified frozen 100-image cohort:',dict(counts),flush=True)
from pathlib import Path
for root in ['runs/existing','runs/pca/ip2p','runs/editshield']:
    if not any((Path(root)/'protected').rglob('*.json')):raise SystemExit('Missing source protection records: '+root+'. Complete or copy that baseline before resuming comparison.')
PY
if [[ "$start" == recovery ]]; then python regenerate_object_png.py --apply; fi
if [[ "$start" == recovery || "$start" == edit ]]; then
  python -m reviewlab edit --roots runs/existing runs/pca/ip2p runs/editshield --out runs/comparison/ip2p --target ip2p --precision fp16 --steps 50 --guidance 7.5 --image-guidance 1.5 --seeds 0 1 2
fi
if [[ "$start" != report ]]; then
  python -m reviewlab metrics --roots runs/existing runs/pca/ip2p runs/editshield runs/comparison/ip2p --out runs/comparison/ip2p
fi
python -m reviewlab report --roots runs/existing runs/pca/ip2p runs/editshield runs/comparison/ip2p --out reports/comparison/ip2p
