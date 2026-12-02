#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
study="${1:-both}"
manifest="${2:-prepared_study/manifest.json}"
case "$study" in both|objective|target) ;; *) echo 'Usage: bash scripts/machine2_ablations.sh [both|objective|target] [manifest]'; exit 2;; esac
python - "$manifest" <<'PY'
import sys
from collections import Counter
from reviewlab.common import load_manifest
m,_=load_manifest(sys.argv[1]);counts=Counter(r['category'] for r in m['images'])
if counts!={'human':70,'animal':15,'object':15}:raise SystemExit('Expected frozen 70 human / 15 animal / 15 object cohort; do not reselect images.')
print('Verified frozen 100-image cohort:',dict(counts),flush=True)
PY
if [[ "$study" == both || "$study" == objective ]]; then
  bash scripts/machine1_ablations.sh "$manifest"
fi
if [[ "$study" == both || "$study" == target ]]; then
  bash scripts/target_distribution.sh "$manifest"
fi
