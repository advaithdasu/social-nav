#!/usr/bin/env bash
# Repeat a scenario over seeds (Gate 5), appending to demos/metrics.csv.
#   scripts/run_batch.sh <scenario> <n_seeds> [run_demo.sh args...]   e.g. my_splat 10 --no-record
set -uo pipefail
source "$(dirname "$0")/common.sh"
SC="${1:?scenario}"; N="${2:?n seeds}"; shift 2
for s in $(seq 0 $((N - 1))); do
  sngo2_log "=== $SC seed $s ==="
  "$WORK/scripts/run_demo.sh" "$SC" --seed "$s" --keep-vlm "$@" || sngo2_log "seed $s failed"
done
python3 - "$WORK/demos/metrics.csv" "$SC" <<'PY'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["scenario"] == sys.argv[2]]
ok = sum(r["success"] == "True" for r in rows); loose = sum(r["success_loose"] == "True" for r in rows)
print(f"{sys.argv[2]}: {len(rows)} runs in metrics.csv, success(1 m) {ok}/{len(rows)}, success(3 m,<3 coll) {loose}/{len(rows)}")
PY
