#!/bin/bash
# In-cluster entry point for the pilot Job (README section 3, run on OpenShift AI).
# Launched by pilot_openshift.sh; every pilot.py step resumes, so a restarted
# Job continues where it stopped.
#
# Task selection: screen the blocks in SCREEN_BLOCKS in order until at least
# TARGET_TASKS have baseline success in [0.25, 0.75]. Every qualifier from earlier
# blocks is kept; the remainder is filled at random (seed 0) from the last block
# screened. With a single block this is the README's "trim at random" rule.
# Task ids 0-114 are the retail test split; 1000 + j is retail train task j.
set -euo pipefail
pip install --quiet --disable-pip-version-check "litellm>=1.41" matplotlib numpy \
  git+https://github.com/sierra-research/tau-bench

OUT=/data/pilot_out
TARGET=${TARGET_TASKS:-10}
BLOCKS=${SCREEN_BLOCKS:-"0-39 40-79 80-114 1000-1039 1040-1079 1080-1119 1120-1159 1160-1199"}
mkdir -p "$OUT"
COMMON=(--out "$OUT" --env retail
  --base-url "http://qwen-base-predictor:8080/v1" --pert-base-url "http://qwen-awq-predictor:8080/v1"
  --base-model Qwen/Qwen2.5-7B-Instruct --pert-model Qwen/Qwen2.5-7B-Instruct-AWQ
  --workers "${WORKERS:-16}" --k-probe "${K_PROBE:-50}")
P="python3 /code/pilot.py"

# Qualifiers among the given blocks. pilot.py selects over every screening record on
# the volume, including blocks screened in earlier runs, so count only these blocks.
count_qualified() {
  python3 - "$OUT" "$@" <<'PY'
import json, sys
def ids(spec):
    lo, hi = map(int, spec.split("-")); return set(range(lo, hi + 1))
screened = set().union(*(ids(b) for b in sys.argv[2:]))
print(sum(1 for t in json.load(open(sys.argv[1] + "/selected_tasks.json")) if t in screened))
PY
}

done_blocks=()
for blk in $BLOCKS; do
  echo "== screen tasks $blk"
  $P screen "${COMMON[@]}" --tasks "$blk"
  done_blocks+=("$blk")
  n=$(count_qualified "${done_blocks[@]}")
  echo "   $n qualifying tasks so far"
  if [ "$n" -ge "$TARGET" ]; then break; fi
done

python3 - "$OUT" "$TARGET" "${done_blocks[@]}" <<'PY'
import json, random, sys, pathlib
out, target, blocks = pathlib.Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
def ids(spec):
    lo, hi = map(int, spec.split("-")); return set(range(lo, hi + 1))
screened = set().union(*(ids(b) for b in blocks))
last_ids = ids(blocks[-1])
qual = [t for t in json.loads((out / "selected_tasks.json").read_text()) if t in screened]
earlier = [t for t in qual if t not in last_ids]
in_last = [t for t in qual if t in last_ids]
fill = random.Random(0).sample(in_last, min(max(target - len(earlier), 0), len(in_last)))
keep = sorted(earlier + fill)
if not keep:
    sys.exit("screening selected 0 tasks; stopping before probe/run")
# analysis.py uses every task found in probes/trajectories, so earlier data for a
# task outside the selection would leak into the estimates.
stray = set()
for f in ("probes.jsonl", "trajectories.jsonl"):
    p = out / f
    if p.exists():
        stray |= {json.loads(l)["task_id"] for l in p.open()} - set(keep)
if stray:
    sys.exit(f"existing probe/trajectory data for tasks {sorted(stray)} not in the selection "
             f"{keep}; move those records aside before continuing")
(out / "selected_tasks_before_trim.json").write_text(json.dumps(qual))
(out / "selected_tasks.json").write_text(json.dumps(keep))
how = ("kept every qualifying task (no random draw)" if keep == sorted(qual) else
       f"kept all {len(earlier)} from earlier blocks; filled {len(fill)} at random "
       f"(random.Random(0).sample) from the {len(in_last)} in the last block")
note = (f"screened blocks {' '.join(blocks)} (ids >= 1000 are train-split tasks); "
        f"{len(qual)} qualified: {qual}\n{how}\nselected {len(keep)} tasks: {keep}\n")
(out / "trim_note.txt").write_text(note)
print(note)
PY

echo "== probe";   $P probe   "${COMMON[@]}" --tasks-file "$OUT/selected_tasks.json"
echo "== run";     $P run     "${COMMON[@]}" --tasks-file "$OUT/selected_tasks.json"
echo "== analyze"; $P analyze "${COMMON[@]}"
echo PILOT_DONE
