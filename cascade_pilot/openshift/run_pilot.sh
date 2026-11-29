#!/bin/bash
# In-cluster entry point for the pilot Job (README section 3, run on OpenShift AI).
# Launched by pilot_openshift.sh; every pilot.py step resumes, so a restarted
# Job continues where it stopped.
#
# Task selection: screen tasks in blocks of SCREEN_BLOCK (0-39, 40-79, ...) until
# at least TARGET_TASKS have baseline success in [0.25, 0.75], or MAX_SCREEN_TASKS
# have been screened. Every qualifier from earlier blocks is kept; the remainder
# is filled at random (seed 0) from the last block. With a single block this is
# the README's "trim at random to ~10" rule.
set -euo pipefail
pip install --quiet --disable-pip-version-check "litellm>=1.41" matplotlib numpy \
  git+https://github.com/sierra-research/tau-bench

OUT=/data/pilot_out
BLOCK=${SCREEN_BLOCK:-40}
TARGET=${TARGET_TASKS:-10}
MAX=${MAX_SCREEN_TASKS:-120}
mkdir -p "$OUT"
COMMON=(--out "$OUT" --env retail
  --base-url "http://qwen-base-predictor:8080/v1" --pert-base-url "http://qwen-awq-predictor:8080/v1"
  --base-model Qwen/Qwen2.5-7B-Instruct --pert-model Qwen/Qwen2.5-7B-Instruct-AWQ
  --workers "${WORKERS:-16}" --k-probe "${K_PROBE:-50}")
P="python3 /code/pilot.py"

start=0
while :; do
  end=$((start + BLOCK - 1))
  echo "== screen tasks $start-$end"
  $P screen "${COMMON[@]}" --tasks "$start-$end"
  # pilot.py selects over every screening record on the volume, including blocks
  # screened in earlier runs, so count only qualifiers up to the current block.
  n=$(python3 -c "import json; print(sum(1 for t in json.load(open('$OUT/selected_tasks.json')) if t <= $end))")
  start=$((end + 1))
  if [ "$n" -ge "$TARGET" ] || [ "$start" -ge "$MAX" ]; then break; fi
done

python3 - "$OUT" "$BLOCK" "$TARGET" "$((start / BLOCK - 1))" <<'PY'
import json, random, sys, pathlib
out, block, target, last = pathlib.Path(sys.argv[1]), *map(int, sys.argv[2:])
qual = json.loads((out / "selected_tasks.json").read_text())
earlier = [t for t in qual if t // block < last]
in_last = [t for t in qual if t // block == last]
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
note = (f"screened tasks 0-{(last + 1) * block - 1} in blocks of {block}; "
        f"{len(qual)} qualified: {qual}\n{how}\nselected {len(keep)} tasks: {keep}\n")
(out / "trim_note.txt").write_text(note)
print(note)
PY

echo "== probe";   $P probe   "${COMMON[@]}" --tasks-file "$OUT/selected_tasks.json"
echo "== run";     $P run     "${COMMON[@]}" --tasks-file "$OUT/selected_tasks.json"
echo "== analyze"; $P analyze "${COMMON[@]}"
echo PILOT_DONE
