#!/bin/bash
# In-cluster follow-up arms, started by `pilot_openshift.sh followup`. Runs after the
# main pilot Job, on the same tasks, with the same A-vs-B null:
#   F  forced error at step 3 (positive control for latent amplification)
#   R  reworded system prompt (a second, unrelated change)
#   Q  official Qwen Q3_K_M GGUF on upstream vLLM (positive control: harsher compression)
# F and R use the 16-bit server. For Q, the AWQ server is deleted and the Q3 server
# started in its place (they cannot share the GPU). Every step resumes on restart.
set -euo pipefail
pip install --quiet --disable-pip-version-check "litellm>=1.41" matplotlib numpy \
  git+https://github.com/sierra-research/tau-bench

OUT=/data/pilot_out
NS=${NS:-cascade-pilot}
P="python3 /code/pilot.py"
COMMON=(--out "$OUT" --env retail
  --base-url "http://qwen-base-predictor:8080/v1" --pert-base-url "http://qwen-awq-predictor:8080/v1"
  --base-model Qwen/Qwen2.5-7B-Instruct --pert-model Qwen/Qwen2.5-7B-Instruct-AWQ
  --q3-base-url "http://qwen-q3-predictor:8080/v1" --q3-model Qwen/Qwen2.5-7B-Instruct-Q3_K_M
  --reworded-wiki /code/retail_wiki_reworded.md --forced-step 3
  --workers "${WORKERS:-16}" --k-probe "${K_PROBE:-100}")
K8S="python3 /code/k8s.py"

echo "== waiting for the main pilot Job"
while :; do
  s=$($K8S job-state cascade-pilot)
  case "$s" in
    Complete) break ;;
    Failed) echo "main pilot Job failed; follow-up not started"; exit 1 ;;
    *) sleep 60 ;;
  esac
done
SEL="$OUT/selected_tasks.json"
echo "   main Job complete; tasks: $(cat "$SEL")"

echo "== arms F (forced error) and R (reworded prompt)"
$P probe "${COMMON[@]}" --arms F,R --tasks-file "$SEL"
$P run   "${COMMON[@]}" --arms F,R --tasks-file "$SEL"
$P analyze "${COMMON[@]}"

echo "== arm Q: replace the AWQ server with the Q3_K_M server"
$K8S delete-isvc qwen-awq
$K8S create-isvc /code/isvc-q3.json
if ! $K8S wait-isvc qwen-q3 2700; then
  echo "Q3 server did not become ready; arm Q skipped (arms F and R are complete)"
  exit 3
fi
$P probe "${COMMON[@]}" --arms Q --tasks-file "$SEL"
$P run   "${COMMON[@]}" --arms Q --tasks-file "$SEL"
$P analyze "${COMMON[@]}"
echo FOLLOWUP_DONE
