#!/bin/bash
# Run the cascade-drift pilot on OpenShift AI with one NVIDIA GPU.
#
#   ./pilot_openshift.sh setup      GPU node, operators, OpenShift AI, models, vLLM servers
#   ./pilot_openshift.sh run        (re)start the pilot Job; resumes from data on the volume
#   ./pilot_openshift.sh status     servers, Job stage, record counts
#   ./pilot_openshift.sh collect    copy results to cascade_pilot/pilot_out (old copy is backed up)
#   ./pilot_openshift.sh gpu-down   scale the GPU node to 0 (stops GPU billing, keeps everything)
#   ./pilot_openshift.sh teardown   delete the project, the GPU MachineSet and the data
#
# Requires `oc` logged in as cluster-admin. Every subcommand can be rerun safely.
# Tested on OpenShift 4.21 (AWS), OpenShift AI 3.5, GPU Operator 26.7, g6e.xlarge (L40S).
set -euo pipefail

NS=${NS:-cascade-pilot}
GPU_INSTANCE_TYPE=${GPU_INSTANCE_TYPE:-g6e.xlarge}      # 1x L40S 48 GB; both models fit
GPU_DISK_GB=${GPU_DISK_GB:-200}
RHOAI_CHANNEL=${RHOAI_CHANNEL:-stable-3.x}
SCREEN_BLOCK=${SCREEN_BLOCK:-40}
TARGET_TASKS=${TARGET_TASKS:-10}
MAX_SCREEN_TASKS=${MAX_SCREEN_TASKS:-120}
WORKERS=${WORKERS:-16}
K_PROBE=${K_PROBE:-50}                                 # first-decision samples per set
BASE_GPU_UTIL=${BASE_GPU_UTIL:-0.55}                    # README section 2 values
AWQ_GPU_UTIL=${AWQ_GPU_UTIL:-0.35}

HERE=$(cd "$(dirname "$0")" && pwd)
PILOT_DIR=$(dirname "$HERE")
MAPI=openshift-machine-api
T=--request-timeout=60s
log() { echo "[$(date +%T)] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

# wait_for <description> <timeout-seconds> <command that succeeds when ready> [failure-check command]
wait_for() {
  local what=$1 timeout=$2 ok=$3 bad=${4:-false} t=0
  log "waiting for $what"
  until eval "$ok" >/dev/null 2>&1; do
    if eval "$bad" >/dev/null 2>&1; then die "$what failed"; fi
    (( t >= timeout )) && die "timed out after ${timeout}s waiting for $what"
    sleep 15; t=$((t + 15))
  done
  log "$what: ready"
}

secctx='securityContext: {allowPrivilegeEscalation: false, runAsNonRoot: true, capabilities: {drop: [ALL]}, seccompProfile: {type: RuntimeDefault}}'

gpu_machineset() {
  oc get machinesets -n $MAPI $T -o name | { grep -- '-gpu-' || true; } | head -1 | sed 's|.*/||'
}

# ── setup ────────────────────────────────────────────────────────────────
setup_gpu_node() {
  local ms; ms=$(gpu_machineset)
  if [ -n "$ms" ]; then
    log "GPU MachineSet $ms exists; scaling to 1"
    oc scale machineset "$ms" -n $MAPI --replicas=1 $T
  else
    local src; src=$(oc get machinesets -n $MAPI $T -o name | { grep -- '-worker-' || true; } | head -1 | sed 's|.*/||')
    [ -n "$src" ] || die "no worker MachineSet to copy (this script supports installer-provisioned clusters)"
    log "creating GPU MachineSet from $src ($GPU_INSTANCE_TYPE)"
    oc get machineset "$src" -n $MAPI $T -o json | python3 -c "
import json, sys
m = json.load(sys.stdin)
for k in ('uid', 'resourceVersion', 'creationTimestamp', 'generation', 'managedFields', 'annotations'):
    m['metadata'].pop(k, None)
m.pop('status', None)
name = '$src'.replace('-worker-', '-gpu-')
m['metadata']['name'] = name
m['spec']['replicas'] = 1
m['spec']['selector']['matchLabels']['machine.openshift.io/cluster-api-machineset'] = name
t = m['spec']['template']
t['metadata']['labels']['machine.openshift.io/cluster-api-machineset'] = name
t['spec'].setdefault('metadata', {}).setdefault('labels', {})['node-role.kubernetes.io/gpu'] = ''
p = t['spec']['providerSpec']['value']
p['instanceType'] = '$GPU_INSTANCE_TYPE'
p['blockDevices'][0]['ebs']['volumeSize'] = $GPU_DISK_GB
json.dump(m, sys.stdout)
" | oc apply $T -f -
  fi
  wait_for "GPU machine" 1200 \
    "oc get machines -n $MAPI $T --no-headers | grep -- '-gpu-' | grep -q Running" \
    "oc get machines -n $MAPI $T --no-headers | grep -- '-gpu-' | grep -q Failed"
}

setup_operators() {
  local gpu_channel
  gpu_channel=$(oc get packagemanifest gpu-operator-certified -n openshift-marketplace $T -o jsonpath='{.status.defaultChannel}')
  log "subscribing NFD, GPU Operator ($gpu_channel), OpenShift AI ($RHOAI_CHANNEL)"
  oc apply $T -f - <<EOF
apiVersion: v1
kind: Namespace
metadata: {name: openshift-nfd}
---
apiVersion: operators.coreos.com/v1
kind: OperatorGroup
metadata: {name: nfd, namespace: openshift-nfd}
spec: {targetNamespaces: [openshift-nfd]}
---
apiVersion: operators.coreos.com/v1alpha1
kind: Subscription
metadata: {name: nfd, namespace: openshift-nfd}
spec: {channel: stable, name: nfd, source: redhat-operators, sourceNamespace: openshift-marketplace}
---
apiVersion: v1
kind: Namespace
metadata: {name: nvidia-gpu-operator}
---
apiVersion: operators.coreos.com/v1
kind: OperatorGroup
metadata: {name: nvidia-gpu-operator, namespace: nvidia-gpu-operator}
spec: {targetNamespaces: [nvidia-gpu-operator]}
---
apiVersion: operators.coreos.com/v1alpha1
kind: Subscription
metadata: {name: gpu-operator-certified, namespace: nvidia-gpu-operator}
spec: {channel: "$gpu_channel", name: gpu-operator-certified, source: certified-operators, sourceNamespace: openshift-marketplace}
---
apiVersion: v1
kind: Namespace
metadata: {name: redhat-ods-operator}
---
apiVersion: operators.coreos.com/v1
kind: OperatorGroup
metadata: {name: rhods-operator, namespace: redhat-ods-operator}
---
apiVersion: operators.coreos.com/v1alpha1
kind: Subscription
metadata: {name: rhods-operator, namespace: redhat-ods-operator}
spec: {channel: "$RHOAI_CHANNEL", name: rhods-operator, source: redhat-operators, sourceNamespace: openshift-marketplace}
EOF
  for ns in openshift-nfd nvidia-gpu-operator redhat-ods-operator; do
    wait_for "operator in $ns" 900 \
      "oc get csv -n $ns $T -o jsonpath='{.items[*].status.phase}' | grep -q Succeeded" \
      "oc get csv -n $ns $T -o jsonpath='{.items[*].status.phase}' | grep -q Failed"
  done
}

setup_instances() {
  log "creating NFD instance, GPU ClusterPolicy (time-slicing x2) and DataScienceCluster"
  local tmp; tmp=$(mktemp -d)
  for ns in openshift-nfd nvidia-gpu-operator redhat-ods-operator; do
    oc get csv -n "$ns" $T -o jsonpath='{.items[0].metadata.annotations.alm-examples}' > "$tmp/$ns.json"
  done
  # Instances come from each operator's own example, so they match the installed version.
  python3 - "$tmp" <<'PY' > "$tmp/instances.json"
import json, sys
d = sys.argv[1]
pick = lambda ns, kind: next(e for e in json.load(open(f"{d}/{ns}.json")) if e["kind"] == kind)
nfd = pick("openshift-nfd", "NodeFeatureDiscovery")
nfd["metadata"]["namespace"] = "openshift-nfd"
cp = pick("nvidia-gpu-operator", "ClusterPolicy")
# Time-slicing exposes the one GPU as 2 slots so both vLLM servers share it.
cp["spec"].setdefault("devicePlugin", {})["config"] = {"name": "time-slicing-config", "default": "any"}
ts = {"apiVersion": "v1", "kind": "ConfigMap",
      "metadata": {"name": "time-slicing-config", "namespace": "nvidia-gpu-operator"},
      "data": {"any": "version: v1\nflags:\n  migStrategy: none\nsharing:\n  timeSlicing:\n"
                      "    resources:\n    - name: nvidia.com/gpu\n      replicas: 2\n"}}
dsc = pick("redhat-ods-operator", "DataScienceCluster")
for k, v in dsc["spec"]["components"].items():
    if isinstance(v, dict) and "managementState" in v:
        v["managementState"] = "Managed" if k in ("dashboard", "kserve") else "Removed"
items = [nfd, ts, cp]
print(json.dumps({"apiVersion": "v1", "kind": "List", "items": items}))
open(f"{d}/dsc.json", "w").write(json.dumps(dsc))
PY
  oc apply $T -f "$tmp/instances.json"
  if [ -z "$(oc get dsc -o name $T 2>/dev/null)" ]; then
    oc apply $T -f "$tmp/dsc.json"
  else
    log "a DataScienceCluster already exists; leaving it as is (KServe must be Managed)"
  fi
  rm -rf "$tmp"
  wait_for "GPU with 2 time-sliced slots" 1800 \
    "[ \"\$(oc get nodes -l node-role.kubernetes.io/gpu $T -o jsonpath='{.items[0].status.allocatable.nvidia\.com/gpu}')\" = 2 ]"
  wait_for "OpenShift AI" 1200 \
    "[ \"\$(oc get dsc $T -o jsonpath='{.items[0].status.phase}')\" = Ready ]"
}

setup_models() {
  log "creating project $NS, volumes and model download Job"
  oc apply $T -f - <<EOF
apiVersion: v1
kind: Namespace
metadata:
  name: $NS
  labels: {opendatahub.io/dashboard: "true"}
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata: {name: models, namespace: $NS}
spec: {accessModes: [ReadWriteOnce], resources: {requests: {storage: 60Gi}}}
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata: {name: pilot-data, namespace: $NS}
spec: {accessModes: [ReadWriteOnce], resources: {requests: {storage: 10Gi}}}
EOF
  if ! oc get job download-models -n "$NS" $T >/dev/null 2>&1; then
    # Pinned to the GPU node so the volume is created in that node's zone.
    oc apply $T -f - <<EOF
apiVersion: batch/v1
kind: Job
metadata: {name: download-models, namespace: $NS}
spec:
  backoffLimit: 3
  template:
    spec:
      restartPolicy: OnFailure
      nodeSelector: {node-role.kubernetes.io/gpu: ""}
      containers:
      - name: dl
        image: registry.access.redhat.com/ubi9/python-311
        $secctx
        env: [{name: HF_HOME, value: /models/.hf}]
        command: [bash, -c]
        args:
        - |
          set -e
          pip install --quiet --disable-pip-version-check huggingface_hub
          python3 -c "
          from huggingface_hub import snapshot_download as d
          for r in ['Qwen/Qwen2.5-7B-Instruct', 'Qwen/Qwen2.5-7B-Instruct-AWQ']:
              print(r, d(r, local_dir='/models/' + r.split('/')[1]), flush=True)
          "
          du -sh /models/Qwen2.5-7B-Instruct /models/Qwen2.5-7B-Instruct-AWQ
        resources: {requests: {cpu: "1", memory: 2Gi}}
        volumeMounts: [{name: models, mountPath: /models}]
      volumes: [{name: models, persistentVolumeClaim: {claimName: models}}]
EOF
  fi
  wait_for "model download" 3600 \
    "[ \"\$(oc get job download-models -n $NS $T -o jsonpath='{.status.succeeded}')\" = 1 ]" \
    "[ \"\$(oc get job download-models -n $NS $T -o jsonpath='{.status.failed}')\" = 3 ]"
}

isvc() {  # isvc <name> <model dir> <served name> <gpu util> <mem request> <mem limit>
  oc apply $T -f - <<EOF
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: $1
  namespace: $NS
  annotations: {serving.kserve.io/deploymentMode: RawDeployment}
  labels: {opendatahub.io/dashboard: "true"}
spec:
  predictor:
    minReplicas: 1
    maxReplicas: 1
    nodeSelector: {node-role.kubernetes.io/gpu: ""}
    model:
      modelFormat: {name: vLLM}
      runtime: vllm-cuda-pilot
      storageUri: pvc://models/$2
      args: [--served-model-name=$3, --gpu-memory-utilization=$4]
      resources:
        requests: {cpu: "1", memory: $5, nvidia.com/gpu: "1"}
        limits: {cpu: "2", memory: $6, nvidia.com/gpu: "1"}
EOF
}

wait_isvc() {
  wait_for "model server $1" 1200 \
    "[ \"\$(oc get isvc $1 -n $NS $T -o jsonpath='{.status.conditions[?(@.type==\"Ready\")].status}')\" = True ]" \
    "oc get pods -n $NS -l serving.kserve.io/inferenceservice=$1 --no-headers $T | grep -qE 'CrashLoopBackOff|Error|ImagePullBackOff'"
}

setup_serving() {
  local img
  img=$(oc get template vllm-cuda-runtime-template -n redhat-ods-applications $T \
        -o jsonpath='{.objects[0].spec.containers[0].image}')
  [ -n "$img" ] || die "OpenShift AI vLLM CUDA runtime template not found"
  log "creating vLLM runtime ($img)"
  oc apply $T -f - <<EOF
apiVersion: serving.kserve.io/v1alpha1
kind: ServingRuntime
metadata:
  name: vllm-cuda-pilot
  namespace: $NS
  annotations:
    openshift.io/display-name: vLLM CUDA (cascade pilot)
    opendatahub.io/recommended-accelerators: '["nvidia.com/gpu"]'
  labels: {opendatahub.io/dashboard: "true"}
spec:
  multiModel: false
  supportedModelFormats: [{name: vLLM, autoSelect: true}]
  containers:
  - name: kserve-container
    image: $img
    command: [python, -m, vllm.entrypoints.openai.api_server]
    args: [--port=8080, --model=/mnt/models, --enable-prefix-caching,
           --enable-auto-tool-choice, --tool-call-parser=hermes, --max-model-len=32768]
    env: [{name: HF_HOME, value: /tmp/hf_home}]
    ports: [{containerPort: 8080, protocol: TCP}]
EOF
  # Start one at a time so the two servers do not race for GPU memory.
  isvc qwen-base Qwen2.5-7B-Instruct Qwen/Qwen2.5-7B-Instruct "$BASE_GPU_UTIL" 12Gi 18Gi
  wait_isvc qwen-base
  isvc qwen-awq Qwen2.5-7B-Instruct-AWQ Qwen/Qwen2.5-7B-Instruct-AWQ "$AWQ_GPU_UTIL" 8Gi 12Gi
  wait_isvc qwen-awq
}

cmd_setup() {
  setup_gpu_node; setup_operators; setup_instances; setup_models; setup_serving
  log "setup done. Next: $0 run"
}

# ── run / status / collect ───────────────────────────────────────────────
cmd_run() {
  oc get isvc qwen-base qwen-awq -n "$NS" $T >/dev/null || die "model servers missing; run: $0 setup"
  wait_isvc qwen-base; wait_isvc qwen-awq
  oc create configmap pilot-code -n "$NS" --dry-run=client -o yaml \
    --from-file="$PILOT_DIR/pilot.py" --from-file="$PILOT_DIR/analysis.py" \
    --from-file="$HERE/run_pilot.sh" | oc apply $T -f -
  oc delete job cascade-pilot -n "$NS" --ignore-not-found $T   # data stays on the volume
  oc delete pod pilot-data-reader -n "$NS" --ignore-not-found $T
  oc apply $T -f - <<EOF
apiVersion: batch/v1
kind: Job
metadata: {name: cascade-pilot, namespace: $NS}
spec:
  backoffLimit: 4          # each retry is a new pod; failed pods (and their logs) are kept
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: pilot
        image: registry.access.redhat.com/ubi9/python-311
        $secctx
        command: [bash, /code/run_pilot.sh]
        env:
        - {name: WORKERS, value: "$WORKERS"}
        - {name: SCREEN_BLOCK, value: "$SCREEN_BLOCK"}
        - {name: TARGET_TASKS, value: "$TARGET_TASKS"}
        - {name: MAX_SCREEN_TASKS, value: "$MAX_SCREEN_TASKS"}
        - {name: K_PROBE, value: "$K_PROBE"}
        - {name: PYTHONUNBUFFERED, value: "1"}
        resources: {requests: {cpu: "1", memory: 2Gi}, limits: {memory: 4Gi}}
        volumeMounts:
        - {name: code, mountPath: /code}
        - {name: data, mountPath: /data}
      volumes:
      - {name: code, configMap: {name: pilot-code}}
      - {name: data, persistentVolumeClaim: {claimName: pilot-data}}
EOF
  log "pilot Job started. Follow with: oc logs -f job/cascade-pilot -n $NS"
  if [ "${1:-}" = "--wait" ]; then
    wait_for "pilot Job" 21600 \
      "[ \"\$(oc get job cascade-pilot -n $NS $T -o jsonpath='{.status.succeeded}')\" = 1 ]" \
      "oc get job cascade-pilot -n $NS $T -o jsonpath='{.status.conditions[?(@.type==\"Failed\")].status}' | grep -q True"
    oc logs job/cascade-pilot -n "$NS" --tail=20 $T
  fi
}

reader_pod() {
  # The Job pod exits when done, so a small pod mounts the volume to read it.
  oc get job cascade-pilot -n "$NS" $T -o jsonpath='{.status.active}' 2>/dev/null | grep -q 1 \
    && die "the pilot Job is still running; wait for it to finish"
  oc apply $T -f - <<EOF
apiVersion: v1
kind: Pod
metadata: {name: pilot-data-reader, namespace: $NS}
spec:
  restartPolicy: Never
  containers:
  - name: r
    image: registry.access.redhat.com/ubi9/python-311
    $secctx
    command: [sleep, "3600"]
    volumeMounts: [{name: data, mountPath: /data}]
  volumes: [{name: data, persistentVolumeClaim: {claimName: pilot-data}}]
EOF
  oc wait --for=condition=Ready pod/pilot-data-reader -n "$NS" --timeout=300s >/dev/null
}

cmd_status() {
  oc get isvc -n "$NS" $T 2>/dev/null || true
  oc get job cascade-pilot -n "$NS" $T 2>/dev/null && \
    oc logs job/cascade-pilot -n "$NS" $T 2>/dev/null | grep -E "^== |selected|PILOT_DONE" | tail -5 || true
}

cmd_collect() {
  reader_pod
  local dest="$PILOT_DIR/pilot_out"
  if [ -e "$dest" ]; then
    local bak; bak="$dest.bak.$(date +%Y%m%d-%H%M%S)"
    log "backing up existing $dest to $bak"
    mv "$dest" "$bak"
  fi
  oc cp "$NS/pilot-data-reader:/data/pilot_out" "$dest" $T
  oc delete pod pilot-data-reader -n "$NS" --wait=false $T
  python3 - "$dest" <<'PY'
import json, sys, collections, pathlib
d = pathlib.Path(sys.argv[1])
assert not json.loads((d / "config.json").read_text()).get("mock"), "mock output!"
for f in ("screen.jsonl", "probes.jsonl", "trajectories.jsonl"):
    r = [json.loads(l) for l in (d / f).open()]
    print(f"{f}: {len(r)} records, {sum(1 for x in r if x.get('error'))} errors, "
          f"stops {dict(collections.Counter(x['stop'] for x in r if x.get('stop')))}")
print((d / "trim_note.txt").read_text())
s = json.loads((d / "results.json").read_text())["summary"]
print({k: s[k] for k in ("n_tasks", "E_out", "delta_1", "CAF", "baseline_success")})
PY
  log "results in $dest. Next: regenerate the paper with your paper generator (e.g. generate_cascade_drift_paper_v4.py)"
}

# ── GPU billing ──────────────────────────────────────────────────────────
cmd_gpu_down() {
  local ms; ms=$(gpu_machineset)
  [ -n "$ms" ] || { log "no GPU MachineSet"; return; }
  oc scale machineset "$ms" -n $MAPI --replicas=0 $T
  log "GPU node scaling to 0. Bring it back with: $0 setup"
}

cmd_teardown() {
  read -r -p "Delete project $NS (models, results on the cluster) and the GPU MachineSet? [y/N] " a
  [ "$a" = y ] || exit 1
  oc delete project "$NS" --ignore-not-found $T
  local ms; ms=$(gpu_machineset)
  [ -n "$ms" ] && oc delete machineset "$ms" -n $MAPI $T
  log "operators and OpenShift AI were left installed"
}

case "${1:-}" in
  setup) cmd_setup ;;
  run) cmd_run "${2:-}" ;;
  status) cmd_status ;;
  collect) cmd_collect ;;
  gpu-down) cmd_gpu_down ;;
  teardown) cmd_teardown ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
