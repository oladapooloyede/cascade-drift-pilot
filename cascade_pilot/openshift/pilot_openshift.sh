#!/bin/bash
# Run the cascade-drift pilot on OpenShift AI with one NVIDIA GPU.
#
#   ./pilot_openshift.sh setup      GPU node, operators, OpenShift AI, models, vLLM servers
#   ./pilot_openshift.sh run [--auto-gpu-down] [--wait]
#                                   (re)start the pilot Job; resumes from data on the volume.
#                                   --auto-gpu-down: an in-cluster CronJob scales the GPU node to 0
#                                   when the Job finishes or fails, so nothing depends on this
#                                   computer staying awake.
#   ./pilot_openshift.sh status     servers, Job stage, record counts
#   ./pilot_openshift.sh collect    copy results to cascade_pilot/pilot_out (old copy is backed up)
#   ./pilot_openshift.sh gpu-down   scale the GPU node to 0 (stops GPU billing, keeps everything)
#   ./pilot_openshift.sh gpu-reaper install only the in-cluster GPU auto-shutdown
#   ./pilot_openshift.sh followup   arms F (forced error), R (reworded prompt), Q (Q3_K_M) after
#                                   the main Job, in the cluster; removes the AWQ server for arm Q
#   ./pilot_openshift.sh teardown   delete the project, the GPU MachineSet and the data
#
# Requires `oc` logged in as cluster-admin. Every subcommand can be rerun safely.
# Tested on OpenShift 4.21 (AWS), OpenShift AI 3.5, GPU Operator 26.7, g6e.xlarge (L40S).
set -euo pipefail

NS=${NS:-cascade-pilot}
GPU_INSTANCE_TYPE=${GPU_INSTANCE_TYPE:-g6e.xlarge}      # 1x L40S 48 GB; both models fit
GPU_DISK_GB=${GPU_DISK_GB:-200}
RHOAI_CHANNEL=${RHOAI_CHANNEL:-stable-3.x}
TARGET_TASKS=${TARGET_TASKS:-10}
# Task blocks screened in order until TARGET_TASKS qualify (ids >= 1000: train split)
SCREEN_BLOCKS=${SCREEN_BLOCKS:-"0-39 40-79 80-114 1000-1039 1040-1079 1080-1119 1120-1159 1160-1199"}
WORKERS=${WORKERS:-16}
K_PROBE=${K_PROBE:-50}                                 # first-decision samples per set
BASE_GPU_UTIL=${BASE_GPU_UTIL:-0.55}                    # README section 2 values
AWQ_GPU_UTIL=${AWQ_GPU_UTIL:-0.35}

# Pods use a copy of the Python image cached in the cluster's own registry, so a
# Red Hat registry outage cannot stop a run (image pulls retry, but stall the run).
PY_IMAGE="image-registry.openshift-image-registry.svc:5000/$NS/python-311:latest"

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
  cache_python_image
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
        image: $PY_IMAGE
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

cache_python_image() {
  # Import once into the internal registry (the pull-through copy is served from there).
  oc get imagestreamtag python-311:latest -n "$NS" $T >/dev/null 2>&1 && return
  log "caching the Python image in the cluster registry"
  oc import-image python-311:latest --from=registry.access.redhat.com/ubi9/python-311:latest \
    --confirm --reference-policy=local -n "$NS" $T >/dev/null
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
  # A new GPU machine has no cached images and must pull the large vLLM image. Pull
  # errors (e.g. registry outages) are retried by the node, so only a crashing server
  # counts as failure; check `oc get pods -n $NS` if the wait seems long.
  wait_for "model server $1" 2700 \
    "[ \"\$(oc get isvc $1 -n $NS $T -o jsonpath='{.status.conditions[?(@.type==\"Ready\")].status}')\" = True ]" \
    "oc get pods -n $NS -l serving.kserve.io/inferenceservice=$1 --no-headers $T | grep -qE 'CrashLoopBackOff|[^a-zA-Z]Error[^a-zA-Z]'"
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
  # Hard stop: a stuck Job is marked Failed after this, so gpu-reaper still shuts
  # the GPU down. A full 40-task run takes about 2-3 hours; rerun `run` to resume.
  activeDeadlineSeconds: ${JOB_DEADLINE_SECONDS:-28800}
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: pilot
        image: $PY_IMAGE
        $secctx
        command: [bash, /code/run_pilot.sh]
        env:
        - {name: WORKERS, value: "$WORKERS"}
        - {name: TARGET_TASKS, value: "$TARGET_TASKS"}
        - {name: SCREEN_BLOCKS, value: "$SCREEN_BLOCKS"}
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
  local wait=false a
  for a in "$@"; do
    case "$a" in
      --auto-gpu-down) install_gpu_reaper ;;
      --wait) wait=true ;;
      *) die "unknown option $a" ;;
    esac
  done
  if $wait; then
    wait_for "pilot Job" 21600 \
      "[ \"\$(oc get job cascade-pilot -n $NS $T -o jsonpath='{.status.succeeded}')\" = 1 ]" \
      "oc get job cascade-pilot -n $NS $T -o jsonpath='{.status.conditions[?(@.type==\"Failed\")].status}' | grep -q True"
    oc logs job/cascade-pilot -n "$NS" --tail=20 $T
  fi
}

install_gpu_reaper() {
  # Runs in the cluster every 5 minutes: once the pilot Jobs have completed or failed,
  # scale the GPU MachineSet to 0 and delete itself. Its permissions cover only that
  # one Job, its own CronJob, and the one GPU MachineSet.
  local ms; ms=$(gpu_machineset)
  [ -n "$ms" ] || die "no GPU MachineSet"
  log "installing gpu-reaper: scales $ms to 0 when the pilot Jobs end"
  oc apply $T -f - <<EOF
apiVersion: v1
kind: ServiceAccount
metadata: {name: gpu-reaper, namespace: $NS}
---
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata: {name: gpu-reaper, namespace: $NS}
rules:
- {apiGroups: [batch], resources: [jobs], resourceNames: [cascade-pilot, cascade-followup], verbs: [get]}
- {apiGroups: [batch], resources: [cronjobs], resourceNames: [gpu-reaper], verbs: [get, delete]}
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata: {name: gpu-reaper, namespace: $NS}
roleRef: {apiGroup: rbac.authorization.k8s.io, kind: Role, name: gpu-reaper}
subjects: [{kind: ServiceAccount, name: gpu-reaper, namespace: $NS}]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata: {name: cascade-pilot-gpu-reaper, namespace: $MAPI}
rules:
- {apiGroups: [machine.openshift.io], resources: [machinesets, machinesets/scale], resourceNames: [$ms], verbs: [get, patch]}
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata: {name: cascade-pilot-gpu-reaper, namespace: $MAPI}
roleRef: {apiGroup: rbac.authorization.k8s.io, kind: Role, name: cascade-pilot-gpu-reaper}
subjects: [{kind: ServiceAccount, name: gpu-reaper, namespace: $NS}]
---
apiVersion: batch/v1
kind: CronJob
metadata: {name: gpu-reaper, namespace: $NS}
spec:
  schedule: "*/5 * * * *"
  concurrencyPolicy: Forbid
  successfulJobsHistoryLimit: 1
  failedJobsHistoryLimit: 2
  jobTemplate:
    spec:
      backoffLimit: 0
      template:
        spec:
          serviceAccountName: gpu-reaper
          restartPolicy: Never
          containers:
          - name: reaper
            image: $PY_IMAGE
            $secctx
            env:
            - {name: NS, value: "$NS"}
            - {name: MACHINESET, value: "$ms"}
            - {name: JOBS, value: "cascade-pilot,cascade-followup"}
            command: [python3, -c]
            args:
            - |
              import json, os, ssl, urllib.request
              sa = "/var/run/secrets/kubernetes.io/serviceaccount/"
              tok = open(sa + "token").read()
              ctx = ssl.create_default_context(cafile=sa + "ca.crt")
              ns, ms = os.environ["NS"], os.environ["MACHINESET"]
              def call(method, path, body=None):
                  req = urllib.request.Request("https://kubernetes.default.svc" + path, method=method,
                      data=json.dumps(body).encode() if body is not None else None,
                      headers={"Authorization": "Bearer " + tok,
                               "Content-Type": "application/merge-patch+json"})
                  with urllib.request.urlopen(req, context=ctx) as r:
                      return json.load(r)
              import urllib.error
              def state(name):
                  try:
                      job = call("GET", f"/apis/batch/v1/namespaces/{ns}/jobs/{name}")
                  except urllib.error.HTTPError as e:
                      if e.code == 404:
                          return "Missing"
                      raise
                  c = {x["type"]: x["status"] for x in job.get("status", {}).get("conditions", [])}
                  return "Complete" if c.get("Complete") == "True" else "Failed" if c.get("Failed") == "True" else "Running"
              # Shut down only when every pilot Job has ended (a missing Job counts as ended).
              states = {j: state(j) for j in os.environ["JOBS"].split(",")}
              if "Running" not in states.values():
                  call("PATCH", f"/apis/machine.openshift.io/v1beta1/namespaces/openshift-machine-api/machinesets/{ms}/scale",
                       {"spec": {"replicas": 0}})
                  print("pilot Jobs ended", states, "-> scaled", ms, "to 0", flush=True)
                  call("DELETE", f"/apis/batch/v1/namespaces/{ns}/cronjobs/gpu-reaper")
              else:
                  print("pilot Jobs still running", states, flush=True)
            resources: {requests: {cpu: 50m, memory: 64Mi}}
EOF
}

cmd_followup() {
  # Follow-up arms on the same tasks, run in the cluster after the main pilot Job:
  # F forced error at step 3, R reworded prompt, Q Qwen Q3_K_M GGUF (upstream vLLM).
  oc get job cascade-pilot -n "$NS" $T >/dev/null || die "start the main pilot first: $0 run"
  # The arms must use the main run's K: a different K on one side of the noise
  # correction biases the decision effect.
  local k_main
  k_main=$(oc get job cascade-pilot -n "$NS" $T \
    -o jsonpath='{.spec.template.spec.containers[0].env[?(@.name=="K_PROBE")].value}')
  if [ -n "$k_main" ]; then
    [ "$k_main" != "$K_PROBE" ] && log "using the main run's K_PROBE=$k_main (not $K_PROBE)"
    K_PROBE=$k_main
  fi
  [ -f "$PILOT_DIR/prompts/retail_wiki_reworded.md" ] || die "missing prompts/retail_wiki_reworded.md"
  oc get imagestreamtag vllm-openai:v0.23.0 -n "$NS" $T >/dev/null 2>&1 || \
    oc import-image vllm-openai:v0.23.0 --from=docker.io/vllm/vllm-openai:v0.23.0 \
      --confirm --reference-policy=local -n "$NS" $T >/dev/null
  if ! oc get job download-q3km -n "$NS" $T >/dev/null 2>&1; then
    oc apply $T -f - <<EOF
apiVersion: batch/v1
kind: Job
metadata: {name: download-q3km, namespace: $NS}
spec:
  backoffLimit: 3
  template:
    spec:
      restartPolicy: OnFailure
      nodeSelector: {node-role.kubernetes.io/gpu: ""}
      containers:
      - name: dl
        image: $PY_IMAGE
        $secctx
        env: [{name: HF_HOME, value: /models/.hf}]
        command: [bash, -c]
        args:
        - |
          set -e
          D=/models/Qwen2.5-7B-Instruct-Q3_K_M-GGUF
          pip install --quiet --disable-pip-version-check huggingface_hub
          python3 -c "from huggingface_hub import hf_hub_download as d; print(d('Qwen/Qwen2.5-7B-Instruct-GGUF', 'qwen2.5-7b-instruct-q3_k_m.gguf', local_dir='\$D'))"
          cd /models/Qwen2.5-7B-Instruct
          cp config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt "\$D"/
        resources: {requests: {cpu: 200m, memory: 1Gi}}
        volumeMounts: [{name: models, mountPath: /models}]
      volumes: [{name: models, persistentVolumeClaim: {claimName: models}}]
EOF
  fi
  log "creating the upstream vLLM runtime for GGUF"
  oc apply $T -f - <<EOF
apiVersion: serving.kserve.io/v1alpha1
kind: ServingRuntime
metadata:
  name: vllm-upstream-gguf
  namespace: $NS
  annotations: {openshift.io/display-name: vLLM v0.23.0 upstream (GGUF)}
spec:
  multiModel: false
  supportedModelFormats: [{name: vLLM, autoSelect: false}]
  containers:
  - name: kserve-container
    image: image-registry.openshift-image-registry.svc:5000/$NS/vllm-openai:v0.23.0
    command: [python3, -m, vllm.entrypoints.openai.api_server]
    args: [--port=8080, --model=/mnt/models/qwen2.5-7b-instruct-q3_k_m.gguf,
           --tokenizer=/mnt/models, --hf-config-path=/mnt/models, --enable-prefix-caching,
           --enable-auto-tool-choice, --tool-call-parser=hermes, --max-model-len=32768]
    # The upstream image expects a named user; OpenShift runs it under a random UID.
    env:
    - {name: HOME, value: /tmp}
    - {name: USER, value: vllm}
    - {name: LOGNAME, value: vllm}
    - {name: XDG_CACHE_HOME, value: /tmp/.cache}
    - {name: HF_HOME, value: /tmp/hf}
    - {name: HF_HUB_OFFLINE, value: "1"}
    - {name: VLLM_CACHE_ROOT, value: /tmp/vllm}
    - {name: TORCHINDUCTOR_CACHE_DIR, value: /tmp/inductor}
    - {name: TRITON_CACHE_DIR, value: /tmp/triton}
    ports: [{containerPort: 8080, protocol: TCP}]
EOF
  local tmp; tmp=$(mktemp -d)
  cat > "$tmp/isvc-q3.json" <<EOF
{"apiVersion": "serving.kserve.io/v1beta1", "kind": "InferenceService",
 "metadata": {"name": "qwen-q3", "namespace": "$NS",
   "annotations": {"serving.kserve.io/deploymentMode": "RawDeployment"},
   "labels": {"opendatahub.io/dashboard": "true"}},
 "spec": {"predictor": {"minReplicas": 1, "maxReplicas": 1,
   "nodeSelector": {"node-role.kubernetes.io/gpu": ""},
   "model": {"modelFormat": {"name": "vLLM"}, "runtime": "vllm-upstream-gguf",
     "storageUri": "pvc://models/Qwen2.5-7B-Instruct-Q3_K_M-GGUF",
     "args": ["--served-model-name=Qwen/Qwen2.5-7B-Instruct-Q3_K_M", "--gpu-memory-utilization=$AWQ_GPU_UTIL"],
     "resources": {"requests": {"cpu": "1", "memory": "8Gi", "nvidia.com/gpu": "1"},
                   "limits": {"cpu": "2", "memory": "12Gi", "nvidia.com/gpu": "1"}}}}}}
EOF
  # Separate ConfigMap: the main Job's code must not change while it runs.
  oc create configmap pilot-code-followup -n "$NS" --dry-run=client -o yaml \
    --from-file="$PILOT_DIR/pilot.py" --from-file="$PILOT_DIR/analysis.py" \
    --from-file="$HERE/run_followup.sh" --from-file="$HERE/k8s.py" \
    --from-file="$PILOT_DIR/prompts/retail_wiki_reworded.md" \
    --from-file="$tmp/isvc-q3.json" | oc apply $T -f -
  rm -rf "$tmp"
  oc apply $T -f - <<EOF
apiVersion: v1
kind: ServiceAccount
metadata: {name: pilot-orchestrator, namespace: $NS}
---
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata: {name: pilot-orchestrator, namespace: $NS}
rules:
- {apiGroups: [batch], resources: [jobs], resourceNames: [cascade-pilot], verbs: [get]}
- {apiGroups: [serving.kserve.io], resources: [inferenceservices], verbs: [get, create, delete]}
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata: {name: pilot-orchestrator, namespace: $NS}
roleRef: {apiGroup: rbac.authorization.k8s.io, kind: Role, name: pilot-orchestrator}
subjects: [{kind: ServiceAccount, name: pilot-orchestrator, namespace: $NS}]
EOF
  oc delete job cascade-followup -n "$NS" --ignore-not-found $T
  oc apply $T -f - <<EOF
apiVersion: batch/v1
kind: Job
metadata: {name: cascade-followup, namespace: $NS}
spec:
  backoffLimit: 2
  activeDeadlineSeconds: ${FOLLOWUP_DEADLINE_SECONDS:-50400}
  template:
    spec:
      serviceAccountName: pilot-orchestrator
      restartPolicy: Never
      # Same node as the main Job's pod if possible, so both can mount the
      # ReadWriteOnce results volume; otherwise it waits until the volume is free.
      affinity:
        podAffinity:
          preferredDuringSchedulingIgnoredDuringExecution:
          - weight: 100
            podAffinityTerm:
              labelSelector: {matchLabels: {job-name: cascade-pilot}}
              topologyKey: kubernetes.io/hostname
      containers:
      - name: followup
        image: $PY_IMAGE
        $secctx
        command: [bash, /code/run_followup.sh]
        env:
        - {name: NS, value: "$NS"}
        - {name: WORKERS, value: "$WORKERS"}
        - {name: K_PROBE, value: "$K_PROBE"}
        - {name: PYTHONUNBUFFERED, value: "1"}
        resources: {requests: {cpu: "1", memory: 2Gi}, limits: {memory: 4Gi}}
        volumeMounts:
        - {name: code, mountPath: /code}
        - {name: data, mountPath: /data}
      volumes:
      - {name: code, configMap: {name: pilot-code-followup}}
      - {name: data, persistentVolumeClaim: {claimName: pilot-data}}
EOF
  install_gpu_reaper
  log "follow-up Job created; it starts the arms when the main Job completes."
  log "Follow with: oc logs -f job/cascade-followup -n $NS"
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
    image: $PY_IMAGE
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
  # Wall-clock time of the pilot Jobs, for the paper's runtime paragraph.
  oc get jobs -n "$NS" -o json $T | python3 -c "
import json, sys
from datetime import datetime
ts = lambda s: datetime.strptime(s, '%Y-%m-%dT%H:%M:%SZ')
out = []
for j in json.load(sys.stdin)['items']:
    name, st = j['metadata']['name'], j.get('status', {})
    if name not in ('cascade-pilot', 'cascade-followup') or 'startTime' not in st:
        continue
    end = st.get('completionTime') or max((c['lastTransitionTime'] for c in st.get('conditions', [])), default=None)
    if end:
        out.append({'name': name, 'start': st['startTime'], 'end': end,
                    'hours': round((ts(end) - ts(st['startTime'])).total_seconds() / 3600, 2)})
json.dump(out, open('$dest/cluster_jobs.json', 'w'), indent=1)
print('job hours:', {j['name']: j['hours'] for j in out})"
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
  run) shift; cmd_run "$@" ;;
  status) cmd_status ;;
  collect) cmd_collect ;;
  gpu-down) cmd_gpu_down ;;
  gpu-reaper) install_gpu_reaper ;;
  followup) cmd_followup ;;
  teardown) cmd_teardown ;;
  *) sed -n '2,19p' "$0"; exit 1 ;;
esac
