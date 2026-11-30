# Cascade-drift pilot (paper Section VII)

Compares Qwen2.5-7B-Instruct at 16-bit (`c`) and 4-bit AWQ (`c′`) on τ-bench.
It measures the noise-corrected outcome effect `E_out`, the first-decision
effect `δ₁`, `CAF = E_out / δ₁`, and branching curves. The paper's pilot table
and Fig. 2 are filled from `cascade_pilot/pilot_out/`, which holds the results
reported in the paper. The paper generator is kept with the manuscript, not in
this repository.

## 0. Check the pipeline without a GPU (about 1 minute)

```bash
python3 cascade_pilot/test_analysis.py            # 8 tests, includes mock end-to-end runs
python3 cascade_pilot/pilot.py all --mock --out /tmp/mock_out --tasks 0-5
```

Never point `--out` at `cascade_pilot/pilot_out` with `--mock`. If you do, the paper
generator refuses to build, so mock numbers cannot reach the paper.

## 1. Environment

```bash
python3 -m venv .venv-pilot && source .venv-pilot/bin/activate
pip install "litellm>=1.41" matplotlib numpy
pip install git+https://github.com/sierra-research/tau-bench   # or clone and pip install -e .
```

## 2. Serve the two models (one 40 GB or 80 GB GPU, e.g., a rented A100; with 24 GB, use two GPUs or lower the utilization values)

```bash
# 16-bit base model: used by the agent in sets A and B, and by the user simulator
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser hermes --gpu-memory-utilization 0.55
# 4-bit AWQ release of the same weights: used by the agent in set P
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --port 8001 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser hermes --gpu-memory-utilization 0.35
```

Prefix caching matters here: the τ-bench system prompt is several thousand tokens long.
A local Mac with Ollama works for a small smoke test, using the OpenAI endpoint
`http://localhost:11434/v1` and tags such as `qwen2.5:7b-instruct-fp16` and
`qwen2.5:7b-instruct-q4_K_M`. It is too slow for the full pilot. Note that those two
tags are GGUF Q4 rather than AWQ, so they are a different quantization method.

To run sections 2 and 3 on an OpenShift AI cluster from one script, see section 4.

## 3. Run

```bash
# an array, so this works in both bash and zsh (zsh does not word-split "$COMMON")
COMMON=(--out cascade_pilot/pilot_out --env retail
  --base-url http://localhost:8000/v1 --pert-base-url http://localhost:8001/v1
  --base-model Qwen/Qwen2.5-7B-Instruct --pert-model Qwen/Qwen2.5-7B-Instruct-AWQ)

# a) screen 40 candidate tasks: 4 baseline runs each; keeps tasks with success in [0.25, 0.75]
python3 cascade_pilot/pilot.py screen "${COMMON[@]}" --tasks 0-39
# b) probes and trajectories on the selected tasks
#    (10 tasks x 50 x 3 = 1,500 calls; 10 x 30 = 300 trajectories)
python3 cascade_pilot/pilot.py probe "${COMMON[@]}" --tasks-file cascade_pilot/pilot_out/selected_tasks.json
python3 cascade_pilot/pilot.py run   "${COMMON[@]}" --tasks-file cascade_pilot/pilot_out/selected_tasks.json
# c) analysis -> results.json, branching.png
python3 cascade_pilot/pilot.py analyze --out cascade_pilot/pilot_out
```

Every step can be resumed: rerunning it skips the records already written, and failed
calls are logged and retried on the next run.

**Task selection.** Pick a target number of tasks. Screen blocks of tasks in a fixed
order until the target is reached: retail test tasks 0–39, 40–79 and 80–114 (the whole
test split), then train-split tasks. Train task *j* has id `1000 + j` (for example
`--tasks 1000-1039`), so test and train tasks share one set of output files. Keep every
qualifier from the earlier blocks, and fill the rest at random from the last block.
With a single block, this means trimming `selected_tasks.json` at random. Do this before steps b and c, because `analyze`
uses every task found in `probes.jsonl` and `trajectories.jsonl`. Report the rule and
the blocks you screened. The OpenShift script (section 4) applies this rule
automatically and writes it to `trim_note.txt`.

## 4. Alternative: run everything on OpenShift AI (one script)

`cascade_pilot/openshift/pilot_openshift.sh` does sections 2 and 3 on an OpenShift
cluster. You need `oc` logged in as cluster-admin, and an installer-provisioned
cluster (it copies a worker MachineSet to add the GPU node; it was tested on AWS).

```bash
cd cascade_pilot/openshift
./pilot_openshift.sh setup     # GPU node, NFD, GPU Operator, OpenShift AI, models, both vLLM servers
./pilot_openshift.sh run --auto-gpu-down  # screen, select, probe, run, analyze (a Kubernetes Job)
./pilot_openshift.sh followup  # optional: arms F, R, Q (below), run in the cluster after the main Job
./pilot_openshift.sh collect   # copy results to cascade_pilot/pilot_out (backs up an older copy)
./pilot_openshift.sh gpu-down  # stop GPU billing; `setup` brings the node back
./pilot_openshift.sh teardown  # delete the project, data and GPU MachineSet (asks first)
```

What `setup` creates:

- A GPU MachineSet (`GPU_INSTANCE_TYPE`, default `g6e.xlarge` with one 48 GB L40S).
- NFD, the NVIDIA GPU Operator, and OpenShift AI (`RHOAI_CHANNEL`, default `stable-3.x`)
  with only the dashboard and KServe enabled.
- GPU time-slicing set to 2, so both model servers share the one GPU, as in section 2.
- Project `cascade-pilot` with a `models` volume (downloaded from Hugging Face) and a
  `pilot-data` volume for results.
- Two KServe InferenceServices, `qwen-base` and `qwen-awq`. They use OpenShift AI's vLLM
  CUDA image with the flags from section 2, plus `--max-model-len 32768`.

Every subcommand can be rerun. `run` resumes from the data on the volume, and
`status` shows progress. Settings are environment variables at the top of the script:
`WORKERS`, `K_PROBE` (first-decision samples per set, default 50), `TARGET_TASKS`,
`SCREEN_BLOCKS` (blocks screened in order), `BASE_GPU_UTIL`, and `AWQ_GPU_UTIL`. The
paper's final pilot used `TARGET_TASKS=40 K_PROBE=100`. The in-cluster steps are in
`openshift/run_pilot.sh`.

**Follow-up arms.** `followup` adds three perturbed sets on the same tasks, each compared
with the same A-vs-B null. Each gets its own entry under `arms` in `results.json`.

- **F, forced error (positive control for latent amplification).** This uses the 16-bit
  model, but the agent's 3rd action is replaced by `transfer_to_human_agents`, which ends
  the episode. Step 1 is untouched, so `δ₁` should be about 0 while outcomes drop.
- **R, reworded prompt (a second change).** This uses the 16-bit model with
  `prompts/retail_wiki_reworded.md`. That file keeps the original policy's sections,
  bullets, and every quoted value and number, and rewords the rest (38% word overlap).
- **Q, harsher compression (positive control for amplification).** This uses Qwen's
  official `qwen2.5-7b-instruct-q3_k_m.gguf`, which is mostly 3-bit (3.6 GB vs. 5.2 GB
  for AWQ). Red Hat's vLLM build serves nothing below 4 bits, and upstream vLLM dropped
  GGUF after v0.23.0, so this arm runs on upstream `vllm/vllm-openai:v0.23.0` with the
  same tool parser. It is the one arm on a different vLLM build; report that.

The follow-up Job waits for the main Job, runs F and R, then deletes the AWQ server and
starts the Q3 server in its place. It runs under a service account that can only read
the main Job and create or delete InferenceServices. `setup` restores the AWQ server
afterwards.

**Your computer can sleep.** After `setup`, the pilot runs entirely in the cluster.
`run --auto-gpu-down` (and `followup`) install a small CronJob, `gpu-reaper`. Every
5 minutes it checks the pilot Jobs, and when all of them have completed or failed it
scales the GPU MachineSet to 0 and deletes itself. Its permissions cover only those
Jobs, itself, and the GPU MachineSet. Each Job also has a deadline (8 h main, 14 h
follow-up), so a stuck Job still ends and the GPU still shuts down. Pods use a copy of
the Python image cached in the cluster registry, so a Red Hat registry outage does
not stall a run. The results stay on the `pilot-data` volume until you run `collect`.
`setup` itself runs from your computer and takes about 20 minutes; on a Mac, run it under
`caffeinate -i` so the Mac does not idle-sleep. Use `run --wait` instead if you want the
command to block until the Job ends.

Two cluster details the script handles for you:

- OpenShift AI creates headless predictor Services, so the endpoints are
  `http://qwen-base-predictor:8080/v1` and `http://qwen-awq-predictor:8080/v1`.
  Port 80 does not reach vLLM.
- The two servers are started one after the other, so they do not compete for GPU
  memory while starting up.

## Design notes (keep these consistent with the paper)

- **Identical start state.** Each task gets one opening user message, generated once and
  stored in `first_messages.json`. Every probe and every trajectory starts from it, so `δ₁`
  is exactly the step-1 divergence in the branching model.
- **User simulator.** It always runs on the 16-bit model at `--user-temp`. Only the agent
  model differs between conditions, and the simulator's randomness ends up in the null
  comparison.
- **Sets.** A and B are both baseline (`c`). The null comparison is A vs. B, and the drift
  comparison is A vs. P (`c′`).
- **Screening runs** are written to `screen.jsonl` and are never used in the estimates.
- **The κ proxy** in `results.json` comes from *uncoupled* run pairs, so it overstates
  the coupled κ in the paper. Treat it as descriptive only.
- **Branch points.** `full/` stores each trajectory's messages, for annotating branch
  points by mechanism.
- **Extra arms share the null.** Arms F, R, and Q are each compared with the same A and
  B baseline sets. `analysis.py` resamples only the sets in each comparison, so adding
  arms leaves the main A-vs-P result unchanged (`test_analysis.py` checks this).
- **Task ids.** Ids below 1000 are retail test tasks; `1000 + j` is retail train task `j`.
- **Context overflow counts as failure.** If a conversation grows past the model's
  context window (32,768 tokens for Qwen2.5), the trajectory stops with reward 0 and the
  actions taken so far. The record gets `"stop": "context_window"`. This works the same
  way as running out of `--max-steps`. Treating it as an error instead would drop failures
  only and inflate success. Report how many trajectories hit this limit.
- **Reaching into τ-bench internals.** `TauBackend._reset_with` copies `Env.reset()` but
  inserts the stored opening message. It relies on `LLMUserSimulationEnv.messages` and
  `build_system_prompt`. Re-check it if you upgrade τ-bench.
