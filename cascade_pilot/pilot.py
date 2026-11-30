#!/usr/bin/env python3
"""Stage-1 pilot harness for the cascade-drift paper.

Measures, on tau-bench, whether an upstream change to the agent model (here:
the same weights served at lower precision) moves task outcomes more than it
moves the agent's first decision, after subtracting run-to-run noise.

Pipeline (each step resumable; outputs go to --out):
  screen          baseline runs on candidate tasks -> selected_tasks.json
  first-messages  one fixed opening user message per task -> first_messages.json
  probe           K first-decision samples per task for sets A, B (base), P (pert)
  run             N trajectories per task for sets A, B (base), P (pert)
  analyze         noise-corrected E_out, delta_1, CAF, branching -> results.json

Models are reached through any OpenAI-compatible endpoint (vLLM, Ollama, ...).
The user simulator is always the *base* model at fixed settings, so only the
agent model differs between conditions. Use --mock to exercise the whole
pipeline without tau-bench or a model server.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis  # noqa: E402

RESPOND = "respond"
# Task ids at or above this offset are train-split tasks: id 1000 + j is train task j.
# Keeping ids numeric lets test- and train-split tasks share one set of output files.
TRAIN_OFFSET = 1000
# Resend a request that times out or hits a server error (same request, so results
# are unaffected). litellm also resends context-overflow errors; they fail again and
# still surface as ContextWindowExceededError, so they still count as failures.
NUM_RETRIES = 3
_lock = threading.Lock()


# ═════════════════════════════════════════════════════════════════════════
# I/O helpers
# ═════════════════════════════════════════════════════════════════════════
def append_jsonl(path, rec):
    with _lock, open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def done_keys(path, fields):
    return {tuple(r[k] for k in fields) for r in analysis.load_jsonl(path) if not r.get("error")}


def parse_tasks(spec, tasks_file=None):
    if tasks_file:
        return json.loads(Path(tasks_file).read_text())
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def action_key(name, kwargs):
    if name == RESPOND:
        return RESPOND
    return name + json.dumps(kwargs, sort_keys=True, separators=(",", ":"))


# ═════════════════════════════════════════════════════════════════════════
# Real backend: tau-bench + OpenAI-compatible servers via litellm
# ═════════════════════════════════════════════════════════════════════════
class TauBackend:
    def __init__(self, a):
        import litellm  # noqa: F401
        from functools import partial
        import tau_bench.envs.user as user_mod

        self.a = a
        self.litellm = litellm
        # Route the tau-bench user simulator to the base model at fixed settings.
        user_mod.completion = partial(
            litellm.completion, api_base=a.user_base_url, api_key=a.api_key,
            temperature=a.user_temp, num_retries=NUM_RETRIES)
        self.local = threading.local()
        self.models = {
            "base": (a.base_url, a.base_model),
            "pert": (a.pert_base_url or a.base_url, a.pert_model),
            "forced": (a.base_url, a.base_model),
            "reworded": (a.base_url, a.base_model),
            "q3": (getattr(a, "q3_base_url", None) or a.base_url, getattr(a, "q3_model", None)),
        }
        rw = getattr(a, "reworded_wiki", None)
        self.reworded = Path(rw).read_text() if rw else None

    def split_index(self, task_id):
        """Task ids >= TRAIN_OFFSET are train-split tasks (id - TRAIN_OFFSET);
        smaller ids index --split (test by default)."""
        if task_id >= TRAIN_OFFSET:
            return "train", task_id - TRAIN_OFFSET
        return self.a.split, task_id

    def env(self, split=None):
        split = split or self.a.split
        envs = self.local.__dict__.setdefault("envs", {})
        if split not in envs:
            from tau_bench.envs import get_env
            envs[split] = get_env(
                self.a.env, user_strategy="llm", user_model=self.a.user_model,
                task_split=split, user_provider="openai", task_index=0)
        return envs[split]

    def agent_call(self, config, messages, tools):
        url, model = self.models[config]
        res = self.litellm.completion(
            model=model, messages=messages, tools=tools, api_base=url,
            api_key=self.a.api_key, custom_llm_provider="openai",
            temperature=self.a.agent_temp, num_retries=NUM_RETRIES)
        return res.choices[0].message.model_dump()

    @staticmethod
    def to_action(msg):
        calls = msg.get("tool_calls") or []
        if calls and calls[0].get("function"):
            fn = calls[0]["function"]
            try:
                kwargs = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                kwargs = {"__unparsed__": fn.get("arguments")}
            return fn["name"], kwargs
        return RESPOND, {"content": msg.get("content") or ""}

    def first_message(self, task_id):
        split, i = self.split_index(task_id)
        return self.env(split).reset(task_index=i).observation

    def _reset_with(self, env, index, first_msg):
        # Equivalent to Env.reset() but with a fixed opening user message, so
        # every run of a task starts from the identical state.
        env.task_index = index
        env.data = env.data_load_func()
        env.task = env.tasks[index]
        env.actions = []
        env.user.messages = [
            {"role": "system", "content": env.user.build_system_prompt(instruction=env.task.instruction)},
            {"role": "user", "content": "Hi! How can I help you today?"},
            {"role": "assistant", "content": first_msg},
        ]

    def system_prompt(self, config, env):
        if config == "reworded":
            if not self.reworded:
                sys.exit("arm R needs --reworded-wiki")
            return self.reworded
        return env.wiki

    def probe(self, config, task_id, first_msg):
        env = self.env(self.split_index(task_id)[0])
        messages = [{"role": "system", "content": self.system_prompt(config, env)},
                    {"role": "user", "content": first_msg}]
        return action_key(*self.to_action(self.agent_call(config, messages, env.tools_info)))

    def trajectory(self, config, task_id, first_msg):
        from tau_bench.types import Action
        split, index = self.split_index(task_id)
        env = self.env(split)
        self._reset_with(env, index, first_msg)
        messages = [{"role": "system", "content": self.system_prompt(config, env)},
                    {"role": "user", "content": first_msg}]
        keys, reward = [], 0.0
        self.local.stop = None
        for step in range(1, self.a.max_steps + 1):
            try:
                if config == "forced" and step == self.a.forced_step:
                    name, kwargs = FORCED_ACTION
                    msg = {"role": "assistant", "content": None, "tool_calls": [{
                        "id": f"forced-{step}", "type": "function",
                        "function": {"name": name, "arguments": json.dumps(kwargs)}}]}
                else:
                    msg = self.agent_call(config, messages, env.tools_info)
                    name, kwargs = self.to_action(msg)
                keys.append(action_key(name, kwargs))
                resp = env.step(Action(name=name, kwargs=kwargs))
            except self.litellm.ContextWindowExceededError:
                # The conversation outgrew the model's context: the task did not
                # finish, so it counts as a failure, like running out of steps.
                # Dropping it instead would remove failures only.
                self.local.stop = "context_window"
                return 0.0, keys, messages
            reward = resp.reward
            if name != RESPOND:
                msg["tool_calls"] = msg["tool_calls"][:1]
                messages += [msg, {"role": "tool", "tool_call_id": msg["tool_calls"][0]["id"],
                                   "name": name, "content": resp.observation}]
            else:
                messages += [msg, {"role": "user", "content": resp.observation}]
            if resp.done:
                break
        return reward, keys, messages

    def last_stop(self):
        """Why the calling thread's last trajectory ended early, or None."""
        return getattr(self.local, "stop", None)


# ═════════════════════════════════════════════════════════════════════════
# Mock backend: toy multi-step tasks, for testing the pipeline end to end
# ═════════════════════════════════════════════════════════════════════════
class MockBackend:
    """Each task is a fixed sequence of tool calls. At each step the agent picks
    the correct call with probability q (base) or q - shift (pert); a wrong call
    is recovered from with probability `recover`. Success = reaching the end."""

    def __init__(self, a, q=0.92, shift=0.03, recover=0.3):
        self.a, self.q, self.shift, self.recover = a, q, shift, recover

    def _plan(self, task_id):
        r = random.Random(task_id)
        return [f"tool{r.randrange(5)}" for _ in range(r.randint(3, 10))]

    def first_message(self, task_id):
        return f"mock opening message for task {task_id}"

    def _step(self, config, correct):
        p = self.q - (self.shift if config in ("pert", "reworded", "q3") else 0.0)
        if random.random() < p:
            return correct, True
        return f"wrong{random.randrange(3)}", False

    def probe(self, config, task_id, first_msg):
        return self._step(config, self._plan(task_id)[0])[0]

    def trajectory(self, config, task_id, first_msg):
        plan, keys, i, off = self._plan(task_id), [], 0, False
        while i < len(plan) and len(keys) < self.a.max_steps:
            if config == "forced" and len(keys) + 1 == self.a.forced_step:
                keys.append(FORCED_ACTION[0])
                off = True
                break
            k, ok = self._step(config, plan[i])
            keys.append(k)
            if ok:
                i += 1
            elif random.random() > self.recover:
                off = True
                break
        reward = 1.0 if (i == len(plan) and not off) else 0.0
        return reward, keys, None


# ═════════════════════════════════════════════════════════════════════════
# Pipeline steps
# ═════════════════════════════════════════════════════════════════════════
SETS = [("A", "base"), ("B", "base"), ("P", "pert")]
# Extra perturbed sets, each compared with the same A-vs-B null (--arms F,R,Q):
#   F  forced error: base model, but the agent's --forced-step-th action is replaced
#      by transfer_to_human_agents (ends the episode); step 1 is untouched
#   R  reworded prompt: base model with the --reworded-wiki system prompt
#   Q  harsher compression: the model at --q3-base-url / --q3-model
ARMS = {"F": "forced", "R": "reworded", "Q": "q3"}
FORCED_ACTION = ("transfer_to_human_agents",
                 {"summary": "Transferring the customer to a human agent."})


def all_sets(a):
    arms = [x for x in (a.arms or "").split(",") if x]
    unknown = set(arms) - set(ARMS)
    if unknown:
        sys.exit(f"unknown --arms {sorted(unknown)}; choose from {sorted(ARMS)}")
    return SETS + [(x, ARMS[x]) for x in arms]


def with_stop(be, rec):
    """Tag a trajectory record that ended early (e.g. context overflow)."""
    stop = be.last_stop() if hasattr(be, "last_stop") else None
    if stop:
        rec["stop"] = stop
    return rec


def _pool(a, jobs, fn):
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(fn, *j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            f.result()
            if i % 25 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)}", flush=True)


def cmd_screen(a, be, out):
    path = out / "screen.jsonl"
    have = done_keys(path, ("task_id", "run"))
    tasks = parse_tasks(a.tasks, a.tasks_file)
    first = load_first(out, be, tasks, a)

    def job(t, r):
        try:
            rew, keys, _ = be.trajectory("base", t, first[str(t)])
            append_jsonl(path, with_stop(be, {"task_id": t, "run": r, "reward": rew, "actions": keys}))
        except Exception as e:  # keep going; failures are recorded
            append_jsonl(path, {"task_id": t, "run": r, "error": repr(e)})

    _pool(a, [(t, r) for t in tasks for r in range(a.screen_runs) if (t, r) not in have], job)
    rates = {}
    for rec in analysis.load_jsonl(path):
        if not rec.get("error"):
            rates.setdefault(rec["task_id"], []).append(analysis.success(rec["reward"]))
    sel = sorted(t for t, v in rates.items() if a.lo <= sum(v) / len(v) <= a.hi)
    (out / "selected_tasks.json").write_text(json.dumps(sel))
    print(f"selected {len(sel)} tasks with baseline success in [{a.lo}, {a.hi}]: {sel}")


def load_first(out, be, tasks, a):
    path = out / "first_messages.json"
    first = json.loads(path.read_text()) if path.exists() else {}
    missing = [t for t in tasks if str(t) not in first]
    for t in missing:
        first[str(t)] = be.first_message(t)
    if missing:
        path.write_text(json.dumps(first, indent=1))
    return first


def cmd_first(a, be, out):
    first = load_first(out, be, parse_tasks(a.tasks, a.tasks_file), a)
    print(f"{len(first)} opening messages in first_messages.json")


def cmd_probe(a, be, out):
    path = out / "probes.jsonl"
    have = done_keys(path, ("task_id", "set", "sample"))
    tasks = parse_tasks(a.tasks, a.tasks_file)
    first = load_first(out, be, tasks, a)

    def job(t, s, cfg, k):
        try:
            key = be.probe(cfg, t, first[str(t)])
            append_jsonl(path, {"task_id": t, "config": cfg, "set": s, "sample": k, "action_key": key})
        except Exception as e:
            append_jsonl(path, {"task_id": t, "config": cfg, "set": s, "sample": k, "error": repr(e)})

    jobs = [(t, s, c, k) for t in tasks for s, c in all_sets(a) for k in range(a.k_probe)
            if (t, s, k) not in have]
    print(f"probe: {len(jobs)} single calls")
    _pool(a, jobs, job)


def cmd_run(a, be, out):
    path = out / "trajectories.jsonl"
    full = out / "full"
    full.mkdir(exist_ok=True)
    have = done_keys(path, ("task_id", "set", "run"))
    tasks = parse_tasks(a.tasks, a.tasks_file)
    first = load_first(out, be, tasks, a)

    def job(t, s, cfg, r):
        try:
            rew, keys, msgs = be.trajectory(cfg, t, first[str(t)])
            append_jsonl(path, with_stop(be, {"task_id": t, "config": cfg, "set": s, "run": r,
                                              "reward": rew, "actions": keys}))
            if msgs is not None:
                (full / f"t{t}_{s}_{r}.json").write_text(json.dumps(msgs))
        except Exception as e:
            append_jsonl(path, {"task_id": t, "config": cfg, "set": s, "run": r, "error": repr(e)})

    jobs = [(t, s, c, r) for t in tasks for s, c in all_sets(a) for r in range(a.n_runs)
            if (t, s, r) not in have]
    print(f"run: {len(jobs)} trajectories")
    _pool(a, jobs, job)


def cmd_analyze(a, be, out):
    res = analysis.analyze(out, n_boot=a.n_boot, seed=a.seed)
    s = res["summary"]
    fmt = lambda x: "nan" if x != x else f"{x:.3f}"  # noqa: E731
    print(json.dumps({k: (fmt(v) if isinstance(v, float) else v) for k, v in s.items()
                      if not isinstance(v, tuple)}, indent=1))
    print("E_out CI", tuple(map(fmt, s["E_out_ci"])), " delta_1 CI", tuple(map(fmt, s["delta_1_ci"])),
          " CAF CI", tuple(map(fmt, s["CAF_ci"])))
    write_figure(res, out)


def write_figure(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    br = res["branching"]
    fig, ax = plt.subplots(figsize=(3.4, 2.3), dpi=300)
    ks = range(1, len(br["null"]["branch_curve"]) + 1)
    ax.plot(ks, br["null"]["branch_curve"], "--", color="#555", lw=1.1, label="null (A vs. B)")
    ax.plot(ks, br["drift"]["branch_curve"], "-", color="#111", lw=1.2, label="drift (A vs. P)")
    ax.set_xlabel("Step"); ax.set_ylabel("P(branched by step)")
    ax.set_ylim(0, 1.02); ax.legend(frameon=False, fontsize=7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(pad=0.2)
    fig.savefig(out / "branching.png")
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["screen", "first-messages", "probe", "run", "analyze", "all"])
    p.add_argument("--out", default="pilot_out")
    p.add_argument("--mock", action="store_true", help="toy backend; no tau-bench or server")
    p.add_argument("--env", default="retail", choices=["retail", "airline"])
    p.add_argument("--split", default="test")
    p.add_argument("--tasks", default="0-9", help="e.g. 0-29 or 1,4,7")
    p.add_argument("--tasks-file", help="JSON list, e.g. selected_tasks.json from screen")
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--pert-base-url", help="defaults to --base-url")
    p.add_argument("--user-base-url", default=None, help="defaults to --base-url")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--pert-model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    p.add_argument("--user-model", default=None, help="defaults to --base-model")
    p.add_argument("--api-key", default="EMPTY")
    p.add_argument("--agent-temp", type=float, default=0.7)
    p.add_argument("--user-temp", type=float, default=0.7)
    p.add_argument("--max-steps", type=int, default=30)
    p.add_argument("--screen-runs", type=int, default=4)
    p.add_argument("--lo", type=float, default=0.25)
    p.add_argument("--hi", type=float, default=0.75)
    p.add_argument("--n-runs", type=int, default=10, help="N per set (baseline gets 2N)")
    p.add_argument("--k-probe", type=int, default=50)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arms", default="", help="extra perturbed sets, e.g. F,R,Q (see ARMS)")
    p.add_argument("--forced-step", type=int, default=3, help="arm F: step that is forced")
    p.add_argument("--reworded-wiki", help="arm R: file with the reworded system prompt")
    p.add_argument("--q3-base-url", help="arm Q: endpoint of the compressed model")
    p.add_argument("--q3-model", help="arm Q: served model name")
    a = p.parse_args(argv)
    a.user_base_url = a.user_base_url or a.base_url
    a.user_model = a.user_model or a.base_model
    random.seed(a.seed)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    be = MockBackend(a) if a.mock else TauBackend(a)
    steps = {"screen": cmd_screen, "first-messages": cmd_first, "probe": cmd_probe,
             "run": cmd_run, "analyze": cmd_analyze}
    if a.command == "all":
        for name in ("first-messages", "probe", "run", "analyze"):
            print(f"== {name}")
            steps[name](a, be, out)
    else:
        steps[a.command](a, be, out)


if __name__ == "__main__":
    main()
