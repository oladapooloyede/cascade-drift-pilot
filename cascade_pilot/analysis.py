"""Estimators for the cascade-drift pilot (paper Section III).

All effects are noise-corrected: each drift comparison (baseline set A vs.
perturbed) has the matching null comparison (baseline set A vs. baseline set B)
subtracted.

Inputs (JSONL, one record per line):
  trajectories.jsonl  {task_id, config: "base"|"pert", set: "A"|"B"|"P",
                       run, reward, actions: [action_key, ...]}
  probes.jsonl        {task_id, config, set: "A"|"B"|"P", sample, action_key}
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def load_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    with p.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def success(reward, eps=1e-6):
    return 1.0 if reward is not None and reward >= 1 - eps else 0.0


def tv_distance(xs, ys):
    """Total variation distance between two empirical distributions."""
    if not xs or not ys:
        return float("nan")
    cx, cy = Counter(xs), Counter(ys)
    nx, ny = len(xs), len(ys)
    return 0.5 * sum(abs(cx[k] / nx - cy[k] / ny) for k in set(cx) | set(cy))


def first_branch(a, b):
    """Index (1-based) of the first differing action; None if identical."""
    for i, (x, y) in enumerate(zip(a, b), 1):
        if x != y:
            return i
    if len(a) != len(b):
        return min(len(a), len(b)) + 1
    return None


# ── grouping ─────────────────────────────────────────────────────────────
def group_trajectories(trajs):
    """task -> set -> list of (success, actions)."""
    g = defaultdict(lambda: defaultdict(list))
    for t in trajs:
        if t.get("error"):
            continue
        g[t["task_id"]][t["set"]].append((success(t["reward"]), t["actions"]))
    return g


def group_probes(probes):
    g = defaultdict(lambda: defaultdict(list))
    for p in probes:
        if p.get("error"):
            continue
        g[p["task_id"]][p["set"]].append(p["action_key"])
    return g


# ── per-task effects ─────────────────────────────────────────────────────
def task_outcome_effect(sets, pert="P"):
    """|p_P - p_A| - |p_A - p_B| for one task (Eq. 3 summand)."""
    A, B, P = (sets.get(k, []) for k in ("A", "B", pert))
    if not (A and B and P):
        return None
    pa, pb, pp = (mean(s for s, _ in x) for x in (A, B, P))
    return abs(pp - pa) - abs(pa - pb)


def task_decision_effect(sets, pert="P"):
    """TV(pi_P, pi_A) - TV(pi_A, pi_B) for one task's first decision."""
    A, B, P = (sets.get(k, []) for k in ("A", "B", pert))
    if not (A and B and P):
        return None
    return tv_distance(P, A) - tv_distance(A, B)


def _resample(xs, rng):
    return [xs[rng.randrange(len(xs))] for _ in xs] if xs else xs


def _effects(traj_g, probe_g, tasks, pert="P"):
    eo = [task_outcome_effect(traj_g[t], pert) for t in tasks]
    dd = [task_decision_effect(probe_g[t], pert) for t in tasks]
    eo = [x for x in eo if x is not None]
    dd = [x for x in dd if x is not None and not math.isnan(x)]
    return (mean(eo) if eo else float("nan"), mean(dd) if dd else float("nan"))


def _pooled(traj_g, tasks, pert="P"):
    """Robustness check on the outcome side: success rates are averaged over tasks
    first, then compared. Per-task |p_P - p_A| - |p_A - p_B| with few runs per set is
    dominated by noise in each absolute difference, which shrinks a real effect toward
    zero; averaging over tasks before taking absolute values avoids most of that.
    Returns (signed success drop S_A - S_P, pooled E_out |S_P - S_A| - |S_A - S_B|)."""
    rates = {k: [] for k in ("A", "B", pert)}
    for t in tasks:
        sets = traj_g[t]
        if not all(sets.get(k) for k in rates):
            continue
        for k in rates:
            rates[k].append(mean(s for s, _ in sets[k]))
    if not rates["A"]:
        return float("nan"), float("nan")
    sa, sb, sp = (mean(rates[k]) for k in ("A", "B", pert))
    return sa - sp, abs(sp - sa) - abs(sa - sb)


def bootstrap(traj_g, probe_g, n_boot=2000, seed=0, hierarchical=True, pert="P"):
    """Bootstrap E_out, delta_1, and CAF over tasks (and runs within tasks)."""
    rng = random.Random(seed)
    tasks = sorted(t for t in set(traj_g) & set(probe_g)
                   if pert in traj_g[t] and pert in probe_g[t])
    e_hat, d_hat = _effects(traj_g, probe_g, tasks, pert)
    used = ("A", "B", pert)
    samples, pooled = [], []
    for _ in range(n_boot):
        bt = _resample(tasks, rng)
        tg, pg = {}, {}
        for i, t in enumerate(bt):
            key = (t, i)
            if hierarchical:
                # Only the sets in this comparison: resampling other sets would use
                # random draws and change the result when extra arms are present.
                tg[key] = {s: _resample(v, rng) for s, v in traj_g[t].items() if s in used}
                pg[key] = {s: _resample(v, rng) for s, v in probe_g[t].items() if s in used}
            else:
                tg[key], pg[key] = traj_g[t], probe_g[t]
        samples.append(_effects(tg, pg, list(tg), pert))
        pooled.append(_pooled(tg, list(tg), pert))   # same resample, no extra random draws
    drop, p_eout = _pooled(traj_g, tasks, pert)
    return {"tasks": tasks, "E_out": e_hat, "delta_1": d_hat, "samples": samples,
            "pooled": pooled, "drop": drop, "pooled_E_out": p_eout}


def ci(xs, alpha=0.05):
    xs = sorted(x for x in xs if not math.isnan(x))
    if not xs:
        return (float("nan"), float("nan"))
    lo = xs[int(math.floor(alpha / 2 * (len(xs) - 1)))]
    hi = xs[int(math.ceil((1 - alpha / 2) * (len(xs) - 1)))]
    return (lo, hi)


def summarize(boot):
    es = [s[0] for s in boot["samples"]]
    ds = [s[1] for s in boot["samples"]]
    cafs = [e / d for e, d in boot["samples"] if d > 0]
    e_ci, d_ci = ci(es), ci(ds)
    e_sig = e_ci[0] > 0
    d_sig = d_ci[0] > 0
    caf = boot["E_out"] / boot["delta_1"] if boot["delta_1"] > 0 else float("nan")
    return {
        "n_tasks": len(boot["tasks"]),
        "E_out": boot["E_out"], "E_out_ci": e_ci, "E_out_distinguishable": e_sig,
        "delta_1": boot["delta_1"], "delta_1_ci": d_ci, "delta_1_distinguishable": d_sig,
        "CAF": caf if d_sig else float("nan"),
        "CAF_ci": ci(cafs) if d_sig else (float("nan"), float("nan")),
        # Latent amplification: outcome moves, first decision does not (H4).
        "latent_amplification": bool(e_sig and not d_sig),
        **_pooled_summary(boot, d_sig),
    }


def _pooled_summary(boot, d_sig):
    """Robustness check (see _pooled): signed drop, pooled E_out, pooled CAF and
    delta_1 - pooled E_out, from the same bootstrap resamples."""
    if "pooled" not in boot:
        return {}
    drops = [p[0] for p in boot["pooled"]]
    peo = [p[1] for p in boot["pooled"]]
    ds = [s[1] for s in boot["samples"]]
    d = boot["delta_1"]
    out = {"success_drop": boot["drop"], "success_drop_ci": ci(drops),
           "pooled_E_out": boot["pooled_E_out"], "pooled_E_out_ci": ci(peo),
           "pooled_E_out_distinguishable": ci(peo)[0] > 0,
           "delta1_minus_pooled_E_out": d - boot["pooled_E_out"],
           "delta1_minus_pooled_E_out_ci": ci([dd - e for dd, e in zip(ds, peo)])}
    out["pooled_CAF"] = boot["pooled_E_out"] / d if d_sig and d > 0 else float("nan")
    out["pooled_CAF_ci"] = (ci([e / dd for e, dd in zip(peo, ds) if dd > 0]) if d_sig
                            else (float("nan"), float("nan")))
    return out


# ── drifted-task labels (Section VI-F ground truth) ──────────────────────
def drifted_tasks(traj_g, n_perm=2000, q=0.95, seed=0, pert="P"):
    """Label a task drifted if |p_P - p_A| exceeds the q-quantile of a
    permutation null built from the pooled baseline runs."""
    rng = random.Random(seed)
    out = {}
    for t, sets in traj_g.items():
        A, B, P = (sets.get(k, []) for k in ("A", "B", pert))
        if not (A and B and P):
            continue
        pooled = [s for s, _ in A + B]
        nA, nP = len(A), len(P)
        null = []
        for _ in range(n_perm):
            rng.shuffle(pooled)
            null.append(abs(mean(pooled[:nA]) - mean(pooled[nA:nA + nP])))
        thr = sorted(null)[int(q * (n_perm - 1))]
        obs = abs(mean(s for s, _ in P) - mean(s for s, _ in A))
        out[t] = {"observed": obs, "threshold": thr, "drifted": obs > thr}
    return out


# ── branching (H2) and empirical kappa ───────────────────────────────────
def branching(traj_g, max_step=30, pert="P"):
    """Pairwise first-branch statistics for null (A vs B) and drift (A vs pert)."""
    res = {}
    for label, (s1, s2) in {"null": ("A", "B"), "drift": ("A", pert)}.items():
        firsts, diff_outcome_given_branch = [], []
        for sets in traj_g.values():
            for sa, aa in sets.get(s1, []):
                for sb, ab in sets.get(s2, []):
                    fb = first_branch(aa, ab)
                    firsts.append(fb)
                    if fb is not None:
                        diff_outcome_given_branch.append(float(sa != sb))
        n = len(firsts)
        curve = [sum(1 for f in firsts if f is not None and f <= k) / n if n else float("nan")
                 for k in range(1, max_step + 1)]
        res[label] = {
            "pairs": n,
            "branch_curve": curve,
            # Uncoupled proxy for kappa: P(outcomes differ | trajectories branched).
            "kappa_proxy": mean(diff_outcome_given_branch) if diff_outcome_given_branch else float("nan"),
        }
    res["excess_branch_curve"] = [d - n for d, n in zip(res["drift"]["branch_curve"],
                                                        res["null"]["branch_curve"])]
    return res


def mean_length(traj_g, sets_used=("A", "B", "P")):
    # Only the given sets, so extra arms (e.g. short forced-error runs) do not
    # change the main comparison's trajectory length.
    lens = [len(a) for sets in traj_g.values() for k, v in sets.items() if k in sets_used
            for _, a in v]
    return mean(lens) if lens else float("nan")


def analyze_arm(traj_g, probe_g, arm, n_boot=2000, seed=0):
    """Summary for an extra perturbed set (e.g. a positive control) against the
    same A-vs-B null as the main comparison."""
    boot = bootstrap(traj_g, probe_g, n_boot=n_boot, seed=seed, pert=arm)
    summ = summarize(boot)
    diffs = [d - e for e, d in boot["samples"]]
    summ["delta1_minus_Eout"] = boot["delta_1"] - boot["E_out"]
    summ["delta1_minus_Eout_ci"] = ci(diffs)
    br = branching(traj_g, pert=arm)
    summ["mean_trajectory_length"] = mean_length(traj_g, sets_used=(arm,))
    summ["arm_success"] = mean(s for sets in traj_g.values() for s, _ in sets.get(arm, [])) \
        if traj_g else float("nan")
    drifted = drifted_tasks(traj_g, seed=seed, pert=arm)
    summ["n_drifted"] = sum(v["drifted"] for v in drifted.values())
    return {"summary": summ, "branching": br, "drifted": drifted}


def analyze(outdir, n_boot=2000, seed=0):
    outdir = Path(outdir)
    traj_g = group_trajectories(load_jsonl(outdir / "trajectories.jsonl"))
    probe_g = group_probes(load_jsonl(outdir / "probes.jsonl"))
    boot = bootstrap(traj_g, probe_g, n_boot=n_boot, seed=seed)
    summ = summarize(boot)
    br = branching(traj_g)
    n = mean_length(traj_g)
    summ["mean_trajectory_length"] = n
    summ["bound_n_kappa"] = n * br["drift"]["kappa_proxy"]
    summ["baseline_success"] = mean(
        s for sets in traj_g.values() for k in ("A", "B") for s, _ in sets.get(k, [])
    ) if traj_g else float("nan")
    per_task = {
        t: {"outcome_effect": task_outcome_effect(traj_g[t]),
            "decision_effect": task_decision_effect(probe_g[t])}
        for t in boot["tasks"]
    }
    result = {"summary": summ, "branching": br, "drifted": drifted_tasks(traj_g, seed=seed),
              "per_task": per_task}
    arms = sorted({k for sets in traj_g.values() for k in sets} - {"A", "B", "P"})
    if arms:
        result["arms"] = {a: analyze_arm(traj_g, probe_g, a, n_boot, seed) for a in arms}
    (outdir / "results.json").write_text(json.dumps(result, indent=2, default=str))
    return result
