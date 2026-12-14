"""Additional estimates for the paper (v7), computed from the saved pilot data.

Nothing in pilot_out/ is modified. The bootstrap replays analysis.bootstrap with the
same seed and the same sequence of random draws, so every resample is identical to
the one behind the published intervals; extra statistics are computed on top.

Per comparison (main P and arms F, Q, R):
  * bounds on the outcome effect. The target of Eq. (3) is T = mean_q |p_P - p_A|.
      lower  L = |S_P - S_A| - |S_A - S_B|   (pooled; |mean d| <= mean |d|)
      upper  U = sqrt(max(0, mean_q u_q)),   u_q = (p_P - p_A)^2
                 - p_P(1 - p_P)/(N_P - 1) - p_A(1 - p_A)/(N_A - 1)
             u_q is unbiased for d_q^2, and sqrt(mean d^2) >= mean |d| (Jensen).
    so L <= T <= U up to sampling error, and CAF lies between L/delta_1 and U/delta_1.
  * delta_1 with coarse actions (tool name only; every reply is "respond") next to the
    fine actions used in the paper (tool name plus arguments).
  * 90% interval of delta_1, for an equivalence (TOST) version of the H4 check.

The upper bound is bootstrapped over tasks only (runs fixed), because its variance
correction assumes one layer of binomial sampling; all other statistics use the
hierarchical resamples of analysis.bootstrap.
"""
import json
import math
import random
from statistics import mean

import analysis as pa


def coarse(key):
    return key.split("{", 1)[0]


def _rates(sets, k):
    xs = [s for s, _ in sets[k]]
    return mean(xs), len(xs)


def _upper(tg, tasks, pert):
    us = []
    for t in tasks:
        sets = tg[t]
        if not all(sets.get(k) for k in ("A", pert)):
            continue
        (pp, n_p), (pa_, n_a) = _rates(sets, pert), _rates(sets, "A")
        u = (pp - pa_) ** 2
        u -= pp * (1 - pp) / (n_p - 1) if n_p > 1 else 0.0
        u -= pa_ * (1 - pa_) / (n_a - 1) if n_a > 1 else 0.0
        us.append(u)
    return math.sqrt(max(0.0, mean(us))) if us else float("nan")


def _delta(pg, tasks, pert, fn=None):
    vals = []
    for t in tasks:
        sets = pg[t]
        if fn:
            sets = {k: [fn(x) for x in v] for k, v in sets.items()}
        d = pa.task_decision_effect(sets, pert)
        if d is not None and not math.isnan(d):
            vals.append(d)
    return mean(vals) if vals else float("nan")


def extra(traj_g, probe_g, n_boot=2000, seed=0, pert="P"):
    """Mirror of analysis.bootstrap (same draws) with the extra statistics."""
    rng = random.Random(seed)
    tasks = sorted(t for t in set(traj_g) & set(probe_g)
                   if pert in traj_g[t] and pert in probe_g[t])
    used = ("A", "B", pert)
    point = {"upper": _upper(traj_g, tasks, pert),
             "pooled": pa._pooled(traj_g, tasks, pert)[1],
             "d_fine": _delta(probe_g, tasks, pert),
             "d_coarse": _delta(probe_g, tasks, pert, coarse),
             "e_task": pa._effects(traj_g, probe_g, tasks, pert)[0]}
    bs = {k: [] for k in point}
    for _ in range(n_boot):
        bt = pa._resample(tasks, rng)
        tg, pg = {}, {}
        for i, t in enumerate(bt):
            key = (t, i)
            tg[key] = {s: pa._resample(v, rng) for s, v in traj_g[t].items() if s in used}
            pg[key] = {s: pa._resample(v, rng) for s, v in probe_g[t].items() if s in used}
        keys = list(tg)
        # Upper bound: resample tasks only. Resampling runs as well adds a second layer
        # of binomial noise that the variance correction in u_q does not remove.
        bs["upper"].append(_upper({(t, i): traj_g[t] for i, t in enumerate(bt)},
                                  [(t, i) for i, t in enumerate(bt)], pert))
        bs["pooled"].append(pa._pooled(tg, keys, pert)[1])
        bs["d_fine"].append(_delta(pg, keys, pert))
        bs["d_coarse"].append(_delta(pg, keys, pert, coarse))
        bs["e_task"].append(pa._effects(tg, pg, keys, pert)[0])

    def ratio(num, den):
        return [n / d for n, d in zip(bs[num], bs[den]) if d > 0]

    out = {k: point[k] for k in point}
    out.update({k + "_ci": pa.ci(v) for k, v in bs.items()})
    out["d_fine_ci90"] = pa.ci(bs["d_fine"], alpha=0.10)
    out["d_coarse_ci90"] = pa.ci(bs["d_coarse"], alpha=0.10)
    for d in ("d_fine", "d_coarse"):
        sig = out[d + "_ci"][0] > 0 and point[d] > 0
        for num, name in (("pooled", "lower"), ("upper", "upper"), ("e_task", "task")):
            tag = f"CAF_{name}_{d[2:]}"
            out[tag] = point[num] / point[d] if sig else float("nan")
            out[tag + "_ci"] = pa.ci(ratio(num, d)) if sig else (float("nan"), float("nan"))
    return out


def run(outdir, n_boot=2000, seed=0):
    trajs = pa.load_jsonl(f"{outdir}/trajectories.jsonl")
    probes = pa.load_jsonl(f"{outdir}/probes.jsonl")
    tg, pg = pa.group_trajectories(trajs), pa.group_probes(probes)
    res = {"P": extra(tg, pg, n_boot, seed, "P")}
    for arm in ("F", "Q", "R"):
        if any(arm in tg[t] for t in tg):
            res[arm] = extra(tg, pg, n_boot, seed, arm)
    return res


if __name__ == "__main__":
    import sys
    print(json.dumps(run(sys.argv[1] if len(sys.argv) > 1 else "pilot_out"), indent=1))
