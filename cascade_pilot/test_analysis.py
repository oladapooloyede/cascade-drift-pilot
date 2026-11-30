"""Tests for the pilot estimators. Run: python3 -m pytest cascade_pilot -q
(or python3 cascade_pilot/test_analysis.py)."""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis as an  # noqa: E402


def test_tv_distance():
    assert an.tv_distance(["a"] * 4, ["a"] * 4) == 0
    assert an.tv_distance(["a"] * 4, ["b"] * 4) == 1
    assert math.isclose(an.tv_distance(["a", "b"], ["a", "a"]), 0.5)


def test_first_branch():
    assert an.first_branch([1, 2, 3], [1, 2, 3]) is None
    assert an.first_branch([1, 2, 3], [1, 9, 3]) == 2
    assert an.first_branch([1, 2], [1, 2, 3]) == 3


def _sets(pa, pb, pp, n=40):
    mk = lambda p: [(1.0 if i < round(p * n) else 0.0, ["x"]) for i in range(n)]  # noqa: E731
    return {"A": mk(pa), "B": mk(pb), "P": mk(pp)}


def test_outcome_effect_is_noise_corrected():
    # Perturbed differs from A by 0.3; null difference A vs B is 0.1.
    assert math.isclose(an.task_outcome_effect(_sets(0.5, 0.4, 0.8)), 0.2, abs_tol=1e-9)
    # No change beyond noise -> effect <= 0.
    assert an.task_outcome_effect(_sets(0.5, 0.4, 0.4)) <= 0


def test_decision_effect():
    s = {"A": ["a"] * 10, "B": ["a"] * 10, "P": ["a"] * 8 + ["b"] * 2}
    assert math.isclose(an.task_decision_effect(s), 0.2)


def test_drifted_labels():
    rng = random.Random(1)
    g = {0: _sets(0.5, 0.5, 0.5), 1: _sets(0.8, 0.8, 0.1)}
    lab = an.drifted_tasks(g, n_perm=500, seed=rng.randrange(10**6))
    assert not lab[0]["drifted"] and lab[1]["drifted"]


def test_latent_amplification_detected():
    # Outcomes shift clearly, first decision does not change at all.
    traj = {t: _sets(0.7, 0.7, 0.2) for t in range(10)}
    probes = {t: {"A": ["a"] * 30, "B": ["a"] * 30, "P": ["a"] * 30} for t in range(10)}
    s = an.summarize(an.bootstrap(traj, probes, n_boot=300, seed=0))
    assert s["E_out_distinguishable"] and not s["delta_1_distinguishable"]
    assert s["latent_amplification"]


def test_mock_pipeline_end_to_end(tmp_path):
    import pilot
    out = tmp_path / "mock"
    pilot.main(["all", "--mock", "--out", str(out), "--tasks", "0-5", "--n-runs", "6",
                "--k-probe", "20", "--workers", "2", "--n-boot", "200"])
    res = an.analyze(out, n_boot=200)
    s = res["summary"]
    assert s["n_tasks"] == 6
    assert len(res["branching"]["null"]["branch_curve"]) == 30
    assert (out / "branching.png").exists()


def test_extra_arms_leave_main_result_unchanged(tmp_path):
    """Arms F/R/Q get their own summaries; the main A/B/P result must not move."""
    import json
    import shutil
    import pilot
    out = tmp_path / "arms"
    pilot.main(["all", "--mock", "--out", str(out), "--tasks", "0-11", "--arms", "F,R,Q",
                "--n-runs", "12", "--k-probe", "40", "--n-boot", "300"])
    with_arms = an.analyze(out, n_boot=300)
    only = tmp_path / "main_only"
    only.mkdir()
    for f in ("trajectories.jsonl", "probes.jsonl"):
        (only / f).write_text("".join(l for l in (out / f).open()
                                      if json.loads(l)["set"] in ("A", "B", "P")))
    without = an.analyze(only, n_boot=300)
    dump = lambda r: json.dumps(r["summary"], default=str, sort_keys=True)  # noqa: E731
    assert dump(with_arms) == dump(without)
    assert sorted(with_arms["arms"]) == ["F", "Q", "R"]
    f = with_arms["arms"]["F"]["summary"]
    # Forced error at step 3: step 1 untouched, outcomes hurt -> latent amplification.
    assert f["latent_amplification"] and f["E_out"] > 0.2 and abs(f["delta_1"]) < 0.1
    shutil.rmtree(tmp_path, ignore_errors=True)


if __name__ == "__main__":
    import tempfile
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            if "tmp_path" in fn.__code__.co_varnames:
                fn(Path(tempfile.mkdtemp()))
            else:
                fn()
            print("ok", name)
