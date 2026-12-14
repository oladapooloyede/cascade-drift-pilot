# cascade-drift-pilot

Code and data for the pilot study (Section VII) of the cascade-drift paper. The pilot
compares Qwen2.5-7B-Instruct at 16-bit precision and its 4-bit AWQ release on
τ-bench (retail). It measures the noise-corrected outcome effect `E_out`, the
first-decision effect `δ₁`, the Cascade Amplification Factor `CAF = E_out / δ₁`, and
trajectory branching curves.

- `cascade_pilot/pilot.py`: pipeline (screen, first messages, probe, run, analyze)
- `cascade_pilot/analysis.py`: noise-corrected estimates, bootstrap CIs, branching
- `cascade_pilot/test_analysis.py`: tests, including a mock end-to-end run (no GPU)
- `cascade_pilot/openshift/`: one script that runs the whole pilot on OpenShift AI
- `cascade_pilot/pilot_out/`: the results reported in the paper: 40 tasks; the main
  comparison (16-bit vs. AWQ) plus conditions F (forced error), R (reworded prompt), and
  Q (Q3_K_M GGUF); 2,400 trajectories and 24,000 first-decision probes (`results.json`,
  with per-condition results under `arms` and a pooled robustness check)
- `cascade_pilot/prompts/`: the reworded policy used by condition R

See [`cascade_pilot/README.md`](cascade_pilot/README.md) for how to run it.

Quick check without a GPU:

```bash
pip install matplotlib numpy
python3 cascade_pilot/test_analysis.py
# recompute the paper's numbers from the saved data (on a copy, so pilot_out stays untouched)
cp -r cascade_pilot/pilot_out /tmp/pilot_check
python3 -c "import sys; sys.path.insert(0, 'cascade_pilot'); import analysis, json; \
s = analysis.analyze('/tmp/pilot_check')['summary']; print({k: s[k] for k in ('n_tasks', 'E_out', 'E_out_ci', 'delta_1', 'delta_1_ci', 'CAF')})"
```

## License and citation

The code and data are released under the [MIT License](LICENSE). If you use them, please
cite the paper and this repository (see [`CITATION.cff`](CITATION.cff), or GitHub's
"Cite this repository" button).
