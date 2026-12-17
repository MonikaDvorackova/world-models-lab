# Researcher's guide: memory in world models

**Question:** When physical observations omit actuator state, can history improve prediction and planning under changed dynamics?

## Reproduce the CPU reference

Use Python 3.12 and a fresh virtual environment. Pin the [reference revision](https://github.com/MonikaDvorackova/world-models-lab/tree/03950ccd926c145d18e2dd014147e38db5280a19).

```bash
git clone https://github.com/MonikaDvorackova/world-models-lab.git
cd world-models-lab
git checkout --detach 03950ccd926c145d18e2dd014147e38db5280a19
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-research.txt
python -m pytest -q
OPENBLAS_NUM_THREADS=1 python -m experiments.neural_rollout
```

Compare [report.json](results/neural_rollout/report.json) and [summary.csv](results/neural_rollout/summary.csv) to the checked-in reference. At horizon 20, nominal RMSE was 0.07966 without history, 0.02843 with neural history, and 0.00592 for affine history. Faster/slower neural history RMSE was 0.04673/0.06293. **The affine baseline wins in the nominal regime.** Report all regimes and seeds; small numeric differences may depend on platform. This is a synthetic oscillator, not measured physical-robot performance.

## Reproduce the MuJoCo study

```bash
python -m pip install -r requirements-mujoco.txt
OPENBLAS_NUM_THREADS=1 python -m experiments.selective_adaptation
```

Compare [the frozen protocol](protocols/selective_adaptation.md) and [reference report](results/selective_adaptation/report.json). At horizon 15, observed macro action accuracy was 79.42% fixed, 93.91% always-adapt and 94.98% selective, on the matched evaluation grid. Accuracy is oracle optimal-action-set membership; also report true squared-velocity regret and gate activation by regime. Repeated horizons and seeds on matched contexts are not independent samples. This is a known-actuator-family, contact-free simulation, not deployment validation.

## Open research problems

- Evaluate the history encoder against an equal-information affine baseline on new held-out actuator regimes, with protocol, seeds, training budget and uncertainty analysis fixed before running. Report cases where history or the neural model loses.
- Extend the selective adaptation study to unfamiliar dynamics or noisy current observations and report regret, accuracy, gate activation and failure rates; do not tune the gate on its evaluation split.
- Add an independently specified morphology or nonlinear actuator; distinguish failure to identify controller memory from failure of the approximate transition model.

## Share evidence

Open a replication issue with exact revision, commands, dependencies, seed-level outputs and limitations. Preserve the reference artifacts (run in a disposable checkout); no result is assumed to generalize. See [CONTRIBUTING](CONTRIBUTING.md) and [CITATION.cff](CITATION.cff). Cite the exact tested commit and any upstream simulator or method separately.
