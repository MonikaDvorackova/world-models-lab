# world-models-lab

System identification and rollout evaluation.

## Scope

A small, inspectable, reproducible **v0.1 reference implementation**. The project is not presented as a production system or peer-reviewed research result.

## Requirements

Python 3.12; NumPy

## Setup

```bash
python -m pip install -r requirements-research.txt
```

## Run example / experiment

From the repository root:

```bash
python -m experiments.synthetic_rollout
```

## Test

```bash
python -m pytest -q
```

## Reproducibility

Experiments use deterministic inputs or explicitly seeded generators. See the experiment sources for assumptions and input sizes. CI exercises both tests and the example; check the Actions tab for actual run results. No empirical results are claimed without executed measurements.

## Limitations

The original synthetic rollout is a linear state-space system-identification baseline. States are directly observed; no neural latent encoder, learned visual representation, model-based controller or real-world validation is included.

## License

MIT. Contributions should include a focused regression test and an explanation of changed assumptions.

## Run without local setup

The repository is self-tested by GitHub Actions. To run validation remotely, open [CI](https://github.com/MonikaDvorackova/world-models-lab/actions/workflows/ci.yml), select **Run workflow**, choose `main`, and inspect the test job. You do not need to run Python, Rust, or C++ commands from your Mac. For local execution, clone this repository and run commands from its root (not `~`).

## Project showcase and feedback

Part of a public [trustworthy AI and reliable ML research engineering portfolio](https://github.com/MonikaDvorackova/MonikaDvorackova#research-engineering-projects). For project scope, test coverage and limitations, see this README and the repository's GitHub Actions. Reproducible issues and narrowly scoped contributions are welcome. These reference implementations are not certified production systems.

## MuJoCo actuator-memory intervention

A controlled physics-simulator experiment asks whether identical logged joint position, velocity and candidate action determine a transition when actuator activation is omitted.

```bash
python -m pip install -r requirements-research.txt -r requirements-mujoco.txt
python -m pytest -q
python -m experiments.actuator_memory
```

The fixture is a one-joint pendulum with a stateful force actuator (`filterexact`, 0.12 s time constant). Every counterfactual resets the simulator and sets the same joint position and velocity while independently setting its initial activation to −0.8 or +0.8. The only intervention is activation. The experiment trains two small least-squares feature models on the same randomly sampled one-step transitions: one observes physical state, the other also observes activation and predicts its next state. Known analytic features (sine and cosine) help represent this fixture.

Five training seeds (3,000 transitions each), 120 held-out physical contexts, two activation values and three constant candidate actions are evaluated at four horizons. The evaluation objective is terminal squared joint velocity. Accuracy means membership in the simulator's optimal-action set (absolute tie tolerance 1e-8); a reversal means the two activation conditions have **disjoint** optimal-action sets.

| Steps (0.01 s each) | Contexts with disjoint optimal actions | State-only velocity RMSE | With activation velocity RMSE | State-only action accuracy | With activation accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0/120 | 0.0894 | 5.79e-11 | 100% | 100% |
| 5 | 59/120 | 0.2583 | 1.88e-10 | 41.92% | 100% |
| 15 | 63/120 | 0.5453 | 4.71e-10 | 35.17% | 100% |
| 30 | 30/120 | 0.8335 | 6.89e-10 | 28.00% | 100% |

![Action selection accuracy](results/actuator_memory/accuracy.svg)

At 15 steps, the same-action mean absolute velocity difference across activation interventions is 1.266 rad/s. State-only mean squared-velocity decision regret is 1.549; with activation it is zero in this grid. At one step, the candidate actions are tied because the force uses prior activation, so accuracy is uninformative. Near-zero errors for the augmented model reflect the known system equations being expressible in its engineered feature basis.

Artifacts: [configuration, model versions and summary](results/actuator_memory/report.json), [summary CSV](results/actuator_memory/summary.csv), [paired intervention data](results/actuator_memory/mechanism.csv), [model XML](results/actuator_memory/joint.xml), [compressed per-seed raw rows](results/actuator_memory/). CI includes a separate optional simulator job.

**Scope:** This establishes a mechanism in an explicitly constructed MuJoCo fixture, not evidence that omitted controller memory caused discrepancies in another robotics environment. It uses oracle access to actuator activation and does not infer a latent controller state; the model is not neural, the sampled states need not be reachable from arbitrary real trajectories, and no contact, multi-joint or physical-robot validation is claimed. Shared evaluation contexts and nested horizons are not independent replicates. It does not establish research novelty or generalization. See the [MuJoCo computation reference](https://mujoco.readthedocs.io/en/3.0.0/computation/index.html) for actuator activation dynamics.
