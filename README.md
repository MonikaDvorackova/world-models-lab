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

## Two-joint reachable-state history observer

The controlled one-joint intervention above gives the predictor access to the true actuator activation. This follow-up learns to estimate it from **past observations and commands at evaluation time** in a coupled two-joint MuJoCo arm with filtered actuators (0.12 s and 0.20 s time constants).

```bash
python -m pip install -r requirements-research.txt -r requirements-mujoco.txt
OPENBLAS_NUM_THREADS=1 python -m experiments.history_observer
python -m pytest -q
```

All evaluation states are reached by rolling out randomly initialized simulated episodes with piecewise-constant commands. Three independent training seeds each generate 200 episodes of 50 transitions. Evaluation uses 80 held-out episodes, nine constant two-joint command candidates, three horizons, and a terminal squared-joint-velocity objective. The two transition models are fixed random-feature regressors with quadratic terms and learned ridge readouts. Both use the same transitions. All memory-aware variants use the **same** augmented transition model and known actuator recurrence; only initialization of activation changes:

- **State only:** no activation or history input.
- **Commands (1, 4, or 12):** known actuator filter, initialized at zero at start of window.
- **Observer (1, 4, or 12):** regress activation from observed physical transitions and commands, using activation labels available in training; propagate estimates to the window end using the known filter and average.
- **Oracle:** exact current activation (reference initialization, not an upper bound on the learned model's accuracy).

### Observed results

Mean joint-velocity rollout RMSE (rad/s), action accuracy (optimal-set membership, tolerance 1e-8), and mean true terminal squared-speed regret at horizon 15:

| Model | Activation RMSE | Velocity RMSE | Action accuracy | Regret |
| --- | ---: | ---: | ---: | ---: |
| State only | — | 0.34095 | 44.17% | 0.53847 |
| Commands, 12 steps | 0.10054 | 0.14286 | 78.75% | 0.02615 |
| Observer, 1 step | 0.00758 | 0.01196 | 96.67% | 0.00089 |
| Observer, 4 steps | 0.00632 | 0.01192 | 96.25% | 0.00103 |
| Observer, 12 steps | 0.00432 | 0.01219 | 95.83% | 0.00142 |
| Oracle | 0 | 0.01306 | 96.25% | 0.00103 |

Twelve-step observer activation error falls compared with one step, but action accuracy does **not** monotonically improve. At horizon 30, the command-only 12-step baseline already reaches 96.67% accuracy, versus 98.33% for both the observer and oracle. The observer initialization can slightly outperform oracle initialization on the learned approximate model; this does not imply better recovery of the actual actuator state.

A fixed velocity-noise sensitivity test in the observer's history (standard deviations 0.001 and 0.01 rad/s) raises the 12-step estimate RMSE to 0.00451 and 0.01312 respectively; horizon-15 accuracy remains 95.83% at both levels in this grid. The current physical state given to the transition predictor is kept exact to isolate estimation sensitivity.

![Action accuracy versus rollout horizon](results/history_observer/accuracy.svg)

### Stability and limitations

The first, unbounded polynomial-feature rollout produced nonfinite values in the state-only model. The reported follow-up uses standardized-feature clipping to ±5 for **all** fitted regressors, including both transition models. Clipped forecast-step fractions are reported per evaluation cell; this is a post-failure stabilization choice, not a preregistered protocol. At horizon 30, the mean clipped-step fraction is 1.50% for state-only and 1.06% for the 12-step observer. There is no state clipping or removal of failed cells in the reported run.

This is a supervised simulator-state observer, using privileged training labels and known filter parameters. It is not a learned latent neural model, proof of generalization to unknown actuator parameters or real robots, or a novelty claim. The task has a single simulated morphology, no contact, constant candidate commands and a narrow velocity-regulation cost. Noise is applied only to the estimator's history, not to all sensors or the initial physical state; no robustness claim beyond the reported grid is supported. Evaluation contexts and nested horizons are shared across seeds and models; the 240 cells per model/horizon are not independent samples. No claim is made about omitted-controller-memory discrepancies in other environments.

Artifacts: [config and summary](results/history_observer/report.json), [summary CSV](results/history_observer/summary.csv), [raw per-seed/horizon results, history, activation estimates, and oracle candidate costs](results/history_observer/), [arm XML](results/history_observer/arm.xml).
