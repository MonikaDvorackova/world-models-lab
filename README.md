# World Models Lab

**Research experiments** · Controlled simulation and synthetic dynamics

**Verification:** Seeded experiments, raw reports and regression tests · [GitHub Actions](https://github.com/MonikaDvorackova/world-models-lab/actions)

[Research engineering portfolio](https://github.com/MonikaDvorackova)

System identification, learned dynamics and action-ranking evaluation under actuator memory and parameter shifts.

## Start with the experiments

| Study | Evidence |
| --- | --- |
| [Actuator-memory intervention](#mujoco-actuator-memory-intervention) | Controlled state intervention with matched observed position, velocity and candidate action. |
| [Frozen shift holdout](#frozen-holdout-evaluation) | 63.33% fixed vs 85.14% adaptive macro action accuracy across shifted regimes at the primary noise setting; adaptation also hurts under some conditions. |
| [Selective adaptation](#selective-adaptation-without-actuator-activation-labels) | 94.98% selective, 93.91% always-adapt and 79.42% fixed nominal macro action accuracy at horizon 15 across five simulator regimes and three noise levels. [Frozen protocol](protocols/selective_adaptation.md) · [Raw report](results/selective_adaptation/report.json) |
| [Learned recurrent dynamics](#learned-recurrent-latent-dynamics-cpu-benchmark) | End-to-end recurrent transition comparison with persistence and an affine history baseline in a synthetic oscillator. |

These are controlled simulation and synthetic-system experiments, not physical robot validation. The selective gate is evaluated on disjoint calibration/test seeds, but repeated evaluation cells are not independent samples and performance does not generalize automatically beyond the tested fixture.

[Researcher's guide and replication tasks](RESEARCH.md) · [Contributing](CONTRIBUTING.md) · [Cite](CITATION.cff)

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

## Held-out actuator dynamics and window-based adaptation

Can the history observer retain useful action rankings when its actuator time constants change? Train all regressors only at the nominal parameters (0.12 s, 0.20 s), then evaluate four regimes: nominal, twice as fast (0.06, 0.10), twice as slow (0.24, 0.40), and asymmetric (0.06, 0.40). The nominal physical transition and pre-transition activation regressors are frozen during evaluation. Each of three training seeds uses 200 independently sampled episodes; each regime contains 60 held-out contexts, generated with matched random initial states and commands across regimes. Each context has a 24-transition history; nine candidate actions and three prediction horizons are evaluated.

The observer predicts pre-transition activation from observed positions, velocities, velocity differences and commands, using privileged activation labels during nominal training only. At evaluation, it estimates filter decay per context and joint either by direct least squares on consecutive inferred activations or by fitting the entire inferred activation trajectory. The trajectory fit profiles out the initial activation analytically (bounded to [-1, 1]) for each of 80 candidate time constants on a logarithmic grid from 0.04 to 0.60 s, then chooses the minimum residual. Fixed-nominal and known-test-parameter versions use the same fitting procedure with a single candidate each; an oracle additionally receives true current activation. The known-parameter and oracle variants are references, not deployment assumptions.

```bash
OPENBLAS_NUM_THREADS=1 python -m experiments.actuator_shift
```

Horizon 15 (0.15 s), action accuracy in percent:

| Evaluation regime | Fixed nominal, window fit | Adaptive window fit | Known parameters, window fit | Fixed nominal, noisy history | Adaptive pairwise, noisy history | Adaptive window fit, noisy history | Known parameters, noisy window fit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal | 98.89 | 98.33 | 98.89 | 98.89 | 47.22 | 86.11 | 98.89 |
| Faster | 74.44 | 93.33 | 97.22 | 74.44 | 61.11 | 84.44 | 96.11 |
| Slower | 82.22 | 96.11 | 100.00 | 82.22 | 52.78 | 88.89 | 100.00 |
| Asymmetric | 37.78 | 96.67 | 96.67 | 37.78 | 42.78 | 91.11 | 96.67 |

Noise is additive Gaussian velocity observation noise (0.01 rad/s standard deviation) applied **only** to the history; the forecast begins from exact physical state. The asymmetric noisy case improves from 37.78% to 91.11% accuracy under window adaptation, and mean squared-speed regret decreases from 0.3268 to 0.0153. Adaptation is not uniformly beneficial: the nominal noisy case drops to 86.11% from 98.89%, and the slower noisy case increases regret (0.0129 versus 0.0097) despite improving accuracy. Direct pairwise decay estimation is strongly noise-sensitive, motivating the trajectory-fit variant added after inspecting the initial results on this same grid. These are exploratory rather than confirmatory results; an independent evaluation is needed to establish robustness.

The full factorial grid contains 38,880 decision cells across four regimes, two noise levels, three training seeds, 60 contexts, nine modes and three shared horizons. These are not independent samples. This is a fixed-morphology simulator without contacts, with a known first-order actuator family, privileged nominal training labels, bounded time-constant search and exact initial physical state; it does not demonstrate generalization to arbitrary unseen actuator dynamics or physical robots. Standardized feature clipping is inherited from the earlier experiment.

Artifacts: [summary CSV](results/actuator_shift/summary.csv), [configuration and all aggregate metrics](results/actuator_shift/report.json), [compressed context-level decisions, fitted time constants and regret](results/actuator_shift/).

## Frozen holdout evaluation

The exploratory trajectory-fit result above was followed by a new evaluation. The [protocol and implementation were committed before the full holdout run](https://github.com/MonikaDvorackova/world-models-lab/commit/f06adc3aabcb634405ef7772d7001b220ee58039). This is an internal timestamped protocol, not an external preregistration. The original methods and hyperparameters were not changed; the experiment function was parameterized to accept new regimes and noise levels.

Three new nominal training seeds (110–112), evaluation seed 901, and 80 matched contexts per regime were used. The primary endpoint is the paired difference in action accuracy (adaptive minus fixed nominal window fit), averaged equally across the three new shifted regimes and training seeds, at horizon 15 and history velocity noise 0.01 rad/s. A nominal control and 0.025 rad/s noise are secondary. The bootstrap resamples the 80 matched contexts while retaining all seeds and regimes together (5,000 draws); intervals are conditional on these three trained models and fixed simulator regimes. They do not establish population-level or real-robot generalization.

```bash
OPENBLAS_NUM_THREADS=1 python -m experiments.actuator_shift_validation
```

| Regime (time constants in seconds) | Fixed nominal, 0.01 noise | Adaptive, 0.01 noise | Fixed nominal, 0.025 noise | Adaptive, 0.025 noise |
| --- | ---: | ---: | ---: | ---: |
| Nominal (0.12, 0.20) | 99.58% | 85.00% | 99.17% | 60.42% |
| Moderately fast (0.09, 0.14) | 80.00% | 90.42% | 80.83% | 78.75% |
| Moderately slow (0.18, 0.31) | 81.67% | 76.67% | 80.83% | 60.42% |
| Reverse asymmetric (0.33, 0.075) | 28.33% | 88.33% | 29.17% | 80.42% |

Primary shifted-regime macro accuracy: **63.33% fixed vs 85.14% adaptive**, a paired gain of 21.81 percentage points (conditional context-bootstrap 95% interval +14.86 to +28.47 points). Mean regret drops from 0.39816 to 0.01273 (difference −0.38543; interval −0.47723 to −0.29582). The three seed-specific macro accuracy gains are +22.08, +22.92 and +20.42 points.

The benefit is dominated by the reverse-asymmetric regime (+60 points); adaptation is **not uniformly preferable**. In the moderately slow regime at the primary noise level, accuracy falls by 5 points and mean regret rises from 0.00814 to 0.01624; at the stronger noise level, the decline is 20.42 points. The nominal control loses 14.58 and 38.75 points under the two noise levels. This confirms a substantial adaptation penalty when shift is absent or mild and observations are noisy. It does not establish a safe decision rule for choosing when to adapt. The next methodological challenge is validating a shift detector or shrinkage policy on separately held-out contexts; the present results must not serve as its final evaluation.

The 51,840 decision cells include nine modes, three horizons, three training seeds, four regimes, two noise levels and 80 contexts. These are not independent samples. Limitations from the exploratory study remain: privileged nominal training labels, known first-order actuator family, a single contact-free morphology and exact initial physical state; noise is applied only to the history.

Artifacts: [frozen protocol](protocols/actuator_shift_validation.json), [summary CSV](results/actuator_shift_validation/summary.csv), [paired effects, intervals and provenance](results/actuator_shift_validation/report.json), [compressed context-level decisions](results/actuator_shift_validation/).

## Selective adaptation without actuator-activation labels

A follow-up asks whether a validation gate can distinguish beneficial online
adaptation from unnecessary adaptation. See the [frozen protocol](protocols/selective_adaptation.md)
and [complete results](results/selective_adaptation/). Unlike the earlier
supervised observer, training uses only physical observations and commands:
a command-derived proxy is reconstructed using known nominal actuator dynamics
after washout. The test gate fits nominal and adaptive candidates on a history
prefix and checks their velocity residuals on the disjoint suffix, then refits
the selected model on the available observations. A nominal calibration split
sets each model's threshold; no test regime identity or true activation labels
are supplied to the model. All tested velocities, including the forecast
initial state, receive the designated observation noise.

```bash
OPENBLAS_NUM_THREADS=1 python -m experiments.selective_adaptation
python -m pytest -q
```

![Macro action accuracy at horizon 15](results/selective_adaptation/accuracy.svg)

Horizon 15 (0.15 s), macro action accuracy, averaged over 3 training seeds,
100 matched contexts per regime and 3 noise levels:

| Regime | State only | Fixed nominal | Always adapt | Selective | Selective gate fires |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal | 30.33% | 98.56% | 95.00% | 98.33% | 5.56% |
| Mild | 33.56% | 94.56% | 93.67% | 96.33% | 55.89% |
| Faster | 21.78% | 81.33% | 92.56% | 92.11% | 90.56% |
| Slower | 36.00% | 84.56% | 93.11% | 93.33% | 80.67% |
| Reversed asymmetry | 17.44% | 38.11% | 95.22% | 94.78% | 98.67% |
| Overall | 27.82% | 79.42% | 93.91% | 94.98% | 66.27% |

Selective minus fixed nominal: +15.56 percentage points (paired context
bootstrap conditional 95% interval +12.87 to +18.27 pp). Selective minus
always adapt: +1.07 pp (+0.22 to +2.02 pp). Mean decision regret is 0.00313
versus 0.00427 for always adapt and 0.19307 for fixed nominal. The largest
noise level yields 90.93% selective versus 88.33% always adapt. The gate
does not invariably win: the faster and reversed-asymmetry cells have
slightly lower accuracy than always-adapt; nominal accuracy is slightly
below fixed nominal. The experiment contains 54,000 repeated evaluations,
not 54,000 independent samples.

**Scope:** nonprivileged observed-state training, conditional on known nominal
first-order actuator structure and washout. This is still a narrow, simulated,
contact-free two-joint task with observable q/v, constant candidate actions,
engineered features and known nominal parameters. The gate is calibrated on
nominal contexts; no formal significance or safety guarantee on arbitrary
shifts, general robot performance or algorithmic novelty is established.
Calibration and held-out evaluation use disjoint seeds and no test outcomes
were used to change the protocol.


## Learned recurrent latent dynamics (CPU benchmark)

Run `OPENBLAS_NUM_THREADS=1 python -m experiments.neural_rollout`.
A trainable history encoder, recurrent latent transition (48 units) and readout
are optimized end-to-end through backpropagation through 20 future transitions.
The target is observed position/velocity relative to the forecast start, not
hidden actuator labels. Compare identical neural architectures with and without
history, persistence, and a direct horizon-specific affine history regression.
The nonlinear oscillator has a hidden filtered actuation state; training uses
nominal dynamics only, with disjoint test seed under nominal, faster and slower
actuators. All conditions share matched initial contexts and action sequences.

| Regime (horizon 20) | Affine history | Neural without history | Neural with history |
| --- | ---: | ---: | ---: |
| Nominal | 0.00592 | 0.07966 | 0.02843 |
| Faster | 0.11308 | 0.07664 | 0.04673 |
| Slower | 0.08795 | 0.09378 | 0.06293 |

Values are mean per-context rollout RMSE across 3 training seeds and 128
matched evaluation contexts per regime. History helps the recurrent model in
each regime; the affine baseline remains substantially better at nominal
dynamics. This is a controlled synthetic oscillator experiment, not a neural
MuJoCo or visual world model, and does not establish real-robot generalization.
The 13,824 repeated decision-free forecast evaluations are not independent.
Training and evaluation operate on exact position/velocity observations;
no sensor noise or closed-loop control is evaluated. See [report](results/neural_rollout/report.json),
[summary](results/neural_rollout/summary.csv) and compressed per-seed rows.
