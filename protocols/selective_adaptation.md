# Selective adaptation using observed state and commands

Frozen experimental design before the full run. Follow-up to PR #9 (not a
reanalysis of its holdout). The aim is to determine whether a predictive
validation gate prevents harmful adaptation rather than assuming it does.

- Use the existing two-joint MuJoCo model with a first-order actuator filter.
  Nominal filter form and time constants are known; no true activation labels
  enter training or inference. Reconstruct proxy activations from nominal
  commands after a 120-transition washout (initial proxy zero).
- Train state-only, augmented, and proxy-observer regressions using 150 nominal
  episodes per seed (910, 911, 912), retaining 50 transitions after washout.
  This is model-guided system identification, not an unconstrained latent learner.
- Compare state-only, fixed nominal, always-adapted, and selectively adapted
  forecasts. Selective gate fits both candidates on the first 24 observed
  transitions of the 40-transition history, then tests their teacher-forced
  velocity-increment errors on the remaining 16 observed transitions. Adapt
  only if relative residual improvement exceeds a threshold calibrated as the
  empirical 95th percentile (and at least zero) across 120 *nominal-only*
  calibration contexts at all three noise levels, per model seed. Refit both
  candidates on all 40 transitions only after the gate decision.
- Distinct evaluation seed 930: 100 matched contexts in each of five regimes
  in code, including mild shift and reversed asymmetry. Noise std 0, .003,
  .015 rad/s on all observed velocities including forecast initial velocity.
  No regime identity, actual test time constant, hidden state or future
  observations are input to prediction or gating. True full state is used
  exclusively to generate simulator ground truth for counterfactual candidates.
- Score all nine constant actions at 5, 15, 30 steps with the existing terminal
  squared-speed objective. Primary: macro action accuracy at 15 steps, paired
  effect of selective vs nominal and selective vs always-adapt. Report regret,
  velocity RMSE, clipped fractions and the gate firing rate per cell/regime,
  including negative results. Keep protocol fixed irrespective of results.
- Pair by context across all regimes, noise levels and three model seeds.
  Bootstrap 5,000 context blocks, conditional on the trained seeds and fixed
  regimes; neither repeated modes/horizons nor seed-context cells are independent.
  The gate has no guaranteed coverage on shifted test regimes. No claim of
  algorithmic novelty, physical robot generalization, or real-time performance.
