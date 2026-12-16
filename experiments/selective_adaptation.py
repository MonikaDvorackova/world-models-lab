"""Nonprivileged history adaptation with a calibrated pre-decision gate."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import platform

import mujoco
import numpy as np

from experiments.history_observer import (
    ACTIONS, DT, TAU, HORIZONS, Simulator, FeatureRidge, episode,
    state_features, observer_features, optimal_set, csv_bytes,
)
from experiments.actuator_shift import ShiftSimulator, trajectory_fit, propagate, forecast

TRAIN_SEEDS = (910, 911, 912)
CAL_SEED = 920
TEST_SEED = 930
REGIMES = {"nominal": (0.12, 0.20), "mild": (0.14, 0.23),
           "fast": (0.075, 0.125), "slow": (0.19, 0.32),
           "reverse_asymmetry": (0.31, 0.085)}
NOISES = (0., .003, .015)
WINDOW, PREFIX, BURN = 40, 24, 120
MODES = ("state_only", "nominal", "always_adapt", "selective")
GRID = np.exp(-DT / np.geomspace(.04, .60, 80))
NOMINAL = np.exp(-DT / TAU)


def command_proxy(commands, decay=NOMINAL, initial=None):
    """Known nominal filter applied to commands; no activation measurements."""
    w = np.zeros((*commands.shape[:-2], 2)) if initial is None else initial.copy()
    history = [w]
    for i in range(commands.shape[-2]):
        w = propagate(w, commands[..., i, :], decay)
        history.append(w)
    return np.stack(history, axis=-2)


def fit_observed(states, commands, seed, burn=BURN):
    """Only q, v and commands enter the training API; reject hidden columns."""
    if states.ndim != 3 or states.shape[-1] != 4 or commands.shape != (
            states.shape[0], states.shape[1]-1, 2):
        raise ValueError("training requires observed q/v and matched commands only")
    if not 0 <= burn < commands.shape[1]:
        raise ValueError("invalid burn-in")
    proxy = command_proxy(commands)[:, burn:-1].reshape(-1, 2)
    before = states[:, burn:-1].reshape(-1, 4)
    after = states[:, burn+1:].reshape(-1, 4)
    u = commands[:, burn:].reshape(-1, 2)
    delta = after - before
    return (FeatureRidge(state_features(before, u, False), delta, seed),
            FeatureRidge(state_features(np.c_[before, proxy], u, True), delta, seed),
            FeatureRidge(observer_features(before, after, u), proxy, seed))


def train(seed, episodes):
    sim = Simulator()
    rng = np.random.default_rng(seed)
    trajectories = [episode(sim, rng, BURN+50) for _ in range(episodes)]
    return fit_observed(np.array([s[:, :4] for s, _ in trajectories]),
                        np.array([u for _, u in trajectories]), seed)


def fit_history(observer, obs, commands):
    if obs.ndim != 3 or obs.shape[-1] != 4:
        raise ValueError("history must contain q/v only")
    w = np.clip(observer.predict(observer_features(obs[:, :-1], obs[:, 1:], commands)), -1, 1)
    n = len(obs)
    nominal = np.broadcast_to(NOMINAL, (n, 2))
    grid = np.broadcast_to(GRID[:, None, None], (len(GRID), n, 2))
    return (trajectory_fit(w, commands, nominal[None]),
            trajectory_fit(w, commands, grid))


def validation_loss(model, obs, commands, decay, initial_w):
    """Teacher-forced velocity residual on observed suffix, before decision time."""
    w = command_proxy(commands, decay, initial_w)[:, :-1]
    inputs = np.concatenate((obs[:, :-1], w), axis=-1)
    predicted_delta = model.predict(state_features(inputs, commands, True))
    residual = predicted_delta[..., 2:4] - np.diff(obs[..., 2:4], axis=1)
    return np.mean(residual**2, axis=(1, 2))


def gate_score(model, observer, obs, commands):
    nominal, adapted = fit_history(observer, obs[:, :PREFIX+1], commands[:, :PREFIX])
    losses = [validation_loss(model, obs[:, PREFIX:], commands[:, PREFIX:], d, w)
              for d, w in (nominal, adapted)]
    return (losses[0]-losses[1]) / np.maximum(losses[0], 1e-12)


def choose_adaptation(score, threshold):
    return np.asarray(score) > max(0., threshold)


def histories(tau, seed, contexts):
    sim = ShiftSimulator(tau)
    rng = np.random.default_rng(seed)
    trajectories = [episode(sim, rng, int(rng.integers(WINDOW, 81))) for _ in range(contexts)]
    return sim, np.array([s[-WINDOW-1:] for s, _ in trajectories]), np.array(
        [u[-WINDOW:] for _, u in trajectories])


def noisy_observations(hist, noise, seed):
    obs = hist[..., :4].copy()
    obs[..., 2:4] += noise * np.random.default_rng(seed).normal(size=obs[..., 2:4].shape)
    return obs


def calibration(model, observer, contexts):
    _, hist, u = histories(TAU, CAL_SEED, contexts)
    scores = np.concatenate([gate_score(model, observer,
        noisy_observations(hist, noise, CAL_SEED+1), u) for noise in NOISES])
    return max(0., float(np.quantile(scores, .95, method="higher")))


def experiment(episodes=150, contexts=100, cal_contexts=120, seeds=TRAIN_SEEDS):
    if episodes < 2 or contexts < 1 or cal_contexts < 2 or not seeds:
        raise ValueError("invalid sample sizes")
    if len(set(seeds)) != len(seeds) or set(seeds) & {CAL_SEED, CAL_SEED+1, TEST_SEED, TEST_SEED+1}:
        raise ValueError("disjoint seeds required")
    fitted = {seed: train(seed, episodes) for seed in seeds}
    thresholds = {seed: calibration(aug, observer, cal_contexts)
                  for seed, (_, aug, observer) in fitted.items()}
    rows = []
    for regime, tau in REGIMES.items():
        sim, hist, commands = histories(tau, TEST_SEED, contexts)
        # Full state used only by the simulator evaluator, never any predictor.
        truth = np.array([[sim.rollout(s, u, max(HORIZONS))[:, :4]
                           for u in ACTIONS] for s in hist[:, -1]])
        for noise in NOISES:
            obs = noisy_observations(hist, noise, TEST_SEED+1)
            for seed, (base, aug, observer) in fitted.items():
                score = gate_score(aug, observer, obs, commands)
                gate = choose_adaptation(score, thresholds[seed])
                nominal, adapted = fit_history(observer, obs, commands)
                nom_d, nom_w = nominal
                adapt_d, adapt_w = adapted
                selective = (np.where(gate[:, None], adapt_d, nom_d),
                             np.where(gate[:, None], adapt_w, nom_w))
                for mode, pair in zip(MODES, (None, nominal, adapted, selective)):
                    if pair is None:
                        pred, clipped = forecast(base, obs[:, -1], nom_d, False)
                    else:
                        decay, w = pair
                        pred, clipped = forecast(aug, np.c_[obs[:, -1], w], decay, True)
                    if not np.isfinite(pred).all():
                        raise RuntimeError(f"nonfinite predictions in {regime}/{mode}")
                    for h in HORIZONS:
                        costs = np.sum(truth[:, :, h-1, 2:4]**2, axis=-1)
                        selected = np.argmax(optimal_set(np.sum(pred[:, :, h-1, 2:4]**2, axis=-1)), axis=-1)
                        valid = optimal_set(costs)
                        for i,j in enumerate(selected):
                            rows.append(dict(regime=regime, noise=noise, seed=int(seed), context=i,
                                mode=mode, horizon=h, chosen=int(j), correct=int(valid[i,j]),
                                regret=float(costs[i,j]-costs[i].min()),
                                velocity_rmse=float(np.sqrt(np.mean((pred[i,:,:h,2:4]-truth[i,:,:h,2:4])**2))),
                                clipped_fraction=float(clipped[i,:,:h].mean()),
                                score=float(score[i]), threshold=thresholds[seed],
                                adapted=int(mode=="always_adapt" or (mode=="selective" and gate[i]))))
    return rows, thresholds


def summarize(rows):
    groups = {}
    for r in rows:
        key = (r["regime"], r["noise"], r["mode"], r["horizon"])
        groups.setdefault(key, []).append(r)
    return [dict(zip(("regime", "noise", "mode", "horizon"), key),
        cells=len(cells), **{k: float(np.mean([r[k] for r in cells])) for k in (
            "correct", "regret", "velocity_rmse", "clipped_fraction", "adapted")})
        for key, cells in groups.items()]


def paired_effect(rows, contexts, a, b, horizon=15, reps=5000):
    """Matched context block bootstrap; training seeds held fixed."""
    vals = np.zeros((2, contexts))
    counts = np.zeros((2, contexts))
    for r in rows:
        if r["horizon"] == horizon and r["mode"] in (a, b):
            k = int(r["mode"] == b)
            vals[k, r["context"]] += r["correct"]
            counts[k, r["context"]] += 1
    if np.any(counts == 0) or not np.array_equal(counts[0], counts[1]):
        raise ValueError("unbalanced comparison")
    delta = vals[0]/counts[0]-vals[1]/counts[1]
    rng = np.random.default_rng(945)
    boot = delta[rng.integers(contexts, size=(reps, contexts))].mean(axis=1)
    return dict(a=a, b=b, horizon=horizon, effect=float(delta.mean()),
                conditional_interval=np.quantile(boot, [.025,.975]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/selective_adaptation"))
    parser.add_argument("--episodes", type=int, default=150)
    parser.add_argument("--contexts", type=int, default=100)
    parser.add_argument("--cal-contexts", type=int, default=120)
    args = parser.parse_args()
    rows, thresholds = experiment(args.episodes, args.contexts, args.cal_contexts)
    summary = summarize(rows)
    effects = [paired_effect(rows, args.contexts, a, b) for a,b in (
        ("selective","nominal"), ("selective","always_adapt"), ("always_adapt","nominal"))]
    report = dict(config=dict(train_seeds=TRAIN_SEEDS, calibration_seed=CAL_SEED,
        test_seed=TEST_SEED, regimes=REGIMES, noise=NOISES, window=WINDOW, prefix=PREFIX,
        burn=BURN, episodes=args.episodes, contexts=args.contexts, calibration_contexts=args.cal_contexts,
        horizons=HORIZONS, bootstrap_reps=5000, threshold_quantile=.95),
        provenance=dict(python=platform.python_version(), numpy=np.__version__, mujoco=mujoco.__version__),
        thresholds=thresholds, evaluations=len(rows), effects=effects, summary=summary)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"rows.csv.gz").write_bytes(gzip.compress(csv_bytes(rows), mtime=0))
    (args.out/"summary.csv").write_bytes(csv_bytes(summary))
    (args.out/"report.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k != "summary"}, indent=2))


if __name__ == "__main__":
    main()
