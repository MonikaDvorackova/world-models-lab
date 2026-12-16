"""Held-out actuator time-constant shift and per-history adaptation.

Train only on the nominal simulator; identify decay from inferred consecutive
pre-transition activations, without evaluation activation labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform

import mujoco
import numpy as np

from experiments.history_observer import (
    ACTIONS, DT, TAU, XML, HORIZONS, Simulator, FeatureRidge, episode,
    state_features, observer_features, optimal_set, csv_bytes,
)

REGIMES = {"nominal": (0.12, 0.20), "fast": (0.06, 0.10),
           "slow": (0.24, 0.40), "asymmetric": (0.06, 0.40)}
MODES = ("state_only", "command_nominal", "observer_nominal",
         "observer_adaptive", "observer_known_tau", "observer_nominal_fit",
         "observer_adaptive_fit", "observer_known_tau_fit", "oracle")
WINDOW = 24
TAU_BOUNDS = (0.04, 0.60)
SEEDS = (100, 101, 102)


class ShiftSimulator(Simulator):
    def __init__(self, tau):
        super().__init__()
        self.model.actuator_dynprm[:, 0] = tau


def fit(seed, episodes):
    sim = Simulator()
    rng = np.random.default_rng(seed)
    trajectories = [episode(sim, rng, 50) for _ in range(episodes)]
    before = np.concatenate([x[:-1] for x, u in trajectories])
    after = np.concatenate([x[1:] for x, u in trajectories])
    u = np.concatenate([u for x, u in trajectories])
    delta = after[:, :4] - before[:, :4]
    # Before-activation labels avoid assuming a nominal decay in the observer.
    return (FeatureRidge(state_features(before, u, False), delta, seed),
            FeatureRidge(state_features(before, u, True), delta, seed),
            FeatureRidge(observer_features(before, after, u), before[:, 4:], seed))


def identify_decay(w, u):
    """Fit w[t+1]-u[t] = decay*(w[t]-u[t]) independently per context/joint.

    A nominal fallback is used if a joint has insufficient excitation.
    The bounds are fixed before evaluation and shared across regimes.
    """
    x = w[:, :-1] - u[:, :-1]
    y = w[:, 1:] - u[:, :-1]
    denominator = np.sum(x*x, axis=1)
    nominal = np.exp(-DT / TAU)
    decay = np.broadcast_to(nominal, denominator.shape).copy()
    np.divide(np.sum(x*y, axis=1), denominator, out=decay, where=denominator > 1e-4)
    return np.clip(decay, *np.exp(-DT / np.asarray(TAU_BOUNDS)))


def estimate(observer, states, commands):
    """Shape [context, time, joint]; ignores hidden labels even if supplied."""
    states = states[..., :4]
    w = np.clip(observer.predict(observer_features(
        states[:, :-1], states[:, 1:], commands)), -1, 1)
    return w, identify_decay(w, commands)


def trajectory_fit(w, u, decay_grid):
    """Fit bounded initial activation by least squares for each candidate decay.

    Returns the selected decay and the activation at the forecast boundary.
    Fits all observed pre-transition estimates rather than regressing noisy pairs.
    Candidate grid is per context and joint, with shape [grid, context, joint].
    """
    powers = [np.ones_like(decay_grid)]
    forced = [np.zeros_like(decay_grid)]
    for t in range(w.shape[1]-1):
        powers.append(powers[-1]*decay_grid)
        forced.append(propagate(forced[-1], u[None,:,t], decay_grid))
    a = np.stack(powers, axis=-1)
    b = np.stack(forced, axis=-1)
    target = w.transpose(0,2,1)[None]
    initial = np.clip(np.sum(a*(target-b), axis=-1)/np.sum(a*a, axis=-1), -1, 1)
    mse = np.mean((a*initial[...,None]+b-target)**2, axis=-1)
    winner = np.argmin(mse, axis=0)[None]
    decay = np.take_along_axis(decay_grid, winner, axis=0)[0]
    last = np.take_along_axis(a[..., -1]*initial+b[..., -1], winner, axis=0)[0]
    return decay, propagate(last, u[:, -1], decay)


def propagate(w, u, decay):
    return w * decay + u * (1-decay)


def forecast(model, initial, decay, memory):
    current = np.broadcast_to(initial[:, None], (len(initial), len(ACTIONS), initial.shape[-1])).copy()
    u = np.broadcast_to(ACTIONS[None], (len(initial), len(ACTIONS), 2))
    predictions, clipped = [], []
    for _ in range(max(HORIZONS)):
        f = state_features(current, u, memory)
        clipped.append(np.any(np.abs((f-model.mean)/model.scale) > 5, axis=-1))
        current[..., :4] += model.predict(f)
        if memory:
            current[..., 4:] = propagate(current[..., 4:], u, decay[:, None])
        predictions.append(current[..., :4].copy())
    return np.stack(predictions, axis=2), np.stack(clipped, axis=2)


def experiment(episodes=200, contexts=60, seeds=SEEDS, eval_seed=400, *,
               regimes=None, noise_levels=(0., .01)):
    regimes = REGIMES if regimes is None else regimes
    if not regimes or not noise_levels or len(set(noise_levels)) != len(noise_levels):
        raise ValueError("need unique noise levels and nonempty regimes")
    if any(not np.isfinite(n) or n < 0 for n in noise_levels):
        raise ValueError("invalid noise level")
    if any(np.shape(tau) != (2,) or not np.all(np.isfinite(tau)) or np.any(np.asarray(tau) <= 0) for tau in regimes.values()):
        raise ValueError("invalid time constants")
    if episodes < 2 or contexts < 1 or not seeds or len(set(seeds)) != len(seeds) or eval_seed in seeds:
        raise ValueError("invalid training/evaluation split")
    fitted = {seed: fit(seed, episodes) for seed in seeds}
    rows = []
    for regime, tau in regimes.items():
        sim = ShiftSimulator(tau)
        rng = np.random.default_rng(eval_seed)
        trajectories = [episode(sim, rng, int(rng.integers(WINDOW, 61))) for _ in range(contexts)]
        hist = np.array([s[-WINDOW-1:] for s, u in trajectories])
        commands = np.array([u[-WINDOW:] for s, u in trajectories])
        initial = hist[:, -1]
        truth = np.array([[sim.rollout(s, u, max(HORIZONS))[:, :4]
                           for u in ACTIONS] for s in initial])
        nominal = np.broadcast_to(np.exp(-DT/TAU), (contexts, 2))
        known = np.broadcast_to(np.exp(-DT/np.asarray(tau)), (contexts, 2))
        # Physical state at forecast start remains exact; noise applies to observer history.
        noise = np.random.default_rng(eval_seed+1).normal(size=hist[:, :, 2:4].shape)
        for std in noise_levels:
            observed = hist.copy()
            observed[:, :, 2:4] += std*noise
            for seed, (base, augmented, observer) in fitted.items():
                estimates, inferred = estimate(observer, observed, commands)
                grid_tau = np.geomspace(*TAU_BOUNDS, 80)
                grid = np.broadcast_to(np.exp(-DT/grid_tau)[:,None,None], (len(grid_tau), contexts, 2))
                smooth = {"observer_nominal_fit": trajectory_fit(estimates, commands, nominal[None]),
                          "observer_adaptive_fit": trajectory_fit(estimates, commands, grid),
                          "observer_known_tau_fit": trajectory_fit(estimates, commands, known[None])}
                for mode in MODES:
                    decay = inferred if mode == "observer_adaptive" else (
                        known if mode in ("observer_known_tau", "oracle") else nominal)
                    if mode == "state_only":
                        start = initial[:, :4]
                        w = None
                    else:
                        if mode in smooth:
                            decay, w = smooth[mode]
                        elif mode == "oracle":
                            w = initial[:, 4:]
                        elif mode == "command_nominal":
                            w = np.zeros((contexts, 2))
                            for u in commands.transpose(1, 0, 2):
                                w = propagate(w, u, decay)
                        else:
                            # Same inferred pre-transition activation for all observer variants.
                            w = propagate(estimates[:, -1], commands[:, -1], decay)
                        start = np.concatenate((initial[:, :4], w), axis=-1)
                    pred, clipped = forecast(base if w is None else augmented, start, decay, w is not None)
                    if not np.isfinite(pred).all():
                        raise RuntimeError(f"nonfinite rollout: {regime}/{mode}/{seed}")
                    for h in HORIZONS:
                        costs = np.sum(truth[:, :, h-1, 2:4]**2, axis=-1)
                        pc = np.sum(pred[:, :, h-1, 2:4]**2, axis=-1)
                        selected = np.argmax(optimal_set(pc), axis=-1)
                        correct = optimal_set(costs)
                        for i,j in enumerate(selected):
                            rows.append(dict(regime=regime, noise=std, seed=seed, context=i,
                                mode=mode, horizon=h, chosen=int(j), correct=int(correct[i,j]),
                                true_cost=float(costs[i,j]), optimal_cost=float(costs[i].min()),
                                regret=float(costs[i,j]-costs[i].min()),
                                velocity_rmse=float(np.sqrt(np.mean((pred[i,:,:h,2:4]-truth[i,:,:h,2:4])**2))),
                                activation_rmse=None if w is None else float(np.sqrt(np.mean((w[i]-initial[i,4:])**2))),
                                tau1=None if w is None else float(-DT/np.log(decay[i,0])),
                                tau2=None if w is None else float(-DT/np.log(decay[i,1])),
                                clipped_fraction=float(clipped[i,:,:h].mean())))
    summary = []
    for regime in regimes:
        for std in noise_levels:
            for mode in MODES:
                for h in HORIZONS:
                    cells = [r for r in rows if (r["regime"],r["noise"],r["mode"],r["horizon"]) == (regime,std,mode,h)]
                    summary.append(dict(regime=regime, noise=std, mode=mode, horizon=h,
                        cells=len(cells), **{k: float(np.mean([r[k] for r in cells])) if cells[0][k] is not None else None
                        for k in ("correct","regret","velocity_rmse","activation_rmse","tau1","tau2","clipped_fraction")}))
    return {"config": {"regimes": regimes, "window": WINDOW, "tau_bounds": TAU_BOUNDS, "tau_grid_points": 80,
                        "train_seeds": list(seeds), "eval_seed": eval_seed,
                        "episodes": episodes, "contexts": contexts, "actions": ACTIONS.tolist(),
                        "horizons": HORIZONS, "velocity_history_noise": list(noise_levels)},
            "provenance": {"mujoco": mujoco.__version__, "numpy": np.__version__,
                           "python": platform.python_version(), "nominal_xml_sha256": hashlib.sha256(XML.encode()).hexdigest()},
            "summary": summary, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/actuator_shift"))
    args = parser.parse_args()
    report = experiment()
    args.out.mkdir(parents=True, exist_ok=True)
    import gzip
    rows = report.pop("rows")
    for regime in REGIMES:
        for seed in SEEDS:
            subset = [r for r in rows if r["regime"] == regime and r["seed"] == seed]
            (args.out / f"{regime}_{seed}.csv.gz").write_bytes(gzip.compress(csv_bytes(subset), mtime=0))
    (args.out / "report.json").write_text(json.dumps(report, indent=2)+"\n")
    (args.out / "summary.csv").write_bytes(csv_bytes(report["summary"]))


if __name__ == "__main__":
    main()
