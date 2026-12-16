"""Controlled MuJoCo experiment: omitted actuator activation and action rankings.

This is an identification fixture, not a reconstruction of any real robot controller.
Install the optional simulator dependencies; run from the repository root.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import gzip
import io
import json
from pathlib import Path
import platform

import mujoco
import numpy as np

XML = """<mujoco model="actuator_memory_joint">
  <option timestep="0.01" gravity="0 0 -9.81" integrator="Euler"/>
  <worldbody>
    <body pos="0 0 1">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="0.1"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.04" mass="1"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <actuator>
    <general joint="hinge" dyntype="filterexact" dynprm="0.12"
             gainprm="1" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>"""
ACTIONS = (-1.0, 0.0, 1.0)
HORIZONS = (1, 5, 15, 30)
TRAIN_SEEDS = (100, 101, 102, 103, 104)
EVAL_SEED = 200
ACTIVATIONS = (-0.8, 0.8)


class Simulator:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        assert self.model.nq == self.model.nv == self.model.na == self.model.nu == 1

    def reset(self, state):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0], self.data.qvel[0], self.data.act[0] = state
        mujoco.mj_forward(self.model, self.data)

    def state(self):
        return np.array([self.data.qpos[0], self.data.qvel[0], self.data.act[0]])

    def step(self, action):
        self.data.ctrl[0] = action
        mujoco.mj_step(self.model, self.data)
        return self.state()

    def rollout(self, state, actions):
        self.reset(state)
        return np.array([self.step(action) for action in actions])


def features(state, action, memory):
    q, v = state[:2]
    base = [1.0, q, v, np.sin(q), np.cos(q), action]
    if memory:
        base.append(state[2])
    return np.array(base)


def train(sim, seed, n=3000):
    """Same one-step transitions for both models; only activation feature differs."""
    rng = np.random.default_rng(seed)
    states = rng.uniform([-0.8, -1.0, -1.0], [0.8, 1.0, 1.0], (n, 3))
    actions = rng.uniform(-1, 1, n)
    targets = np.array([sim.rollout(state, [action])[0] - state
                        for state, action in zip(states, actions)])
    models = {}
    for memory in (False, True):
        inputs = np.array([features(state, action, memory)
                           for state, action in zip(states, actions)])
        y = targets if memory else targets[:, :2]
        reg = np.eye(inputs.shape[1]) * 1e-8
        models[memory] = np.linalg.solve(inputs.T @ inputs + reg, inputs.T @ y)
    return models


def model_rollout(coef, state, actions, memory):
    current = np.array(state if memory else state[:2], dtype=float)
    trajectory = []
    for action in actions:
        current += features(current, action, memory) @ coef
        trajectory.append(current.copy())
    return np.array(trajectory)


def score(trajectory):
    # Terminal speed regulation: smaller is better. Angle is not in this cost.
    return float(trajectory[-1, 1] ** 2)


def optimal_set(costs, atol=1e-8):
    """Treat numerically indistinguishable actions as equally optimal."""
    values = np.asarray(costs)
    return set(np.flatnonzero(values <= np.min(values) + atol).tolist())


def experiment(n_train=3000, n_contexts=120, train_seeds=TRAIN_SEEDS, eval_seed=EVAL_SEED):
    if n_train < 10 or n_contexts < 1:
        raise ValueError("insufficient training transitions or evaluation contexts")
    if len(set(train_seeds)) != len(train_seeds) or not train_seeds or eval_seed in train_seeds:
        raise ValueError("training seeds must be unique and disjoint from evaluation seed")
    sim = Simulator()
    rng = np.random.default_rng(eval_seed)
    contexts = rng.uniform([-0.55, -0.8], [0.55, 0.8], (n_contexts, 2))
    # Every context is tested under both activation states, for every candidate.
    truth = {}
    for i, context in enumerate(contexts):
        for act in ACTIVATIONS:
            initial = np.array([*context, act])
            for action in ACTIONS:
                truth[i, act, action] = sim.rollout(initial, [action] * max(HORIZONS))
    rows = []
    for seed in train_seeds:
        models = train(sim, seed, n_train)
        for i, context in enumerate(contexts):
            for act in ACTIVATIONS:
                initial = np.array([*context, act])
                preds = {memory: [model_rollout(models[memory], initial,
                            [action] * max(HORIZONS), memory) for action in ACTIONS]
                         for memory in (False, True)}
                for horizon in HORIZONS:
                    true = [truth[i, act, action][:horizon] for action in ACTIONS]
                    true_costs = [score(t) for t in true]
                    truth_best = optimal_set(true_costs)
                    for memory in (False, True):
                        pred = [t[:horizon] for t in preds[memory]]
                        chosen = min(optimal_set([score(t) for t in pred]))
                        error = np.stack([p[:, :2] - t[:, :2] for p, t in zip(pred, true)])
                        rows.append(dict(training_seed=seed, context=i, activation=act,
                            horizon=horizon, model="with_activation" if memory else "state_only",
                            q_rmse=float(np.sqrt(np.mean(error[:, :, 0]**2))),
                            v_rmse=float(np.sqrt(np.mean(error[:, :, 1]**2))),
                            chosen_action=ACTIONS[chosen], oracle_actions=";".join(str(ACTIONS[j]) for j in sorted(truth_best)),
                            correct=chosen in truth_best,
                            regret=true_costs[chosen]-min(true_costs)))
    summary = []
    mechanism = []
    for horizon in HORIZONS:
        for i, context in enumerate(contexts):
            deltas = [abs(truth[i, ACTIVATIONS[0], a][horizon-1, 1] -
                          truth[i, ACTIVATIONS[1], a][horizon-1, 1]) for a in ACTIONS]
            oracle = [optimal_set([score(truth[i, act, action][:horizon]) for action in ACTIONS])
                      for act in ACTIVATIONS]
            mechanism.append(dict(context=i, horizon=horizon,
                mean_same_action_velocity_difference=float(np.mean(deltas)),
                oracle_ranking_reversal=oracle[0].isdisjoint(oracle[1])))
        mask = [m for m in mechanism if m["horizon"] == horizon]
        for name in ("state_only", "with_activation"):
            selected = [r for r in rows if r["horizon"] == horizon and r["model"] == name]
            summary.append(dict(horizon=horizon, model=name, cells=len(selected),
                mean_q_rmse=float(np.mean([r["q_rmse"] for r in selected])),
                mean_v_rmse=float(np.mean([r["v_rmse"] for r in selected])),
                accuracy=float(np.mean([r["correct"] for r in selected])),
                mean_regret=float(np.mean([r["regret"] for r in selected])),
                oracle_action_reversal_contexts=sum(m["oracle_ranking_reversal"] for m in mask),
                contexts=n_contexts,
                mean_velocity_difference=float(np.mean([m["mean_same_action_velocity_difference"] for m in mask]))))
    return dict(config=dict(n_train=n_train, n_contexts=n_contexts, train_seeds=list(train_seeds),
                    eval_seed=eval_seed, actions=list(ACTIONS), activations=list(ACTIVATIONS),
                    horizons=list(HORIZONS), tie_tolerance=1e-8),
                provenance=dict(mujoco=mujoco.__version__, numpy=np.__version__,
                    python=platform.python_version(), xml_sha256=hashlib.sha256(XML.encode()).hexdigest()),
                summary=summary, rows=rows, mechanism=mechanism)


def write_csv(path, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = stream.getvalue().encode()
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def accuracy_svg(summary):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="340" viewBox="0 0 760 340">',
             '<rect width="760" height="340" fill="white"/>',
             '<g font-family="sans-serif" font-size="13" fill="#222">',
             '<text x="380" y="28" font-size="18" font-weight="bold" text-anchor="middle">Candidate-action selection accuracy</text>',
             '<text x="380" y="48" text-anchor="middle">One-joint MuJoCo fixture · optimal-set membership</text>']
    for tick in range(0, 101, 25):
        y = 257 - 1.8*tick
        parts.append(f'<path d="M75 {y}H720" stroke="#ddd"/><text x="65" y="{y+4}" text-anchor="end">{tick}%</text>')
    for i, horizon in enumerate(HORIZONS):
        x = 110 + 195*i
        parts.append(f'<text x="{x}" y="279" text-anchor="middle">{horizon}</text>')
    for name,color,label,lx in [("state_only","#b45309","Physical state only",140),
                               ("with_activation","#155eaa","With actuator activation",415)]:
        data = [r for r in summary if r["model"] == name]
        coords = [(110+195*i, 257-180*r["accuracy"]) for i,r in enumerate(data)]
        points = " ".join(f"{x:.2f},{y:.2f}" for x,y in coords)
        parts.append(f'<polyline points="{points}" stroke="{color}" stroke-width="3" fill="none"/>')
        for x,y in coords:
            parts.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')
        parts.append(f'<path d="M{lx} 320h25" stroke="{color}" stroke-width="3"/><text x="{lx+31}" y="324">{label}</text>')
    parts.append('<text x="380" y="298" text-anchor="middle">Horizon (simulation steps)</text></g></svg>')
    return "\n".join(parts)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/actuator_memory"))
    args = parser.parse_args()
    report = experiment()
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in report["config"]["train_seeds"]:
        write_csv(args.out / f"rows_seed_{seed}.csv.gz",
                  [row for row in report["rows"] if row["training_seed"] == seed])
    del report["rows"]
    write_csv(args.out / "mechanism.csv", report.pop("mechanism"))
    write_csv(args.out / "summary.csv", report["summary"])
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out / "joint.xml").write_text(XML + "\n")
    (args.out / "accuracy.svg").write_text(accuracy_svg(report["summary"]))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
