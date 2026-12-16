"""Frozen holdout protocol for the previously explored actuator adaptation."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.actuator_shift import experiment
from experiments.history_observer import csv_bytes

PROTOCOL = Path(__file__).resolve().parents[1] / "protocols/actuator_shift_validation.json"


def paired_effect(rows, protocol, regimes, noise, horizon):
    """Average matched decisions over seeds/regimes, bootstrap context blocks."""
    keys = [(regime, seed, context) for regime in regimes
            for seed in protocol["train_seeds"] for context in range(protocol["contexts"])]
    modes = (protocol["baseline_mode"], protocol["adaptive_mode"])
    lookup = {}
    for r in rows:
        if r["regime"] in regimes and r["noise"] == noise and r["horizon"] == horizon and r["mode"] in modes:
            key = (r["mode"], r["regime"], r["seed"], r["context"])
            if key in lookup:
                raise ValueError(f"duplicate decision: {key}")
            lookup[key] = r
    if len(lookup) != len(keys)*2:
        raise ValueError("incomplete pair grid")
    shape = (len(regimes), len(protocol["train_seeds"]), protocol["contexts"])
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    indices = rng.integers(0, protocol["contexts"], (protocol["bootstrap_draws"], protocol["contexts"]))
    output = dict(regimes=list(regimes), noise=noise, horizon=horizon,
                  independent_context_blocks=protocol["contexts"], paired_cells=len(keys))
    for metric in ("correct", "regret"):
        base, adapt = (np.array([lookup[(m,*k)][metric] for k in keys]).reshape(shape) for m in modes)
        differences = (adapt-base).mean(axis=(0,1))
        bootstrap = differences[indices].mean(axis=1)
        output[metric] = dict(baseline=float(base.mean()), adaptive=float(adapt.mean()),
                              difference=float(differences.mean()),
                              ci95=np.quantile(bootstrap,[.025,.975]).tolist(),
                              per_training_seed=(adapt-base).mean(axis=(0,2)).tolist())
    return output


def run(protocol):
    report = experiment(episodes=protocol["training_episodes"], contexts=protocol["contexts"],
                        seeds=tuple(protocol["train_seeds"]), eval_seed=protocol["evaluation_seed"],
                        regimes=protocol["regimes"], noise_levels=tuple(protocol["noise_levels"]))
    rows = report["rows"]
    report["effects"] = [paired_effect(rows, protocol, protocol["primary_regimes"],
                                         protocol["primary_noise"], protocol["primary_horizon"])]
    for noise in protocol["noise_levels"]:
        for regime in protocol["regimes"]:
            report["effects"].append(paired_effect(rows, protocol, [regime], noise, protocol["primary_horizon"]))
    report["protocol"] = protocol
    report["protocol_sha256"] = hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/actuator_shift_validation"))
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text())
    report = run(protocol)
    rows = report.pop("rows")
    args.out.mkdir(parents=True, exist_ok=True)
    for regime in protocol["regimes"]:
        for seed in protocol["train_seeds"]:
            subset = [r for r in rows if r["regime"] == regime and r["seed"] == seed]
            (args.out / f"{regime}_{seed}.csv.gz").write_bytes(gzip.compress(csv_bytes(subset), mtime=0))
    (args.out / "summary.csv").write_bytes(csv_bytes(report["summary"]))
    (args.out / "report.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
