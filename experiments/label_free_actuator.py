"""Known-mechanics observer without hidden activation training labels.

Exploratory: compare torque-window fitting and a temporal holdout gate.
Only the privileged comparison and simulator scoring use activation labels.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from experiments.history_observer import (
    ACTIONS, DT, TAU, Simulator, FeatureRidge, episode, observer_features,
    state_features, optimal_set, csv_bytes,
)
from experiments.actuator_shift import (
    ShiftSimulator, forecast, propagate, trajectory_fit, TAU_BOUNDS,
)

REGIMES = {"nominal": (.12,.20), "mild_mixed": (.15,.16),
           "strong_asymmetric": (.32,.08), "uniform_fast": (.07,.11)}
NOISE = ((.01, .0002), (.025, .0005))  # velocity and position noise
SEEDS = (120,121,122)
EVAL_SEED = 1200
WINDOW = 30
PREFIX = 20
HORIZONS = (15,30)
MODES = ("supervised_nominal", "supervised_adaptive", "physics_nominal",
         "physics_adaptive_direct", "physics_adaptive_integrated",
         "physics_gated", "oracle")
GATE_RATIO = .8


class InverseObserver:
    """Known nominal mechanics, Euler implicit-damping correction, no act reads."""
    def __init__(self):
        self.sim = Simulator()
        m = self.sim.model
        self.damping = np.diag(m.dof_damping.copy())
        self.gain = m.actuator_gainprm[:,0].copy()

    def estimate(self, history):
        history = np.asarray(history)[..., :4]
        flat = history.reshape(-1, history.shape[-2],4)
        w = np.empty((len(flat),flat.shape[1]-1,2))
        m,d = self.sim.model,self.sim.data
        mass = np.zeros((2,2))
        for i, sequence in enumerate(flat):
            for t,(a,b) in enumerate(zip(sequence[:-1],sequence[1:])):
                self.sim.reset(np.r_[a,[0.,0.]])
                mujoco.mj_fullM(m,mass,d.qM)
                accel = (b[2:4]-a[2:4])/DT
                w[i,t] = ((mass+DT*self.damping)@accel+d.qfrc_bias-d.qfrc_passive)/self.gain
        return w.reshape(*history.shape[:-2],history.shape[-2]-1,2)


def fit_models(seed, episodes):
    sim = Simulator()
    rng = np.random.default_rng(seed)
    trajectories = [episode(sim,rng,50) for _ in range(episodes)]
    states = np.array([s for s,u in trajectories])
    commands = np.array([u for s,u in trajectories])
    observed = states[..., :4].copy()
    # The label-free fit consumes only observed physical state and commands.
    pseudo = InverseObserver().estimate(observed)
    before = observed[:,:-1].reshape(-1,4)
    after = observed[:,1:].reshape(-1,4)
    u = commands.reshape(-1,2)
    delta = after-before
    label_free = FeatureRidge(state_features(np.c_[before,pseudo.reshape(-1,2)],u,True),delta,seed)
    # Privileged comparator uses identical trajectories.
    labels = states[:,:-1,4:].reshape(-1,2)
    supervised = FeatureRidge(state_features(np.c_[before,labels],u,True),delta,seed)
    observer = FeatureRidge(observer_features(before,after,u),labels,seed)
    return label_free,supervised,observer


def integrated_fit(w,u,grid):
    """Fit cumulative torque residuals rather than noisy finite differences."""
    powers=[np.ones_like(grid)]
    forced=[np.zeros_like(grid)]
    for t in range(w.shape[1]-1):
        powers.append(powers[-1]*grid)
        forced.append(propagate(forced[-1],u[None,:,t],grid))
    a,b=np.stack(powers,axis=-1),np.stack(forced,axis=-1)
    target=w.transpose(0,2,1)[None]
    ca=np.cumsum(a,axis=-1)
    cb=np.cumsum(target-b,axis=-1)
    initial=np.clip(np.sum(ca*cb,axis=-1)/np.sum(ca*ca,axis=-1),-1,1)
    residual=np.mean((ca*initial[...,None]-cb)**2,axis=-1)
    idx=np.argmin(residual,axis=0)[None]
    decay=np.take_along_axis(grid,idx,axis=0)[0]
    last=np.take_along_axis(a[...,-1]*initial+b[...,-1],idx,axis=0)[0]
    return decay,propagate(last,u[:,-1],decay)


def holdout_error(w,u,decay,start):
    predictions=[]
    for t in range(w.shape[1]):
        predictions.append(start)
        start=propagate(start,u[:,t],decay)
    return np.mean(np.cumsum(np.stack(predictions,axis=1)-w,axis=1)**2,axis=1)


def gate(w,u,nominal,grid):
    # Fit only the prefix, compare predictions on the unseen suffix.
    dn,wn=integrated_fit(w[:,:PREFIX],u[:,:PREFIX],nominal[None])
    da,wa=integrated_fit(w[:,:PREFIX],u[:,:PREFIX],grid)
    err_n=holdout_error(w[:,PREFIX:],u[:,PREFIX:],dn,wn)
    err_a=holdout_error(w[:,PREFIX:],u[:,PREFIX:],da,wa)
    choose=err_a < GATE_RATIO*err_n
    dn,wn=integrated_fit(w,u,nominal[None])
    da,wa=integrated_fit(w,u,grid)
    return np.where(choose,da,dn),np.where(choose,wa,wn),choose


def experiment(episodes=200,contexts=60,seeds=SEEDS,eval_seed=EVAL_SEED):
    if contexts<1 or episodes<2 or not seeds or len(set(seeds))!=len(seeds) or eval_seed in seeds:
        raise ValueError("invalid split")
    models={seed:fit_models(seed,episodes) for seed in seeds}
    observer=InverseObserver()
    rows=[]
    for regime,tau in REGIMES.items():
        sim=ShiftSimulator(tau)
        rng=np.random.default_rng(eval_seed)
        trajectories=[episode(sim,rng,int(rng.integers(WINDOW,61))) for _ in range(contexts)]
        hist=np.array([s[-WINDOW-1:] for s,u in trajectories])
        u=np.array([u[-WINDOW:] for s,u in trajectories])
        initial=hist[:,-1]
        truth=np.array([[sim.rollout(s,a,max(HORIZONS))[:,:4] for a in ACTIONS] for s in initial])
        nominal=np.broadcast_to(np.exp(-DT/TAU),(contexts,2))
        known=np.broadcast_to(np.exp(-DT/np.asarray(tau)),(contexts,2))
        grid=np.broadcast_to(np.exp(-DT/np.geomspace(*TAU_BOUNDS,80))[:,None,None],(80,contexts,2))
        noise=np.random.default_rng(eval_seed+1).normal(size=hist[:,:,:4].shape)
        for v_noise,q_noise in NOISE:
            obs=hist[:,:,:4].copy()+noise*np.array([q_noise,q_noise,v_noise,v_noise])
            pseudo=observer.estimate(obs)
            # Unclipped inverse estimates: clipping would bias the integrated residual.
            d_g,w_g,selected=gate(pseudo,u,nominal,grid)
            physics={"physics_nominal":integrated_fit(pseudo,u,nominal[None]),
                     "physics_adaptive_direct":trajectory_fit(pseudo,u,grid),
                     "physics_adaptive_integrated":integrated_fit(pseudo,u,grid),
                     "physics_gated":(d_g,w_g)}
            for seed,(label_free,supervised,learned) in models.items():
                estimates=np.clip(learned.predict(observer_features(obs[:,:-1],obs[:,1:],u)),-1,1)
                states={**physics,"supervised_nominal":trajectory_fit(estimates,u,nominal[None]),
                        "supervised_adaptive":trajectory_fit(estimates,u,grid),"oracle":(known,initial[:,4:])}
                for mode in MODES:
                    decay,w=states[mode]
                    model=label_free if mode.startswith("physics") else supervised
                    pred,clipped=forecast(model,np.c_[initial[:,:4],w],decay,True)
                    if not np.isfinite(pred).all():
                        raise RuntimeError(f"nonfinite rollout: {regime}/{mode}")
                    for h in HORIZONS:
                        costs=np.sum(truth[:,:,h-1,2:4]**2,axis=-1)
                        choices=np.argmax(optimal_set(np.sum(pred[:,:,h-1,2:4]**2,axis=-1)),axis=-1)
                        opt=optimal_set(costs)
                        for i,j in enumerate(choices):
                            rows.append(dict(regime=regime,velocity_noise=v_noise,position_noise=q_noise,
                                seed=seed,context=i,mode=mode,horizon=h,chosen=int(j),correct=int(opt[i,j]),
                                true_cost=float(costs[i,j]),optimal_cost=float(costs[i].min()),
                                regret=float(costs[i,j]-costs[i].min()),
                                velocity_rmse=float(np.sqrt(np.mean((pred[i,:,:h,2:4]-truth[i,:,:h,2:4])**2))),
                                activation_rmse=float(np.sqrt(np.mean((w[i]-initial[i,4:])**2))),
                                tau1=float(-DT/np.log(decay[i,0])),tau2=float(-DT/np.log(decay[i,1])),
                                gate_joint_fraction=float(selected[i].mean()) if mode=="physics_gated" else None,
                                clipped_fraction=float(clipped[i,:,:h].mean())))
    summary=[]
    for regime in REGIMES:
        for vn,qn in NOISE:
            for mode in MODES:
                for h in HORIZONS:
                    cells=[r for r in rows if (r["regime"],r["velocity_noise"],r["mode"],r["horizon"])==(regime,vn,mode,h)]
                    summary.append(dict(regime=regime,velocity_noise=vn,position_noise=qn,mode=mode,horizon=h,
                        cells=len(cells),**{k:float(np.mean([r[k] for r in cells])) if cells[0][k] is not None else None
                        for k in ("correct","regret","velocity_rmse","activation_rmse","tau1","tau2","gate_joint_fraction","clipped_fraction")}))
    return dict(config=dict(regimes=REGIMES,noise=NOISE,training_seeds=list(seeds),evaluation_seed=eval_seed,
                            contexts=contexts,episodes=episodes,window=WINDOW,prefix=PREFIX,gate_ratio=GATE_RATIO,
                            time_constant_bounds=TAU_BOUNDS,grid_points=80,horizons=HORIZONS,actions=ACTIONS.tolist()),
                provenance=dict(mujoco=mujoco.__version__,numpy=np.__version__,
                                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
                rows=rows,summary=summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("results/label_free_actuator"))
    args=parser.parse_args()
    report=experiment()
    args.out.mkdir(parents=True,exist_ok=True)
    rows=report.pop("rows")
    for regime in REGIMES:
        for seed in SEEDS:
            subset=[r for r in rows if r["regime"]==regime and r["seed"]==seed]
            (args.out/f"{regime}_{seed}.csv.gz").write_bytes(gzip.compress(csv_bytes(subset),mtime=0))
    (args.out/"summary.csv").write_bytes(csv_bytes(report["summary"]))
    (args.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
