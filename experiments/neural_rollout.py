"""CPU-only learned latent recurrent dynamics on a nonlinear hidden-actuator fixture.

No actuator labels are supplied to models. Test trajectories use disjoint seeds.
The synthetic fixture is not a MuJoCo or real-robot evaluation.
"""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path
import platform
import numpy as np

HISTORY=12
HORIZON=20
HORIZONS=(5,10,20)
TRAIN_SEEDS=(51,52,53)
TEST_SEED=601
REGIMES={"nominal":.15,"fast":.075,"slow":.30}
DT=.04

def dataset(seed,n,tau):
    rng=np.random.default_rng(seed)
    q,v,w=rng.uniform(-1,1,(3,n))
    actions=rng.uniform(-1,1,(n, (HISTORY+HORIZON+3)//4)).repeat(4,axis=1)[:,:HISTORY+HORIZON]
    states=[np.stack((q,v),axis=-1)]
    decay=np.exp(-DT/tau)
    for u in actions.T:
        # Nonlinear damped oscillator with hidden lagged actuation.
        v=v+DT*(-2*np.sin(q)-.2*v+2*w)
        q=q+DT*v
        w=decay*w+(1-decay)*u
        states.append(np.stack((q,v),axis=-1))
    s=np.stack(states,axis=1)
    history=np.concatenate((s[:,:HISTORY],actions[:,:HISTORY,None]),axis=-1)
    current=s[:,HISTORY]
    future=s[:,HISTORY+1:]
    return history,current,actions[:,HISTORY:],future

def features(hist,current,use_history):
    return np.concatenate((hist.reshape(len(hist),-1),current),axis=1) if use_history else current

class Neural:
    """Trainable history encoder, recurrent latent transition, linear readout."""
    def __init__(self,dim,seed,width=48):
        r=np.random.default_rng(seed)
        self.p=[r.normal(0,.3/np.sqrt(dim),(dim,width)),np.zeros(width),
                r.normal(0,.5/np.sqrt(width),(width,width)),r.normal(0,.2,(1,width)),
                np.zeros(width),r.normal(0,.1/np.sqrt(width),(width,2)),np.zeros(2)]
        self.m=[np.zeros_like(p) for p in self.p]
        self.v=[np.zeros_like(p) for p in self.p]
        self.step=0

    def forward(self,x,u):
        e,eb,r,a,b,o,ob=self.p
        h=[np.tanh(x@e+eb)]
        for t in range(u.shape[1]):
            h.append(np.tanh(h[-1]@r+u[:,t,None]@a+b))
        hs=np.stack(h[1:],axis=1)
        return hs@o+ob,h

    def train(self,x,u,target,epochs=80,batch=64,seed=1):
        rng=np.random.default_rng(seed)
        for _ in range(epochs):
            for idx in np.array_split(rng.permutation(len(x)),int(np.ceil(len(x)/batch))):
                xb,ub,y=x[idx],u[idx],target[idx]
                pred,h=self.forward(xb,ub)
                err=2*(pred-y)/y.size
                e,eb,r,a,b,o,ob=self.p
                g=[np.zeros_like(p) for p in self.p]
                g[5]=np.einsum("bti,btj->ij",np.stack(h[1:],axis=1),err)
                g[6]=err.sum(axis=(0,1))
                dh=np.zeros_like(h[0])
                for t in reversed(range(ub.shape[1])):
                    dz=(dh+err[:,t]@o.T)*(1-h[t+1]**2)
                    g[2]+=h[t].T@dz
                    g[3]+=ub[:,t,None].T@dz
                    g[4]+=dz.sum(axis=0)
                    dh=dz@r.T
                dz=dh*(1-h[0]**2)
                g[0]=xb.T@dz
                g[1]=dz.sum(axis=0)
                self.step+=1
                for i,p in enumerate(self.p):
                    self.m[i]=.9*self.m[i]+.1*g[i]
                    self.v[i]=.999*self.v[i]+.001*g[i]**2
                    p-=.003*(self.m[i]/(1-.9**self.step))/(np.sqrt(self.v[i]/(1-.999**self.step))+1e-8)
        return self

def affine_fit(hist,current,actions,target):
    # Direct per-horizon affine prediction from the same history and known future actions up to that step.
    base=features(hist,current,True)
    coefficients=[]
    for t in range(actions.shape[1]):
        x=np.c_[base,actions[:,:t+1],np.ones(len(base))]
        coefficients.append(np.linalg.solve(x.T@x+1e-3*np.eye(x.shape[1]),x.T@target[:,t]))
    return coefficients

def affine_predict(coef,hist,current,actions):
    base=features(hist,current,True)
    return np.stack([np.c_[base,actions[:,:t+1],np.ones(len(base))]@c for t,c in enumerate(coef)],axis=1)

def run(n_train=1024,n_test=128,epochs=80,seeds=TRAIN_SEEDS):
    rows=[]
    for seed in seeds:
        hist,current,u,y=dataset(seed,n_train,REGIMES["nominal"])
        delta=y-current[:,None]
        affine=affine_fit(hist,current,u,delta)
        models={}
        for history in (False,True):
            x=features(hist,current,history)
            models[history]=Neural(x.shape[1],seed).train(x,u,delta,epochs=epochs,seed=seed)
        for regime,tau in REGIMES.items():
            h,c,a,truth=dataset(TEST_SEED,n_test,tau)
            predictions={"persistence":np.broadcast_to(c[:,None],truth.shape),
                         "affine_history":c[:,None]+affine_predict(affine,h,c,a)}
            for history,model in models.items():
                predictions["neural_history" if history else "neural_state"]=c[:,None]+model.forward(features(h,c,history),a)[0]
            for mode,pred in predictions.items():
                if not np.isfinite(pred).all():
                    raise RuntimeError("nonfinite prediction")
                for horizon in HORIZONS:
                    err=pred[:,:horizon]-truth[:,:horizon]
                    for i,e in enumerate(err):
                        rows.append(dict(seed=seed,regime=regime,mode=mode,context=i,horizon=horizon,
                                         rollout_rmse=float(np.sqrt(np.mean(e**2))),
                                         terminal_rmse=float(np.sqrt(np.mean(e[-1]**2)))))
    summary=[]
    for regime in REGIMES:
        for mode in ("persistence","affine_history","neural_state","neural_history"):
            for h in HORIZONS:
                cells=[r for r in rows if (r["regime"],r["mode"],r["horizon"])==(regime,mode,h)]
                summary.append(dict(regime=regime,mode=mode,horizon=h,cells=len(cells),
                                    rollout_rmse=float(np.mean([r["rollout_rmse"] for r in cells])),
                                    terminal_rmse=float(np.mean([r["terminal_rmse"] for r in cells]))))
    return dict(config=dict(train_seeds=list(seeds),test_seed=TEST_SEED,n_train=n_train,n_test=n_test,
                            epochs=epochs,history=HISTORY,horizons=HORIZONS,tau=REGIMES,dt=DT,width=48),
                provenance=dict(numpy=np.__version__,python=platform.python_version()),summary=summary,rows=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("results/neural_rollout"))
    args=p.parse_args()
    report=run()
    rows=report.pop("rows")
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in [("summary",report["summary"])]+[(f"rows_{seed}",[r for r in rows if r["seed"]==seed]) for seed in TRAIN_SEEDS]:
        f=io.StringIO(newline="")
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
        w.writeheader();w.writerows(data)
        if name.startswith("rows_"):
            (args.out/f"{name}.csv.gz").write_bytes(gzip.compress(f.getvalue().encode(),mtime=0))
        else:
            (args.out/"summary.csv").write_text(f.getvalue())
    (args.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":
    main()
