"""Simulation-only 2-DOF arm behaviour cloning and dataset quality benchmark."""
import argparse
import json
from pathlib import Path
import warnings
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
import joblib

LIMIT = 0.15
TOL = 0.06

def fk(q):
    q = np.asarray(q)
    a, b = q[..., 0], q[..., 0] + q[..., 1]
    return np.stack((np.cos(a) + 0.8*np.cos(b), np.sin(a) + 0.8*np.sin(b)), axis=-1)

def features(q, goal):
    return np.concatenate((np.sin(q), np.cos(q), goal - fk(q)), axis=-1)

def expert(q, goal):
    a, b = q[..., 0], q[..., 0] + q[..., 1]
    J = np.stack((np.stack((-np.sin(a)-0.8*np.sin(b), -0.8*np.sin(b)), -1),
                  np.stack((np.cos(a)+0.8*np.cos(b), 0.8*np.cos(b)), -1)), -2)
    error = (goal - fk(q))[..., None]
    dq = np.linalg.solve(np.swapaxes(J,-1,-2) @ J + 0.08**2*np.eye(2),
                         np.swapaxes(J,-1,-2) @ error)[...,0]
    return np.clip(0.45*dq, -LIMIT, LIMIT)

def scenarios(n, seed):
    rng = np.random.default_rng(seed)
    q = rng.uniform(-2.4,2.4,(n,2))
    q[:,1] += np.where(q[:,1]>=0,0.25,-0.25)
    target = q + rng.uniform(-0.7,0.7,(n,2))
    return q, fk(target)

def dataset(n, seed):
    q, goal = scenarios(n, seed)
    return features(q, goal), expert(q, goal)

def inject(x,y,seed):
    rng = np.random.default_rng(seed)
    x,y = x.copy(), y.copy()
    ids = rng.permutation(len(x))
    m = len(x)//20
    x[ids[:m], 0] = np.nan
    y[ids[m:2*m], 0] = LIMIT*8
    return np.concatenate((x,x[ids[2*m:3*m]])), np.concatenate((y,y[ids[2*m:3*m]]))

def clean(x,y):
    finite = np.isfinite(x).all(1) & np.isfinite(y).all(1)
    bounded = (np.abs(y) <= LIMIT + 1e-9).all(1)
    valid = finite & bounded
    rows = np.column_stack((x[valid],y[valid]))
    _, ix = np.unique(rows,axis=0,return_index=True)
    ix = np.sort(ix)
    return x[valid][ix], y[valid][ix], {
        "raw_rows":len(x), "nonfinite_rows":int((~finite).sum()),
        "out_of_bounds_rows":int((finite & ~bounded).sum()),
        "duplicate_rows":int(valid.sum()-len(ix)), "retained_rows":len(ix)}

def rollout(predict,n,seed,steps=60):
    q,goal = scenarios(n,seed)
    initial = np.linalg.norm(fk(q)-goal,axis=1)
    reached = initial <= TOL
    for _ in range(steps):
        action = np.clip(predict(q,goal), -LIMIT,LIMIT)
        q += np.where(reached[:,None],0,action)
        reached |= np.linalg.norm(fk(q)-goal,axis=1)<=TOL
    error = np.linalg.norm(fk(q)-goal,axis=1)
    return {"episodes":n,"success_rate":float(reached.mean()),
            "mean_final_error":float(error.mean()),
            "p95_final_error":float(np.percentile(error,95)),
            "failed_episodes":int((~reached).sum())}

def main(out,n):
    out.mkdir(parents=True,exist_ok=True)
    x,y = dataset(n,101)
    x,y = inject(x,y,202)
    xc,yc,qc = clean(x,y)
    xv,yv = dataset(1000,303)
    xt,yt = dataset(2000,505)
    metrics = {"environment":"synthetic planar two-joint arm; not real hardware",
               "success_tolerance":TOL,"quality_audit":qc,
               "train_seed":101,"validation_seed":404,"test_seed":606,
               "candidates":[]}
    models=[]
    for hidden,alpha in [((32,32),0.001),((64,64),0.001),((64,64),0.01)]:
        model=make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=hidden,
             alpha=alpha, max_iter=100, early_stopping=True, random_state=17,
             learning_rate_init=0.002, batch_size=128))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",ConvergenceWarning)
            model.fit(xc,yc)
        val = rollout(lambda q,g:model.predict(features(q,g)),200,404)
        metrics["candidates"].append({"hidden":list(hidden),"alpha":alpha,
              "validation_action_mae":float(np.abs(model.predict(xv)-yv).mean()),
              "validation_rollout":val})
        models.append(model)
    best = min(range(len(models)), key=lambda i:(
       -metrics["candidates"][i]["validation_rollout"]["success_rate"],
       metrics["candidates"][i]["validation_rollout"]["mean_final_error"]))
    model=models[best]
    metrics["selected_index"]=best
    metrics["test"] = rollout(lambda q,g:model.predict(features(q,g)),300,606)
    metrics["test"]["action_mae"]=float(np.abs(model.predict(xt)-yt).mean())
    metrics["expert_test"]=rollout(expert,300,606)
    metrics["zero_action_test"]=rollout(lambda q,g:np.zeros_like(q),300,606)
    joblib.dump(model,out/"policy.joblib")
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps(metrics,indent=2))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples",type=int,default=12000)
    parser.add_argument("--out",type=Path,default=Path("results"))
    args=parser.parse_args()
    main(args.out,args.samples)
