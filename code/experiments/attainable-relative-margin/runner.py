"""Replay immutable E14 step-30 checkpoints; no optimizer or Test access."""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from margin_lp import geometry, solve, coverage, require, TOL

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "synthetic-noise-feature-sensitivity"
sys.path[:0] = [str(EXP), str(HERE.parent/"benchmark_v1")]
from engine import ExactMaskedWalk, masked_softmax, DT
from checkpoints import load_checkpoint
from data import fingerprint

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_inputs(record, family):
    sid = record["subset_id"]
    run_id = f"{sid}__{family}"
    dataset = EXP/"inputs/derived"/f"{sid}.npz"
    require(sha(dataset)==record["file_sha256"],"dataset hash")
    with np.load(dataset,allow_pickle=False) as f:
        x,y = f["train_x"],f["train_y"]
    require(x.shape==(300,record["d"]) and x.dtype==np.float64 and
            y.shape==(300,) and y.dtype==np.int64 and not np.isinf(x).any(),"dataset shape")
    require(fingerprint(x)==record["hashes"]["train_x_sha256"] and
            fingerprint(y)==record["hashes"]["train_y_sha256"] and
            fingerprint(np.isfinite(x))==record["hashes"]["train_mask_sha256"],"array hash")
    cp = EXP/"results/checkpoints"/run_id/"step_30.pt"
    manifest = json.loads((EXP/"results/continuation_30_60"/run_id/"manifest.json").read_text())
    require(manifest["run_id"]==run_id and manifest["test_accessed"] is False,"checkpoint manifest")
    digest = manifest["old_checkpoint_sha256"]
    saved = load_checkpoint(cp,expected_sha256=digest)
    meta = saved["metadata"]
    expected = {"subset_id":sid,"family":family,"data_sha256":record["hashes"]["train_x_sha256"],
                "validation_sha256":record["hashes"]["validation_x_sha256"],
                "feature_mapping":record["feature_mapping"],"gamma":record["gamma"],
                "objective":"softplus_JS_tau005","test_accessed":False,"H":12,"beta":.4,"lambda":.8}
    require(all(meta.get(k)==v for k,v in expected.items()),"checkpoint metadata mismatch")
    trace = EXP/"results/traces"/run_id/"trace.json"
    require(sha(trace)==meta["trace_sha256"],"training trace hash")
    z = saved["logits"]
    require(torch.isfinite(z).all().item(),"nonfinite logits")
    return x,y,z,meta,digest

@torch.no_grad()
def reconstruct(x,y,z,meta,family):
    g = ExactMaskedWalk(x,y,meta["gamma"],beta=meta["beta"],lam=meta["lambda"],horizon=meta["H"])
    g.check_logits(z,family)
    n,d=x.shape
    mask=np.isfinite(x)
    require(np.all(mask.sum(1)>0),"empty feature mask")
    require(np.all(g.mass.numpy()[mask]>1-1e-8),"available feature has no vertical mass")
    points=np.full((n,d,g.k),np.nan)
    pfull=np.zeros((n,d))
    for c in range(g.k):
        ids=np.flatnonzero(y==c)
        base=z if family=="shared" else z[c]
        pfull[ids]=masked_softmax(base[d].expand(len(ids),d),g.available[ids]).numpy()
        # A node-family table with the same mid rows everywhere and deterministic
        # start selection. -1e25 underflows to exact zero for unchosen features.
        # Use only origins for which the chosen feature is available.
        for b in range(d):
            chosen=ids[mask[ids,b]]
            if not len(chosen):
                continue
            node=base.expand(n,d+1,d).clone()
            node[:,d,:]=-1e25
            node[:,d,b]=0
            points[chosen,b,:]=g.represent_train(node,"node",origin_ids=chosen).numpy()
    U=[points[i,mask[i],:] for i in range(n)]
    p=[pfull[i,mask[i]] for i in range(n)]
    reps,centers,Q,current,den=geometry(U,p,y)
    # Independent replay through the original, unmodified shared/class path.
    orig=g.train_outputs(z,family)
    error=float(np.max(np.abs(reps-orig.correct_representations.numpy())))
    center_error=float(np.max(np.abs(centers-orig.centers.numpy())))
    require(max(error,center_error)<=TOL,"original-engine replay mismatch")
    return U,p,reps,centers,Q,current,den,mask,points,pfull,error,center_error

def scalar_result(r):
    return {k:v for k,v in r.items() if not isinstance(v,(np.ndarray,list))}

def run_one(record,family,out):
    start=time.perf_counter()
    x,y,z,meta,digest=load_inputs(record,family)
    sid=record["subset_id"]; run_id=f"{sid}__{family}"
    U,p,reps,centers,Q,current,den,mask,points,pfull,error,center_error=reconstruct(x,y,z,meta,family)
    relaxed=solve(U,p,y,Q,centers,np.arange(len(y)))
    # Separate class LPs are obtained by holding other class probabilities at
    # witness? Instead use the full geometry and restrict objective rows via
    # class subset below; global LP already provides the required optimum.
    # Fixed probabilities are valid only when all masks are identical.
    fixed=None
    if np.all(mask==mask[0]):
        groups=np.zeros(len(y),dtype=int) if family=="shared" else y
        fixed=solve(U,p,y,Q,centers,groups)
        require(current.min()<=fixed["alpha"]+TOL and
                fixed["alpha"]<=relaxed["upper_numerical"]+TOL,"hierarchy failed")
    target=out/"raw"/run_id
    target.mkdir(parents=True,exist_ok=False)
    pstar=np.zeros_like(pfull)
    qfull=np.full((len(y),x.shape[1],centers.shape[1]-1),np.nan)
    for i in range(len(y)):
        pstar[i,mask[i]]=relaxed["probabilities"][i]
        qfull[i,mask[i]]=Q[i]
    data={"y":y,"mask":mask,"U":points,"Q":qfull,"p_current":pfull,"p_relaxed":pstar,
          "centers":centers,"reps_current":reps,"margin_current":current,
          "margin_relaxed":relaxed["margins"],"dual_weights":relaxed["dual_weights"],
          "center_dual":relaxed["center_dual"],"denominators":np.stack(den)}
    if fixed is not None:
        pf=np.zeros_like(pfull)
        for i,w in enumerate(fixed["probabilities"]):pf[i,mask[i]]=w
        data.update(p_fixed=pf,margin_fixed=fixed["margins"],
                    fixed_dual_weights=fixed["dual_weights"],fixed_center_dual=fixed["center_dual"])
    np.savez_compressed(target/"witness.npz",**data)
    den_by_sample=np.stack(den)[y]
    summary={"run_id":run_id,"subset_id":sid,"family":family,"noise":record["k"],
             "checkpoint_sha256":digest,"dataset_sha256":record["file_sha256"],
             "alpha_current":float(current.min()),"alpha_relaxed":relaxed["alpha"],
             "alpha_relaxed_upper_numerical":relaxed["upper_numerical"],
             "delta_alpha":relaxed["alpha"]-float(current.min()),
             "alpha_fixed":None if fixed is None else fixed["alpha"],
             "fixed_status":"SKIP_DIFFERENT_MASKS" if fixed is None else "SOLVED",
             "min_absolute_margin_current":float(np.min(current*den_by_sample)),
             "min_absolute_margin_relaxed":float(np.min(relaxed["margins"]*den_by_sample)),
             "min_center_KL":float(np.min(den)),"replay_error":error,
             "replay_center_error":center_error,"relaxed_audit":scalar_result(relaxed),
             "fixed_audit":None if fixed is None else scalar_result(fixed),
             "coverage_current":coverage(current),"coverage_relaxed":coverage(relaxed["margins"]),
             "bottleneck_sample":int(np.unravel_index(np.argmin(relaxed["margins"]),current.shape)[0]),
             "per_class_current_min":[float(current[y==c].min()) for c in range(centers.shape[0])],
             "per_class_relaxed_witness_min":[float(relaxed["margins"][y==c].min()) for c in range(centers.shape[0])],
             "seconds":time.perf_counter()-start,"test_accessed":False}
    (target/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    return summary

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--scope",choices=["pilot","all"],default="pilot")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((EXP/"inputs/derived/manifest.json").read_text())
    require(manifest["test_accessed"] is False and len(manifest["datasets"])==18,"data manifest")
    records=[r for r in manifest["datasets"] if args.scope=="all" or r["subset_id"] in ("N0-01","N5-01")]
    require(len(records)==(18 if args.scope=="all" else 2),"grid mismatch")
    summaries=[]; failures=[]
    for rec in records:
        for family in ("shared","class"):
            try:
                s=run_one(rec,family,out)
                summaries.append(s)
                print(f'{s["run_id"]}: current={s["alpha_current"]:.8f}, relaxed={s["alpha_relaxed"]:.8f}, '
                      f'upper={s["alpha_relaxed_upper_numerical"]:.8f}',flush=True)
            except Exception as exc:
                failures.append({"run_id":f'{rec["subset_id"]}__{family}',"error":repr(exc)})
                print(failures[-1],flush=True)
    (out/"summary.json").write_text(json.dumps({"scope":args.scope,"runs":summaries,"failures":failures,
                                                "test_accessed":False},indent=2,allow_nan=False)+"\n")
    fields=["run_id","subset_id","family","noise","alpha_current","alpha_relaxed",
            "alpha_relaxed_upper_numerical","alpha_fixed","fixed_status","delta_alpha",
            "min_absolute_margin_current","min_absolute_margin_relaxed","min_center_KL","seconds"]
    with (out/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields,delimiter=";",extrasaction="ignore")
        writer.writeheader();writer.writerows(summaries)
    md=["# ARM results","","| Run | Current | Relaxed | Numerical upper | Fixed |",
        "|---|---:|---:|---:|---:|"]
    for s in summaries:
        fixed="N/A" if s["alpha_fixed"] is None else f'{s["alpha_fixed"]:.6f}'
        md.append(f'| {s["run_id"]} | {s["alpha_current"]:.6f} | {s["alpha_relaxed"]:.6f} | '
                  f'{s["alpha_relaxed_upper_numerical"]:.6f} | {fixed} |')
    md += ["",f"Successful: {len(summaries)}; failures: {len(failures)}.",
           "Reference KL nearest-center diagnostic; numerical bounds, not exact certificates.",
           "Fixed LP omitted for differing masks. No training or Test access."]
    (out/"summary.md").write_text("\n".join(md)+"\n")
    if failures:raise SystemExit(1)

if __name__=="__main__":
    main()
