"""Fixed-center relative KL margin LP; float64 numerical audit, not exact certificates."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog

TOL = 1e-8
DEN_MIN = 1e-10

def require(condition, message):
    if not condition:
        raise ValueError(message)

def geometry(U, p, y):
    """U[i] has one row for each available initial feature, p[i] its probabilities."""
    n = len(y)
    k = U[0].shape[1]
    require(len(U) == len(p) == n and k >= 2, "invalid geometry dimensions")
    require(np.array_equal(np.unique(y), np.arange(k)), "missing class")
    for u, w in zip(U, p):
        require(u.shape == (len(w), k) and len(w) > 0, "shape mismatch")
        require(np.isfinite(u).all() and np.min(u) >= -TOL and
                np.max(np.abs(u.sum(1)-1)) <= TOL, "invalid feature points")
        require(np.isfinite(w).all() and np.min(w) >= 0 and abs(w.sum()-1) <= TOL,
                "invalid witness probabilities")
    reps = np.stack([w @ u for u, w in zip(U, p)])
    centers = np.stack([reps[y == c].mean(0) for c in range(k)])
    require(np.min(centers) > 0, "zero center coordinate: relative KL undefined")
    rivals = [np.array([r for r in range(k) if r != c]) for c in range(k)]
    a = [np.log(centers[c]) - np.log(centers[rivals[c]]) for c in range(k)]
    den = [aa @ centers[c] for c, aa in enumerate(a)]
    require(min(np.min(x) for x in den) > DEN_MIN, "coincident/near-coincident centers")
    Q = [u @ a[c].T / den[c] for u, c in zip(U, y)]
    margins = np.stack([w @ q for w, q in zip(p, Q)])
    require(max(np.max(np.abs(margins[y == c].mean(0)-1)) for c in range(k)) <= TOL,
            "margin conservation failed")
    return reps, centers, Q, margins, den

def solve(U, p, y, Q, centers, groups):
    """One simplex per group; groups share the same ordered feature coordinates.
    For the relaxed family groups=np.arange(n); fixed family requires identical masks.
    """
    n, k = len(y), centers.shape[1]
    groups = np.asarray(groups)
    unique = np.unique(groups)
    require(np.array_equal(unique, np.arange(len(unique))), "group numbering")
    members = [np.flatnonzero(groups == g) for g in unique]
    dims = [len(p[ix[0]]) for ix in members]
    offsets = np.r_[0, np.cumsum(dims)]
    slices = [slice(offsets[g], offsets[g+1]) for g in unique]
    m = int(offsets[-1])
    # Exact simplex constraints plus k-1 coordinates per class; last follows by mass.
    E = np.zeros((len(unique)+k*(k-1), m+1))
    b = np.r_[np.ones(len(unique)), centers[:, :-1].ravel()]
    A = np.zeros((n*(k-1), m+1))
    for g, ix in enumerate(members):
        sl = slices[g]
        E[g, sl] = 1
        require(all(len(p[i]) == dims[g] and np.allclose(p[i], p[ix[0]], rtol=0, atol=TOL)
                    for i in ix), "incompatible group witness")
    for i, c in enumerate(y):
        sl = slices[groups[i]]
        E[len(unique)+c*(k-1):len(unique)+(c+1)*(k-1), sl] += U[i][:, :-1].T / np.sum(y == c)
        A[i*(k-1):(i+1)*(k-1), sl] = -Q[i].T
    A[:, -1] = 1
    witness = np.r_[np.concatenate([p[ix[0]] for ix in members]), min(np.min(w@q) for w,q in zip(p,Q))]
    require(np.max(np.abs(E@witness-b)) <= TOL and np.max(A@witness) <= TOL,
            "infeasible baseline")
    obj = np.zeros(m+1)
    obj[-1] = -1
    res = linprog(obj, A_ub=A, b_ub=np.zeros(len(A)), A_eq=E, b_eq=b,
                  bounds=[(0,None)]*m+[(None,None)], method="highs",
                  options={"primal_feasibility_tolerance":1e-9,
                           "dual_feasibility_tolerance":1e-9})
    require(res.success and res.x is not None, f"LP failed: {res.message}")
    x = res.x
    new = [x[slices[g]].copy() for g in groups]
    rep = np.stack([w@u for w,u in zip(new,U)])
    nc = np.stack([rep[y==c].mean(0) for c in range(k)])
    margin = np.stack([w@q for w,q in zip(new,Q)])
    lower = float(margin.min())
    eq = float(np.max(np.abs(E@x-b)))
    ub = float(max(0,np.max(A@x)))
    center_error = float(np.max(np.abs(nc-centers)))
    simplex_error = float(max(abs(w.sum()-1) for w in new))
    min_p = float(min(np.min(w) for w in new))
    # Independently reconstruct an upper bound: alpha <= convex combination
    # of all margins; add arbitrary multiples of center equalities, then
    # maximize over each simplex separately. No dual stationarity assumed.
    lam = np.maximum(-res.ineqlin.marginals,0)
    require(np.isfinite(lam).all() and lam.sum() > 0, "invalid dual multipliers")
    lam /= lam.sum()
    center_E = E[len(unique):,:m]
    center_b = b[len(unique):]
    mu = res.eqlin.marginals[len(unique):]
    v = -A[:,:m].T@lam + center_E.T@mu
    raw_upper = float(sum(np.max(v[sl]) for sl in slices) - center_b@mu)
    allowance = 1e-10*(1+np.abs(v).sum()+np.abs(center_b*mu).sum())
    upper = min(1.0,raw_upper+allowance)
    gap = upper-lower
    require(max(eq,ub,center_error,simplex_error,-min_p) <= TOL,
            "primal residual audit failed")
    require(abs(lower-x[-1]) <= TOL and lower >= witness[-1]-TOL and
            upper >= lower-TOL and gap <= 1e-6, "objective/dual audit failed")
    return {"alpha":lower,"upper_numerical":upper,"gap_numerical":gap,
            "solver_alpha":float(x[-1]),"eq_residual":eq,"ineq_residual":ub,
            "center_error":center_error,"simplex_error":simplex_error,
            "min_probability":min_p,"solver_status":int(res.status),
            "probabilities":new,"margins":margin,"dual_weights":lam,"center_dual":mu,
            "classification":("positive" if lower > 1e-7 else
                              "negative" if upper < -1e-7 else "near_zero_or_uncertain")}

def coverage(margins, levels=(0,.01,.05,.1,.25,.5,1)):
    return {str(a):float(np.mean(margins.min(1)>=a)) for a in levels}
