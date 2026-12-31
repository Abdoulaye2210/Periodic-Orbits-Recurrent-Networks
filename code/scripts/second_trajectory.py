"""Two tests of the one-dimensional models (Sections 5.5 and 5.6); not part of the proofs.

  1. One-step errors on data to which the models were not fitted: the linear model, the position along the curve and the learned
     latent map are fitted to the section points of the first trajectory (data/sec_R24.npz), and the relative error of the
     predicted next section point is evaluated on this trajectory and on the second one (data/sec_R24b.npz).
  2. Shape of the learned coordinates: how often does the coordinate change its direction along the curve of section points?
     It is one-to-one along the curve if and only if it is monotone.  Sections z_16 = 1 (R24) and z_5 = -1 (R24c), one-step loss
     and rollout loss, three seeds each.
Result: results/second_trajectory.json"""
import os, json
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from config import CASES, RES
from searches import load_sec
from plnet.learn import ReturnMapModel
from plnet.symbolic import DataCurve, curve_model

size = lambda Y: np.sqrt(np.sum(np.var(Y, axis=0))); err = lambda pred, Y: float(np.sqrt(np.mean(np.sum((pred - Y[1::10]) ** 2, axis=1))) / size(Y)); errors, shape = {}, {}
for name in ("R24", "R24c"):
    A, kap = load_sec(name); sets = [A, load_sec(name, "B")[0]] if name == "R24" else [A]; mu = A.mean(0); X = A - mu; _, s, Vt = np.linalg.svd(X[:20000], full_matrices=False)
    v = lambda Y: (Y - mu) @ Vt[0]; C = DataCurve(v(A), A); errors[name + " linear"] = [err(C.lift(C.f(v(Y)[:-1:10])), Y) for Y in sets]
    e, w, Cc, pos = curve_model(X, A); errors[name + " curve"] = [err(Cc.lift(Cc.f(pos(Y - mu)[:-1:10])), Y) for Y in sets]; print(name, errors, flush=True)
    r = min(X.shape[1], 8); scale = s[0] / np.sqrt(min(len(X), 20000)); Z = lambda Y: ((Y - mu) @ Vt[:r].T) / scale; ZA = Z(A); o = np.argsort(w); W = w[o]; edges = np.linspace(W[0], W[-1] + 1e-9, 81); ep = CASES[name]["epochs"]
    for kind in ("learned", "rollout"):
        for seed in (1, 2, 3):
            M = ReturnMapModel(r, 1, width=64, depth=2, seed=seed)
            if kind == "learned": M.fit(ZA[:-1], ZA[1:], epochs=ep, batch=256, lr=2e-3, seed=seed)
            else: M.fit_rollout(ZA, S=4, epochs=ep, batch=256, lr=2e-3, seed=seed)
            lift = lambda u: (M.Dn(u[:, None]) * scale) @ Vt[:r] + mu; u = M.E(ZA)[o, 0]; q = np.array([u[(W >= a) & (W < b)].mean() for a, b in zip(edges[:-1], edges[1:]) if ((W >= a) & (W < b)).any()]); d = np.diff(q)
            key = "%s %s%d" % (name, kind, seed); errors[key] = [err(lift(M.Phi(M.E(Z(Y)[:-1:10]))[:, 0]), Y) for Y in sets]; big = np.abs(d) > 1e-3 * (q.max() - q.min()); sg = np.sign(d[big])
            shape[key] = dict(changes_of_direction=int(np.sum(sg[1:] != sg[:-1])), values=q.tolist()); print(key, errors[key], "changes of direction", shape[key]["changes_of_direction"], flush=True)
            json.dump(dict(errors=errors, coordinate=shape), open(os.path.join(RES, "second_trajectory.json"), "w"), indent=1)
