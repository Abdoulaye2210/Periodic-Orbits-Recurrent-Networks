"""The searches of Section 5.5 and 5.6 under one protocol: the same section points, the same multiple shooting Newton
method, the same bookkeeping, wall-clock times on two processes.

Usage: python3 searches.py NAME METHOD [METHOD ...] [--data B] [--K n] [--label L]
  NAME    R24 (section z_16 = 1) or R24c (section z_5 = -1)
  METHOD  close | randomS | linear | curve | kernelS | linear_nnS | learnedS | rolloutS      (S = random seed)
  L       name of the entry in the results file (default: the method); the paper uses "linear15" for the words with K = 15
The one-dimensional models (all methods except close and random) give one first guess for every cycle of length k <= K.
Results: results/searches_NAME.json (one entry per method); new orbits are added to results/orbits_NAME.pkl."""
import sys, time, json, os, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
from config import CASES, RES, DATA
from plnet import search as S_
from plnet.search import newton_ms, OrbitSet, close_return_candidates
from plnet.plsim import FastFlow
from plnet.learn import ReturnMapModel
from plnet.symbolic import IntervalMap, DataCurve, curve_model

_G = {}


def _init(name, maxit):
    c = CASES[name]; _G.update(fl=FastFlow(c["net"]()), kap=c["kap"], s=c.get("s", 1.0), maxit=maxit)


def _work(Y):
    i0, e0 = S_.COUNT["iters"], S_.COUNT["evals"]; r = newton_ms(_G["fl"], Y, _G["kap"], s=_G["s"], maxit=_G["maxit"])
    return r, S_.COUNT["iters"] - i0, S_.COUNT["evals"] - e0


def load_sec(name, data="A"):
    d = np.load(os.path.join(DATA, "sec_%s%s.npz" % (name, "" if data == "A" else "b"))); kap = int(d["kap"]); return np.delete(d["P"], kap, axis=1), kap


def model(method, Ysec, epochs):
    """interval map, lift of a cycle to the section, rms error of the predicted next section point / size of the section
    set, training time"""
    mu = Ysec.mean(0); X = Ysec - mu; _, S_v, Vt = np.linalg.svd(X[:20000], full_matrices=False)
    r = min(X.shape[1], 8); scale = S_v[0] / np.sqrt(min(len(X), 20000)); Zr = (X @ Vt[:r].T) / scale; size = np.sqrt(np.sum(np.var(Ysec, axis=0)))
    seed = int(method[-1]) if method[-1].isdigit() else 0; kind = method.rstrip("0123456789"); t0 = time.time()
    if kind in ("linear", "curve", "kernel"):
        if kind == "linear": v = X @ Vt[0]
        elif kind == "curve": v = curve_model(X, Ysec)[1]
        else:
            from sklearn.decomposition import KernelPCA
            rng = np.random.default_rng(seed); sub = Zr[rng.choice(len(Zr), 3000, replace=False)]; d2 = np.sum((sub[:300, None, :] - sub[None, :300, :]) ** 2, axis=2); sig = np.sqrt(np.median(d2[d2 > 0]))
            v = KernelPCA(n_components=1, kernel="rbf", gamma=1 / (2 * sig ** 2), random_state=seed).fit(sub).transform(Zr)[:, 0]
        C = DataCurve(v, Ysec); M = IntervalMap(C.f, C.lo, C.hi); lift = C.lift; pred = C.lift(C.f(v[:-1:10])); tt = time.time() - t0
    elif kind == "linear_nn":
        v = X @ Vt[0]; sc = v.std(); vz = (v / sc)[:, None]; Mdl = ReturnMapModel(1, 1, width=96, depth=3, seed=seed, identity=True)
        Mdl.fit(vz[:-1], vz[1:], epochs=epochs, batch=256, lr=2e-3, seed=seed); tt = time.time() - t0
        C = DataCurve(v / sc, Ysec); f = lambda x: Mdl.Phi(np.asarray(x)[:, None])[:, 0]; M = IntervalMap(f, vz.min(), vz.max()); lift = C.lift; pred = C.lift(f(vz[:-1:10, 0]))
    else:
        Mdl = ReturnMapModel(r, 1, width=64, depth=2, seed=seed)
        if kind == "learned": Mdl.fit(Zr[:-1], Zr[1:], epochs=epochs, batch=256, lr=2e-3, seed=seed)
        else: Mdl.fit_rollout(Zr, S=4, epochs=epochs, batch=256, lr=2e-3, seed=seed)
        tt = time.time() - t0; u = Mdl.E(Zr)[:, 0]; f = lambda x: Mdl.Phi(np.asarray(x)[:, None])[:, 0]; M = IntervalMap(f, u.min(), u.max())
        lift = lambda p: (Mdl.Dn(np.asarray(p)[:, None]) * scale) @ Vt[:r] + mu; pred = lift(f(u[:-1:10]))
    err = float(np.sqrt(np.mean(np.sum((pred - Ysec[1::10]) ** 2, axis=1))) / size)
    return M, lift, err, tt


def main(name, method, data="A", K=None, label=None):
    c = CASES[name]; K = K or c["K"]; Ysec, kap = load_sec(name, data); label = label or method + ("" if data == "A" else "@B"); t0 = time.time(); extra = {}; words = {k: None for k in range(1, K + 1)}
    if method == "close":
        diam = np.linalg.norm(Ysec.max(0) - Ysec.min(0)); g = {k: [Ysec[i:i + k] for i in close_return_candidates(Ysec, k, 0.03 * diam, 60)[0]] for k in range(1, K + 1)}
    elif method.startswith("random"):
        rng = np.random.default_rng(999 + int(method[6:])); g = {k: [Ysec[i:i + k] for i in rng.choice(len(Ysec) - k, 20, replace=False)] for k in range(1, K + 1)}
    else:
        M, lift, err, tt = model(method, Ysec, c["epochs"]); t1 = time.time(); cy = M.cycles(K); extra = dict(error=err, train=tt, enumerate=time.time() - t1, turning=[float(t) for t in M.turning], laps=[M.laps[k] for k in range(1, K + 1)])
        g = {k: [lift(p) for w, p in cy[k]] for k in cy}; words = {k: [w for w, p in cy[k]] for k in cy}
    fstore = os.path.join(RES, "orbits_%s.pkl" % name); store = pickle.load(open(fstore, "rb")) if os.path.exists(fstore) else dict(OS=OrbitSet(), stats={}); OS = store["OS"]
    pool = Pool(2, initializer=_init, initargs=(name, 12 if method.startswith("random") else 30)); per = {}; keys = []; wd = {}; failed = []; t1 = time.time()
    for k in range(1, K + 1):
        res = pool.map(_work, g[k], chunksize=1) if g[k] else []; found = set(); conv = its = evs = 0
        for q, (rr, it, ev) in enumerate(res):
            its += it; evs += ev
            if rr is None:
                if words[k]: failed.append(words[k][q])
                continue
            conv += 1; OS.add(rr[0], rr[1], "v8_" + label); i = OS.find(rr[0], rr[1])
            if i is not None and OS.orbits[i]["k"] == k:
                found.add(i)
                if words[k]: wd["%d:%.9f:%.9f" % (k, OS.orbits[i]["T"], OS.orbits[i]["Y"][0][0])] = words[k][q]
        per[k] = dict(runs=len(g[k]), converged=conv, orbits=len(found), iters=its, evals=evs); keys += ["%d:%.9f:%.9f" % (k, OS.orbits[i]["T"], OS.orbits[i]["Y"][0][0]) for i in sorted(found)]
        print("%-12s k=%2d runs %4d converged %4d orbits %4d iterations %5d evaluations %5d  %.0fs" % (label, k, len(g[k]), conv, len(found), its, evs, time.time() - t0), flush=True)
    pool.close(); tot = {q: sum(p[q] for p in per.values()) for q in ("runs", "converged", "orbits", "iters", "evals")}; tot.update(newton=time.time() - t1, wall=time.time() - t0)
    f = os.path.join(RES, "searches_%s.json" % name); A = json.load(open(f)) if os.path.exists(f) else {}
    A[label] = dict(per_k={str(k): v for k, v in per.items()}, total=tot, found=keys, words=wd, failed=failed, K=K, **extra); json.dump(A, open(f, "w"), indent=1); pickle.dump(store, open(fstore, "wb")); print(label, "total", tot, extra.get("error"), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]; opt = {a[i][2:]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("--")}; pos = [x for i, x in enumerate(a) if not x.startswith("--") and not (i > 0 and a[i - 1].startswith("--"))]
    for m in pos[1:]:
        main(pos[0], m, data=opt.get("data", "A"), K=int(opt["K"]) if "K" in opt else None, label=opt.get("label"))
