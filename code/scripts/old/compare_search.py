"""Search methods compared under one protocol: the same section data, the same multiple shooting Newton method,
and per method the number of Newton runs, of converged runs, of distinct orbits, of Newton iterations, of
evaluations of the return maps, and the computing time.

Usage: python3 compare_search.py NAME METHOD [options]
  METHOD in  close | random | pca1 | pc1nn | kpca1 | learned | rollout
  options:   --data B       use the second trajectory (data/sec_NAMEb.npz) instead of the first
             --seed S       training seed of the learned maps (default 1)
             --S S          rollout length for METHOD rollout (default 4)
             --per_k N      Newton runs per k for close and random (default 60 and 20)
Results: results/search_stats_NAME.json (one entry per method label) and orbits added to results/orbits_NAME.pkl
with the method label as tag."""
import sys, time, json, os, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
from config import CASES, DATA, RES
from plnet.flow import PLFlow
from plnet import search as S_
from plnet.search import newton_ms, OrbitSet, close_return_candidates
from plnet.learn import ReturnMapModel, distinct_cycles

_fl = None; _kap = None; _maxit = 30; _s = 1.0


def _init(name, maxit):
    global _fl, _kap, _maxit, _s
    c = CASES[name]
    _fl = PLFlow(c["net"](), h=c["h"]); _kap = c["kap"]; _maxit = maxit; _s = c.get("s", 1.0)


def _work(Y):
    i0, e0 = S_.COUNT["iters"], S_.COUNT["evals"]
    t = time.time()
    r = newton_ms(_fl, Y, _kap, s=_s, maxit=_maxit)
    return r, S_.COUNT["iters"] - i0, S_.COUNT["evals"] - e0, time.time() - t


def periodic_points_1d(f, lo, hi, k, ngrid=40001):
    """sign changes of f^k(u) - u on a uniform grid, refined by bisection (candidates, not a complete list)"""
    grid = np.linspace(lo, hi, ngrid)[:, None]
    g = grid.copy()
    for _ in range(k):
        g = f(g)
    fv = (g - grid)[:, 0]
    sc = np.where(np.sign(fv[:-1]) * np.sign(fv[1:]) < 0)[0]
    roots = []
    for i in sc:
        a, b = grid[i, 0], grid[i + 1, 0]; fa = fv[i]
        for _ in range(50):
            cm = 0.5 * (a + b); x = np.array([[cm]])
            for _ in range(k):
                x = f(x)
            fc = x[0, 0] - cm
            if fa * fc <= 0:
                b = cm
            else:
                a = cm; fa = fc
        roots.append([0.5 * (a + b)])
    return np.array(roots).reshape(-1, 1)


class BinnedMap:
    """map of the line and curve in the section, from averages over bins of a scalar coordinate v"""
    def __init__(self, v, Ysec, nbins=400):
        lo, hi = v.min(), v.max()
        edges = np.linspace(lo, hi, nbins + 1); idx = np.clip(np.digitize(v, edges) - 1, 0, nbins - 1)
        cen, nxt, ys = [], [], []
        for b in range(nbins):
            sel = np.where(idx[:-1] == b)[0]
            if len(sel) >= 3:
                cen.append(v[sel].mean()); nxt.append(v[sel + 1].mean()); ys.append(Ysec[sel].mean(0))
        self.cen, self.nxt, self.ys = np.array(cen), np.array(nxt), np.array(ys)
        self.lo, self.hi = self.cen[0], self.cen[-1]

    def __call__(self, x):
        return np.interp(x[:, 0], self.cen, self.nxt)[:, None]

    def lift(self, u):
        return np.array([[np.interp(t, self.cen, self.ys[:, c]) for c in range(self.ys.shape[1])] for t in u])


class Fn:
    def __init__(self, f):
        self.f = f

    def __call__(self, x):
        return self.f(x)


def load_sec(name, data):
    fn = os.path.join(DATA, "sec_%s%s.npz" % (name, "" if data == "A" else "b"))
    d = np.load(fn)
    kap = int(d["kap"])
    return np.delete(d["P"], kap, axis=1), kap


def main(name, method, data="A", seed=1, S=4, per_k=None):
    c = CASES[name]; K = c["K"]
    Ysec, kap = load_sec(name, data)
    diam = np.linalg.norm(Ysec.max(0) - Ysec.min(0))
    label = method + ("" if method in ("close", "random", "pca1", "kpca1") else str(seed)) + \
        ("" if method != "rollout" else "_S%d" % S) + ("" if data == "A" else "@B")
    if label not in ("close", "pca1"):
        label = "c_" + label          # runs of this comparison, kept apart from the earlier searches
    fstore = os.path.join(RES, "orbits_%s.pkl" % name)
    if not os.path.exists(fstore):
        pickle.dump(dict(OS=OrbitSet(), stats={}), open(fstore, "wb"))
    store = pickle.load(open(fstore, "rb"))
    OS = store["OS"]
    fstats = os.path.join(RES, "search_stats_%s.json" % name)
    allstats = json.load(open(fstats)) if os.path.exists(fstats) else {}
    maxit = 12 if method == "random" else 30
    pool = Pool(2, initializer=_init, initargs=(name, maxit))
    t0 = time.time(); train_time = 0.0
    cand = {}                                     # k -> list of first guesses
    extra = {}
    if method == "close":
        nk = per_k or 60
        for k in range(1, K + 1):
            idx, dist = close_return_candidates(Ysec, k, 0.03 * diam, nk)
            cand[k] = [Ysec[i:i + k] for i in idx]
    elif method == "random":
        nk = per_k or 20
        rng = np.random.default_rng(1000)
        for k in range(1, K + 1):
            st = rng.choice(len(Ysec) - k, nk, replace=False)
            cand[k] = [Ysec[i:i + k] for i in st]
    else:
        mu = Ysec.mean(0); X = Ysec - mu
        U_, S_v, Vt = np.linalg.svd(X[:20000], full_matrices=False)
        if method == "pca1":
            v = X @ Vt[0]
            bm = BinnedMap(v, Ysec)
            f, lo, hi, lift = bm, bm.lo, bm.hi, (lambda cc, bm=bm: bm.lift(cc[:, 0]))
        elif method == "kpca1":
            from sklearn.decomposition import KernelPCA
            r = min(X.shape[1], 8)
            Zr = (X @ Vt[:r].T) / (S_v[0] / np.sqrt(min(len(X), 20000)))
            rng = np.random.default_rng(seed)
            sub = Zr[rng.choice(len(Zr), 3000, replace=False)]
            d2 = np.sum((sub[:300, None, :] - sub[None, :300, :]) ** 2, axis=2)
            sigma = np.sqrt(np.median(d2[d2 > 0]))
            tt = time.time()
            kp = KernelPCA(n_components=1, kernel="rbf", gamma=1.0 / (2 * sigma ** 2), random_state=seed).fit(sub)
            v = kp.transform(Zr)[:, 0]
            train_time = time.time() - tt
            bm = BinnedMap(v, Ysec)
            f, lo, hi, lift = bm, bm.lo, bm.hi, (lambda cc, bm=bm: bm.lift(cc[:, 0]))
            extra["sigma"] = float(sigma)
        elif method == "pc1nn":
            v = X @ Vt[0]; sc = v.std(); vz = (v / sc)[:, None]
            tt = time.time()
            Mdl = ReturnMapModel(1, 1, width=96, depth=3, seed=seed, identity=True)
            Mdl.fit(vz[:-1], vz[1:], epochs=c["epochs"], batch=256, lr=2e-3, seed=seed)
            train_time = time.time() - tt
            bm = BinnedMap(v / sc, Ysec)
            f, lo, hi = Mdl.Phi, vz.min(), vz.max()
            lift = (lambda cc, bm=bm: bm.lift(cc[:, 0]))
            pred = Mdl.Phi(vz[:-1]); extra["rms_pred_pc1"] = float(np.sqrt(np.mean((pred - vz[1:]) ** 2)))
        elif method in ("learned", "rollout"):
            r = min(X.shape[1], 8); scale = S_v[0] / np.sqrt(min(len(X), 20000))
            Zr = (X @ Vt[:r].T) / scale
            tt = time.time()
            Mdl = ReturnMapModel(r, 1, width=64, depth=2, seed=seed)
            if method == "learned":
                Mdl.fit(Zr[:-1], Zr[1:], epochs=c["epochs"], batch=256, lr=2e-3, seed=seed)
            else:
                Mdl.fit_rollout(Zr, S=S, epochs=c["epochs"], batch=256, lr=2e-3, seed=seed)
            train_time = time.time() - tt
            e = Mdl.errors(Zr[:-1], Zr[1:]); extra["rms"] = e
            U = Mdl.E(Zr)
            f, lo, hi = Mdl.Phi, U[:, 0].min(), U[:, 0].max()
            lift = (lambda cc, Mdl=Mdl, Vt=Vt, r=r, scale=scale, mu=mu: (Mdl.Dn(cc) * scale) @ Vt[:r] + mu)
            pickle.dump(dict(M=Mdl, mu=mu, Vt=Vt[:r], scale=scale), open(os.path.join(RES, "model_%s_%s.pkl" % (name, label)), "wb"))
        for k in range(1, K + 1):
            pts = periodic_points_1d(f, lo, hi, k)
            cyc = distinct_cycles(f, pts, k, 1e-4 * (hi - lo)) if len(pts) else []
            cand[k] = [lift(cc) for cc in cyc]
    per = {}; found_keys = []
    for k in range(1, K + 1):
        tk = time.time()
        res = pool.map(_work, cand[k], chunksize=1) if cand[k] else []
        conv = 0; new = 0; its = 0; evs = 0; found = set()
        for (rr, it, ev, dt) in res:
            its += it; evs += ev
            if rr is not None:
                conv += 1
                OS.add(rr[0], rr[1], label)
                idx = OS.find(rr[0], rr[1])
                if idx is not None and OS.orbits[idx]["k"] == k:
                    found.add(idx)
        per[k] = dict(runs=len(cand[k]), converged=conv, orbits=len(found), iters=its, evals=evs,
                      time=time.time() - tk)
        for i in sorted(found):
            o = OS.orbits[i]
            found_keys.append("%d:%.9f:%.9f" % (o["k"], o["T"], o["Y"][0][0]))
        print("%-12s k=%2d runs %4d converged %4d orbits %4d iterations %5d evaluations %5d  %.0fs" % (
            label, k, len(cand[k]), conv, len(found), its, evs, per[k]["time"]), flush=True)
    pool.close()
    total = dict(runs=sum(p["runs"] for p in per.values()), converged=sum(p["converged"] for p in per.values()),
                 orbits=sum(p["orbits"] for p in per.values()), iters=sum(p["iters"] for p in per.values()),
                 evals=sum(p["evals"] for p in per.values()), time=time.time() - t0, train_time=train_time)
    allstats = json.load(open(fstats)) if os.path.exists(fstats) else {}      # reread: other runs may have written
    allstats[label] = dict(per_k={str(k): v for k, v in per.items()}, total=total, extra=extra, data=data,
                           found=found_keys)
    json.dump(allstats, open(fstats, "w"), indent=1)
    store["OS"] = OS
    pickle.dump(store, open(fstore, "wb"))
    print(label, "total", total)


if __name__ == "__main__":
    args = sys.argv[1:]
    name, method = args[0], args[1]
    opt = {args[i][2:]: args[i + 1] for i in range(2, len(args) - 1, 2)}
    main(name, method, data=opt.get("data", "A"), seed=int(opt.get("seed", 1)), S=int(opt.get("S", 4)),
         per_k=int(opt["per_k"]) if "per_k" in opt else None)
