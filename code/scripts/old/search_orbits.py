"""Search for periodic orbits by (a) close returns of the trajectory and (b) the learned return map.
Usage: python3 search_orbits.py NAME [close|learned|both]"""
import sys, time, json, os, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
from config import CASES, DATA, RES
from plnet.flow import PLFlow
from plnet.search import newton_ms, OrbitSet, close_return_candidates
from plnet.learn import ReturnMapModel, latent_cycles, distinct_cycles

_fl = None; _kap = None


def _init(name):
    global _fl, _kap
    c = CASES[name]
    _fl = PLFlow(c["net"](), h=c["h"]); _kap = c["kap"]


def _work(Y):
    return newton_ms(_fl, Y, _kap)


def reduce_data(Ysec, r):
    mu = Ysec.mean(0); X = Ysec - mu
    U, S, Vt = np.linalg.svd(X[:20000], full_matrices=False)
    scale = S[0] / np.sqrt(min(len(X), 20000))
    return mu, Vt[:r], scale


def main(name, what="both", ncand_close=60, eps_close=0.03, seed=1, dlat=None):
    c = CASES[name]; K = c["K"]
    d = np.load(os.path.join(DATA, "sec_%s.npz" % name)); P = d["P"]; kap = int(d["kap"])
    Ysec = np.delete(P, kap, axis=1)
    diam = np.linalg.norm(Ysec.max(0) - Ysec.min(0))
    fout = os.path.join(RES, "orbits_%s.pkl" % name)
    store = pickle.load(open(fout, "rb")) if os.path.exists(fout) else dict(OS=OrbitSet(), stats={})
    OS = store["OS"]; stats = store["stats"]
    pool = Pool(2, initializer=_init, initargs=(name,))
    if what in ("close", "both"):
        t0 = time.time(); st = {}
        for k in range(1, K + 1):
            idx, dist = close_return_candidates(Ysec, k, eps_close * diam, ncand_close)
            res = pool.map(_work, [Ysec[i:i + k] for i in idx], chunksize=2)
            conv = 0; new = 0; found = set()
            for rr in res:
                if rr is not None:
                    conv += 1
                    OS.add(rr[0], rr[1], "close")
            st[k] = dict(candidates=int(len(idx)), within_eps=int((dist < eps_close * diam).sum()), converged=conv)
            print("close returns k=%2d: %3d Newton runs, %3d converged; orbits so far %s" % (k, len(idx), conv, OS.count("close")), flush=True)
        stats["close"] = dict(per_k=st, time=time.time() - t0, eps=eps_close, ncand=ncand_close)
    if what in ("learned", "both"):
        t0 = time.time(); st = {}
        dl = c["dlat"] if dlat is None else dlat
        tag = ("learned%d" % seed) if dl == c["dlat"] else ("learned%d_d%d" % (seed, dl))
        ident = (dl == Ysec.shape[1])
        r = dl if ident else min(Ysec.shape[1], 8)
        mu, Vt, scale = reduce_data(Ysec, r)
        if ident:
            Vt = np.eye(dl)
        Z = ((Ysec - mu) @ Vt.T) / scale
        lift = lambda z: (z * scale) @ Vt + mu
        M = ReturnMapModel(r, dl, width=64 if not ident else 96, depth=2 if not ident else 3, seed=seed, identity=ident)
        hist = M.fit(Z[:-1], Z[1:], epochs=c["epochs"], batch=256, lr=2e-3, seed=seed)
        e_rec, e_pred, e_lat = M.errors(Z[:-1], Z[1:])
        t_train = time.time() - t0
        print("learned map: training %.0fs, rms reconstruction %.3e, rms prediction %.3e, latent consistency %.3e" % (
            t_train, e_rec, e_pred, e_lat), flush=True)
        U = M.E(Z)
        rng = np.random.default_rng(0)
        for k in range(1, K + 1):
            if dl == 1:
                lo, hi = U[:, 0].min(), U[:, 0].max()
                grid = np.linspace(lo, hi, 40001)[:, None]
                g = grid.copy()
                for _ in range(k):
                    g = M.Phi(g)
                f = (g - grid)[:, 0]
                sc = np.where(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]
                roots = []
                for i in sc:
                    a, b = grid[i, 0], grid[i + 1, 0]; fa = f[i]
                    for _ in range(50):
                        cm = 0.5 * (a + b); x = np.array([[cm]])
                        for _ in range(k):
                            x = M.Phi(x)
                        fc = x[0, 0] - cm
                        if fa * fc <= 0:
                            b = cm
                        else:
                            a = cm; fa = fc
                    roots.append([0.5 * (a + b)])
                pts = np.array(roots).reshape(-1, 1)
                cyc = distinct_cycles(M.Phi, pts, k, 1e-4 * (hi - lo))
            else:
                U0 = U[rng.choice(len(U), min(3000, len(U)), replace=False)]
                pts = latent_cycles(M.Phi, U0, k)
                cyc = distinct_cycles(M.Phi, pts, k, 1e-5 * np.abs(U).max())
                span = np.linalg.norm(U.max(0) - U.min(0))
                cyc = [cc for cc in cyc if max(np.min(np.linalg.norm(U - p, axis=1)) for p in cc) < 0.05 * span]
            res = pool.map(_work, [lift(M.Dn(cc)) for cc in cyc], chunksize=2)
            conv = 0
            for rr in res:
                if rr is not None:
                    conv += 1
                    OS.add(rr[0], rr[1], tag)
            st[k] = dict(candidates=len(cyc), converged=conv)
            print("learned map   k=%2d: %3d Newton runs, %3d converged; orbits so far %s" % (k, len(cyc), conv, OS.count(tag)), flush=True)
        stats[tag] = dict(per_k=st, time=time.time() - t0, train_time=t_train, rms_rec=e_rec, rms_pred=e_pred, rms_lat=e_lat,
                                loss=hist, dlat=dl)
        pickle.dump(dict(M=M, mu=mu, Vt=Vt, scale=scale, U=U[:20000]), open(os.path.join(RES, "model_%s_%s.pkl" % (name, tag)), "wb"))
    if what == "pca1":
        # ablation: the return map in the first principal component, fitted by averages over 400 bins
        t0 = time.time(); st = {}
        mu = Ysec.mean(0); X = Ysec - mu
        U_, S_, Vt = np.linalg.svd(X[:20000], full_matrices=False)
        u = X @ Vt[0]
        lo, hi = u.min(), u.max()
        edges = np.linspace(lo, hi, 401); idx = np.clip(np.digitize(u, edges) - 1, 0, 399)
        cen = []; nxt = []; ys = []
        for b in range(400):
            sel = np.where(idx[:-1] == b)[0]
            if len(sel) >= 3:
                cen.append(u[sel].mean()); nxt.append(u[sel + 1].mean()); ys.append(Ysec[sel].mean(0))
        cen = np.array(cen); nxt = np.array(nxt); ys = np.array(ys)

        class Fit1D:
            def __call__(self, x):
                return np.interp(x[:, 0], cen, nxt)[:, None]
        f1 = Fit1D()
        dec = lambda uu: np.array([[np.interp(v, cen, ys[:, c]) for c in range(ys.shape[1])] for v in uu])
        for k in range(1, K + 1):
            grid = np.linspace(cen[0], cen[-1], 40001)[:, None]
            g = grid.copy()
            for _ in range(k):
                g = f1(g)
            fv = (g - grid)[:, 0]
            sc = np.where(np.sign(fv[:-1]) * np.sign(fv[1:]) < 0)[0]
            roots = []
            for i in sc:
                a, b = grid[i, 0], grid[i + 1, 0]; fa = fv[i]
                for _ in range(50):
                    cm = 0.5 * (a + b); x = np.array([[cm]])
                    for _ in range(k):
                        x = f1(x)
                    fc = x[0, 0] - cm
                    if fa * fc <= 0:
                        b = cm
                    else:
                        a = cm; fa = fc
                roots.append([0.5 * (a + b)])
            cyc = distinct_cycles(f1, np.array(roots).reshape(-1, 1), k, 1e-4 * (hi - lo))
            res = pool.map(_work, [dec(cc[:, 0]) for cc in cyc], chunksize=2)
            conv = 0
            for rr in res:
                if rr is not None:
                    conv += 1
                    OS.add(rr[0], rr[1], "pca1")
            st[k] = dict(candidates=len(cyc), converged=conv)
            print("PC1 fit     k=%2d: %3d Newton runs, %3d converged; orbits so far %s" % (k, len(cyc), conv, OS.count("pca1")), flush=True)
        stats["pca1"] = dict(per_k=st, time=time.time() - t0)
    pool.close()
    pickle.dump(dict(OS=OS, stats=stats), open(fout, "wb"))
    print(name, "all orbits:", OS.count(), " close:", OS.count("close"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "both", seed=int(sys.argv[3]) if len(sys.argv) > 3 else 1,
         dlat=int(sys.argv[4]) if len(sys.argv) > 4 else None)
