"""Discovery curves on the network R24: distinct periodic orbits found as a function of the number of Newton
runs, for (a) close returns of the trajectory (closest first), (b) segments of the trajectory taken at random,
(c) the periodic points of the learned latent map.  Usage: python3 discovery.py K NCLOSE NRANDOM"""
import sys, time, json, os, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
from config import CASES, DATA, RES
from plnet.flow import PLFlow
from plnet.search import newton_ms, OrbitSet, close_return_candidates, canonical
from plnet.learn import distinct_cycles

_fl = None; _kap = None


def _init(name):
    global _fl, _kap
    c = CASES[name]
    _fl = PLFlow(c["net"](), h=c["h"]); _kap = c["kap"]


def _work(Y, maxit=20):
    t = time.time()
    r = newton_ms(_fl, Y, _kap, maxit=maxit)
    return r, time.time() - t


def _work_random(Y):
    return _work(Y, maxit=12)


def curve(results, OSall):
    """list of (converged, orbit index or -1, time) -> cumulative number of distinct orbits"""
    seen = set(); cum = []; out = []
    for r, dt in results:
        idx = -1
        if r is not None:
            idx = OSall.find(r[0], r[1])
            if idx is None:
                OSall.add(r[0], r[1], "discovery")
                idx = OSall.find(r[0], r[1])
            seen.add(idx)
        out.append((r is not None, idx, dt))
        cum.append(len(seen))
    return cum, out


def main(name, K, nclose, nrand):
    c = CASES[name]
    d = np.load(os.path.join(DATA, "sec_%s.npz" % name)); P = d["P"]; kap = int(d["kap"])
    Ysec = np.delete(P, kap, axis=1)
    diam = np.linalg.norm(Ysec.max(0) - Ysec.min(0))
    store = pickle.load(open(os.path.join(RES, "orbits_%s.pkl" % name), "rb"))
    OSall = store["OS"]
    m = pickle.load(open(os.path.join(RES, "model_%s_learned1.pkl" % name), "rb"))
    M, mu, Vt, scale = m["M"], m["mu"], m["Vt"], m["scale"]
    lift = lambda z: (z * scale) @ Vt + mu
    U = m["U"]
    fout = os.path.join(RES, "discovery_%s.json" % name)
    allres = json.load(open(fout)) if os.path.exists(fout) else {}
    with Pool(2, initializer=_init, initargs=(name,)) as pool:
        for k in K:
            t0 = time.time()
            idx, dist = close_return_candidates(Ysec, k, 0.03 * diam, nclose)
            rc = pool.map(_work, [Ysec[i:i + k] for i in idx], chunksize=1)
            rng = np.random.default_rng(1000 + k)
            starts = rng.choice(len(Ysec) - k, nrand, replace=False)
            rr = pool.map(_work_random, [Ysec[i:i + k] for i in starts], chunksize=1)
            # learned: periodic points of the latent map, in the order of the latent coordinate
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
            cyc = distinct_cycles(M.Phi, np.array(roots).reshape(-1, 1), k, 1e-4 * (hi - lo))
            rl = pool.map(_work, [lift(M.Dn(cc)) for cc in cyc], chunksize=1)
            res = {}
            for lab, R in (("close", rc), ("random", rr), ("learned", rl)):
                cum, out = curve(R, OSall)
                res[lab] = dict(cum=cum, converged=[bool(o[0]) for o in out], orbit=[int(o[1]) for o in out],
                                time=[float(o[2]) for o in out])
                print("k=%d %-8s runs %4d converged %4d distinct %4d  time per run %.2fs" % (
                    k, lab, len(R), sum(o[0] for o in out), cum[-1] if cum else 0,
                    np.mean([o[2] for o in out]) if out else 0), flush=True)
            res["within_eps"] = int((dist < 0.03 * diam).sum())
            allres[str(k)] = res
            json.dump(allres, open(fout, "w"))
            print("   k=%d done in %.0fs; close returns within eps: %d" % (k, time.time() - t0, res["within_eps"]), flush=True)
    store["OS"] = OSall
    pickle.dump(store, open(os.path.join(RES, "orbits_%s.pkl" % name), "wb"))


if __name__ == "__main__":
    main("R24", [int(v) for v in sys.argv[1].split(",")], int(sys.argv[2]), int(sys.argv[3]))
