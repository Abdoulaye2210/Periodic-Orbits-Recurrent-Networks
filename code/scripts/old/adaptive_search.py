"""Adaptive search: the learned return map is trained again where Newton's method failed.

Round 0 is the search with the learned map of compare_search.py (method "learned", same seed and data).
After each round, every first guess for which Newton's method did not converge to a primitive orbit of the
predicted period gives new training pairs: from each of its k section points the true return map is applied
NA times, and the pairs of consecutive points are added to the training data, each repeated W times. The model
is trained for EP more epochs on the enlarged data, the candidates are computed again, and Newton's method is
run on the candidates that differ from all the first guesses already tried.

Usage: python3 adaptive_search.py NAME [--seed 1] [--rounds 2]
Results: entry "adaptiveSEED" of results/search_stats_NAME.json, orbits added to results/orbits_NAME.pkl."""
import sys, os, time, json, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
from config import CASES, RES
from plnet.flow import PLFlow
from plnet.learn import ReturnMapModel, distinct_cycles
import compare_search as CS

NA, W, EP, LR = 4, 10, 40, 5e-4


def rot_dist(Y1, Y2):
    """distance between two cycles of section points, minimized over cyclic shifts"""
    if Y1.shape != Y2.shape:
        return np.inf
    return min(np.abs(Y1 - np.roll(Y2, s, axis=0)).max() for s in range(len(Y1)))


def candidates(Mdl, Zr, lift, K):
    U = Mdl.E(Zr); lo, hi = U[:, 0].min(), U[:, 0].max()
    cand = {}
    for k in range(1, K + 1):
        pts = CS.periodic_points_1d(Mdl.Phi, lo, hi, k)
        cyc = distinct_cycles(Mdl.Phi, pts, k, 1e-4 * (hi - lo)) if len(pts) else []
        cand[k] = [lift(cc) for cc in cyc]
    return cand


def main(name, seed=1, rounds=2):
    c = CASES[name]; K = c["K"]
    Ysec, kap = CS.load_sec(name, "A")
    diam = np.linalg.norm(Ysec.max(0) - Ysec.min(0))
    mu = Ysec.mean(0); X = Ysec - mu
    U_, S_v, Vt = np.linalg.svd(X[:20000], full_matrices=False)
    r = min(X.shape[1], 8); scale = S_v[0] / np.sqrt(min(len(X), 20000))
    Zr = (X @ Vt[:r].T) / scale
    fmod = os.path.join(RES, "model_%s_c_learned%d.pkl" % (name, seed))
    t_train = time.time()
    if os.path.exists(fmod):
        Mdl = pickle.load(open(fmod, "rb"))["M"]
    else:
        Mdl = ReturnMapModel(r, 1, width=64, depth=2, seed=seed)
        Mdl.fit(Zr[:-1], Zr[1:], epochs=c["epochs"], batch=256, lr=2e-3, seed=seed)
    t_train = time.time() - t_train
    lift = (lambda cc: (Mdl.Dn(cc) * scale) @ Vt[:r] + mu)
    fl = PLFlow(c["net"](), h=c["h"])
    label = "adaptive%d" % seed
    fstore = os.path.join(RES, "orbits_%s.pkl" % name)
    store = pickle.load(open(fstore, "rb")); OS = store["OS"]
    pool = Pool(2, initializer=CS._init, initargs=(name, 30))
    tried = {k: [] for k in range(1, K + 1)}
    found_by_round = []
    Zin, Zout = Zr[:-1], Zr[1:]
    stats = []; found_keys = []
    for rd in range(rounds + 1):
        t0 = time.time()
        if rd > 0:
            # training pairs from the failed first guesses
            new_in, new_out = [], []
            for Y in failed:
                for y in Y:
                    cur = y
                    for _ in range(NA):
                        rr = fl.retmap(cur, kap, 1.0, 1, jac=False, tmax=200.0)
                        if rr is None:
                            break
                        new_in.append(cur); new_out.append(rr[0]); cur = rr[0]
            npairs = len(new_in)
            if npairs:
                zi = ((np.array(new_in) - mu) @ Vt[:r].T) / scale
                zo = ((np.array(new_out) - mu) @ Vt[:r].T) / scale
                Zin = np.concatenate([Zin] + [zi] * W); Zout = np.concatenate([Zout] + [zo] * W)
                tt = time.time()
                Mdl.fit(Zin, Zout, epochs=EP, batch=256, lr=LR, seed=seed + rd)
                t_train += time.time() - tt
        else:
            npairs = 0
        cand = candidates(Mdl, Zr, lift, K)
        runs, conv, failed, new_orbits, its, evs = 0, 0, [], 0, 0, 0
        for k in range(1, K + 1):
            todo = [Y for Y in cand[k] if all(rot_dist(Y, Z) > 0.02 * diam for Z in tried[k])]
            tried[k] += todo
            res = pool.map(CS._work, todo, chunksize=1) if todo else []
            for Y, (rr, it, ev, dt) in zip(todo, res):
                runs += 1; its += it; evs += ev
                ok = False
                if rr is not None:
                    conv += 1
                    was = OS.find(rr[0], rr[1])
                    before = (was is not None and label in OS.orbits[was]["methods"])
                    OS.add(rr[0], rr[1], label)
                    idx = OS.find(rr[0], rr[1])
                    if idx is not None and OS.orbits[idx]["k"] == k:
                        ok = True
                        if not before:
                            new_orbits += 1
                            o = OS.orbits[idx]
                            found_keys.append(("%d:%.9f:%.9f" % (o["k"], o["T"], o["Y"][0][0]), rd))
                if not ok:
                    failed.append(Y)
        st = dict(round=rd, candidates=sum(len(v) for v in cand.values()), runs=runs, converged=conv,
                  new_orbits=new_orbits, failed=len(failed), new_pairs=npairs, iters=its, evals=evs,
                  time=time.time() - t0)
        stats.append(st)
        print(label, st, flush=True)
    pool.close()
    total = dict(runs=sum(s["runs"] for s in stats), converged=sum(s["converged"] for s in stats),
                 orbits=sum(s["new_orbits"] for s in stats), iters=sum(s["iters"] for s in stats),
                 evals=sum(s["evals"] for s in stats), time=sum(s["time"] for s in stats), train_time=t_train)
    fstats = os.path.join(RES, "search_stats_%s.json" % name)
    allstats = json.load(open(fstats)) if os.path.exists(fstats) else {}
    allstats[label] = dict(rounds=stats, total=total, extra=dict(NA=NA, W=W, EP=EP, LR=LR), data="A",
                           found=[k for k, rd in found_keys], found_round=[rd for k, rd in found_keys])
    json.dump(allstats, open(fstats, "w"), indent=1)
    store["OS"] = OS
    pickle.dump(store, open(fstore, "wb"))
    print(label, "total", total)


if __name__ == "__main__":
    args = sys.argv[1:]
    opt = {args[i][2:]: args[i + 1] for i in range(1, len(args) - 1, 2)}
    main(args[0], seed=int(opt.get("seed", 1)), rounds=int(opt.get("rounds", 2)))
