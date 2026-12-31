"""A family of random networks W = round_3(6 J), J_ij ~ N(0, 1/n), J_ii = 0, b = 0 (Section 5.8).

  python3 ensemble.py survey N0 [N1 ...]     Lyapunov exponents of the seeds 1, 2, 3, ... for n = N0, ...; keeps the first
                                             ones that are still chaotic after a long time (10 for n = 24, 5 for n = 48,
                                             3 for n = 96)
  python3 ensemble.py exponents               exponents and Lyapunov dimensions of these networks from longer trajectories, with
                                             standard errors (the values of Table 9)
  python3 ensemble.py run NAME [NAME ...]     section, one-dimensional models, searches and proofs for one network;
                                             NAME = E24_s6 etc., or a prefix such as E24
  python3 ensemble.py again NAME [NAME ...]   proofs with higher precision for the orbits that run could not prove
Results: results/ensemble_survey.json, results/ensemble_exponents.json, results/networks/NAME.json (summary) and NAME_orbits.json (proofs).
The section is one of the planes z_i = 1 or z_i = -1, crossed upwards: the one with the best one-dimensional model if its
relative error is below 0.05, and otherwise the plane that is crossed most often."""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
from config import RES
from plnet.nets import random_net
from plnet.plsim import PLSim, FastFlow, mean_err
from plnet.search import newton_ms, OrbitSet, close_return_candidates
from plnet.symbolic import IntervalMap, DataCurve, curve_model
from plnet.cap import PLCap, Orbit, orbit_from_points, certify_orbit

DIR = os.path.join(RES, "networks"); os.makedirs(DIR, exist_ok=True)
SURVEY = os.path.join(RES, "ensemble_survey.json"); GAIN = 6.0; WANT = {24: 10, 48: 5, 96: 3}; LONG = {24: 1e5, 48: 5e4, 96: 2e4}
PAR = {24: dict(prec=512, K1=10, time=60.0, runs=20, cap=60, cert=30, far=20, close=0.03, nsec=8000, tsec=4e4), 48: dict(prec=512, K1=8, time=45.0, runs=16, cap=40, cert=12, far=12, close=0.05, nsec=4000, tsec=1.5e4),
       96: dict(prec=512, K1=4, time=45.0, runs=10, cap=8, cert=2, far=2, close=0.10, nsec=2000, tsec=1e4)}
# K1: largest number of crossings for the words; time: close returns are used for all k <= 12 with k times the mean return time below this
# number; runs: Newton runs for each k; close: largest distance of a close return / diameter of the section set; cert, far: largest
# number of orbits proved, with and without a section near a curve


def sim(net):
    return PLSim(-np.eye(net.n), net.W, net.b)


def persistence(n, seed, z):
    """largest exponent after a long time (LONG), to exclude networks whose chaos is only a long transient"""
    L = sim(random_net(n, GAIN, seed)).lyap(np.array(z), 1, ttrans=0.96 * LONG[n], nb=8, tb=0.005 * LONG[n], hmax=0.05)[0]; m, e = mean_err(L); return float(m[0]), float(e[0])


def survey(ns):
    """classifies the seeds 1, 2, 3, ...; entries that exist in the results file are not computed again"""
    out = json.load(open(SURVEY)) if os.path.exists(SURVEY) else {}
    for n in ns:
        got = 0
        for seed in range(1, 400):
            if got >= WANT[n]:
                break
            name = "E%d_s%d" % (n, seed)
            if name not in out:
                net = random_net(n, GAIN, seed); S = sim(net); z0 = np.random.default_rng(1000 + seed).normal(size=n); nv = 6 if n == 24 else (10 if n == 48 else 16)
                L, Iz, I2, R, z = S.lyap(z0, nv, ttrans=2000.0, nb=20, tb=500.0 if n < 96 else 200.0, hmax=0.05)
                m, e = mean_err(L); s = np.cumsum(m); j = int(np.sum(s > 0)) if s[-1] < 0 else None
                D = None if j is None else (0.0 if m[0] < -1e-3 else j + s[j - 1] / abs(m[j]) if j > 0 else 0.0)
                out[name] = dict(n=n, seed=seed, lyap=m.tolist(), err=e.tolist(), D=D, chaotic=bool(m[0] > 0.02 and m[0] > 5 * e[0]), z=z.tolist(), positive=int(np.sum((m > 0.01) & (m > 4 * e))))
            v = out[name]
            if v["chaotic"] and "late" not in v:
                v["late"] = persistence(n, seed, v["z"]); v["chaotic"] = bool(v["late"][0] > 0.01 and v["late"][0] > 5 * v["late"][1])
            got += v["chaotic"]
            print(name, "lambda", np.round(v["lyap"][:5], 4), "+/- %.4f" % v["err"][0], "D", None if v["D"] is None else round(v["D"], 2), "late", v.get("late"), "chaotic" if v["chaotic"] else "", flush=True)
            json.dump(out, open(SURVEY + ".tmp", "w")); os.replace(SURVEY + ".tmp", SURVEY)


def dimension(m):
    """Lyapunov dimension of Kaplan and Yorke for the exponents m"""
    s = np.cumsum(m); j = int(np.sum(s > 0)); assert 0 < j < len(m); return j + s[j - 1] / abs(m[j])


def _exponents(a):
    name, v = a; n = v["n"]; nb, tb = {24: (40, 1000.0), 48: (40, 500.0), 96: (40, 500.0)}[n]; t = time.time()
    L = sim(random_net(n, GAIN, v["seed"])).lyap(np.array(v["z"]), len(v["lyap"]), ttrans=500.0, nb=nb, tb=tb, hmax=0.05)[0]; m, e = mean_err(L)
    q = np.array([dimension(np.delete(L, i, axis=0).mean(0)) for i in range(nb)])                    # the standard error of D by the jackknife
    return name, dict(n=n, seed=v["seed"], T=nb * tb, lyap=m.tolist(), err=e.tolist(), D=float(dimension(m)), D_err=float(np.sqrt((nb - 1) / nb * np.sum((q - q.mean()) ** 2))), blocks=np.round(L, 6).tolist(), time=round(time.time() - t, 1))


def exponents():
    """exponents and dimensions of the chaotic networks from longer trajectories that start at the last points of the survey"""
    sv = {k: v for k, v in json.load(open(SURVEY)).items() if v["chaotic"]}; out = {}
    with Pool(2) as pool:
        for name, r in pool.imap_unordered(_exponents, sorted(sv.items(), key=lambda a: -a[1]["n"])):
            out[name] = r; print(name, "lambda_1 %.4f +/- %.4f" % (r["lyap"][0], r["err"][0]), "D %.3f +/- %.3f" % (r["D"], r["D_err"]), "| survey %.4f +/- %.4f, %.3f" % (sv[name]["lyap"][0], sv[name]["err"][0], sv[name]["D"]), r["time"], "s", flush=True)
    json.dump({k: out[k] for k in sv}, open(os.path.join(RES, "ensemble_exponents.json"), "w"))


_G = {}


def _init(n, seed, kap, s, prec):
    net = random_net(n, GAIN, seed); _G.update(fl=FastFlow(net), cap=PLCap(net, prec=prec), kap=kap, s=s)


def _newton(Y):
    t = time.time(); r = newton_ms(_G["fl"], Y, _G["kap"], s=float(_G["s"]), maxit=10, lam_min=0.06); return r, time.time() - t


def _certify(a):
    k, Y = a; orb = orbit_from_points(_G["fl"], Y, _G["kap"], float(_G["s"]))
    if orb is None:
        return dict(success=False, reason="floating point orbit lost", k=k)
    for prec in (_G["cap"].prec, 2 * _G["cap"].prec):
        cap = _G["cap"] if prec == _G["cap"].prec else PLCap(_G["cap"].net, prec=prec); out, x = certify_orbit(cap, orb); out["prec"] = prec
        if out["success"] and out.get("hyperbolic"): break
    out["k"] = k; out["orbit"] = orb.to_json(); return out


def bands(Y, bmax=16):
    """number b of pieces of the section set that are visited cyclically: the smallest b for which almost all the b-th returns
    are close to their starting points, compared with the size of the whole set (1 if there is no such b)"""
    diam = np.linalg.norm(Y.max(0) - Y.min(0))
    for b in range(1, bmax + 1):
        if np.quantile(np.linalg.norm(Y[b:] - Y[:-b], axis=1), 0.99) < 0.25 * diam: return b
    return 1


def sections(S, n, z0, P):
    """one-dimensional models on all the planes z_i = 1 and z_i = -1 that the trajectory crosses upwards often enough,
    ordered by their error (rms distance between the predicted and the true next section point / size of the section set).  If
    the section set consists of b pieces that are visited cyclically, the models describe the b-th return map on one piece, and
    the error refers to the size of this piece."""
    cnt, _, _, z = S.crossings(z0, 100.0, 3000.0); pl = [int(q) for q in np.argsort(-cnt) if cnt[q] >= 150][:24]; NM = P["nsec"]
    cnt, X_, T_, z = S.crossings(z, 0.0, P["tsec"], pl, NM); out = []; sets = {}
    for q, Pq, Tq in zip(pl, X_, T_):
        m = min(int(cnt[q]), NM); Y = np.delete(Pq[:m], q % n, axis=1); sets[(q % n, 1 if q < n else -1)] = (Y, float(np.mean(np.diff(Tq[:m]))))
        if q == pl[0]: first = (q, Y, float(np.mean(np.diff(Tq[:m]))))
        if m < 1000:
            continue
        b = bands(Y); Y = Y[::b]; X = Y - Y.mean(0); Vt = np.linalg.svd(X, full_matrices=False)[2]; size = np.sqrt(np.sum(np.var(Y, axis=0)))
        for lab in ("linear", "curve"):
            try:
                v, C = (X @ Vt[0], DataCurve(X @ Vt[0], Y)) if lab == "linear" else curve_model(X, Y)[1:3]; M = IntervalMap(C.f, C.lo, C.hi)
                err = float(np.sqrt(np.mean(np.sum((C.lift(C.f(v[:-1:7])) - Y[1::7]) ** 2, axis=1))) / size)
                out.append((err, q % n, 1 if q < n else -1, lab, len(M.letters), M, C, b))
            except ValueError:
                out.append((9.0, q % n, 1 if q < n else -1, lab, 99, None, None, b))
    out.sort(key=lambda r: r[0]); return out, first, sets


def run(name):
    sv = json.load(open(SURVEY))[name]; n, seed = sv["n"], sv["seed"]; P = PAR[n]; net = random_net(n, GAIN, seed); S = sim(net); t0 = time.time()
    models, first, sets = sections(S, n, sv["z"], P); good = [r for r in models if 2 <= r[4] <= 12]; best = good[0] if good else None
    near = best is not None and best[0] < 0.05
    kap, s = (best[1], best[2]) if near else (first[0] % n, 1 if first[0] < n else -1); Y, Tbar = sets[(kap, s)]; b = bands(Y)
    pool = Pool(2, initializer=_init, initargs=(n, seed, kap, s, P["prec"])); OS = OrbitSet(); info = {}
    if near:
        err, _, _, lab, nb, M, C, _ = best; K1 = P["K1"] if b == 1 else max(1, 21 // b); cy = M.cycles(K1); K = K1; fl = FastFlow(net)
        while K > 1 and sum(len(cy[k]) for k in range(1, K + 1)) > P["cap"]:
            K -= 1
        def guess(p):                                             # the points on the other pieces are images under the return map
            G = []
            for y in C.lift(p):
                for i in range(b):
                    G.append(y); y = fl.retmap(y, kap, float(s), 1)[0] if i < b - 1 else y
            return np.array(G)
        found = {}; conv = {}
        for k in range(1, K + 1):
            res = pool.map(_newton, [guess(p) for w, p in cy[k]], chunksize=1) if cy[k] else []; f = set()
            for (w, p), (r, dt) in zip(cy[k], res):
                if r is not None:
                    OS.add(r[0], r[1], "words"); i = OS.find(r[0], r[1])
                    if i is not None and OS.orbits[i]["k"] == b * k: f.add(i)
            found[b * k] = len(f); conv[b * k] = sum(1 for r, _ in res if r is not None)
        info["words"] = dict(coordinate=lab, error=err, branches=nb, K=b * K, cycles={b * k: len(cy[k]) for k in range(1, K + 1)}, converged=conv, orbits=found)
    K2 = info["words"]["K"] if near else max(1, min(12, int(P["time"] / Tbar))); diam = np.linalg.norm(Y.max(0) - Y.min(0)); cr = {}; runs = {}; new = 0
    if b > 1: K2 = max(K2, b); diam = np.linalg.norm(Y[::b].max(0) - Y[::b].min(0))
    for k in range(b, K2 + 1, b):
        idx, dist = close_return_candidates(Y, k, P["close"] * diam, P["runs"]); res = pool.map(_newton, [Y[i:i + k] for i in idx], chunksize=1) if len(idx) else []; f = set()
        for r, dt in res:
            if r is not None:
                new += bool(OS.add(r[0], r[1], "close")); i = OS.find(r[0], r[1])
                if i is not None and OS.orbits[i]["k"] == k: f.add(i)
        cr[k] = len(f); runs[k] = len(idx)
    info["close"] = dict(K=K2, runs=runs, orbits=cr, not_in_words=new); ts = time.time() - t0
    print(name, "unit", kap + 1, "s", s, "bands", b, "Tbar %.2f" % Tbar, "best models", [(round(r[0], 4), r[1] + 1, r[2], r[3], r[4]) for r in models[:3]], "orbits", OS.count(), info, "%.0fs" % ts, flush=True)
    tasks = [(o["k"], o["Y"]) for o in sorted(OS.orbits, key=lambda o: o["T"])][:P["cert" if near else "far"]]; t1 = time.time()
    cert = pool.map(_certify, tasks, chunksize=1); pool.close(); good = [c for c in cert if c["success"] and c.get("minimal_period") and c.get("hyperbolic")]
    summ = dict(name=name, n=n, seed=seed, unit=kap + 1, s=s, bands=b, Tbar=Tbar, models=[(r[0], r[1] + 1, r[2], r[3], r[4]) for r in models], near_curve=bool(near), search=info, found={int(k): v for k, v in OS.count().items()}, orbits=len(OS.orbits), attempted=len(tasks), certified=len(good), active=[int(min(c["n_active"] for c in good)), int(max(c["n_active"] for c in good))] if good else None,
                M=[int(min(c["M"] for c in good)), int(max(c["M"] for c in good))] if good else None, unstable=sorted(set(c["n_unstable"] for c in good)), mu_max=max([c["mu_abs"][0] for c in good] or [0]), period_max=max([c["period"] for c in good] or [0]), lyap=sv["lyap"], err=sv["err"], D=sv["D"], time_search=ts, time_certify=time.time() - t1,
                per_k={k: sum(1 for c in good if c["k"] == k) for k in range(1, K2 + 1)}, prec=P["prec"])
    json.dump(summ, open(os.path.join(DIR, name + ".json"), "w"), indent=1); json.dump(cert, open(os.path.join(DIR, name + "_orbits.json"), "w"))
    print(name, "certified %d of %d" % (len(good), len(tasks)), "active", summ["active"], "M", summ["M"], "unstable", summ["unstable"], [c.get("reason") for c in cert if not (c["success"] and c.get("hyperbolic"))][:3], "%.0fs" % summ["time_certify"], flush=True)


def _again(a):
    n, seed, c = a; net = random_net(n, GAIN, seed); orb = Orbit.from_json(c["orbit"])
    for prec in (512, 1024, 2048):
        out, x = certify_orbit(PLCap(net, prec=prec), orb); out["prec"] = prec
        if out["success"] and out.get("hyperbolic"): break
    out["k"] = c["k"]; out["orbit"] = c["orbit"]; return out


def again(name):
    """proofs, with higher precision if necessary, for the orbits of a network that have not been proved by run"""
    f = os.path.join(DIR, name + ".json"); e = json.load(open(f)); cert = json.load(open(f.replace(".json", "_orbits.json"))); ok = lambda c: c["success"] and c.get("minimal_period") and c.get("hyperbolic"); bad = [i for i, c in enumerate(cert) if not ok(c)]
    if not bad: return
    with Pool(2) as pool:
        for i, out in zip(bad, pool.imap(_again, [(e["n"], e["seed"], cert[i]) for i in bad])): cert[i] = out; print(name, "orbit", i, "M", out["M"], "bits", out["prec"], bool(ok(out)), out.get("reason"), "unstable", out.get("n_unstable"), "%.0fs" % out.get("time", 0), flush=True)
    good = [c for c in cert if ok(c)]; rng = lambda q: [int(min(c[q] for c in good)), int(max(c[q] for c in good))]
    e.update(certified=len(good), active=rng("n_active"), M=rng("M"), unstable=sorted({c["n_unstable"] for c in good}), mu_max=max(c["mu_abs"][0] for c in good), period_max=max(c["period"] for c in good)); json.dump(e, open(f, "w"), indent=1); json.dump(cert, open(f.replace(".json", "_orbits.json"), "w"))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "survey":
        survey([int(x) for x in a[1:]])
    elif a[0] == "exponents":
        exponents()
    elif a[0] == "again":
        for nm in a[1:]: again(nm)
    else:
        names = [k for k, v in json.load(open(SURVEY)).items() if v["chaotic"]]
        for nm in names:
            if any(nm == x or (nm.startswith(x) and nm[len(x):len(x) + 1] == "_") for x in a[1:]) and not (os.path.exists(os.path.join(DIR, nm + ".json")) and "--force" not in a):
                run(nm)
