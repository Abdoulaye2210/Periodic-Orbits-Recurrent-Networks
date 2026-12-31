"""Numerical averages of Section 5.4 (not part of the proofs), computed with the exact flow of each region.

  python3 averages.py traj      long trajectories: Lyapunov exponents, mean return time, averages of observables with
                                standard errors, and 10^5 section points      -> results/trajectory_NAME.json, data/long_NAME.npz
  python3 averages.py orbits    the same quantities from the proved orbits: weights 1/|Lambda|, equal weights, cycle
                                expansions, distribution of the section points -> results/averages_NAME.json"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from config import CASES, RES, DATA
from plnet.plsim import PLSim, mean_err
from plnet.cap import Orbit
from cycleexp import expansion

OBS = {"R24": [(15, 15), (4, 15), (2, 2)], "ZN3": [(0, 0), (0, 1), (2, 2)]}; NV = {"R24": 5, "ZN3": 3}


def sim(name):
    net = CASES[name]["net"](); return net, PLSim(-np.eye(net.n), net.W, net.b)


def start(name):
    """a state on the attractor whose trajectory crosses the section upwards (for R24 the mirror image does not)"""
    net, S = sim(name); z = np.random.default_rng(CASES[name]["seed0"]).standard_normal(net.n) * 0.5; kap = CASES[name]["kap"]
    _, _, z, c = S.returns(z, kap, 1.0, 1, ttrans=5000.0, nret=10 ** 6, tmax=6000.0)
    return net, S, (z if c > 0 else -z), kap


def traj(name):
    net, S, z, kap = start(name); nb, tb = 40, 25000.0
    L, Iz, I2, Rb, z = S.lyap(z, NV[name], ttrans=1000.0, nb=nb, tb=tb, hmax=0.05, pairs=OBS[name], kap=kap); m, e = mean_err(L); r, re = mean_err(Rb); s = np.cumsum(m); j = int(np.sum(s > 0)); D = j + s[j - 1] / abs(m[j])
    mz, ez = mean_err(Iz); m2, e2 = mean_err(I2); out = dict(lyap=m.tolist(), err=e.tolist(), D=float(D), Tbar=1 / r, Tbar_err=re / r ** 2, mean_z=mz.tolist(), mean_z_err=ez.tolist(), pairs=OBS[name], mean_2=m2.tolist(), mean_2_err=e2.tolist(), batches=nb, length=tb)
    print(name, "lambda", np.round(m, 5), "+/-", np.round(e, 5), "D %.4f" % D, "Tbar %.4f" % (1 / r), "z_kap %.5f +/- %.5f" % (mz[kap], ez[kap]), "pairs", np.round(m2, 5), "+/-", np.round(e2, 5), flush=True)
    P, T, z, c = S.returns(z, kap, 1.0, 1, ttrans=0.0, nret=100000, tmax=1e7); np.savez_compressed(os.path.join(DATA, "long_%s.npz" % name), P=P.astype(np.float32), T=T); json.dump(out, open(os.path.join(RES, "trajectory_%s.json" % name), "w"), indent=1)


def good(v):
    return v["success"] and v.get("minimal_period") and v.get("hyperbolic") and v.get("itinerary_ok")


def orbits(name):
    net, S = sim(name); kap = CASES[name]["kap"]; C = json.load(open(os.path.join(RES, "certified_%s.json" % name))); TR = json.load(open(os.path.join(RES, "trajectory_%s.json" % name))); O = []; worst = 0
    for key, v in C.items():
        if not good(v): continue
        o = Orbit.from_json(v["orbit"]); z0 = np.insert(np.array(o.theta), o.kap0, float(o.s0)); Iz, I2, e = S.orbit_integrals(z0, o.patterns[0], v["period"], OBS[name]); worst = max(worst, e)
        O.append(dict(k=v["k"], T=v["period"], mu=v["mu_abs"][0], sign=-1 if v["multipliers"][0].strip().startswith("[-") else 1, Iz=Iz, I2=I2, pts=np.array(v["section_points"])))
    K = max(o["k"] for o in O); print(name, len(O), "orbits, K", K, "largest closing error %.1e" % worst); a_ = [kap]; rows = []
    A = np.array([np.concatenate([[np.log(o["mu"])], o["Iz"][a_], o["I2"]]) for o in O]); k_ = np.array([o["k"] for o in O]); T_ = np.array([o["T"] for o in O]); mu = np.array([o["mu"] for o in O])
    long = np.load(os.path.join(DATA, "long_%s.npz" % name)); P = long["P"].astype(float); mean = P.mean(0); X = P - mean; Vt = np.linalg.svd(X[:20000], full_matrices=False)[2]; v = X @ Vt[0]; vs = np.sort(v)
    for k in range(1, K + 1):
        q = np.array([k // d if k % d == 0 else 0 for d in k_]); w = np.where(q > 0, k_ * mu ** (-q.astype(float)), 0.0); N = int(np.sum(k_[q > 0])); G = w.sum(); den = np.sum(w * q * T_)
        row = dict(k=k, orbits=int(np.sum(k_ == k)), N=N, Gamma=float(G), weighted=(np.sum((w * q)[:, None] * A, 0) / den).tolist() if N else None, Tbar=float(den / G / k) if N else None, equal=float(np.sum(np.where(q > 0, k_ * q * A[:, 0], 0)) / N / k) if N else None)
        if N:                                                    # distribution functions of the first principal component
            pts = np.concatenate([o["pts"] for o, qq in zip(O, q) if qq > 0]); u = (pts - mean) @ Vt[0]; ww = np.concatenate([np.full(o["k"], o["mu"] ** (-float(qq))) for o, qq in zip(O, q) if qq > 0])
            i = np.argsort(u); u, ww = u[i], ww[i]; Fe = np.searchsorted(vs, u, side="right") / len(vs); Fw = np.cumsum(ww) / ww.sum(); Fu = np.arange(1, len(u) + 1) / len(u)
            ks = lambda F: float(max(np.max(np.abs(F - Fe)), np.max(np.abs(np.concatenate([[0], F[:-1]]) - Fe)))); row.update(ks_weighted=ks(Fw), ks_equal=ks(Fu))
            if k == K: np.savez(os.path.join(DATA, "measure_%s.npz" % name), u=u, w=ww, v=vs[::20], traj=v[:20000])
        rows.append(row); print({a: (np.round(b, 4).tolist() if isinstance(b, list) else (round(b, 4) if isinstance(b, float) else b)) for a, b in row.items()})
    E = expansion(k_, mu, T_, A, K); cyc = [dict(N=n, zeta=float(E["value"][n]), Tbar=float(E["T"][n] / E["n"][n]), avg=(E["A"][n] / E["T"][n]).tolist()) for n in range(1, K + 1)]
    for c in cyc: print("  cycle expansion N %2d  1/zeta %.4f  Tbar %.4f  averages %s" % (c["N"], c["zeta"], c["Tbar"], np.round(c["avg"], 5)))
    print("  trajectory: Tbar %.4f averages" % TR["Tbar"], np.round([TR["lyap"][0]] + [TR["mean_z"][kap]] + TR["mean_2"], 5), "+/-", np.round([TR["err"][0]] + [TR["mean_z_err"][kap]] + TR["mean_2_err"], 5))
    json.dump(dict(rows=rows, cycles=cyc, observables=["lambda", "z_%d" % (kap + 1)] + ["z_%d z_%d" % (a + 1, b + 1) for a, b in OBS[name]]), open(os.path.join(RES, "averages_%s.json" % name), "w"), indent=1)


if __name__ == "__main__":
    for nm in (sys.argv[2:] or ["R24", "ZN3"]):
        dict(traj=traj, orbits=orbits)[sys.argv[1]](nm)
