"""Lyapunov exponents of the two networks, computed with the corrected routine of plnet/sim.c
(classical Runge-Kutta for the state and the tangent vectors with the same stages), for two step sizes, from a
point of the stored trajectory.  Writes results/lyapunov.json; analyze.py reads the exponents from there.

usage:  python3 scripts/lyapunov_spectrum.py            (about four minutes on two cores)"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from plnet.fastsim import lyapunov, traj, kaplan_yorke
from config import CASES, DATA, RES

out = {}
for name, T in [("ZN3", 50000.0), ("R24", 20000.0)]:
    net = CASES[name]["net"](); sec = np.load(os.path.join(DATA, "sec_%s.npz" % name))
    z = np.array(sec["P"][-1], float)                     # a point of the stored trajectory, on the attractor
    _, z = traj(net.W, net.b, z, 0.005, 20000, 20000)       # 100 time units more
    res = {}
    for dt in (0.002, 0.001):
        t0 = time.time()
        lam = np.sort(lyapunov(net.W, net.b, z, dt, int(round(T / dt)), k=3, every=10))[::-1]
        res["%g" % dt] = [float(x) for x in lam]
        print("%s  dt=%g  T=%g  exponents %s  [%.0f s]" % (name, dt, T, np.array2string(lam, precision=4), time.time() - t0), flush=True)
    lam = np.array(res["0.001"])
    out[name] = dict(T=T, exponents=res, lyap=[float(x) for x in lam], kaplan_yorke=float(kaplan_yorke(lam)),
                     mean_return_time=float(np.mean(np.diff(sec["T"]))))
json.dump(out, open(os.path.join(RES, "lyapunov.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
