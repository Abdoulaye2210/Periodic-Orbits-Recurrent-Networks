"""Independent floating point check of some proved orbits (Section 5.2); not part of the proofs.

The network equation is integrated with the adaptive Runge-Kutta method DOP853 of SciPy from the first switching point of a proved
orbit, together with the variational equation, over the proved period.  The integration stops at every threshold crossing, so that
no step contains a point where the Jacobian matrix jumps.  Only the weights, the starting point and the period are read from the
results.  The program prints the distance between the end point and the starting point, and the modulus of the largest eigenvalue
of the fundamental matrix, to be compared with the proved multiplier."""
import os, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.integrate import solve_ivp
from config import CASES, RES
from plnet.nets import random_net

TOL = dict(method="DOP853", rtol=1e-12, atol=1e-12)


def check(label, net, orb, T, mu):
    W, b, n = net.W, net.b, net.n; z0 = np.insert(np.array([float.fromhex(h) for h in orb["theta_hex"]]), orb["kap0"], float(orb["s0"])); t0 = time.time()

    def rhs(t, y):
        z, P = y[:n], y[n:].reshape(n, n); return np.concatenate([-z + W @ np.clip(z, -1, 1) + b, ((W * (np.abs(z) < 1)[None, :] - np.eye(n)) @ P).ravel()])

    ev = []
    for s in (1.0, -1.0):                                         # all thresholds of all units; the event function of a group is a minimum of distances with sign
        for i in range(n):
            e = (lambda i, s: lambda t, y: y[i] - s)(i, s); e.terminal = True; ev.append(e)
    y = np.concatenate([z0, np.eye(n).ravel()]); t = 0.0; events = 0
    while t < T - 1e-13:
        h = min(1e-7, T - t); y = solve_ivp(rhs, (t, t + h), y, first_step=0.5 * h, **TOL).y[:, -1]; t += h     # leave the threshold that was just crossed
        if t >= T - 1e-13: break
        sol = solve_ivp(rhs, (t, T), y, events=ev, **TOL); te = sol.t[-1]
        if te > t: y = solve_ivp(rhs, (t, te), y, **TOL).y[:, -1]                                        # the same arc again, up to the crossing
        if sol.status == 1:
            i = int(np.argmin([np.min(np.abs(q - te)) if len(q) else np.inf for q in sol.t_events])); s, u = (1.0, i) if i < n else (-1.0, i - n); f = rhs(te, y); dt = -(y[u] - s) / f[u]; y = y + dt * f; te += dt; events += 1
        t = te
    z = y[:n]; ev_ = np.abs(np.linalg.eigvals(y[n:].reshape(n, n))); m = ev_.max()
    print("%-26s M %4d  events %4d  T %.8f  distance %.1e  |mu1| %.9g  proved %.9g  relative difference %.1e  %.0fs" % (label, len(orb["events"]), events, T, np.max(np.abs(z - z0)), m, mu, abs(m / mu - 1), time.time() - t0), flush=True)


if __name__ == "__main__":
    for name in ("ZN3", "R24"):
        C = sorted(json.load(open(os.path.join(RES, "certified_%s.json" % name))).values(), key=lambda v: (v["k"], v["period"])); pick = [C[0], C[len(C) // 2], C[-1]]
        if name == "R24": pick.append(max(C, key=lambda v: v["mu_abs"][0]))
        for v in pick: check("%s k=%d" % (name, v["k"]), CASES[name]["net"](), v["orbit"], v["period"], v["mu_abs"][0])
    from trained import load
    v = [o for o in json.load(open(os.path.join(RES, "certified_L24.json"))) if o["word"] == "LLRLR"][0]; check("L24 LLRLR", load()[0], v["orbit"], v["period"], abs(v["mu1"]))
    v = json.load(open(os.path.join(RES, "networks", "E96_s3_orbits.json")))[0]; check("96 units, seed 3", random_net(96, 6.0, 3), v["orbit"], v["period"], v["mu_abs"][0])
