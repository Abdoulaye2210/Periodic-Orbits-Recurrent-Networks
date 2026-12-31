"""Section data: a long trajectory of the network and its upward crossings of the plane z[kap] = 1."""
import sys, time, json, os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from config import CASES, DATA
from plnet.fastsim import section, traj, lyapunov, kaplan_yorke

if __name__ == "__main__":
    second = "--second" in sys.argv          # a second, independent trajectory (out-of-sample tests)
    for name in [a for a in sys.argv[1:] if not a.startswith("--")]:
        c = CASES[name]; net = c["net"]()
        rng = np.random.default_rng(c["seed0"] + (1000 if second else 0))
        z = rng.standard_normal(net.n) * 0.5
        _, z = traj(net.W, net.b, z, 0.01, 150000, 150000)          # transient
        if second and len(section(net.W, net.b, z, 0.005, 400000, c["kap"], c.get("s", 1.0), maxout=200000)[0]) == 0:
            z = -z      # the network is odd: the trajectory went to the mirror attractor, use its image
        t0 = time.time(); pts = []; tt = []; T0 = 0.0; nsteps = 0
        while sum(len(p) for p in pts) < c["nret"]:
            P, T, z = section(net.W, net.b, z, 0.005, 4000000, c["kap"], c.get("s", 1.0), maxout=200000)
            pts.append(P); tt.append(T + T0); T0 += 4000000 * 0.005; nsteps += 4000000
        P = np.concatenate(pts)[:c["nret"]]; T = np.concatenate(tt)[:c["nret"]]
        lam = (np.sort(lyapunov(net.W, net.b, z, 0.005, 4000000, k=min(net.n, 8), every=10))[::-1]
               if not (second or "s" in c) else np.zeros(1))
        np.savez(os.path.join(DATA, "sec_%s%s.npz" % (name, "b" if second else "")), P=P, T=T, kap=c["kap"], lyap=lam)
        if not second and "s" not in c:
            json.dump(net.to_json(), open(os.path.join(DATA, "net_%s.json" % name), "w"))
        print("%s%s: %d returns, mean return time %.4f, Lyapunov exponents %s  [%.0fs]" % (
            name, "b" if second else "", len(P), np.mean(np.diff(T)), np.array2string(lam[:5], precision=3), time.time() - t0))
