"""Section data: upward crossings of the plane z[kap] = s along a long trajectory, computed with the exact flow.

  python3 make_data.py R24 R24c [--second]     data/sec_NAME.npz (or sec_NAMEb.npz: a second, independent trajectory)
The data of the three-cell network ZN3 (data/sec_ZN3.npz) were made with the classical Runge-Kutta method, step 0.005,
by old/make_data_v7.py."""
import sys, time, json, os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from config import CASES, DATA
from plnet.plsim import PLSim

if __name__ == "__main__":
    second = "--second" in sys.argv
    for name in [a for a in sys.argv[1:] if not a.startswith("--")]:
        c = CASES[name]; net = c["net"](); S = PLSim(-np.eye(net.n), net.W, net.b); kap, s = c["kap"], c.get("s", 1.0); t0 = time.time()
        z = np.random.default_rng(c["seed0"] + (1000 if second else 0)).standard_normal(net.n) * 0.5
        P, T, z, k = S.returns(z, kap, s, 1, ttrans=5000.0, nret=1000, tmax=6000.0)
        if k == 0: z = -z                                       # mirror attractor: use the image under z -> -z
        P, T, z, k = S.returns(z, kap, s, 1, ttrans=0.0, nret=c["nret"], tmax=1e7)
        np.savez(os.path.join(DATA, "sec_%s%s.npz" % (name, "b" if second else "")), P=P, T=T, kap=kap)
        if not second and "s" not in c: json.dump(net.to_json(), open(os.path.join(DATA, "net_%s.json" % name), "w"))
        print("%s%s: %d returns, mean return time %.4f  [%.0fs]" % (name, "b" if second else "", len(P), np.mean(np.diff(T)), time.time() - t0), flush=True)
