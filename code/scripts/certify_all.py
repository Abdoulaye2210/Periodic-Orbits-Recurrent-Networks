"""Computer-assisted proofs for all the orbits found by the searches (results/orbits_NAME.pkl).
Usage: python3 certify_all.py NAME [--force]
For each orbit: itinerary from the floating point flow, refinement of the numerical solution in high precision,
Newton-Kantorovich proof, itinerary certificate, minimal period, Floquet multipliers.  One JSON file per network."""
import sys, time, json, os, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
from config import CASES, DATA, RES
from plnet.plsim import FastFlow
from plnet.cap import PLCap, orbit_from_points, certify_orbit

_fl = None; _cap = None; _kap = None


def _init(name, prec):
    global _fl, _cap, _kap
    c = CASES[name]; net = c["net"]()
    _fl = FastFlow(net); _cap = PLCap(net, prec=prec); _kap = c["kap"]


def _work(args):
    idx, k, Y, methods = args
    orb = orbit_from_points(_fl, Y, _kap, 1.0)
    if orb is None:
        return idx, dict(success=False, reason="floating point orbit lost"), None
    out = None
    for prec in (_cap.prec, 2 * _cap.prec):
        cap = _cap if prec == _cap.prec else PLCap(_cap.net, prec=prec)
        out, x = certify_orbit(cap, orb)
        out["prec"] = prec
        if out["success"] and out.get("hyperbolic"):
            break
    out["k"] = k; out["methods"] = sorted(methods)
    return idx, out, orb.to_json()


def main(name, force=False, prec=512):
    store = pickle.load(open(os.path.join(RES, "orbits_%s.pkl" % name), "rb"))
    OS = store["OS"]
    fout = os.path.join(RES, "certified_%s.json" % name)
    done = json.load(open(fout)) if (os.path.exists(fout) and not force) else {}
    tasks = []
    for idx, o in enumerate(OS.orbits):
        key = "%d:%.9f:%.9f" % (o["k"], o["T"], o["Y"][0][0])     # mirror images have equal periods
        if key not in done:
            tasks.append((key, o["k"], o["Y"], o["methods"]))
    tasks.sort(key=lambda t: t[1])
    print("%s: %d orbits, %d to certify" % (name, len(OS.orbits), len(tasks)), flush=True)
    t0 = time.time()
    with Pool(2, initializer=_init, initargs=(name, prec)) as pool:
        for cnt, (key, out, oj) in enumerate(pool.imap_unordered(_work, tasks, chunksize=1)):
            out["orbit"] = oj
            done[key] = out
            ok = out["success"] and out.get("minimal_period") and out.get("hyperbolic")
            if not ok or cnt % 10 == 0:
                print("  [%4d/%d] k=%d M=%s %s r=%s unstable=%s (%s)  %.0fs" % (
                    cnt + 1, len(tasks), out["k"], out.get("M"), "CERTIFIED" if ok else "NOT CERTIFIED", out.get("r"),
                    out.get("n_unstable"), out.get("reason", ""), time.time() - t0), flush=True)
            if cnt % 20 == 19:
                json.dump(done, open(fout, "w"))
    json.dump(done, open(fout, "w"))
    good = [v for v in done.values() if v["success"] and v.get("minimal_period") and v.get("hyperbolic")]
    print("%s: %d of %d orbits fully certified  [%.0fs]" % (name, len(good), len(done), time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], "--force" in sys.argv)
