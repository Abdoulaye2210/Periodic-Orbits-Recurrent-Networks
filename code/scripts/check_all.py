"""One command for all the checks of the paper:   python3 check_all.py [R24] [ZN3] [L24] [ensemble] [--every m]

For every orbit of the paper the stored numerical solution (itinerary, durations and starting point in double precision) is
read, and the whole proof is done again: refinement, existence (Theorem 3.1), itinerary certificate and minimal period
(Theorem 3.4), multipliers (Theorem 3.7; Lemma 3.8 for the trained network), and for the trained network the word of the orbit.
The new values of the period and of the unstable multiplier are compared with the stored ones.  Then distinct.py repeats the
finite comparisons in the proofs of the main theorems (the orbits are distinct, mirror images, words, the rank of V), and the tables
are rebuilt in a temporary directory and compared with those of the text.  Without names all networks are checked; --every m checks every
m-th orbit only.  The exit code is 0 if and only if all proofs and comparisons succeed and all tables agree."""
import os, sys, json, time, tempfile, subprocess
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool
from config import CASES, RES, TEX
from plnet.nets import random_net
from plnet.cap import PLCap, Orbit, certify_orbit
HERE = os.path.dirname(os.path.abspath(__file__)); _C = {}


def near(a, b, tol=1e-9): return abs(a - b) <= tol * max(1.0, abs(b))


def check(task):
    kind, name, v = task
    if kind == "L24":
        from trained import _prove
        o = _prove((v, None)); return kind, name, bool(o["success"] and o["word_proved"] == v["word"] and near(o["period"], v["period"]) and near(o["mu1"], v["mu1"])), time.time()
    if name not in _C:
        _C.clear(); net = CASES[name]["net"]() if name in CASES else random_net(int(name[1:].split("_s")[0]), 6.0, int(name.split("_s")[1])); _C[name] = net
    for prec in (v.get("prec", 512), 2 * v.get("prec", 512)):     # twice the precision if the stored one is not sufficient on this machine
        out, x = certify_orbit(PLCap(_C[name], prec=prec), Orbit.from_json(v["orbit"]))
        if out["success"] and out.get("hyperbolic"): break
    return kind, name, bool(out["success"] and out.get("minimal_period") and out.get("hyperbolic") and near(out["period"], v["period"]) and near(out["mu_abs"][0], v["mu_abs"][0]) and out["n_unstable"] == v["n_unstable"]), time.time()


def main():
    a = sys.argv[1:]; every = int(a[a.index("--every") + 1]) if "--every" in a else 1; names = [x for i, x in enumerate(a) if not x.startswith("--") and not (i and a[i - 1] == "--every")] or ["R24", "ZN3", "L24", "ensemble"]; tasks = []; J = lambda f: json.load(open(os.path.join(RES, f)))
    good = lambda v: v.get("success") and v.get("minimal_period") and (v.get("hyperbolic") or "mu1" in v)
    for n in ("R24", "ZN3"):
        if n in names: tasks += [(n, n, v) for v in J("certified_%s.json" % n).values() if good(v)]
    if "L24" in names: tasks += [("L24", "L24", v) for v in J("certified_L24.json") if good(v)]
    if "ensemble" in names:
        d = os.path.join(RES, "networks"); sv = J("ensemble_survey.json")
        for f in sorted(os.listdir(d)):
            if f.endswith("_orbits.json") and sv[f[:-12]]["chaotic"]: tasks += [("ensemble", f[:-12], v) for v in json.load(open(os.path.join(d, f))) if good(v)]
    tasks = tasks[::every]; t0 = time.time(); ok = {}; bad = []
    with Pool(2) as pool:
        for i, (kind, name, r, _) in enumerate(pool.imap_unordered(check, tasks, chunksize=1)):
            ok.setdefault(kind, [0, 0]); ok[kind][0] += r; ok[kind][1] += 1; bad += [] if r else [name]
            if i % 25 == 24: print("%d of %d checked, %.0f s" % (i + 1, len(tasks), time.time() - t0), flush=True)
    for k, (g, n) in ok.items(): print("%-9s %d of %d proofs verified" % (k, g, n), flush=True)
    comp = subprocess.run([sys.executable, "distinct.py"], cwd=HERE).returncode; bad += ["distinct.py"] if comp else []
    tmp = tempfile.mkdtemp(); r = subprocess.run([sys.executable, "make_tables.py"], cwd=HERE, env=dict(os.environ, TEX_OUT=tmp), stdout=subprocess.DEVNULL); diff = [f for f in sorted(os.listdir(tmp)) if open(os.path.join(tmp, f)).read() != open(os.path.join(TEX, f)).read()] if r.returncode == 0 else ["make_tables.py failed"]
    print("tables that differ from the paper:", diff if diff else "none"); print("total time %.0f s" % (time.time() - t0)); sys.exit(1 if bad or diff else 0)


if __name__ == "__main__":
    main()
