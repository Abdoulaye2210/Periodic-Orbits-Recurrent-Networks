"""The words of length 15 for which Newton's method fails (Section 5.2): ten more first guesses for each of them, built from pieces of
a long trajectory whose letters agree with the word around every position.  Needs data/long_R24.npz (python3 averages.py traj R24).
No run converges."""
import os, json
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from config import CASES, DATA, RES
from plnet.plsim import FastFlow
from plnet.search import newton_ms

d = np.load(os.path.join(DATA, "long_R24.npz")); s = np.load(os.path.join(DATA, "sec_R24.npz")); kap = int(s["kap"]); Ys = np.delete(s["P"], kap, axis=1); mu = Ys.mean(0)
v = np.linalg.svd((Ys - mu)[:20000], full_matrices=False)[2][0]; P = d["P"].astype(float); S = json.load(open(os.path.join(RES, "searches_R24.json")))["linear15"]; c = S["turning"]
L = "".join("ABC"[i] for i in np.searchsorted(c, (P - mu) @ v)); fl = FastFlow(CASES["R24"]["net"]()); rng = np.random.default_rng(3); print("words", S["failed"])
for w in S["failed"]:
    k = len(w); W = w * 4; pool = []
    for i in range(k):                                            # data points whose letters agree with the word from i - b to i + f
        for f, b in ((12, 4), (10, 3), (9, 2), (8, 2), (7, 1), (6, 1), (5, 1)):
            pat = W[k + i - b:k + i + f]; idx = []; q = L.find(pat)
            while q >= 0: idx.append(q + b); q = L.find(pat, q + 1)
            if len(idx) >= 3: break
        pool.append(np.array(idx))
    ok = sum(newton_ms(fl, np.array([P[rng.choice(p)] for p in pool]), kap, s=1.0, maxit=30) is not None for t in range(10)); print(w, "smallest number of data points for a position", min(map(len, pool)), "converged", ok, "of 10", flush=True)
