"""Lap numbers of the iterates of the learned latent map of R24 on the interval of the data, and the resulting
estimate of its topological entropy (Misiurewicz--Szlenk).  Writes tables/numbers4.tex.  Not part of the proofs."""
import os, sys, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from config import RES, TEX


def lap_numbers(Phi, lo, hi, N, K):
    y = np.linspace(lo, hi, N)[:, None]
    out = []
    for _ in range(K):
        y = Phi(y)
        s = np.sign(np.diff(y[:, 0])); s = s[s != 0]
        out.append(1 + int(np.count_nonzero(s[1:] != s[:-1])))
    return out


if __name__ == "__main__":
    m = pickle.load(open(os.path.join(RES, "model_R24_learned1.pkl"), "rb"))
    U = m["U"][:, 0]; lo, hi = float(U.min()), float(U.max())
    K = 13
    L1 = lap_numbers(m["M"].Phi, lo, hi, 1000001, K)
    L2 = lap_numbers(m["M"].Phi, lo, hi, 200001, K)
    assert L1 == L2, (L1, L2)
    rat = [L1[k + 1] / L1[k] for k in range(K - 1)]
    h = float(np.log(np.mean(rat[-4:])))
    out = "\\newcommand{\\LapList}{%s}\n" % (", ".join(str(v) for v in L1))
    out += "\\newcommand{\\LapRatioMin}{%.3f}\n\\newcommand{\\LapRatioMax}{%.3f}\n" % (min(rat[6:]), max(rat[6:]))
    out += "\\newcommand{\\HlapLo}{%.2f}\n\\newcommand{\\HlapHi}{%.2f}\n" % (np.log(min(rat[6:])), np.log(max(rat[6:])))
    open(os.path.join(TEX, "numbers4.tex"), "w").write(out)
    print(out)
