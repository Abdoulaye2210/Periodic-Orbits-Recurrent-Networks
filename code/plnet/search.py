"""Location of periodic orbits of a piecewise-linear network on a Poincare section z[kap] = 1 (upward):
multiple shooting Newton iteration, close returns, and candidates proposed by a learned return map."""
import numpy as np
from .flow import PLFlow


COUNT = dict(iters=0, evals=0)        # Newton iterations and evaluations of the k return maps with derivatives


def newton_ms(fl, Y, kap, s=1.0, maxit=30, tol=1e-10, verbose=False, lam_min=2e-3):
    """multiple shooting: Y has k rows, the unknowns are the k section points of a period-k orbit of the
    return map P;  residual  P(y_i) - y_{i+1}.  Returns (Y, T_total, residual) or None.  A Newton step that does not
    reduce the residual enough is halved, down to the fraction lam_min."""
    Y = np.array(Y, float); k, d = Y.shape

    def evaluate(Y):
        COUNT["evals"] += 1
        R = np.empty_like(Y); Js = []; T = 0.0
        for i in range(k):
            r = fl.retmap(Y[i], kap, s, 1, jac=True, tmax=200.0)
            if r is None:
                return None
            R[i] = r[0] - Y[(i + 1) % k]; Js.append(r[2]); T += r[1]
        return R, Js, T

    ev = evaluate(Y)
    if ev is None:
        return None
    for it in range(maxit):
        R, Js, T = ev
        COUNT["iters"] += 1
        nr = np.abs(R).max()
        if verbose:
            print("     it %d res %.2e" % (it, nr))
        if nr < tol:
            return Y, T, nr
        A = np.zeros((k * d, k * d))
        for i in range(k):
            A[i * d:(i + 1) * d, i * d:(i + 1) * d] += Js[i]
            j = (i + 1) % k
            A[i * d:(i + 1) * d, j * d:(j + 1) * d] -= np.eye(d)
        try:
            delta = np.linalg.solve(A, -R.ravel()).reshape(k, d)
        except np.linalg.LinAlgError:
            return None
        lam = 1.0
        while True:
            Yn = Y + lam * delta
            evn = evaluate(Yn)
            if evn is not None and (np.abs(evn[0]).max() < (1 - 0.25 * lam) * nr or lam < lam_min):
                break
            lam *= 0.5
            if lam < 0.5 * lam_min:
                return None
        if evn is None:
            return None
        Y, ev = Yn, evn
    return None


def canonical(Y, T):
    """a periodic orbit as (T, section points rotated so that the first one has the smallest first coordinate)"""
    i0 = int(np.argmin(Y[:, 0]))
    return T, np.roll(Y, -i0, axis=0)


def is_primitive(Y, tol=1e-6):
    k = len(Y)
    for i in range(k):
        for j in range(i + 1, k):
            if np.abs(Y[i] - Y[j]).max() < tol:
                return False
    return True


class OrbitSet:
    """collection of distinct periodic orbits (distinct periods or distinct section points)"""
    def __init__(self):
        self.orbits = []          # dicts: k, T, Y, method

    def find(self, Y, T):
        Tc, Yc = canonical(Y, T)
        for idx, o in enumerate(self.orbits):
            if o["k"] == len(Y) and abs(o["T"] - Tc) < 1e-6 * max(1.0, Tc) and np.abs(o["Y"] - Yc).max() < 1e-5:
                return idx
        return None

    def add(self, Y, T, method):
        if not is_primitive(Y):
            return False
        idx = self.find(Y, T)
        if idx is not None:
            self.orbits[idx]["methods"].add(method)
            return False
        Tc, Yc = canonical(Y, T)
        self.orbits.append(dict(k=len(Y), T=Tc, Y=Yc, methods={method}))
        return True

    def count(self, method=None):
        c = {}
        for o in self.orbits:
            if method is None or method in o["methods"]:
                c[o["k"]] = c.get(o["k"], 0) + 1
        return dict(sorted(c.items()))


def close_return_candidates(Ysec, k, eps, max_cand=200):
    """indices i with |y_{i+k} - y_i| < eps and locally minimal, sorted by distance"""
    d = np.linalg.norm(Ysec[k:] - Ysec[:-k], axis=1)
    idx = np.where(d < eps)[0]
    idx = idx[np.argsort(d[idx])]
    return idx[:max_cand], d
