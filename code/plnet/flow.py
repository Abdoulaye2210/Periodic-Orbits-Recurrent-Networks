"""Floating point flow of a piecewise-linear network with exact linear solutions in each region
(matrix exponentials) and location of the switching events.  Not rigorous; used for Newton's method."""
import numpy as np
from scipy.linalg import expm


class PLFlow:
    def __init__(self, net, h=0.01):
        self.W, self.b, self.n = net.W, net.b, net.n
        self.h = h
        self._cache = {}

    # ---- regions
    @staticmethod
    def region_of(z):
        return np.where(z > 1.0, 1, np.where(z < -1.0, -1, 0)).astype(np.int8)

    def aug(self, D):
        """augmented matrix [[A, c], [0, 0]] of the affine field  z' = A z + c  of the region D"""
        key = D.tobytes()
        v = self._cache.get(key)
        if v is None:
            n = self.n
            M = np.zeros((n + 1, n + 1))
            lin = (D == 0)
            M[:n, :n] = -np.eye(n) + self.W * lin[None, :]
            M[:n, n] = self.W @ D.astype(float) + self.b
            v = [M, expm(M * self.h)]
            if len(self._cache) > 20000:
                self._cache.clear()
            self._cache[key] = v
        return v

    def field(self, z, D):
        M = self.aug(D)[0]
        return M[:self.n, :self.n] @ z + M[:self.n, self.n]

    def advance(self, z, D, t):
        M = self.aug(D)[0]
        E = expm(M * t)
        return E[:self.n, :self.n] @ z + E[:self.n, self.n]

    def next_event(self, z, D, tmax=1e9):
        """first time t > 0 at which the solution of the region D started at z reaches a threshold bounding D.
        Returns (t, z(t), i, s, Dnew) or None if no event before tmax."""
        n, h = self.n, self.h
        M, Eh = self.aug(D)
        lo = np.where(D == 1, 1.0, np.where(D == 0, -1.0, -np.inf))
        hi = np.where(D == -1, -1.0, np.where(D == 0, 1.0, np.inf))
        t = 0.0; zc = z
        f0 = M[:n, :n] @ z + M[:n, n]
        while t < tmax:
            zn = Eh[:n, :n] @ zc + Eh[:n, n]
            out = (zn < lo) | (zn > hi)
            if t == 0.0:
                # a coordinate sitting on a threshold at the start is only an event if it moves outwards later
                on = (np.abs(z - lo) < 1e-13) | (np.abs(z - hi) < 1e-13)
            if out.any():
                # refine the earliest crossing in (0, h] from zc
                best = None
                for i in np.where(out)[0]:
                    s = lo[i] if zn[i] < lo[i] else hi[i]
                    a_, b_ = 0.0, h
                    ga = zc[i] - s
                    if ga == 0.0:
                        a_ = 1e-12
                    for _ in range(60):
                        c_ = 0.5 * (a_ + b_)
                        E = expm(M * c_)
                        gc = E[i, :n] @ zc + E[i, n] - s
                        if (gc > 0) == ((zn[i] - s) > 0):
                            b_ = c_
                        else:
                            a_ = c_
                        if b_ - a_ < 1e-15 * max(1.0, t + h):
                            break
                    # Newton polish
                    c_ = 0.5 * (a_ + b_)
                    for _ in range(3):
                        E = expm(M * c_)
                        zz = E[:n, :n] @ zc + E[:n, n]
                        fi = M[i, :n] @ zz + M[i, n]
                        if fi == 0:
                            break
                        c_ = min(max(c_ - (zz[i] - s) / fi, 0.0), h)
                    if best is None or c_ < best[0]:
                        best = (c_, i, s)
                c_, i, s = best
                E = expm(M * c_)
                ze = E[:n, :n] @ zc + E[:n, n]
                ze[i] = s
                Dn = D.copy()
                if D[i] == 0:
                    Dn[i] = 1 if s > 0 else -1
                else:
                    Dn[i] = 0
                return t + c_, ze, int(i), float(s), Dn
            zc = zn; t += h
        return None

    # ---- return map on the section  z[kap] = s  crossed with z[kap] increasing
    def orbit(self, z0, D0, kap, s, nret=1, tmax=500.0, record=False):
        """follow the solution from z0 (region D0) until it has crossed the section nret times.
        Returns (z, D, T, events, Mono): events = list of (dt, i, thr, D_before) and Mono the product of
        the exponentials of the linear parts (the fundamental matrix; the saltation matrices are the identity)."""
        n = self.n
        z = np.array(z0, float); D = D0.copy(); T = 0.0
        Mono = np.eye(n); events = []; cnt = 0
        while T < tmax:
            ev = self.next_event(z, D, tmax - T)
            if ev is None:
                return None
            dt, ze, i, thr, Dn = ev
            Mono = expm(self.aug(D)[0][:n, :n] * dt) @ Mono
            if record:
                events.append((dt, i, thr, D.copy()))
            T += dt; z = ze
            up = (thr == s and i == kap and Dn[i] == (1 if s > 0 else 0))
            D = Dn
            if up:
                cnt += 1
                if cnt == nret:
                    return z, D, T, events, Mono
        return None

    def section_state(self, y, kap, s):
        """point of the section with free coordinates y, and the region entered just after the upward crossing"""
        z = np.insert(np.asarray(y, float), kap, s)
        D = self.region_of(z)
        D[kap] = 1 if s > 0 else 0
        return z, D

    def retmap(self, y, kap, s, nret=1, jac=False, tmax=500.0):
        z, D = self.section_state(y, kap, s)
        r = self.orbit(z, D, kap, s, nret, tmax)
        if r is None:
            return None
        z1, D1, T, _, Mono = r
        y1 = np.delete(z1, kap)
        if not jac:
            return y1, T
        f = self.field(z1, D1)
        Pm = Mono - np.outer(f, Mono[kap, :]) / f[kap]
        J = np.delete(np.delete(Pm, kap, axis=0), kap, axis=1)
        return y1, T, J

    def newton(self, y, kap, s, nret, maxit=40, tol=1e-11, damp=True):
        """Newton's method for  P^nret(y) = y  on the section"""
        y = np.array(y, float)
        r = self.retmap(y, kap, s, nret, jac=True)
        if r is None:
            return None
        for it in range(maxit):
            y1, T, J = r
            res = y1 - y
            nr = np.linalg.norm(res)
            if nr < tol:
                return y, T, nr
            try:
                d = np.linalg.solve(J - np.eye(len(y)), -res)
            except np.linalg.LinAlgError:
                return None
            lam = 1.0
            while True:
                yn = y + lam * d
                rn = self.retmap(yn, kap, s, nret, jac=True)
                if rn is not None and (not damp or np.linalg.norm(rn[0] - yn) < (1 - 0.25 * lam) * nr or lam < 1e-3):
                    break
                lam *= 0.5
                if lam < 1e-4:
                    return None
            if rn is None:
                return None
            y, r = yn, rn
        return None
