"""Python interface of plsim.c: trajectories, returns to a section, Lyapunov exponents and averages of observables of
continuous piecewise-linear systems  z' = A0 z + W sat(z) + b, with the exact flow of each region (Taylor series)."""
import os, ctypes, subprocess, sys
import numpy as np
from scipy.linalg import expm
HERE = os.path.dirname(os.path.abspath(__file__))
_so = os.path.join(HERE, "libplsim.so")
if not os.path.exists(_so) or os.path.getmtime(_so) < os.path.getmtime(os.path.join(HERE, "plsim.c")):
    subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", _so, os.path.join(HERE, "plsim.c"), "-lm"])
_L = ctypes.CDLL(_so)
_d = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"); _i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
_L.returns.argtypes = [ctypes.c_int, _d, _d, _d, _d, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_double, _d, _d]
_L.lyap.argtypes = [ctypes.c_int, _d, _d, _d, _d, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_double, _d, _d, ctypes.c_int, _i, _i, _d, ctypes.c_int, ctypes.c_double, _d]
_L.orbit_integrals.argtypes = [ctypes.c_int, _d, _d, _d, _d, _i, ctypes.c_double, ctypes.c_double, _d, ctypes.c_int, _i, _i, _d]
_L.orbit_integrals.restype = ctypes.c_double
_L.follow.argtypes = [ctypes.c_int, _d, _d, _d, _d, _i, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_double, _d, ctypes.c_int, ctypes.c_int, _d, _i, _d, _i, _i, ctypes.POINTER(ctypes.c_double)]

_L.crossings.argtypes = [ctypes.c_int, _d, _d, _d, _d, ctypes.c_double, ctypes.c_double, ctypes.c_double, _i, ctypes.c_int, _d, _d, _i]


class PLSim:
    def __init__(self, A0, W, b):
        self.A0 = np.ascontiguousarray(A0, float); self.W = np.ascontiguousarray(W, float); self.b = np.ascontiguousarray(b, float)
        self.n = len(self.b)

    def returns(self, z0, kap, s=1.0, up=1, ttrans=1000.0, nret=10000, tmax=1e7, hmax=0.05):
        z = np.array(z0, float); P = np.zeros((nret, self.n)); T = np.zeros(nret)
        c = _L.returns(self.n, self.A0, self.W, self.b, z, kap, s, up, ttrans, nret, tmax, hmax, P, T)
        return P[:max(c, 0)], T[:max(c, 0)], z, c

    def crossings(self, z0, ttrans, tmax, planes=(), nmax=0, hmax=0.05):
        """numbers of upward crossings of the planes z_i = 1 (index i) and z_i = -1 (index n + i), and the first nmax states
        and times for the listed planes"""
        z = np.array(z0, float); n = self.n; slot = -np.ones(2 * n, np.int32); slot[list(planes)] = np.arange(len(planes)); cnt = np.zeros(2 * n, np.int32)
        P = np.zeros((max(len(planes), 1), max(nmax, 1), n)); T = np.zeros((max(len(planes), 1), max(nmax, 1)))
        _L.crossings(n, self.A0, self.W, self.b, z, ttrans, tmax, hmax, slot, nmax, P, T, cnt)
        return cnt, P, T, z

    def lyap(self, z0, nv, ttrans=1000.0, nb=20, tb=1000.0, hmax=0.05, pairs=(), kap=0, s=1.0):
        z = np.array(z0, float); L = np.zeros((nb, max(nv, 1))); Iz = np.zeros((nb, self.n)); no = len(pairs)
        oi = np.array([p[0] for p in pairs] or [0], np.int32); oj = np.array([p[1] for p in pairs] or [0], np.int32)
        I2 = np.zeros((nb, max(no, 1))); R = np.zeros(nb)
        _L.lyap(self.n, self.A0, self.W, self.b, z, nv, ttrans, nb, tb, hmax, L, Iz, no, oi, oj, I2, kap, s, R)
        return L, Iz, I2[:, :no], R, z

    def orbit_integrals(self, z0, D0, T, pairs=(), hmax=0.05):
        z = np.array(z0, float); Iz = np.zeros(self.n); no = len(pairs)
        oi = np.array([p[0] for p in pairs] or [0], np.int32); oj = np.array([p[1] for p in pairs] or [0], np.int32); I2 = np.zeros(max(no, 1))
        e = _L.orbit_integrals(self.n, self.A0, self.W, self.b, z, np.array(D0, np.int32), T, hmax, Iz, no, oi, oj, I2)
        return Iz, I2[:no], e


def mean_err(x):
    """mean and standard error of batch means"""
    x = np.asarray(x, float)
    return x.mean(0), x.std(0, ddof=1) / np.sqrt(len(x))


class FastFlow:
    """The interface of flow.PLFlow used by Newton's method and by the proofs (section_state, orbit, retmap): the solution
    and its switching times are computed in C, the derivative as a product of matrix exponentials."""
    def __init__(self, net, hmax=0.05, maxev=4000):
        self.n = net.n; self.S = PLSim(-np.eye(net.n), net.W, net.b); self.W, self.b = net.W, net.b; self.hmax = hmax; self.maxev = maxev

    def section_state(self, y, kap, s):
        z = np.insert(np.asarray(y, float), kap, s)
        D = np.where(z > 1.0, 1, np.where(z < -1.0, -1, 0)).astype(np.int8); D[kap] = 1 if s > 0 else 0
        return z, D

    def field(self, z, D):
        return -z + self.W @ np.where(D == 0, z, D) + self.b

    def orbit(self, z0, D0, kap, s, nret=1, tmax=500.0, record=False, jac=True):
        n = self.n; z = np.array(z0, float); m = self.maxev; V = np.zeros(1)
        dt = np.empty(m); ie = np.empty(m, np.int32); se = np.empty(m); De = np.empty((m, n), np.int32); D1 = np.empty(n, np.int32); T = ctypes.c_double()
        c = _L.follow(n, self.S.A0, self.S.W, self.S.b, z, np.array(D0, np.int32), kap, float(s), nret, tmax, self.hmax, V, 0, m, dt, ie, se, De, D1, ctypes.byref(T))
        if c < 0:
            return None
        Mono = np.eye(n)
        if jac:
            for j in range(c):
                Mono = expm((self.W * (De[j] == 0)[None, :] - np.eye(n)) * dt[j]) @ Mono
        ev = [(dt[j], int(ie[j]), se[j], De[j].astype(np.int8)) for j in range(c)] if record else []
        return z, D1.astype(np.int8), T.value, ev, Mono

    def retmap(self, y, kap, s, nret=1, jac=False, tmax=500.0):
        z, D = self.section_state(y, kap, s); r = self.orbit(z, D, kap, s, nret, tmax, jac=jac)
        if r is None:
            return None
        z1, D1, T, _, Mono = r; y1 = np.delete(z1, kap)
        if not jac:
            return y1, T
        f = self.field(z1, D1); Pm = Mono - np.outer(f, Mono[kap, :]) / f[kap]
        return y1, T, np.delete(np.delete(Pm, kap, axis=0), kap, axis=1)
