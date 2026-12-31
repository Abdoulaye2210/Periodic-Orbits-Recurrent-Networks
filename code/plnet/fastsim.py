"""ctypes interface to sim.c (fast floating point simulation; not rigorous)."""
import os, ctypes, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_so = os.path.join(HERE, "libsim.so")
if not os.path.exists(_so):
    subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", _so, os.path.join(HERE, "sim.c"), "-lm"])
_lib = ctypes.CDLL(_so)
_dp = ctypes.POINTER(ctypes.c_double)
_lib.simulate_section.restype = ctypes.c_long
_lib.simulate_section.argtypes = [ctypes.c_int, _dp, _dp, _dp, ctypes.c_double, ctypes.c_long, ctypes.c_int,
                                  ctypes.c_double, _dp, ctypes.c_long]
_lib.simulate_traj.argtypes = [ctypes.c_int, _dp, _dp, _dp, ctypes.c_double, ctypes.c_long, ctypes.c_long, _dp]
_lib.lyapunov.argtypes = [ctypes.c_int, _dp, _dp, _dp, ctypes.c_double, ctypes.c_long, ctypes.c_long, ctypes.c_int, _dp]


def _p(a):
    return a.ctypes.data_as(_dp)


def section(W, b, z0, dt, nsteps, kap, s=1.0, maxout=None):
    """upward crossings of z[kap] = s: returns (points (K, n), times (K,), final state)"""
    n = len(b); W = np.ascontiguousarray(W, float); b = np.ascontiguousarray(b, float)
    z = np.array(z0, float)
    maxout = maxout or max(1000, int(nsteps * dt))
    out = np.empty((maxout, n + 1))
    k = _lib.simulate_section(n, _p(W), _p(b), _p(z), dt, nsteps, kap, s, _p(out), maxout)
    return out[:k, :n].copy(), out[:k, n].copy(), z


def traj(W, b, z0, dt, nsteps, every=1):
    n = len(b); W = np.ascontiguousarray(W, float); b = np.ascontiguousarray(b, float)
    z = np.array(z0, float)
    out = np.empty((nsteps // every, n))
    _lib.simulate_traj(n, _p(W), _p(b), _p(z), dt, nsteps, every, _p(out))
    return out, z


def lyapunov(W, b, z0, dt, nsteps, k=None, every=10):
    n = len(b); W = np.ascontiguousarray(W, float); b = np.ascontiguousarray(b, float)
    z = np.array(z0, float); k = k or n
    lam = np.empty(k)
    _lib.lyapunov(n, _p(W), _p(b), _p(z), dt, nsteps, every, k, _p(lam))
    return lam


def kaplan_yorke(lam):
    lam = np.sort(lam)[::-1]; c = np.cumsum(lam)
    j = np.where(c >= 0)[0]
    if len(j) == 0:
        return 0.0
    j = j[-1]
    return float(j + 1 + (c[j] / abs(lam[j + 1]) if j + 1 < len(lam) else 0.0))
