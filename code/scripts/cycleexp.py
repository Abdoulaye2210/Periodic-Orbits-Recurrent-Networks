"""Cycle expansions of the dynamical zeta function 1/zeta = prod_p (1 - t_p), t_p = z^{n_p} |Lambda_p|^{-1} e^{b A_p - s T_p},
truncated at topological length N (Artuso, Aurell and Cvitanovic).  Averages <A> = <A>_zeta / <T>_zeta."""
import numpy as np


def expansion(n, L, T, A, N):
    """n: lengths, L: |Lambda|, T: periods, A: (orbits x q) integrated observables.
    Returns for each N' <= N: value of 1/zeta(0,0), <T>_zeta, <n>_zeta, <A>_zeta (coefficients of the truncated product)."""
    n = np.asarray(n, int); L = np.asarray(L, float); T = np.asarray(T, float); A = np.asarray(A, float).reshape(len(n), -1)
    q = A.shape[1]; o = np.argsort(n)
    c = np.zeros(N + 1); c[0] = 1.0                       # coefficient of z^m of prod (1 - t_p)
    dT = np.zeros(N + 1); dA = np.zeros((N + 1, q))       # coefficient of the derivative with respect to a weight
    for i in o:
        m = n[i]
        if m > N:
            continue
        w = 1.0 / L[i]
        # multiply by (1 - w z^m): derivative of w is w*T (for the period), w*A (for the observable)
        c2, dT2, dA2 = c.copy(), dT.copy(), dA.copy()
        c2[m:] -= w * c[:N + 1 - m]
        dT2[m:] -= w * dT[:N + 1 - m] + w * T[i] * c[:N + 1 - m]
        dA2[m:] -= w * dA[:N + 1 - m] + w * c[:N + 1 - m][:, None] * A[i][None, :]
        c, dT, dA = c2, dT2, dA2
    k = np.arange(N + 1)
    return dict(value=np.cumsum(c), T=-np.cumsum(dT), n=-np.cumsum(k * c), A=-np.cumsum(dA, axis=0), coef=c)
