"""Computer-assisted proofs for periodic orbits of the piecewise-linear network
       z' = -z + W sigma(z) + b,     sigma(u) = (|u+1| - |u-1|)/2,
with rational W and b.  In the region with saturation pattern D in {-1,0,1}^n the field is affine,
z' = A_D z + c_D, and the flow is exp of the augmented matrix [[A_D, c_D], [0, 0]].  All the computations of
this module are done in ball arithmetic (Arb).

A periodic orbit with M switchings is described by the pattern D_j of its j-th arc, the unit i_j and the
threshold s_j reached at the end of the arc, its duration tau_j, and the n-1 free coordinates theta of the
first switching point.  The unknown x = (tau_0, ..., tau_{M-1}, theta) solves the M + n - 1 equations
       (z_{j+1})_{i_j} = s_j   (j = 0..M-1),        (z_M - z_0)_free = 0,
where z_0 = q(theta) and z_{j+1} is the image of z_j under the flow of the pattern D_j after the time tau_j."""
import time
import numpy as np
import flint
from flint import arb, acb, arb_mat, acb_mat, fmpq


def q2arb(fr):
    return arb(fmpq(fr.numerator, fr.denominator))


def ub(x):
    return float(np.nextafter(float(x.abs_upper()), np.inf))


class Orbit:
    """combinatorial data of a periodic orbit (the itinerary) and a floating point approximation"""
    def __init__(self, n, kap0, s0, patterns, events, taus, theta):
        self.n = n; self.kap0 = int(kap0); self.s0 = int(s0)
        self.patterns = [np.array(D, dtype=np.int8) for D in patterns]
        self.events = [(int(i), int(s)) for (i, s) in events]
        self.taus = [float(t) for t in taus]; self.theta = [float(t) for t in theta]
        self.M = len(self.taus)
        self.free = [i for i in range(n) if i != self.kap0]
        assert self.events[-1] == (self.kap0, self.s0)

    def to_json(self):
        return dict(n=self.n, kap0=self.kap0, s0=self.s0, patterns=["".join("-0+"[d + 1] for d in D) for D in self.patterns],
                    events=self.events, taus_hex=[t.hex() for t in self.taus], theta_hex=[t.hex() for t in self.theta])

    @staticmethod
    def from_json(d):
        pat = [[{"-": -1, "0": 0, "+": 1}[c] for c in s] for s in d["patterns"]]
        return Orbit(d["n"], d["kap0"], d["s0"], pat, d["events"], [float.fromhex(h) for h in d["taus_hex"]],
                     [float.fromhex(h) for h in d["theta_hex"]])


def orbit_from_flow(fl, y, kap, s, nret):
    """follow the floating point flow from the section point y and record the itinerary"""
    z, D = fl.section_state(y, kap, s)
    r = fl.orbit(z, D, kap, s, nret=nret, record=True)
    if r is None:
        return None
    z1, D1, T, ev, Mono = r
    return Orbit(fl.n, kap, int(s), [e[3] for e in ev], [(e[1], int(e[2])) for e in ev], [e[0] for e in ev], list(y))


def orbit_from_points(fl, Y, kap, s):
    """the same from all the section points Y[0], ..., Y[k-1] of the orbit: the itinerary and the durations are read off k
    separate returns, so that the rounding errors are not amplified along the whole orbit"""
    ev = []
    for i in range(len(Y)):
        z, D = fl.section_state(Y[i], kap, s); r = fl.orbit(z, D, kap, s, nret=1, record=True)
        if r is None:
            return None
        ev += r[3]
    return Orbit(fl.n, kap, int(s), [e[3] for e in ev], [(e[1], int(e[2])) for e in ev], [e[0] for e in ev], list(Y[0]))


class PLCap:
    def __init__(self, net, prec=192):
        self.net = net; self.n = net.n; self.prec = prec
        flint.ctx.prec = prec
        self.Wq = [[q2arb(x) for x in row] for row in net.Wq]
        self.bq = [q2arb(x) for x in net.bq]
        self._aug = {}

    # ---------------------------------------------------------------- the flow of a region
    def block(self, D):
        """In the region D let a be the set of the active units (D = 0) and s the set of the saturated ones.  Every unit satisfies
               z_i' = -z_i + sum_{l in a} W_il z_l + c_i .
        Let y' = -y + z_a, y(0) = 0.  Then z(t) = e^{-t} z(0) + W_a y(t) + (1 - e^{-t}) c, where W_a consists of the columns a of W,
        and the first |a| of these equations give y(t) = W_aa^{-1} ( z_a(t) - e^{-t} z_a(0) - (1 - e^{-t}) c_a ).  So the flow needs one
        exponential of size |a| + 1.  If W_aa cannot be inverted, y is computed together with z_a (size 2|a| + 1).  If W = V K with
        a small number q of columns of V, then u = K_a z_a and w = K_a y satisfy u' = -u + K_a V_a u + K_a c_a, w' = u - w, w(0) = 0,
        and W_a y = V w, so that the size is 2q + 1 for every a."""
        key = D.tobytes(); B = self._aug.get(key)
        if B is None:
            old = flint.ctx.prec; flint.ctx.prec = self.prec; n = self.n; a = [i for i in range(n) if D[i] == 0]; s = [i for i in range(n) if D[i] != 0]; p = len(a); c = []; S = None
            for i in range(n):
                v = self.bq[i]
                for l in s: v = v + self.Wq[i][l] * int(D[l])
                c.append(v)
            W = arb_mat(n, p, [self.Wq[i][l] for i in range(n) for l in a]) if p else None
            if p and self.net.fac is not None:
                Vq, Kq = self.net.fac; m = len(Kq); Ka = arb_mat(m, p, [q2arb(Kq[r][l]) for r in range(m) for l in a]); V = arb_mat(n, m, [q2arb(v) for row in Vq for v in row])
                H = Ka * arb_mat(p, m, [V[l, r] for l in a for r in range(m)]); h = Ka * arb_mat(p, 1, [c[l] for l in a]); G = arb_mat(2 * m + 1, 2 * m + 1)
                for r in range(m):
                    for k in range(m): G[r, k] = H[r, k]
                    G[r, r] = G[r, r] - 1; G[r, 2 * m] = h[r, 0]; G[m + r, r] = arb(1); G[m + r, m + r] = arb(-1)
                B = (a, G, W, arb_mat(n, 1, c), s, (V, Ka, m)); self._aug[key] = B; flint.ctx.prec = old; return B
            if p:
                try:
                    S = arb_mat(len(s), p, [self.Wq[i][l] for i in s for l in a]) * arb_mat(p, p, [self.Wq[i][l] for i in a for l in a]).inv() if s else arb_mat(0, p)
                    if s and max(float(v.rad()) for v in S.entries()) > 1e-40: S = None
                except Exception:
                    S = None
            q = p + 1 if S is not None else 2 * p + 1; G = arb_mat(q, q)
            for r, i in enumerate(a):
                for k, l in enumerate(a): G[r, k] = self.Wq[i][l]
                G[r, r] = G[r, r] - 1; G[r, q - 1] = c[i]
                if S is None: G[p + r, r] = arb(1); G[p + r, p + r] = arb(-1)
            B = (a, G, W, arb_mat(n, 1, c), s, S); self._aug[key] = B; flint.ctx.prec = old
        return B

    def expo(self, B, t, md=lambda X: X):
        """The flow is z(t) = T z_a(0) + e^{-t} z_s(0) + k, where z_s has the entries of the saturated units and zeros elsewhere.
        Returns T (n x |a|), k (n x 1) and e^{-t}."""
        a, G, W, c, s, S = B; p = len(a); n = self.n; em = (-t).exp(); e1 = 1 - em
        if p == 0:
            return None, c * e1, em
        X = md((G * t).exp())
        if isinstance(S, tuple):
            V, Ka, m = S; T = V * (arb_mat(m, m, [X[m + i, l] for i in range(m) for l in range(m)]) * Ka); k = V * arb_mat(m, 1, [X[m + i, 2 * m] for i in range(m)]) + c * e1
            for r, i in enumerate(a): T[i, r] = T[i, r] + em
            return md(T), md(k), em
        if S is None:
            T = W * arb_mat(p, p, [X[p + i, l] for i in range(p) for l in range(p)]); k = W * arb_mat(p, 1, [X[p + i, 2 * p] for i in range(p)]) + c * e1
            for r, i in enumerate(a): T[i, r] = T[i, r] + em
            return md(T), md(k), em
        T = arb_mat(n, p); k = arb_mat(n, 1)
        if s: U = md(S * arb_mat(p, p + 1, [X[i, l] - (em if i == l else 0) if l < p else X[i, p] - e1 * c[a[i], 0] for i in range(p) for l in range(p + 1)]))
        for r, i in enumerate(a):
            k[i, 0] = X[r, p]
            for l in range(p): T[i, l] = X[r, l]
        for r, i in enumerate(s):
            k[i, 0] = U[r, p] + e1 * c[i, 0]
            for l in range(p): T[i, l] = U[r, l]
        return T, md(k), em

    def move(self, B, X, z, md=lambda X: X):
        """image of the point z, an n x 1 matrix, under the flow with the blocks X"""
        a = B[0]; T, k, em = X; act = set(a); out = arb_mat(self.n, 1, [arb(0) if i in act else z[i, 0] * em for i in range(self.n)]) + k
        if a: out = out + T * arb_mat(len(a), 1, [z[i, 0] for i in a])
        return md(out)

    def field(self, B, z):
        a, G, W, c = B[:4]; out = c - z
        return out + W * arb_mat(len(a), 1, [z[i, 0] for i in a]) if a else out

    # ---------------------------------------------------------------- the map F and its derivative
    def evaluate(self, orb, tau, theta, jac=True, approx=False):
        """tau: list of M balls, theta: list of n-1 balls.  Returns F (list of balls), DF (arb_mat) or None, and the points
        z_0, ..., z_M.  With approx=True all intermediate results are replaced by their midpoints: a computation without error
        bounds, used by the refinement only.

        Derivatives with respect to the durations (Lemma 3.2(a)).  Let g_j be the affine field of the arc j.  Then dz_{j+1}/dtau_j =
        g_j(z_{j+1}), and for l < j the vector dz_{j+1}/dtau_l is g_j(z_{j+1}) + r_{j+1,l}, where r_{l+1,l} = 0 and
            r_{j+1,l} = E_j ( r_{j,l} + g_{j-1}(z_j) - g_j(z_j) ),      E_j = exp(tau_j A_j),
        because E_j g_j(z_j) = g_j(z_{j+1}).  The fields of two consecutive arcs differ at z_j by the column i of W times
        +-(z_{j,i} - s), where i and s are the unit and the threshold of the event j-1; this vanishes on a true orbit.  The
        remainders of all l < j are enclosed together in the box [-rho, rho]."""
        n, M = self.n, orb.M; md = (lambda X: X.mid()) if approx else (lambda X: X); d = M + n - 1; q = n - 1; k = 0; z = arb_mat(n, 1)
        for i in range(n):
            if i == orb.kap0:
                z[i, 0] = arb(orb.s0)
            else:
                z[i, 0] = theta[k]; k += 1
        pts = [z]; F = []; rows = []; zero = arb(0)
        if jac:
            V = arb_mat(n, q); rho = [arb(0)] * n
            for c, i in enumerate(orb.free): V[i, c] = arb(1)
        for j in range(M):
            B = self.block(orb.patterns[j]); X = self.expo(B, tau[j], md); a = B[0]; T, _, em = X
            if jac:
                if j and not approx:                              # rho <- rho + |g_{j-1}(z_j) - g_j(z_j)|
                    i, s = orb.events[j - 1]; e = arb((z[i, 0] - s).abs_upper()); rho = [arb((rho[m] + abs(self.Wq[m][i]) * e).abs_upper()) for m in range(n)]
                if a:
                    Va = arb_mat(len(a), q, [V[i, c] for i in a for c in range(q)])
                    for i in a:
                        for c in range(q): V[i, c] = zero
                    V = md(V * em + T * Va)
                else:
                    V = md(V * em)
                if not approx:
                    act = set(a); rho = [arb(((zero if m in act else em * rho[m]) + sum((abs(T[m, r]) * rho[i] for r, i in enumerate(a)), zero)).abs_upper()) for m in range(n)]
            z = self.move(B, X, z, md); pts.append(z); i_j, s_j = orb.events[j]; F.append(z[i_j, 0] - s_j)
            if jac: g = self.field(B, z); rows.append(([V[i_j, c] for c in range(q)], g[i_j, 0], g[i_j, 0] + arb(0, rho[i_j])))
        zM = pts[-1]; z0 = pts[0]
        for i in orb.free:
            F.append(zM[i, 0] - z0[i, 0])
        if not jac:
            return F, None, pts
        # DF = [[G, H], [K, N]]: G_jl = gb_j (l < j), g_j (l = j), 0 (l > j);  K_rl = kb_r (l < M-1), k_r (l = M-1)
        fr = orb.free; D = dict(g=[r[1] for r in rows], gb=[r[2] for r in rows], H=arb_mat(M, q, [v for r in rows for v in r[0]]), k=[g[i, 0] for i in fr], kb=[g[i, 0] + arb(0, rho[i]) for i in fr],
                                N=arb_mat(q, q, [V[i, c] - (1 if r == c else 0) for r, i in enumerate(fr) for c in range(q)]))
        return F, D, pts

    @staticmethod
    def full(D):
        """DF as a full matrix (for tests only)"""
        M, q = D["H"].nrows(), D["H"].ncols(); X = arb_mat(M + q, M + q)
        for j in range(M):
            for l in range(j): X[j, l] = D["gb"][j]
            X[j, j] = D["g"][j]
            for c in range(q): X[j, M + c] = D["H"][j, c]
        for r in range(q):
            for l in range(M): X[M + r, l] = D["kb"][r] if l < M - 1 else D["k"][r]
            for c in range(q): X[M + r, M + c] = D["N"][r, c]
        return X

    # ---------------------------------------------------------------- the approximate inverse of DF
    @staticmethod
    def inverse(D, md=lambda X: X):
        """The matrix A of Theorem 3.1 (Lemma 3.2(b)).  If the remainders are neglected, G is diag(g) times the lower triangular matrix of ones, whose
        inverse is explicit, and K is the vector k times a row of ones.  So the durations are eliminated by hand, and only the Schur
        complement N - k (h_{M-1} H_{M-1}), of size n - 1, has to be inverted.  Returns the exact numbers h_j = mid(1/g_j), the
        midpoints of H and k, and the midpoint P of the inverse of the complement; A is the product defined by them (see apply)."""
        M, q = D["H"].nrows(), D["H"].ncols(); h = [arb((1 / arb(v.mid())).mid()) for v in D["g"]]; H = D["H"].mid(); k = [arb(v.mid()) for v in D["k"]]
        S = arb_mat(q, q, [(D["N"][r, c] - k[r] * h[M - 1] * H[M - 1, c]).mid() for r in range(q) for c in range(q)])
        return h, H, k, S.inv().mid()

    @staticmethod
    def apply(A, Y1, Y2, md=lambda X: X):
        """A (Y1, Y2) for matrices Y1 with M rows and Y2 with n - 1 rows: w = (h_j y_j - h_{j-1} y_{j-1})_j, p = P (Y2 - k h_{M-1} y_{M-1}),
        and the result is (w - (the same differences for H p), p)"""
        h, H, k, P = A; M, q, m = len(h), len(k), Y1.ncols()
        hY = arb_mat(M, m, [h[j] * Y1[j, c] for j in range(M) for c in range(m)]); p = md(P * arb_mat(q, m, [Y2[r, c] - k[r] * hY[M - 1, c] for r in range(q) for c in range(m)]))
        Q = H * p; hY = arb_mat(M, m, [hY[j, c] - h[j] * Q[j, c] for j in range(M) for c in range(m)])
        return md(arb_mat(M, m, [hY[j, c] - (hY[j - 1, c] if j else 0) for j in range(M) for c in range(m)])), p

    def monodromy(self, orb, tau, block=8):
        """the block M_AA of the product of the linear flows, for the set A of the units that are active on some arc.

        A long product of ball matrices would lose much accuracy, because every multiplication by T enlarges the radii as |T|
        does.  So the partial product is kept in the form Q B, where Q is a floating point matrix, close to an orthogonal one,
        and B is a ball matrix.  After a few arcs with the product P the new Q is the orthogonal factor of the midpoint of P Q,
        and B is multiplied by an enclosure of Q_new^{-1} P Q (the QR method of Lohner)."""
        act = [i for i in range(self.n) if any(D[i] == 0 for D in orb.patterns)]; pos = {i: r for r, i in enumerate(act)}; m = len(act); eye = arb_mat(m, m)
        for r in range(m): eye[r, r] = arb(1)
        V = eye; B_ = None
        for j in range(orb.M):
            B = self.block(orb.patterns[j]); a = B[0]; T, _, em = self.expo(B, tau[j]); p = len(a)
            if p:
                Va = arb_mat(p, m, [V[pos[i], c] for i in a for c in range(m)])
                for i in a:
                    for c in range(m): V[pos[i], c] = arb(0)
                V = V * em + arb_mat(m, p, [T[i, l] for i in act for l in range(p)]) * Va
            else:
                V = V * em
            if (j + 1) % block == 0 and j + 1 < orb.M:
                F = np.array([[float(V[r, c].mid()) for c in range(m)] for r in range(m)]); Qf = np.linalg.qr(F)[0]
                Q = arb_mat(m, m, [arb(float(v)) for v in Qf.ravel()]); R = Q.inv() * V; B_ = R if B_ is None else R * B_; V = arb_mat(m, m, Q.entries())
        return act, (V if B_ is None else V * B_)

    # ---------------------------------------------------------------- Newton refinement in high precision
    def refine(self, orb, steps=12, verbose=False):
        """Newton's method for the midpoints, with a precision that rises as the residual decreases.  Not part of the proof."""
        M = orb.M; x = [arb(t) for t in orb.taus] + [arb(t) for t in orb.theta]; prec = min(160, self.prec); last = None
        for it in range(steps):
            flint.ctx.prec = prec
            F, D, _ = self.evaluate(orb, x[:M], x[M:], approx=True); d = len(F)
            res = max(float(abs(arb(v.mid())).mid()) for v in F)
            if verbose:
                print("      refine step %d (%d bits): residual %.2e" % (it, prec, res))
            try:
                mid = lambda X: X.mid(); a, b = self.apply(self.inverse(D), arb_mat(M, 1, [arb(v.mid()) for v in F[:M]]), arb_mat(d - M, 1, [arb(v.mid()) for v in F[M:]]), mid)
            except Exception:
                return None
            dx = [a[i, 0] for i in range(M)] + [b[i, 0] for i in range(d - M)]
            x = [arb((x[i] - dx[i]).mid()) for i in range(d)]
            bits = -np.log2(max(res, 1e-300))
            if prec == self.prec and (bits > 0.45 * self.prec or (last is not None and res > 0.1 * last)):
                break                                             # the last step brought x down to the level of the rounding errors
            last = res if prec == self.prec else None; prec = self.prec if it > 5 else int(min(self.prec, max(prec, 4 * bits + 100)))
        flint.ctx.prec = self.prec
        return x

    # ---------------------------------------------------------------- existence (Newton-Kantorovich)
    def prove(self, orb, x, verbose=False):
        """x: list of exact balls (midpoints).  Returns dict with success, r, Y, Z."""
        flint.ctx.prec = self.prec
        M = orb.M; d = len(x); q = d - M
        F, D, _ = self.evaluate(orb, x[:M], x[M:])
        try:
            A = self.inverse(D)
        except Exception:
            return dict(success=False, reason="singular Jacobian")
        a, b = self.apply(A, arb_mat(M, 1, F[:M]), arb_mat(q, 1, F[M:]))
        Yv = max([ub(v) for v in a.entries()] + [ub(v) for v in b.entries()])
        out = dict(success=False, Y=Yv, d=d)
        r = None
        for fac in (1e6, 1e12, 1e18, 1e3):
            rr = max(Yv * fac, 2.0 ** (-self.prec + 60), 1e-290)      # not below the range of double precision
            ball = arb(0, rr)
            xb = [v + ball for v in x]
            _, DX, _ = self.evaluate(orb, xb[:M], xb[M:])
            Z = self._defect(A, DX)
            out["Z"] = Z
            if Z < 1 and bool(arb(Yv) + arb(Z) * arb(rr) < arb(rr)):
                r = rr
                break
        if r is None:
            return out
        out.update(success=True, r=r)
        return out

    def _defect(self, A, D):
        """upper bound of the maximum norm of I - A DF for all matrices DF in the enclosure D.  The columns of A DF that belong to the
        starting point are computed one by one.  Those of the M durations have entries that do not depend on the column l, except next to
        the diagonal and for l = M - 1; so the sum of a row is found from a few numbers."""
        h, H, k, P = A; M, q = len(h), len(k); a = [h[j] * D["g"][j] for j in range(M)]; b = [h[j] * D["gb"][j] for j in range(M)]
        T, B = self.apply(A, D["H"], D["N"])                      # columns of the starting point; they should be 0 and the identity
        tau = [sum((abs(T[j, c]) for c in range(q)), arb(0)) + abs(1 - a[j]) + (abs(b[j] - a[j - 1]) if j else 0) + ((j - 1) * abs(b[j] - b[j - 1]) if j > 1 else 0) for j in range(M)]
        th = [sum((abs(B[r, c] - (1 if r == c else 0)) for c in range(q)), arb(0)) for r in range(q)]
        # the parts of the columns l < M - 1 and l = M - 1 that come from the elimination
        S = arb_mat(q, 2, [v for r in range(q) for v in (D["kb"][r] - k[r] * b[M - 1], D["k"][r] - k[r] * a[M - 1])]); p = P * S; Q = H * p
        for c, times in ((0, M - 1), (1, 1)):
            for r in range(q): th[r] = th[r] + times * abs(p[r, c])
            e = [h[j] * Q[j, c] for j in range(M)]
            for j in range(M): tau[j] = tau[j] + times * abs(e[j] - (e[j - 1] if j else 0))
        return max(ub(v) for v in tau + th)

    # ---------------------------------------------------------------- itinerary certificate
    def certify_itinerary(self, orb, x, r, L0=4, maxdepth=16, prec_box=128):
        """checks that every arc stays in its region and crosses the thresholds transversally.  x: exact
        midpoints, r: radius of the existence proof (all unknowns lie within r of x).  Each arc is covered by
        boxes attached to time intervals, which are bisected where a condition cannot be decided.  The switching points are
        enclosed with the full precision, the boxes with prec_box bits."""
        flint.ctx.prec = self.prec
        n, M = self.n, orb.M
        ball = arb(0, float(r))
        xb = [v + ball for v in x]
        tau = xb[:M]
        for j in range(M):
            if not (tau[j] > 0):
                return dict(ok=False, reason="duration %d not positive" % j)
        F, _, pts = self.evaluate(orb, tau, xb[M:], jac=False)
        info = []
        flint.ctx.prec = min(prec_box, self.prec)
        for j in range(M):
            D = orb.patterns[j]
            i_in, s_in = orb.events[j - 1] if j > 0 else (orb.kap0, orb.s0)
            i_out, s_out = orb.events[j]
            Dn = orb.patterns[(j + 1) % M]
            # consistency of the patterns across the exit event
            exp_new = (1 if s_out > 0 else -1) if D[i_out] == 0 else 0
            if D[i_out] != 0 and int(D[i_out]) != s_out:
                return dict(ok=False, reason="segment %d: exit threshold does not bound the region" % j)
            if not (Dn[i_out] == exp_new and all(Dn[l] == D[l] for l in range(n) if l != i_out)):
                return dict(ok=False, reason="segment %d: patterns inconsistent at the exit" % j)
            ineqs = []
            for i in range(n):
                if D[i] == 1:
                    ineqs.append((i, +1, 1))
                elif D[i] == -1:
                    ineqs.append((i, -1, -1))
                else:
                    ineqs.append((i, +1, -1)); ineqs.append((i, -1, 1))
            # intervals: [length as a fraction of tau, start point, box, depth]
            B = self.block(D); Eh = self.expo(B, tau[j] / L0)
            ivs = []
            z = pts[j]
            for c in range(L0):
                ivs.append([arb(1) / L0, z, None, 0])
                z = self.move(B, Eh, z)
            ok_seg = False
            for sweep in range(60):
                for iv in ivs:
                    if iv[2] is None:
                        h = tau[j] * iv[0]
                        hu = arb(0, ub(h)) / 2 + arb(ub(h)) / 2
                        iv[2] = self._rough_enclosure(B, iv[1], hu)
                L = len(ivs)
                bad = set(c for c in range(L) if ivs[c][2] is None)
                if not bad:
                    for (i, sg, s) in ineqs:
                        pos = [bool(sg * (iv[2][i] - s) > 0) for iv in ivs]
                        a_idx, b_idx = 0, L
                        if i == i_in and s == s_in:
                            while a_idx < L and bool(sg * self._vel(B, ivs[a_idx][2], i) > 0):
                                a_idx += 1
                                if a_idx < L and pos[a_idx]:
                                    break
                            if a_idx == 0:
                                bad.add(0)
                        if i == i_out and s == s_out:
                            while b_idx > a_idx and bool(sg * self._vel(B, ivs[b_idx - 1][2], i) < 0):
                                b_idx -= 1
                                if b_idx > a_idx and pos[b_idx - 1]:
                                    break
                            if b_idx == L:
                                bad.add(L - 1)
                        for c in range(a_idx, b_idx):
                            if not pos[c]:
                                bad.add(c)
                if not bad:
                    ok_seg = True
                    break
                if any(ivs[c][3] >= maxdepth for c in bad):
                    break
                new = []
                for c, iv in enumerate(ivs):
                    if c in bad:
                        half = iv[0] / 2
                        zm = self.move(B, self.expo(B, tau[j] * half), iv[1])
                        new.append([half, iv[1], None, iv[3] + 1])
                        new.append([half, zm, None, iv[3] + 1])
                    else:
                        new.append(iv)
                ivs = new
            if not ok_seg:
                return dict(ok=False, reason="segment %d (of %d) could not be certified" % (j, M))
            info.append(len(ivs))
        flint.ctx.prec = self.prec
        # the switching points are pairwise distinct (minimal period)
        P = np.array([[float(pts[j][a, 0].mid()) for a in range(n)] for j in range(M)])
        rad = max(ub(pts[j][a, 0] - arb(float(pts[j][a, 0].mid()))) for j in range(M) for a in range(n))
        dmin = np.inf
        for j in range(M):
            if j + 1 < M:
                dd = np.abs(P[j + 1:] - P[j]).max(axis=1).min()
                dmin = min(dmin, dd)
        distinct = bool(M == 1 or dmin * (1 - 1e-9) > 2 * rad)      # the factor covers the rounding errors of the comparison
        sec = [P[(j + 1) % M].tolist() for j in range(M)
               if orb.events[j] == (orb.kap0, orb.s0) and orb.patterns[(j + 1) % M][orb.kap0] == (1 if orb.s0 > 0 else 0)]
        # points where the orbit crosses the mirror image of the section (z_kap = -s0, entering z_kap < -s0)
        msec = [P[(j + 1) % M].tolist() for j in range(M)
                if orb.events[j] == (orb.kap0, -orb.s0) and orb.patterns[(j + 1) % M][orb.kap0] == (-1 if orb.s0 > 0 else 0)]
        return dict(ok=True, subdivisions=info, distinct_switching_points=distinct, min_gap=float(dmin), rad=rad,
                    section_points=sec, mirror_section_points=msec)

    def _rough_enclosure(self, B, z, hu):
        """a box containing the solution of z' = g(z), g the field of the region with the data B, started at (any point of) z
        during the times in hu = [0, h]: if  z + [0,h] g(U) is contained in U, the solution cannot leave U before the time h."""
        n = self.n; f0 = self.field(B, z); hb = float(hu.abs_upper()) * (1 + 1e-12)
        rho = [float(f0[a, 0].abs_upper()) * hb * 1.5 + 1e-30 for a in range(n)]
        for attempt in range(12):
            fB = self.field(B, arb_mat(n, 1, [z[a, 0] + arb(0, rho[a]) for a in range(n)]))
            need = [float(np.nextafter(float(fB[a, 0].abs_upper()) * hb, np.inf)) for a in range(n)]
            if all(need[a] < rho[a] for a in range(n)):
                return [z[a, 0] + arb(0, need[a]) for a in range(n)]            # tighter box: z + [0,h] g(U)
            rho = [max(rho[a], 1.2 * need[a]) + 1e-30 for a in range(n)]
        return None

    def _vel(self, B, box, i):
        a, G, W, c = B[:4]; s = c[i, 0] - box[i]
        for r, l in enumerate(a): s = s + W[i, r] * box[l]
        return s

    # ---------------------------------------------------------------- Floquet multipliers
    def multipliers(self, orb, x, r, prec=None):
        """The fundamental matrix of the orbit is the product of the linear flows of its arcs.  A unit that is
        saturated along the whole orbit contributes the eigenvalue exp(-T); the other eigenvalues are those of
        the block of the remaining (active) units.  Its characteristic polynomial p is enclosed in ball
        arithmetic.  For a radius rho we verify, by Rouche's theorem on |lambda| = rho, that p has exactly
        m - q zeros in |lambda| < rho, and each of the q other zeros is enclosed by a complex interval Newton
        step.  One of them is the trivial multiplier 1."""
        old = flint.ctx.prec
        flint.ctx.prec = prec or 2 * self.prec
        try:
            n, M = self.n, orb.M
            ball = arb(0, float(r))
            xb = [arb(v.mid()) + ball for v in x]
            act, Ma = self.monodromy(orb, xb[:M]); m = len(act); T = arb(0)
            for j in range(M):
                T += xb[j]
            res = dict(period=T, n_active=m, n_saturated=n - m, determined=False)
            cp = Ma.charpoly()
            c = [cp[i] for i in range(m + 1)]                     # p = sum c_i lambda^i, c_m = 1
            # approximate zeros (floating point, then Newton on the midpoint polynomial)
            cm = [acb(ci.mid()) for ci in c]
            approx = np.roots([float(ci.mid()) for ci in c[::-1]])
            approx = sorted(approx, key=lambda v: -abs(v))
            mods = [abs(v) for v in approx]
            # split: the q largest zeros are treated one by one, the others are shown to be small.  Any q for which the tests
            # below succeed gives a proof; we try the first clear gap below 1/2 and then the other gaps, the largest first.
            gaps = [(mods[qq - 1] / max(mods[qq], 1e-300), qq) for qq in range(1, m) if mods[qq] < 0.5 and mods[qq - 1] > 0]
            clear = [qq for g, qq in gaps if g > 1e3][:1]; cand = clear + [qq for g, qq in sorted(gaps, reverse=True) if qq not in clear]
            for q in (cand[:8] or [m]):
                encl, rho_used, ok_small, ok_big = self._split(c, cm, approx, q)
                if ok_small and ok_big: break
            res.update(big=encl, q=q, rho=rho_used, ok_small=ok_small, ok_big=ok_big)
            if ok_small and ok_big:
                one = [e for e in encl if e.contains(1)]
                out_ = [e for e in encl if bool(abs(e) > 1)]
                in_ = [e for e in encl if bool(abs(e) < 1)]
                res.update(n_one=len(one), n_out=len(out_), n_in_big=len(in_),
                           determined=(len(one) == 1 and len(out_) + len(in_) == len(encl) - 1))
            return res
        finally:
            flint.ctx.prec = old

    def _split(self, c, cm, approx, q):
        """Tests for one q: an enclosure of each of the q zeros of largest modulus by a complex interval Newton step (Lemma 3.5),
        and Rouche's theorem on |lambda| = rho for the other m - q zeros (Lemma 3.6).  c: enclosures of the coefficients of p,
        cm: their midpoints, approx: approximate zeros in decreasing order."""
        m = len(c) - 1; big = []
        for v in approx[:q]:
            lam = acb(float(v.real), float(v.imag)) if abs(v.imag) > 1e-9 * max(1.0, abs(v)) else acb(float(v.real))
            for _ in range(12):                                   # Newton on the midpoint polynomial
                pv = acb(0); dv = acb(0)
                for ci in cm[::-1]:
                    dv = dv * lam + pv
                    pv = pv * lam + ci
                lam = acb((lam - pv / dv).mid())
            big.append(lam)
        # Rouche on |lambda| = rho (Lemma 3.6): p = h s + e with h = prod (lambda - v_i), s the quotient of the midpoint polynomial by h
        ok_small = True; rho_used = None
        if q < m:
            ok_small = False; lo_big = min(float(abs(v).mid()) for v in big); hi_small = abs(approx[q])
            h = [acb(1)]
            for v in big: h = [(h[i - 1] if i > 0 else acb(0)) - v * (h[i] if i < len(h) else acb(0)) for i in range(len(h) + 1)]
            rem = list(cm); quo = [acb(0)] * (m - q + 1)
            for k in range(m - q, -1, -1):                        # division, without error bounds
                quo[k] = acb(rem[k + q].mid())
                for i in range(q + 1): rem[k + i] = acb((rem[k + i] - quo[k] * h[i]).mid())
            quo[m - q] = acb(1)
            err = [acb(ci) for ci in c]                           # e = p - h s with error bounds
            for k in range(m - q + 1):
                for i in range(q + 1): err[k + i] = err[k + i] - quo[k] * h[i]
            lo = max(hi_small, 1e-250)
            for t in (0.5, 0.65, 0.8, 0.35, 0.9, 0.2, 0.97):
                rho = float(lo ** (1 - t) * lo_big ** t)
                if not (0 < rho < lo_big and rho < 1): continue
                rr = arb(rho); den = arb(1)
                for v in big: den *= abs(v) - rr
                if not bool(den > 0): continue
                pw = [arb(1)]
                for i in range(m): pw.append(pw[-1] * rr)
                lhs = sum((abs(quo[k]) * pw[k] for k in range(m - q)), arb(0)) + sum((abs(err[k]) * pw[k] for k in range(m + 1)), arb(0)) / den
                if bool(lhs < pw[m - q]):
                    ok_small = True; rho_used = rho
                    break
        # interval Newton for the large zeros
        encl = []
        ok_big = True
        for lam in big:
            found = None
            for e in (60, 40, 25, 15, 10):
                delta = 10.0 ** (-e) * max(1.0, float(abs(lam).mid()))
                B = lam + acb(arb(0, delta), arb(0, delta))
                pv = acb(0)
                for ci in c[::-1]:
                    pv = pv * lam + ci
                dB = acb(0); pB = acb(0)
                for ci in c[::-1]:
                    dB = dB * B + pB
                    pB = pB * B + ci
                if dB.contains(0):
                    continue
                Nw = lam - pv / dB
                if bool(abs(Nw - lam) < arb(delta) * 0.5):
                    found = lam + acb(arb(0, delta), arb(0, delta))
                    break
            if found is None:
                ok_big = False
            encl.append(found if found is not None else lam)
        # the enclosures must be pairwise disjoint, and outside the disk
        for i in range(len(encl)):
            for j_ in range(i + 1, len(encl)):
                if encl[i].overlaps(encl[j_]):
                    ok_big = False
        if ok_small and q < m:
            for e in encl:
                if not bool(abs(e) > arb(rho_used)):
                    ok_big = False
        return encl, rho_used, ok_small, ok_big


def certify_orbit(cap, orb, verbose=False):
    """complete pipeline for one orbit: refinement, existence, itinerary, multipliers"""
    t0 = time.time()
    out = dict(M=orb.M, success=False)
    x = cap.refine(orb, verbose=verbose)
    if x is None:
        out["reason"] = "refinement failed"; return out, None
    pr = cap.prove(orb, x)
    out.update({k: pr.get(k) for k in ("Y", "Z", "r", "d")})
    if not pr["success"]:
        out["reason"] = "contraction not verified"; return out, x
    it = cap.certify_itinerary(orb, x, pr["r"])
    out["itinerary_ok"] = it["ok"]
    if not it["ok"]:
        out["reason"] = it["reason"]; return out, x
    out["minimal_period"] = it["distinct_switching_points"]
    out["section_points"] = it["section_points"]; out["point_rad"] = it["rad"]
    out["mirror_section_points"] = it["mirror_section_points"]
    out["n_boxes"] = int(sum(it["subdivisions"]))
    mu = cap.multipliers(orb, x, pr["r"])
    T = mu["period"]
    out["period"] = float(T.mid()); out["period_str"] = str(T)
    out["n_active"] = mu["n_active"]
    if mu.get("determined"):
        ev = sorted(mu["big"], key=lambda e: -float(abs(e).mid()))
        out["n_unstable"] = mu["n_out"]
        out["n_enclosed"] = len(ev); out["rho_small"] = mu["rho"]
        out["multipliers"] = [str(e.real) if e.imag == 0 or e.imag.contains(0) and float(abs(e.imag).mid()) == 0 else str(e) for e in ev]
        out["mu_abs"] = [float(abs(e).mid()) for e in ev]
        out["hyperbolic"] = True
    else:
        out["hyperbolic"] = False
    out["success"] = True
    out["time"] = time.time() - t0
    return out, x
