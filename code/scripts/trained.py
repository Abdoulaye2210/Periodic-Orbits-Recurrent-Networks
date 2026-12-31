"""A trained network (Section 5.9): the vector field of the Lorenz system is fitted by x -> -x + K max(Vx + c, 0) + k with 24
hidden units, and periodic orbits of the network are found from those of the Lorenz system and proved.

  python3 trained.py train          fits 24 networks (8 seeds for 16, 20, 24 units), writes results/trained_survey.json and
                                    the selected network data/net_L24.json (all entries with three decimals)
  python3 trained.py orbits [K]     Lorenz orbits and network orbits for all the words of length <= K (default 7)
  python3 trained.py prove          proofs -> results/certified_L24.json
Variables: the Lorenz system in x = (X/10, Y/10, (Z-25)/10); network state r = Vx + c; the proofs use y = 2r/R - 1, R = 4,
for which the network has the saturation sigma (Section 2.4)."""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from fractions import Fraction as Fr
from itertools import product
from multiprocessing import Pool
from scipy.integrate import solve_ivp
from config import RES, DATA
from plnet.nets import Net
from plnet.plsim import PLSim, FastFlow, mean_err
from plnet.search import newton_ms
from plnet.cap import PLCap, Orbit, orbit_from_points, q2arb
from flint import arb, arb_mat
import flint

NET = os.path.join(DATA, "net_L24.json"); R = 4


def F(x):
    return np.stack([10 * (x[..., 1] - x[..., 0]), 3 * x[..., 0] - x[..., 1] - 10 * x[..., 0] * x[..., 2], 10 * x[..., 0] * x[..., 1] - 8 / 3 * x[..., 2] - 20 / 3], -1)


def DF(x):
    return np.array([[-10, 10, 0], [3 - 10 * x[2], -1, -10 * x[0]], [10 * x[1], 10 * x[0], -8 / 3]])


def rk4(x, dt):
    k1 = F(x); k2 = F(x + dt / 2 * k1); k3 = F(x + dt / 2 * k2); k4 = F(x + dt * k3); return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


# ---------------------------------------------------------------------------------------------------- training
def sample(N=1000, dt=0.01, seed=0):
    """40000 points of 200 trajectories on the attractor"""
    x = np.random.default_rng(seed).normal(size=(200, 3)) * np.array([0.8, 0.9, 0.8]); out = []
    for i in range(1000 + N):
        x = rk4(x, dt)
        if i >= 1000 and i % 5 == 0: out.append(x.copy())
    return np.concatenate(out)


def readout(X, V, c, dec=3, reg=1e-10):
    n = len(c); A1 = np.column_stack([np.maximum(X @ V.T + c, 0), np.ones(len(X))]); T = F(X) + X
    K = np.round(np.linalg.solve(A1.T @ A1 + reg * len(X) * np.eye(n + 1), A1.T @ T).T, dec)
    return K[:, :n], K[:, n], float(np.sqrt(np.mean(np.sum((A1 @ K.T - T) ** 2, 1)) / np.mean(np.sum(F(X) ** 2, 1))))


def fit(n, seed, X, its=150, dec=3, npts=6000):
    """hidden weights: random unit vectors, thresholds through random points of the attractor; then the Levenberg-Marquardt
    method for all the parameters; then rounding of V, c to three decimals, least squares for K, k, and rounding of K, k"""
    rng = np.random.default_rng(seed); V = rng.normal(size=(n, 3)); V /= np.linalg.norm(V, axis=1, keepdims=True); V = np.round(V, 2)
    c = np.round(-np.sum(V * X[rng.integers(len(X), size=n)], axis=1), 2); K, k, e0 = readout(X, V, c, reg=1e-7)
    rng = np.random.default_rng(100 + seed); Xf = X[rng.permutation(len(X))[:npts]]; T = F(Xf) + Xf; s2 = np.mean(np.sum(F(X) ** 2, 1)); m = len(Xf); lam = 1e-2
    def res(V, c, K, k):
        a = Xf @ V.T + c; return np.maximum(a, 0) @ K.T + k - T, a
    r, a = res(V, c, K, k); L = np.mean(np.sum(r ** 2, 1)) / s2
    for it in range(its):
        on = (a > 0).astype(float); h = a * on; G = np.concatenate([on * Xf[:, [0]], on * Xf[:, [1]], on * Xf[:, [2]], on], 1)
        H1 = np.column_stack([h, np.ones(m)]); p1 = 4 * n; p2 = n + 1; D = p1 + 3 * p2; N_ = np.zeros((D, D)); g = np.zeros(D)
        for l in range(3):
            Jl = G * np.tile(K[l], 4); N_[:p1, :p1] += Jl.T @ Jl; o = p1 + l * p2; N_[:p1, o:o + p2] = Jl.T @ H1; N_[o:o + p2, :p1] = N_[:p1, o:o + p2].T
            N_[o:o + p2, o:o + p2] = H1.T @ H1; g[:p1] += Jl.T @ r[:, l]; g[o:o + p2] = H1.T @ r[:, l]
        ok = False
        for tr in range(8):
            d = np.linalg.solve(N_ + lam * np.diag(np.diag(N_) + 1e-6 * m), -g); V2 = V + d[:3 * n].reshape(3, n).T; c2 = c + d[3 * n:4 * n]
            K2 = K + np.stack([d[p1 + l * p2:p1 + l * p2 + n] for l in range(3)]); k2 = k + np.array([d[p1 + l * p2 + n] for l in range(3)])
            r2, a2 = res(V2, c2, K2, k2); L2 = np.mean(np.sum(r2 ** 2, 1)) / s2
            if L2 < L:
                ok = True; break
            lam *= 4
        if not ok: break
        done = (L - L2) < 1e-7 * L; V, c, K, k, r, a, L = V2, c2, K2, k2, r2, a2, L2; lam = max(lam / 3, 1e-9)
        if done: break
    q = np.linalg.norm(V, axis=1); V = np.round(V / q[:, None], dec); c = np.round(c / q, dec); K, k, err = readout(X, V, c)
    return V, c, K, k, e0, err


def reduced(V, c, K, k):
    W = V @ K; return W, W.sum(1) - 1 + 2 * (c + V @ k) / R


def train():
    X = sample(); out = []; best = None
    for n in (16, 20, 24):
        for seed in range(1, 9):
            t = time.time(); V, c, K, k, e0, err = fit(n, seed, X); t = time.time() - t; W, b1 = reduced(V, c, K, k); S = PLSim(-np.eye(n), W, b1)
            L, Iz, I2, Rb, z = S.lyap(2 * (V @ X[0] + c) / R - 1, 4, ttrans=100, nb=20, tb=250.0, hmax=0.05); m, e = mean_err(L); bounded = bool(z.max() < 1.0)
            out.append(dict(n=n, seed=seed, err0=e0, err=err, lyap=m.tolist(), lyap_err=e.tolist(), bounded=bounded, time=t)); print(n, seed, "err %.4f -> %.4f" % (e0, err), "lambda", np.round(m, 3), "+/- %.3f" % e[0], bounded, "%.1fs" % t, flush=True)
            if bounded and m[0] > 0.1 and (best is None or err < best[0]):
                best = (err, n, seed, V, c, K, k)
    json.dump(out, open(os.path.join(RES, "trained_survey.json"), "w"), indent=1); err, n, seed, V, c, K, k = best; s3 = lambda a: "%.3f" % (a + 0.0)
    json.dump(dict(name="L%d" % n, n=n, seed=seed, error=err, R=R, V=[[s3(a) for a in r] for r in V], c=[s3(a) for a in c], K=[[s3(a) for a in r] for r in K], k=[s3(a) for a in k]), open(NET, "w"), indent=0)
    print("selected", n, seed, err)


def lorenz_exponent(ntraj=200, T=500.0, dt=0.002, seed=3):
    """largest Lyapunov exponent of the Lorenz system: mean and standard error over independent trajectories"""
    rng = np.random.default_rng(seed); x = rng.normal(size=(ntraj, 3)) * np.array([0.8, 0.9, 0.8]); v = rng.normal(size=(ntraj, 3)); s = np.zeros(ntraj)
    J = lambda x, v: np.stack([10 * (v[:, 1] - v[:, 0]), (3 - 10 * x[:, 2]) * v[:, 0] - v[:, 1] - 10 * x[:, 0] * v[:, 2], 10 * x[:, 1] * v[:, 0] + 10 * x[:, 0] * v[:, 1] - 8 / 3 * v[:, 2]], 1); n0 = int(20 / dt)
    for i in range(n0 + int(T / dt)):
        k1, l1 = F(x), J(x, v); a, b = x + dt / 2 * k1, v + dt / 2 * l1; k2, l2 = F(a), J(a, b); a, b = x + dt / 2 * k2, v + dt / 2 * l2; k3, l3 = F(a), J(a, b); a, b = x + dt * k3, v + dt * l3; k4, l4 = F(a), J(a, b)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4); v = v + dt / 6 * (l1 + 2 * l2 + 2 * l3 + l4)
        if i % 10 == 9:
            r = np.linalg.norm(v, axis=1); v /= r[:, None]; s += np.log(r) if i >= n0 else 0
    s /= T; out = dict(lam=float(s.mean()), err=float(s.std(ddof=1) / np.sqrt(ntraj))); json.dump(out, open(os.path.join(RES, "lorenz_exponent.json"), "w")); print("Lorenz system: lambda_1 = %.4f +/- %.4f" % (out["lam"], out["err"]))


# ---------------------------------------------------------------------------------------------------- orbits
def load():
    d = json.load(open(NET)); q = lambda a: [[Fr(x) for x in r] for r in a]; V, K = q(d["V"]), q(d["K"]); c = [Fr(x) for x in d["c"]]; k = [Fr(x) for x in d["k"]]; n = d["n"]
    W = [[sum(V[i][l] * K[l][j] for l in range(3)) for j in range(n)] for i in range(n)]; b = [c[i] + sum(V[i][l] * k[l] for l in range(3)) for i in range(n)]
    net = Net("L%d" % n, W, [sum(W[i]) - 1 + 2 * b[i] / Fr(R) for i in range(n)]); net.fac = (V, K); return net, V, c, K, k


def words(K):
    out = []
    for k in range(2, K + 1):
        for w in map("".join, product("LR", repeat=k)):
            if w == min(w[i:] + w[:i] for i in range(k)) and not any(k % p == 0 and w == w[:p] * (k // p) for p in range(1, k)): out.append(w)
    return out


class LorenzMap:
    """return map of the Lorenz system to the plane v.x + c = 0, crossed upwards, in coordinates of the plane"""
    def __init__(s, v, c):
        s.v = np.array(v, float); s.c = float(c); s.p = -s.c * s.v / (s.v @ s.v); s.B = np.linalg.svd((s.v / np.linalg.norm(s.v))[None, :])[2][1:].T

    def point(s, y): return s.p + s.B @ y

    def coord(s, x): return s.B.T @ (x - s.p)

    def retmap(s, y, kap, th, nret=1, jac=False, tmax=30.0):
        rhs = lambda t, w: np.concatenate([F(w[:3]), (DF(w[:3]) @ w[3:].reshape(3, 3)).ravel()]); kw = dict(method="DOP853", rtol=1e-13, atol=1e-13)
        w0 = solve_ivp(rhs, (0, 1e-2), np.concatenate([s.point(np.asarray(y)), np.eye(3).ravel()]), **kw).y[:, -1]
        ev = lambda t, w: s.v @ w[:3] + s.c
        ev.direction = 1; ev.terminal = True; so = solve_ivp(rhs, (1e-2, tmax), w0, events=ev, **kw)
        if len(so.t_events[0]) == 0: return None
        w = so.y_events[0][0]; x1 = w[:3]; M = w[3:].reshape(3, 3); f = F(x1); P = M - np.outer(f, s.v @ M) / (s.v @ f)
        return (s.coord(x1), so.t_events[0][0], s.B.T @ P @ s.B) if jac else (s.coord(x1), so.t_events[0][0])


def loops(v, c, ntraj=2000, T=200.0, dt=0.002, seed=5):
    """letters (sign of x1 at the maxima of x3) and next upward crossings of the plane, along many trajectories"""
    x = np.random.default_rng(seed).normal(size=(ntraj, 3)) * np.array([0.8, 0.9, 0.8])
    for i in range(int(20 / dt)): x = rk4(x, dt)
    x0 = x; x1 = rk4(x0, dt); let = [[] for _ in range(ntraj)]; pts = [[] for _ in range(ntraj)]; pend = np.zeros(ntraj, bool); multi = 0; loose = 0
    for i in range(int(T / dt)):
        x2 = rk4(x1, dt); mx = np.where((x1[:, 2] > x0[:, 2]) & (x1[:, 2] >= x2[:, 2]))[0]
        for j in mx:
            loose += bool(pend[j]); let[j].append("R" if x1[j, 0] > 0 else "L"); pend[j] = True
        a1, a2 = x1 @ v + c, x2 @ v + c
        for j in np.where((a1 <= 0) & (a2 > 0))[0]:
            if len(let[j]) == 0: continue
            multi += not pend[j]; pend[j] = False; pts[j].append(x1[j] - a1[j] / (a2[j] - a1[j]) * (x1[j] - x2[j]) * -1.0)
        x0, x1 = x1, x2
    return ["".join(l) for l in let], pts, loose, multi


def section_unit(V, c):
    """a unit whose threshold is crossed upwards exactly once between consecutive maxima of x3"""
    x = np.array([[0.3, 0.2, 0.1]]); P = []
    for i in range(400000):
        x = rk4(x, 0.001)
        if i > 20000: P.append(x[0])
    P = np.array(P); z = P[:, 2]; mx = np.where((z[1:-1] > z[:-2]) & (z[1:-1] >= z[2:]))[0] + 1; best = []
    for i in range(len(c)):
        a = P @ V[i] + c[i]; up = np.where((a[1:] > 0) & (a[:-1] <= 0))[0] + 1; j = np.searchsorted(up, mx); best.append(float(np.mean(np.diff(j) == 1)))
    return int(np.argmax(best)), max(best)


def orbits(K_):
    net, Vq, cq, Kq, kq = load(); V = np.array([[float(x) for x in r] for r in Vq]); c = np.array([float(x) for x in cq]); n = net.n; kap, frac = section_unit(V, c); print("section unit", kap + 1, "crossed once per loop: %.4f" % frac, "v", V[kap], "c", c[kap])
    LM = LorenzMap(V[kap], c[kap]); t = time.time(); let, pts, loose, multi = loops(V[kap], c[kap]); print("%d loops, irregular %d %d, %.0fs" % (sum(map(len, let)), loose, multi, time.time() - t), flush=True)
    fl = FastFlow(net); pinv = np.linalg.pinv(V); out = []
    for w in words(K_):
        kk = len(w); best = None
        for tail in (kk, max(kk // 2, 1), 1):
            pat = w + w[:tail] if tail < kk else w + w + w[:1]
            for s, P in zip(let, pts):
                q = s.find(pat)
                while q >= 0 and q + kk < len(P):
                    e = np.linalg.norm(P[q] - P[q + kk])
                    if best is None or e < best[0]: best = (e, np.array(P[q:q + kk]))
                    q = s.find(pat, q + 1)
            if best is not None: break
        if best is None:
            print(w, "not met"); continue
        r = newton_ms(LM, np.array([LM.coord(x) for x in best[1]]), 0, 0.0, maxit=25, tol=1e-10)
        if r is None:
            print(w, "Newton fails for the Lorenz system"); continue
        P3 = np.array([LM.point(y) for y in r[0]]); J = np.eye(2)
        for y in r[0]: J = LM.retmap(y, 0, 0.0, 1, jac=True)[2] @ J
        mu = np.linalg.eigvals(J); mu = float(mu[np.argmax(abs(mu))].real); rec = dict(word=w, k=kk, tau_lorenz=float(r[1]), mu_lorenz=mu, points_lorenz=P3.tolist())
        rn = newton_ms(fl, np.delete(2 * (P3 @ V.T + c) / R - 1, kap, axis=1), kap, -1.0, maxit=30)
        if rn is not None:
            X = (np.insert(rn[0], kap, -1.0, axis=1) + 1) * R / 2; X = (X - c) @ pinv.T; z0, D0 = fl.section_state(rn[0][0], kap, -1.0); o = fl.orbit(z0, D0, kap, -1.0, kk, record=True); ev = np.linalg.eigvals(o[4])
            rec.update(tau=float(rn[1]), mu=float(ev[np.argmax(abs(ev))].real), Y=rn[0].tolist(), points=X.tolist(), M=len(o[3]), signs="".join("R" if a > 0 else "L" for a in X[:, 0]), dist=float(np.abs(X - P3).max()))
        out.append(rec); print(w, "Lorenz %.5f %.3f" % (rec["tau_lorenz"], mu), "network", ("%.5f %.3f M %d signs %s dist %.3f" % (rec["tau"], rec["mu"], rec["M"], rec["signs"], rec["dist"])) if rn is not None else "Newton fails", flush=True)
    json.dump(dict(kap=kap, orbits=out), open(os.path.join(RES, "orbits_L%d.json" % n), "w"))


# ---------------------------------------------------------------------------------------------------- proofs
def left_inverse(Vq):
    """(V^T V)^{-1} V^T in rational arithmetic"""
    n = len(Vq); G = [[sum(Vq[i][a] * Vq[i][b] for i in range(n)) for b in range(3)] for a in range(3)]
    co = lambda a, b: G[(a + 1) % 3][(b + 1) % 3] * G[(a + 2) % 3][(b + 2) % 3] - G[(a + 1) % 3][(b + 2) % 3] * G[(a + 2) % 3][(b + 1) % 3]
    det = sum(G[0][b] * co(0, b) for b in range(3)); inv = [[co(b, a) / det for b in range(3)] for a in range(3)]
    return [[sum(inv[a][b] * Vq[i][b] for b in range(3)) for i in range(n)] for a in range(3)]


def multipliers3(cap, orb, x, r, Vq, Kq):
    """Lemma 3.8: the two nontrivial multipliers of the orbit of x' = -x + K max(Vx+c,0) + k.  The monodromy matrix is a product of
    exponentials of 3 x 3 matrices, one eigenvalue is 1, and the determinant is the exponential of an integral of traces"""
    old = flint.ctx.prec; flint.ctx.prec = 2 * cap.prec
    try:
        ball = arb(0, float(r)); Mono = None; ltr = arb(0); T = arb(0)
        for j in range(orb.M):
            on = [i for i in range(orb.n) if orb.patterns[j][i] == 0]; A = arb_mat(3, 3, [q2arb(sum((Kq[a][i] * Vq[i][b] for i in on), Fr(0)) - (1 if a == b else 0)) for a in range(3) for b in range(3)])
            tau = arb(x[j].mid()) + ball; E = (A * tau).exp(); Mono = E if Mono is None else E * Mono; ltr += (A[0, 0] + A[1, 1] + A[2, 2]) * tau; T += tau
        tr = Mono[0, 0] + Mono[1, 1] + Mono[2, 2] - 1; det = ltr.exp(); disc = tr * tr - 4 * det; assert disc > 0
        m1 = (tr + disc.sqrt()) / 2 if tr > 0 else (tr - disc.sqrt()) / 2; return m1, det / m1, (-T).exp(), T
    finally:
        flint.ctx.prec = old


def letters(cap, orb, x, r, Linv, maxdepth=12):
    """word of the orbit: x3' is a linear function of the state on every arc.  Each arc is cut into time intervals on which
    x3' has a sign or x3'' has a sign; so the maxima of x3 are found and counted, and x1 has a sign on the intervals that
    contain them.  The first arc starts at the section."""
    flint.ctx.prec = cap.prec; n = orb.n; ball = arb(0, float(r)); xb = [v + ball for v in x]; tau = xb[:orb.M]; _, _, pts = cap.evaluate(orb, tau, xb[orb.M:], jac=False); flint.ctx.prec = 160
    h = [[q2arb(Linv[a][i] * Fr(R, 2)) for i in range(n)] for a in range(3)]; cq = C_[0]; off = [q2arb(sum((Linv[a][i] * (Fr(R, 2) - cq[i]) for i in range(n)), Fr(0))) for a in range(3)]; zero = arb(0); sgn = lambda v: 1 if v > 0 else (-1 if v < 0 else 0); word = ""; last = None
    for j in range(orb.M):
        B = cap.block(orb.patterns[j]); a, _, W, c = B[:4]
        def derive(u):                                            # u = (coefficients, constant) of an affine function -> its derivative along the flow
            v = [-t for t in u[0]]
            for k, l in enumerate(a): v[l] = v[l] + sum((u[0][i] * W[i, k] for i in range(n)), zero)
            return v, sum((u[0][i] * c[i, 0] for i in range(n)), zero)
        d1 = derive((h[2], off[2])); d2 = derive(d1); ev = lambda u, z: sum((p * q for p, q in zip(u[0], z)), zero) + u[1]; stack = [(arb(1), pts[j], 0)]
        while stack:
            fr, z, dep = stack.pop(); hh = tau[j] * fr; hb = float(hh.abs_upper()); U = cap._rough_enclosure(B, z, arb(0, hb) / 2 + arb(hb) / 2); z1 = cap.move(B, cap.expo(B, hh), z); zl = [z[i, 0] for i in range(n)]; z1l = [z1[i, 0] for i in range(n)]
            if U is not None:
                s0, s1 = sgn(ev(d1, zl)), sgn(ev(d1, z1l)); x1 = sgn(ev((h[0], off[0]), U)); m1 = sgn(ev(d1, U)); m2 = sgn(ev(d2, U))
                if s0 and s1 and (m1 or (m2 and (s0 == s1 or x1))):
                    if last is not None and last != s0: return None
                    if s0 > 0 and s1 < 0: word += "R" if x1 > 0 else "L"
                    last = s1; continue
            if dep >= maxdepth: return None
            zm = cap.move(B, cap.expo(B, hh / 2), z); stack.append((fr / 2, zm, dep + 1)); stack.append((fr / 2, z, dep + 1))
    return word


C_ = [None]


def _prove(a):
    rec, kap = a; net, Vq, cq, Kq, kq = load(); C_[0] = cq; t = time.time(); fl = FastFlow(net); out = dict(word=rec["word"], k=rec["k"], tau_lorenz=rec["tau_lorenz"], mu_lorenz=rec["mu_lorenz"], success=False)
    orb = Orbit.from_json(rec["orbit"]) if "orbit" in rec else orbit_from_points(fl, np.array(rec["Y"]), kap, -1.0); out["M"] = orb.M
    if any((D == 1).any() for D in orb.patterns): out["reason"] = "a unit exceeds R"; return out
    for prec in (512, 1024):
        flint.ctx.prec = prec; cap = PLCap(net, prec=prec); x = cap.refine(orb); pr = cap.prove(orb, x); out.update({q: pr.get(q) for q in ("Y", "Z", "r", "d")}); out["prec"] = prec
        if pr["success"]: break
    if not pr["success"]: out["reason"] = "contraction not verified"; return out
    it = cap.certify_itinerary(orb, x, pr["r"]); out["itinerary_ok"] = it["ok"]
    if not it["ok"]: out["reason"] = it["reason"]; return out
    w = letters(cap, orb, x, pr["r"], left_inverse(Vq)); m1, m3, mt, T = multipliers3(cap, orb, x, pr["r"], Vq, Kq); can = lambda w: min(w[i:] + w[:i] for i in range(len(w)))
    out.update(minimal_period=it["distinct_switching_points"], n_boxes=int(sum(it["subdivisions"])), period=float(T.mid()), period_str=str(T), mu1=float(m1.mid()), mu1_str=str(m1), mu3=float(m3.mid()), mu3_str=str(m3), mu_transverse=float(mt.mid()), word_proved=None if w is None else can(w), orbit=orb.to_json(),
               n_active=int(sum(any(D[i] == 0 for D in orb.patterns) for i in range(orb.n))), n_always=int(sum(all(D[i] == 0 for D in orb.patterns) for i in range(orb.n))), time=time.time() - t)
    out["success"] = bool(out["minimal_period"] and abs(m1) > 1 and abs(m3) < 1 and mt < 1 and out["word_proved"] == rec["word"]); return out


def prove():
    d = json.load(open(os.path.join(RES, "orbits_L24.json"))); t = time.time(); f = os.path.join(RES, "certified_L24.json")
    out = [o for o in json.load(open(f)) if o["success"]] if os.path.exists(f) and "--force" not in sys.argv else []; done = {o["word"] for o in out}
    with Pool(2) as pool:
        for o in pool.imap(_prove, [(r, d["kap"]) for r in d["orbits"] if "tau" in r and r["word"] not in done], chunksize=1):
            out.append(o); print(o["word"], o["success"], "M", o["M"], o.get("word_proved"), "T %.10f" % o.get("period", 0), "mu1 %.6f mu3 %.2e" % (o.get("mu1", 0), o.get("mu3", 0)), "r %.1e" % (o.get("r") or 0), o.get("prec"), "%.0fs" % o.get("time", 0), o.get("reason", ""), flush=True)
            json.dump(out, open(os.path.join(RES, "certified_L24.json"), "w"))
    print("%d of %d orbits proved, %.0fs" % (sum(o["success"] for o in out), len(out), time.time() - t))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "train": train()
    elif a[0] == "lorenz": lorenz_exponent()
    elif a[0] == "orbits": orbits(int(a[1]) if len(a) > 1 else 7)
    elif a[0] == "prove": prove()
