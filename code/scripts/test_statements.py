"""Numerical tests of the statements and formulas of Sections 2 to 5 on examples:   python3 test_statements.py [name of a test ...]

These tests are not part of the proofs.  They compare each formula with a second computation that does not use it, so that a
wrong sign, index or constant would show.  The numbers of the results are those of the paper.  One line is printed for each
test, with the largest deviation; the exit code is 0 if and only if all tests succeed (a few minutes on one core)."""
import os, sys, json, itertools, math
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from config import RES, CASES
from plnet.nets import random_net
from plnet.cap import PLCap, Orbit, q2arb
from plnet.plsim import FastFlow
from plnet.symbolic import IntervalMap
import flint
from flint import arb, acb, arb_mat

G = (1 + 5 ** 0.5) / 2; FAIL = []; J = lambda f: json.load(open(os.path.join(RES, f)))


def expect(what, ok, more=""):
    print("%-100s %s  %s" % (what, "ok" if ok else "FAILED", more), flush=True); FAIL.extend([] if ok else [what])


def nets():
    from trained import load
    return {"R24": CASES["R24"]["net"](), "Z3": CASES["ZN3"]["net"](), "L24": load()[0], "48 units": random_net(48, 6.0, 1)}


def examples():
    """an orbit of each network with its itinerary and numerical solution"""
    pick = lambda C, k: next(v for v in C if v.get("k") == k); out = []
    out.append(("R24", 512, Orbit.from_json(pick(J("certified_R24.json").values(), 4)["orbit"]))); out.append(("Z3", 512, Orbit.from_json(pick(J("certified_ZN3.json").values(), 3)["orbit"])))
    out.append(("L24", 512, Orbit.from_json(next(v for v in J("certified_L24.json") if v["word"] == "LLR")["orbit"]))); return out


def full_flow(net, D, t):
    """exponential of the augmented matrix of size n + 1, eq. (2.3), without the reduction to the active units"""
    n = net.n; A = arb_mat(n + 1, n + 1)
    for i in range(n):
        c = q2arb(net.bq[i])
        for l in range(n):
            w = q2arb(net.Wq[i][l])
            if D[l] == 0: A[i, l] = w
            else: c = c + w * int(D[l])
        A[i, i] = A[i, i] - 1; A[i, n] = c
    return (A * t).exp()


mid = lambda v: float(v.mid()); up = lambda v: float(v.abs_upper())


# ---------------------------------------------------------------- Section 2: flow, return map, multipliers
def flow_formulas(N):
    rng = np.random.default_rng(1); flint.ctx.prec = 256
    for name, net in N.items():
        cap = PLCap(net, prec=256); worst = 0.0
        for _ in range(6):
            D = rng.choice([-1, 0, 1], net.n).astype(np.int8) if name != "L24" else rng.choice([-1, 0], net.n).astype(np.int8); t = arb(float(rng.uniform(0.05, 2))); z = arb_mat(net.n, 1, [arb(float(x)) for x in rng.normal(0, 2, net.n)]); B = cap.block(D)
            a = cap.move(B, cap.expo(B, t), z); E = full_flow(net, D, t); b = E * arb_mat(net.n + 1, 1, [z[i, 0] for i in range(net.n)] + [arb(1)]); worst = max(worst, max(up(a[i, 0] - b[i, 0]) for i in range(net.n)))
        expect("(2.3) and Section 3.1: flow with the active units only, against the full exponential, %s" % name, worst < 1e-50, "%.1e" % worst)


def follow(cap, orb, z, tau, steps=7):
    """the point z_M of the solution that starts at z and follows the itinerary; the durations are found by Newton's method"""
    for j in range(orb.M):
        B = cap.block(orb.patterns[j]); i, s = orb.events[j]; t = tau[j]
        for _ in range(steps):
            w = cap.move(B, cap.expo(B, t, lambda X: X.mid()), z, lambda X: X.mid()); t = arb((t - (w[i, 0] - s) / cap.field(B, w)[i, 0]).mid())
        z = cap.move(B, cap.expo(B, t, lambda X: X.mid()), z, lambda X: X.mid())
    return z


def return_map(N):
    """Lemma 2.2, Proposition 2.4 and Lemma 3.2(b): the derivative of the return map by differences, by the monodromy matrix and by
    the matrix S that remains after the durations have been eliminated"""
    for name, prec, orb in examples():
        net = N[name]; cap = PLCap(net, prec=prec); x = cap.refine(orb); M, n, q = orb.M, orb.n, orb.n - 1; tau = x[:M]; k = orb.kap0; h = arb(2) ** (-150); start = lambda th: arb_mat(n, 1, [arb(orb.s0) if i == k else th[i - (i > k)] for i in range(n)]); th = x[M:]
        FD = arb_mat(q, q)
        for c in range(q):
            P = [follow(cap, orb, start([v + s * h if a == c else v for a, v in enumerate(th)]), tau) for s in (1, -1)]
            for r, i in enumerate(orb.free): FD[r, c] = ((P[0][i, 0] - P[1][i, 0]) / (2 * h)).mid()
        Mono = arb_mat(n, n, [arb(int(a == b)) for a in range(n) for b in range(n)])
        for j in range(M): E = full_flow(net, orb.patterns[j], tau[j]); Mono = arb_mat(n, n, [E[a, b] for a in range(n) for b in range(n)]) * Mono
        f = cap.field(cap.block(orb.patterns[0]), start(th)); PM = arb_mat(q, q, [Mono[i, l] - Mono[k, l] * f[i, 0] / f[k, 0] for i in orb.free for l in orb.free])
        D = cap.evaluate(orb, tau, th)[1]; S = arb_mat(q, q, [D["N"][r, c] - D["k"][r] * D["H"][M - 1, c] / D["g"][M - 1] for r in range(q) for c in range(q)])
        size = max(abs(mid(v)) for v in FD.entries()); e1 = max(abs(mid(a - b)) for a, b in zip(FD.entries(), PM.entries())) / size; e2 = max(abs(mid(S[r, c] + (r == c) - FD[r, c])) for r in range(q) for c in range(q)) / size
        expect("Proposition 2.4: derivative of the return map and the monodromy matrix, %s, M = %d" % (name, M), e1 < 1e-40, "%.1e" % e1); expect("Lemma 3.2(b): S = DP^k - I, %s" % name, e2 < 1e-40, "%.1e" % e2)
        fz = arb_mat(n, 1, [f[i, 0] for i in range(n)]); w = Mono * fz; e = max(abs(mid(w[i, 0] - fz[i, 0])) for i in range(n)); T = sum(tau, arb(0)); sat = [i for i in range(n) if all(P[i] != 0 for P in orb.patterns)]; act = [i for i in range(n) if i not in sat]
        ev = lambda A, m, mu: (arb_mat(m, m, [mu * int(a == b) - A[a, b] for a in range(m) for b in range(m)])).det(); MA = arb_mat(len(act), len(act), [Mono[a, b] for a in act for b in act]); d = []
        for mu in (arb(0.3), arb(-1.7), arb(2.9)):
            a = ev(Mono, n, mu); b = ev(PM, q, mu) * (mu - 1); c = ev(MA, len(act), mu) * (mu - (-T).exp()) ** len(sat); d += [abs(mid((a - b) / a)), abs(mid((a - c) / a))]
        expect("Proposition 2.4: M f = f, characteristic polynomials of M, of DP^k and of the active block, %s" % name, e < 1e-40 and max(d) < 1e-30, "%.1e %.1e, %d of %d units stay saturated" % (e, max(d), len(sat), n))


def norms():
    """the norms in the proof of Lemma 2.3"""
    rng = np.random.default_rng(3); bad = 0
    for _ in range(200):
        d = rng.integers(1, 5); Q = rng.normal(size=(d, d)); r = rng.uniform(0.2, 0.95); A = Q @ (np.diag(rng.uniform(-r, r, d)) + np.triu(rng.normal(size=(d, d)), 1)) @ np.linalg.inv(Q); a0 = (1 + r) / 2; star = lambda v: series(A, v, a0)
        for v in rng.normal(size=(3, d)): bad += star(A @ v) > a0 * star(v) * (1 + 1e-9)
    b = np.linspace(1.001, 50, 1000); a = (1 + b) / 2; w = (b - 1) / 4
    expect("Lemma 2.3: |A xi|_* <= a_0 |xi|_* for the adapted norm; b - omega = a + omega = (3b+1)/4 > 1", bad == 0 and np.allclose(b - w, (3 * b + 1) / 4) and np.allclose(a + w, (3 * b + 1) / 4))


def series(A, v, a0):
    s = 0.0; f = 1.0; v = np.array(v, float)
    for i in range(4000):
        t = f * np.linalg.norm(v); s += t; v = A @ v; f /= a0
        if t < 1e-14 * s: break
    return s


def relu(N):
    """Proposition 2.5 with the trained network and Proposition 2.6"""
    from trained import load
    net, Vq, cq, Kq, kq = load(); V, K = (np.array([[float(x) for x in r] for r in Q]) for Q in (Vq, Kq)); c, k = (np.array([float(x) for x in q]) for q in (cq, kq)); W = V @ K; b = c + V @ k; R = 4.0; n = net.n
    fx = lambda x: -x + K @ np.maximum(V @ x + c, 0) + k; fz = lambda z: -z + W @ np.maximum(z, 0) + b; fy = lambda y: -y + net.W @ np.clip(y, -1, 1) + net.b
    e0 = max(np.abs(net.W - W).max(), np.abs(net.b - (W @ np.ones(n) - 1 + 2 / R * b)).max()); rng = np.random.default_rng(4); Zr = R - rng.exponential(2.0, (500, n)); Xr = rng.normal(size=(500, 3)) * [0.8, 0.9, 0.8]
    e1 = max(np.abs(2 / R * fz(z) - fy(2 / R * z - 1)).max() for z in Zr); e2 = max(np.abs(V @ fx(x) - fz(c + V @ x)).max() for x in Xr); expect("Propositions 2.5 and 2.6(a): the vector fields at 500 random points with all z_i < R", e0 < 1e-12 and e1 < 1e-11 and e2 < 1e-11, "%.1e %.1e" % (e1, e2))
    x0 = np.array([0.3, 0.5, 0.1]); T1 = 2.0; kw = dict(method="DOP853", rtol=1e-12, atol=1e-13, max_step=2e-3); X = solve_ivp(lambda t, x: fx(x), (0, T1), x0, **kw).y[:, -1]; Z = solve_ivp(lambda t, z: fz(z), (0, T1), c + V @ x0, **kw); Y = solve_ivp(lambda t, y: fy(y), (0, T1), 2 / R * (c + V @ x0) - 1, **kw).y[:, -1]
    e1 = np.abs(2 / R * Z.y[:, -1] - 1 - Y).max(); e2 = np.abs(c + V @ X - Z.y[:, -1]).max(); expect("Propositions 2.5 and 2.6(a): the three forms of the trained network have the same solutions", Z.y.max() < R and e1 < 1e-7 and e2 < 1e-7, "%.1e %.1e, largest coordinate %.2f < 4" % (e1, e2, Z.y.max()))
    rng = np.random.default_rng(5); worst = 0.0
    for _ in range(50):
        n, q, M = rng.integers(4, 9), rng.integers(1, 4), rng.integers(2, 7); V, K = rng.normal(size=(n, q)), rng.normal(size=(q, n)); A, B = np.eye(n), np.eye(q); T = 0.0
        for j in range(M):
            E = np.diag(rng.integers(0, 2, n).astype(float)); t = rng.uniform(0.1, 0.6); T += t; A = expm(t * (-np.eye(n) + V @ K @ E)) @ A; B = expm(t * (-np.eye(q) + K @ E @ V)) @ B
        for mu in rng.uniform(-3, 3, 3): u = np.linalg.det(mu * np.eye(n) - A); v = np.linalg.det(mu * np.eye(q) - B) * (mu - math.exp(-T)) ** (n - q); worst = max(worst, abs(u - v) / (1 + abs(u)))
    expect("Proposition 2.6(b): characteristic polynomials for 50 random networks of low rank", worst < 1e-6, "%.1e" % worst)


# ---------------------------------------------------------------- Section 3: derivative of the shooting map, bounds, zeros of polynomials
def structure(N):
    """Lemma 3.2(a) and the matrix DF: differences at a point that is not a zero of F, so that the remainders omega do not vanish"""
    rng = np.random.default_rng(7)
    for name, prec, orb in examples():
        prec = 384; flint.ctx.prec = prec; cap = PLCap(N[name], prec=prec); M, n = orb.M, orb.n; x = [arb(v + 1e-4 * float(e)) for v, e in zip(orb.taus + orb.theta, rng.normal(size=M + n - 1))]; h = arb(2) ** (-110); F, D, pts = cap.evaluate(orb, x[:M], x[M:]); X = cap.full(D); d = len(x); miss = tight = 0; worst = 0.0; om = 0.0; Dz = {}
        for l in range(d):
            f = []; p = []
            for s in (1, -1): y = [v + s * h if a == l else v for a, v in enumerate(x)]; a_, _, b_ = cap.evaluate(orb, y[:M], y[M:], jac=False); f.append(a_); p.append(b_)
            for r in range(d): v = (f[0][r] - f[1][r]) / (2 * h); miss += not bool(abs(v - X[r, l].mid()) < arb(X[r, l].rad()) + arb(1e-25)); worst = max(worst, float(X[r, l].rad())); tight += float(X[r, l].rad()) < 1e-40
            if l < M: Dz[l] = [arb_mat(n, 1, [((p[0][j][i, 0] - p[1][j][i, 0]) / (2 * h)).mid() for i in range(n)]) for j in range(M + 1)]
        expect("(3.1), Lemma 3.2: enclosure of DF contains the differences, %s, %d unknowns" % (name, d), miss == 0, "%d entries outside; %d entries have a radius below 1e-40, the largest one is %.1e" % (miss, tight, worst))
        B = [cap.block(P) for P in orb.patterns]; e = 0.0
        for l in range(M):
            w = arb_mat(n, 1)
            for j in range(l, M):
                if j > l:
                    i, s = orb.events[j - 1]; sg = 1 if orb.patterns[j - 1][i] == 0 else -1; u = w + arb_mat(n, 1, [(pts[j][i, 0] - s) * sg * cap.Wq[a][i] for a in range(n)]); E = full_flow(N[name], orb.patterns[j], x[j]); w = arb_mat(n, n, [E[a, b] for a in range(n) for b in range(n)]) * u
                g = cap.field(B[j], pts[j + 1]); e = max(e, max(abs(mid(Dz[l][j + 1][a, 0] - g[a, 0] - w[a, 0])) for a in range(n))); om = max(om, max(abs(mid(v)) for v in w.entries()))
        expect("Lemma 3.2(a): the recursion of the remainders, %s" % name, e < 1e-25 and om > 1e-6, "error %.1e, largest remainder %.1e" % (e, om))


def defect(N):
    """Theorem 3.1: the bound Z of the program against the largest norm of I - A DF over all matrices DF in the enclosure, computed with
    full matrices, and against the norms at points of the ball"""
    rng = np.random.default_rng(9)
    for name, prec, orb in examples():
        cap = PLCap(N[name], prec=prec); x = cap.refine(orb); M, n = orb.M, orb.n; d = M + n - 1; q = n - 1; F, D, _ = cap.evaluate(orb, x[:M], x[M:]); A = cap.inverse(D); unit = lambda a, b: arb(int(a == b)); a, b = cap.apply(A, arb_mat(M, d, [unit(r, c) for r in range(M) for c in range(d)]), arb_mat(q, d, [unit(M + r, c) for r in range(q) for c in range(d)]))
        Af = arb_mat(d, d, a.entries() + b.entries()); Fv = Af * arb_mat(d, 1, F); Y = max(up(v) for v in Fv.entries()); u, v = cap.apply(A, arb_mat(M, 1, F[:M]), arb_mat(q, 1, F[M:])); ok = all(bool(p.overlaps(r)) for p, r in zip(Fv.entries(), u.entries() + v.entries())); ratio = []; Aa = arb_mat(d, d, [abs(t) for t in Af.entries()])
        for r in (1e-30, 1e-60, 1e-90):
            ball = arb(0, r); DX = cap.evaluate(orb, [v + ball for v in x[:M]], [v + ball for v in x[M:]])[1]; Z = cap._defect(A, DX); X = cap.full(DX); E = Af * arb_mat(d, d, [arb(t.mid()) for t in X.entries()]); Q = Aa * arb_mat(d, d, [arb(t.rad()) for t in X.entries()]); big = max(sum(up(E[i, l] - int(i == l)) + up(Q[i, l]) for l in range(d)) for i in range(d)); pt = 0.0
            for _ in range(3):
                y = [v + arb(float(e)) * arb(r) for v, e in zip(x, rng.choice([-1, 1], d) * rng.uniform(0.9, 1, d))]; E = Af * cap.full(cap.evaluate(orb, y[:M], y[M:])[1]); pt = max(pt, max(sum(up(E[i, l] - int(i == l)) for l in range(d)) for i in range(d)))
            ok = ok and max(big, pt) <= Z * (1 + 1e-9); ratio.append((big / Z, pt / Z))
        expect("Theorem 3.1: the bound Z against the norms of I - A DF, %s" % name, ok, "largest norm in the enclosure / Z and norm at points of the ball / Z for r = 1e-30, 1e-60, 1e-90: " + ", ".join("%.3f %.1e" % t for t in ratio))


def polynomials(N):
    """Lemmas 3.5 and 3.6 as used by the program, for random polynomials with known zeros and small errors of the coefficients"""
    rng = np.random.default_rng(11); cap = PLCap(N["Z3"], prec=256); flint.ctx.prec = 256; done = tried = 0; wrong = 0
    for _ in range(300):
        m, q = rng.integers(3, 9), rng.integers(1, 4); q = min(q, m - 1); z = [1.0] if rng.random() < 0.5 else [float(rng.uniform(1.2, 40) * rng.choice([-1, 1]))]
        while len(z) < q: z.append(float(rng.uniform(0.6, 30) * rng.choice([-1, 1])))
        small = [];
        while len(small) < m - q:
            if m - q - len(small) >= 2 and rng.random() < 0.4: w = rng.uniform(1e-6, 0.02) * np.exp(1j * rng.uniform(0.1, 3)); small += [w, np.conj(w)]
            else: small.append(complex(rng.uniform(-0.02, 0.02)))
        zeros = [complex(t) for t in z] + small; c = [acb(1)]
        for w in zeros: c = [(c[i - 1] if i else acb(0)) - acb(w.real, w.imag) * (c[i] if i < len(c) else acb(0)) for i in range(len(c) + 1)]
        c = [t.real + arb(0, 1e-40) for t in c]; approx = sorted(np.roots([mid(t) for t in c[::-1]]), key=lambda t: -abs(t)); tried += 1; encl, rho, a, b = cap._split(c, [acb(t.mid()) for t in c], approx, q)
        if a and b: done += 1; wrong += not (sum(abs(w) < rho for w in zeros) == m - q and all(sum(bool(e.contains(acb(w.real, w.imag))) for w in zeros) == 1 for e in encl))
    expect("Lemmas 3.5 and 3.6: zeros in the enclosures and in the disk, %d random polynomials" % tried, wrong == 0 and done > 0.6 * tried, "%d decided, %d wrong" % (done, wrong))
    wrong = done = 0
    for _ in range(2000):                                       # Lemma 3.5 with rectangles of any size
        m = rng.integers(2, 6); zeros = rng.normal(0, 2, (m, 2)) @ [1, 1j]; lam0 = zeros[0] + rng.normal(0, 0.05) + 1j * rng.normal(0, 0.05); w = rng.uniform(0.05, 0.6); L = acb(arb(lam0.real, w), arb(lam0.imag, w)); l0 = acb(lam0.real, lam0.imag); c = [acb(1)]
        for t in zeros: c = [(c[i - 1] if i else acb(0)) - acb(t.real, t.imag) * (c[i] if i < len(c) else acb(0)) for i in range(len(c) + 1)]
        g = acb(0); p = acb(0); v = acb(0)
        for ci in c[::-1]: g = g * L + p; p = p * L + ci; v = v * l0 + ci
        if g.contains(0): continue
        if L.contains(l0 - v / g): done += 1; wrong += sum(bool(L.contains(acb(t.real, t.imag))) for t in zeros) != 1
    expect("Lemma 3.5: exactly one zero in the rectangle, larger rectangles", wrong == 0 and done > 100, "%d cases, %d wrong" % (done, wrong))


def rank_three(N):
    """Lemma 3.8: the multipliers of three orbits of the trained network and the derivative of the return map of the network with 24 units"""
    net = N["L24"]; fl = FastFlow(net); worst = 0.0
    for w in ("LR", "LLR", "LLRLR"):
        v = next(o for o in J("certified_L24.json") if o["word"] == w); orb = Orbit.from_json(v["orbit"]); n = net.n; A = np.eye(n)
        for D, t in zip(orb.patterns, orb.taus): A = expm(t * (-np.eye(n) + net.W * (D == 0)[None, :])) @ A
        z = np.insert(np.array(orb.theta), orb.kap0, orb.s0); f = fl.field(z, orb.patterns[0]); k = orb.kap0; P = np.delete(np.delete(A - np.outer(f, A[k]) / f[k], k, 0), k, 1); e = np.linalg.eigvals(P); e = e[np.argsort(-abs(e))]; T = sum(orb.taus)
        worst = max(worst, abs(e[0].real / v["mu1"] - 1), abs(e[1:22] - math.exp(-T)).max() if abs(v["mu3"]) < math.exp(-T) else 1); s, dl = v["mu1"] + v["mu3"], v["mu1"] * v["mu3"]; worst = max(worst, abs(v["mu1"] ** 2 - s * v["mu1"] + dl))
    expect("Lemma 3.8: multipliers of three orbits of the trained network", worst < 1e-6, "%.1e" % worst)


# ---------------------------------------------------------------- Sections 4 and 5: words, cycles and laps
def sign_changes(f, lo, hi, k, n=4000001):
    """number of solutions of f^k(x) = x: changes of sign on a grid inside the interval, and the two ends of the interval"""
    e = 1e-9 * np.pi * (hi - lo); x = np.concatenate([np.linspace(lo + e, hi - e, n), [lo, hi]]); y = x.copy()
    for _ in range(k): y = f(y)
    s = np.sign(y - x)[:-2]; return int(np.sum(s[1:] * s[:-1] < 0)) + int(np.sum(np.abs(y - x)[-2:] < 1e-13))


def words():
    maps = {"x -> 3.95 x (1 - x)": (lambda x: 3.95 * x * (1 - x), 0.0, 1.0), "x -> 3.7 x (1 - x)": (lambda x: 3.7 * x * (1 - x), 0.0, 1.0), "x -> 3.8 x^3 - 2.8 x": (lambda x: 3.8 * x ** 3 - 2.8 * x, -1.0, 1.0), "x -> 0.95 (8 x^4 - 8 x^2 + 1) + 0.02 x": (lambda x: 0.95 * (8 * x ** 4 - 8 * x ** 2 + 1) + 0.02 * x, -1.0, 1.0)}
    rng = np.random.default_rng(13)
    for name, (f, lo, hi) in maps.items():
        m = IntervalMap(f, lo, hi); K = 7; cy = m.cycles(K); own = [sum(d * len(cy[d]) for d in range(1, k + 1) if k % d == 0) for k in range(1, K + 1)]; ref = [sign_changes(f, lo, hi, k) for k in range(1, K + 1)]
        expect("Section 4.4: points of period dividing k = 1,...,7, words against sign changes of f^k(x) - x, " + name, own == ref, "%s %s" % (own, "" if own == ref else ref)); bad = 0; res = 0.0
        for d in range(1, K + 1):
            for w, p in cy[d]: res = max(res, np.abs(f(p) - np.roll(p, -1)).max())
        for _ in range(300):                                    # Lemma 4.1(a) and (c)
            w = "".join(rng.choice(list(m.letters), rng.integers(1, 6)))
            def chi(x):
                for a in w[::-1]: x = float(m.inverse(a, x))
                return x
            u, v = lo, hi; seq = [(u, v)]
            for _ in range(60): u, v = chi(chi(u)), chi(chi(v)); seq.append((u, v))
            a, b = np.array(seq).T; bad += np.any(np.diff(a) < -1e-12) or np.any(np.diff(b) > 1e-12) or np.any(a > b + 1e-12)
            if b[-1] - a[-1] < 1e-9: bad += abs(chi(a[-1]) - a[-1]) > 1e-7
        expect("Lemma 4.1: monotone sequences and their common limit for 300 words; the points satisfy the equations of the cycles", bad == 0 and res < 1e-6, "%.1e" % res)


def golden():
    """Lemma 5.1: maps with one turning point"""
    F = lambda s: (lambda x: s * np.minimum(x, 1 - x)); bad = []; top = 0.0; bound = lambda k: 2 * sum(2 * G ** i for i in range(k + 1)); core = lambda w: "AA" not in w
    form = lambda w: (lambda u: core(u[len(u) - len(u.lstrip("A")):]))(w[1:] if w[0] == "B" else w) or core(w)
    for r in np.concatenate([np.linspace(2.2, 3.82, 25), [3.8284]]):
        m = IntervalMap(lambda x, r=r: r * x * (1 - x), 0.0, 1.0, ngrid=100001); L = m.cylinders(14); has3 = any(w for w, p in m.cycles(3)[3]); bad += [r] if has3 or any(len(L[k]) > bound(k) for k in L) or not all(form(w) for w, a, b in L[10]) else []; top = max(top, len(L[14]) ** (1 / 14))
    expect("Lemma 5.1: 26 quadratic maps without a cycle of length three: form of the words and number of laps", not bad, "largest l_14^(1/14) = %.3f" % top)
    ok = True; ratio = []
    for s in (1.2, 1.4, 1.55, 1.6, 1.61, 1.625, 1.65, 1.8, 2.0):
        m = IntervalMap(F(s), 0.0, 1.0, ngrid=200001); three = len(m.cycles(3)[3]) > 0; ok = ok and three == (s * s >= s + 1); L = m.cylinders(15); ratio.append(math.log(len(L[15]) / len(L[13])) / 2 - math.log(s))
    expect("Section 5.3: the tent map with slope s has a cycle of length three if and only if s^2 >= s + 1", ok, "growth of the laps minus log s between %.3f and %.3f" % (min(ratio), max(ratio)))


if __name__ == "__main__":
    T = [flow_formulas, return_map, relu, structure, defect, polynomials, rank_three, norms, words, golden]; N = nets()
    for t in T:
        if len(sys.argv) < 2 or t.__name__ in sys.argv[1:]: t(*([] if t in (norms, words, golden) else [N]))
    print("%d test(s) failed" % len(FAIL)); sys.exit(1 if FAIL else 0)
