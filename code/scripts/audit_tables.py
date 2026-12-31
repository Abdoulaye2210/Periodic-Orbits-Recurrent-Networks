"""Audit of the numbers printed in the tables: python3 audit_tables.py        (a few minutes on two cores, not part of the proofs)

All the proved periodic orbits of the paper are followed again in floating point arithmetic by a small simulator written from the equations
of the text, and the tables of the paper are computed from the result and compared with the printed ones (in tables/printed_tables.tex,
or in the text of the paper if tex/paper2.tex exists).  In every region the network is an
affine system: the solution is the Taylor series of the matrix exponential, a switching time is a zero of a polynomial, and the multipliers are
the eigenvalues of the derivative of the flow over one period.  The program shares no code with the proofs and with the simulator of the archive.
From results/ it takes only the points in which the orbits cross the section (for the Lorenz system an approximate point and period), and it
checks that the arc from each point ends in the next one.  The random networks are made again from their seeds.

  R24               Tables 2 to 5 (without the distances of the distributions and the trajectory) and the list of 381 orbits
  Z3                Table 8
  random networks   Table 9: number of proved orbits, switching events, units that leave saturation
  L24, Lorenz       Table 10 and its continuation"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json, re, sys, time
from multiprocessing import Pool
import numpy as np
from scipy.integrate import solve_ivp
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); load = lambda *p: json.load(open(os.path.join(ROOT, *p)))
TEX = open(next(f for f in (os.path.join(ROOT, "tex", "paper2.tex"), os.path.join(ROOT, "tables", "printed_tables.tex")) if os.path.exists(f))).read(); CHECKED = [0, 0]                         # entries compared, disagreements
K = 24; X, W = np.polynomial.legendre.leggauss(5); X, W = (1 + X) / 2, W / 2


# ------------------------------------------------------------------------------------------------ the simulator
def expo(H, t):
    """exp(tH) by its Taylor series"""
    S = T = np.eye(len(H))
    for k in range(1, K): T = T @ H * (t / k); S = S + T
    return S


class Network:
    """z' = -z + W sat(z) + b with G = W, g = b, or x' = -x + K max(Vx + c, 0) + k with G = K, g = k, L = V, l = c"""
    def __init__(s, G, g, L=None, l=None): s.sat = L is None; s.n = len(g); s.G, s.g = G, g; s.L = np.eye(s.n) if s.sat else L; s.l = np.zeros(s.n) if s.sat else l

    def field(s, x): y = s.L @ x + s.l; return s.G @ (np.clip(y, -1, 1) if s.sat else np.maximum(y, 0)) + s.g - x

    def region(s, D):
        """H with (x,1)' = H (x,1); D is 0 for an active unit and 1 or -1 for a saturated one (second form: 1 active, 0 not active)"""
        on = D == (0 if s.sat else 1); H = np.zeros((s.n + 1, s.n + 1)); H[:-1, :-1] = (s.G * on) @ s.L - np.eye(s.n); H[:-1, -1] = s.G @ (on * s.l + (D if s.sat else 0)) + s.g; return H

    def arc(s, z, i0, th0, h=0.01, obs=None, path=None):
        """from z on the plane y_i0 = th0 to the next crossing of this plane in the same direction: time, end point, derivative of the flow, number
        of switching events, units that were active, integrals of the functions obs(x)"""
        n = s.n; up = (s.L @ s.field(z))[i0] > 0; x = np.append(z, 1.0); y = s.L @ z + s.l; D = np.where(np.abs(y) > 1, np.sign(y), 0).astype(int) if s.sat else (y > 0).astype(int)
        D[i0] = (int(up) if th0 == 1 else int(up) - 1) if s.sat else int(up); M = np.eye(n + 1); t, events, used, I = 0.0, 0, np.zeros(len(y), bool), 0.0
        while t < 500:
            H = s.region(D); E = expo(H, h); used |= D == (0 if s.sat else 1); Q = None if obs is None else np.array([expo(H, h * c) for c in X])
            while True:                                                       # steps of length h until a unit has left its interval
                x1 = E @ x; y = s.L @ x1[:n] + s.l
                out, th = (np.where(D == 0, np.abs(y) > 1, D * y < 1), np.where(D == 0, np.sign(y), D)) if s.sat else ((y > 0) != (D == 1), np.zeros(len(y)))
                if out.any(): break
                if obs is not None: I = I + h * (W @ obs(Q @ x))
                x = x1; M = E @ M; t += h
                if path is not None: path.append(x[:n])
            d = [x]                                                           # Taylor coefficients of the solution
            for k in range(1, K): d.append(H @ d[-1] / k)
            d = np.array(d); first = None
            for i in np.flatnonzero(out):                                     # first zero of y_i - th_i
                p = d[:, :n] @ s.L[i]; p[0] += s.l[i] - th[i]; p = p[::-1]; sg = np.sign(y[i] - th[i]); lo, hi = 0.0, h
                while hi - lo > 1e-16:
                    m = (lo + hi) / 2; v = 0.0
                    if m in (lo, hi): break
                    for a in p: v = v * m + a
                    lo, hi = (lo, m) if v * sg > 0 else (m, hi)
                if first is None or hi < first[0]: first = hi, i, sg
            q, i, sg = first; pw = np.arange(K)
            if obs is not None: I = I + q * (W @ obs((q * X)[:, None] ** pw @ d))
            x = q ** pw @ d; M = expo(H, q) @ M; t += q; events += 1; D = D.copy(); D[i] = (int(th[i]) if D[i] == 0 else 0) if s.sat else 1 - D[i]
            if path is not None: path.append(x[:n])
            if i == i0 and th[i] == (th0 if s.sat else 0) and (sg > 0) == up: return t, x[:n], M[:n, :n], events, used, I
        raise RuntimeError("no return to the section")


def follow(net, points, i0, th0, **kw):
    """the arcs that start in the given section points; with one point, arcs until the orbit closes"""
    T, M, events, used, I, gap, z = 0.0, np.eye(net.n), 0, False, 0.0, 0.0, points[0]; k = 0
    while True:
        t, x, A, e, u, J = net.arc(z, i0, th0, **kw); T += t; M = A @ M; events += e; used = used | u; I = I + J; k += 1
        if len(points) > 1 or k == 1 and np.abs(x - points[0]).max() < 1e-4: z = points[k % len(points)]; gap = max(gap, np.abs(x - z).max()); done = k == len(points)
        else: z = x; done = np.abs(x - points[0]).max() < 1e-4; gap = np.abs(x - points[0]).max() if done else 0.0
        if done: break
    w = np.linalg.eigvals(M); w = np.delete(w, np.argmin(np.abs(w - 1))); w = w[np.argsort(-np.abs(w))]; return dict(T=T, M=events, k=k, mu=w[0].real, one=abs(w[0].imag) == 0, unstable=int(np.sum(np.abs(w) > 1)), used=int(used.sum()), gap=gap, I=I)


def random_network(n, seed):
    J = np.random.default_rng(seed).standard_normal((n, n)) / np.sqrt(n); np.fill_diagonal(J, 0); return Network(np.round(6 * J, 3), np.zeros(n))


def maxima(P):
    z = P[:, 2]; j = np.flatnonzero((z >= np.roll(z, 1)) & (z > np.roll(z, -1))); return "".join("R" if P[i, 0] > 0 else "L" for i in j)


def lorenz(x, T):
    """periodic orbit of the system (5.4) near x: Newton's method with the variational equation"""
    f = lambda t, y: [10 * (y[1] - y[0]), 3 * y[0] - y[1] - 10 * y[0] * y[2], 10 * y[0] * y[1] - 8 / 3 * y[2] - 20 / 3]; x = np.array(x, float); p = x.copy(); n = np.array(f(0, x))
    def rhs(t, w): y = w[:3]; return np.concatenate([f(t, y), (np.array([[-10, 10, 0], [3 - 10 * y[2], -1, -10 * y[0]], [10 * y[1], 10 * y[0], -8 / 3]]) @ w[3:].reshape(3, 3)).ravel()])
    for _ in range(12):
        y = solve_ivp(rhs, (0, T), np.concatenate([x, np.eye(3).ravel()]), method="DOP853", rtol=1e-13, atol=1e-14).y[:, -1]; M = y[3:].reshape(3, 3); y = y[:3]
        d = np.linalg.solve(np.block([[M - np.eye(3), np.array(f(0, y))[:, None]], [n[None, :], np.zeros((1, 1))]]), np.append(x - y, -n @ (x - p))); x = x + d[:3]; T += d[3]
        if np.abs(d).max() < 1e-12: break
    w = np.linalg.eigvals(M); return T, float(w[np.argmax(np.abs(w))].real), maxima(solve_ivp(f, (0, T), x, method="DOP853", rtol=1e-11, atol=1e-11, max_step=0.003).y.T[:-1])


R24, Z3 = random_network(24, 6), Network(np.array([[5 / 4, -16 / 5, -16 / 5], [-16 / 5, 11 / 10, -22 / 5], [-16 / 5, 22 / 5, 1]]), np.zeros(3))
observables = lambda x: np.column_stack([x[:, 15], x[:, 15] ** 2, x[:, 4] * x[:, 15], x[:, 2] ** 2])               # z_16, z_16^2, z_5 z_16, z_3^2


def job(a):
    kind, v = a; o = v["orbit"]
    if kind == "R24": return follow(R24, np.array(v["section_points"]), 15, 1, obs=observables)
    if kind == "Z3": return follow(Z3, np.array(v["section_points"]), 0, 1)
    if kind == "L24":
        q = lambda M: np.array([[float(x) for x in r] for r in M]); d = load("data", "net_L24.json"); net = Network(q(d["K"]), np.array(d["k"], float), q(d["V"]), np.array(d["c"], float))
        z = np.insert(np.array([float.fromhex(h) for h in o["theta_hex"]]), o["kap0"], float(o["s0"])); path = []; r = follow(net, [np.linalg.pinv(net.L) @ (2 * (z + 1) - net.l)], o["kap0"], 0, h=0.004, path=path)
        g = [g for g in load("results", "orbits_L24.json")["orbits"] if g["word"] == v["word"]][0]; return r | dict(word=maxima(np.array(path)), lorenz=lorenz(g["points_lorenz"][0], g["tau_lorenz"]))
    return follow(random_network(*kind), np.array(v["section_points"]), o["kap0"], o["s0"])


# ------------------------------------------------------------------------------------------------ comparison with the printed tables
def rows(label, n):
    """rows with n columns of the table with this label"""
    i = TEX.index(r"\label{%s}" % label); s = TEX[i:TEX.index(r"\end{table}", i)]; s = re.sub(r"\\(midrule|toprule|bottomrule|cmidrule\S*|addlinespace(\[[^\]]*\])?)", "", s); return [c for c in ([x.strip().strip("$").strip() for x in r.split("&")] for r in s.split(r"\\")) if len(c) == n]


def number(c):
    s, i, f, e = re.fullmatch(r"([+-]?)(\d+)(?:\.(\d+))?(?:\\cdot10\^\{(-?\d+)\})?", c.replace("$", "")).groups(); e = int(e or 0); return float(s + i + "." + (f or "0")) * 10.0 ** e, 10.0 ** (e - len(f or ""))


def expect(name, ok):
    CHECKED[0] += 1
    if not ok: CHECKED[1] += 1; print("DISAGREES:", name)


def agree(name, cell, x): v, u = number(cell); expect("%s: printed %s, computed %.12g" % (name, cell, x), abs(v - x) <= 0.501 * u)


def span(name, cell, xs):
    c = cell.replace("$", "").split("--"); [agree(name, a, x) for a, x in zip(c, (min(xs), max(xs)))]; expect(name + ", one value only", len(c) == 2 or min(xs) == max(xs) or number(c[0])[1] < 1)


def fixed_points(R, k):
    """orbits whose number of crossings divides k: number of points, period, log|Lambda|, integrals, weight 1/|Lambda|"""
    q = [(r["k"], k // r["k"], r) for r in R if k % r["k"] == 0]; return [(n, m * r["T"], m * np.log(abs(r["mu"])), m * np.asarray(r["I"]), abs(r["mu"]) ** -float(m)) for n, m, r in q]


def expansion(R, N):
    """product of 1 - t_p over the orbits, truncated at the length N, and its derivatives: Q_N, mean return time, averages"""
    c, dT, dA = np.zeros(N + 1), np.zeros(N + 1), np.zeros((N + 1, 5)); c[0] = 1
    for r in R:
        n = r["k"]; t = 1 / abs(r["mu"]); A = np.append(np.log(abs(r["mu"])), r["I"])
        if n <= N: a, b, d = c[:N + 1 - n].copy(), dT[:N + 1 - n].copy(), dA[:N + 1 - n].copy(); c[n:] -= t * a; dT[n:] -= t * (b + r["T"] * a); dA[n:] -= t * (d + a[:, None] * A)
    return c.sum(), dT.sum() / (np.arange(N + 1) @ c), dA.sum(0) / dT.sum()


def table_R24(R, C):
    for r in rows("tab:R-census", 6):
        if r[0].isdigit() and int(r[2]): q = [a for a in R if a["k"] == int(r[0])]; expect("Table 2, orbits", len(q) == int(r[2])); span("Table 2, M, k = " + r[0], r[3], [a["M"] for a in q]); span("Table 2, mu_1, k = " + r[0], r[4], [abs(a["mu"]) for a in q])
    k, O, N, h = zip(*[r[i:i + 4] for i in (0, 4) for r in rows("tab:entropy", 8) if r[i].isdigit()]); expect("Table 3, number of rows", len(k) == 15)
    for i in range(15): n = sum(f[0] for f in fixed_points(R, i + 1)); expect("Table 3, k = %d" % (i + 1), [int(k[i]), int(O[i]), int(N[i])] == [i + 1, sum(r["k"] == i + 1 for r in R), n]); agree("Table 3, growth rate", h[i], np.log(n) / (i + 1))
    Tbar = float(re.match(r"[\d.]+", rows("tab:exponents", 6)[1][5]).group())
    for r in rows("tab:sums", 7):
        if r[0].isdigit(): F = fixed_points(R, int(r[0])); n = sum(f[0] for f in F); expect("Table 4, N", int(r[1]) == n); agree("Table 4, sum", r[2], sum(f[0] * f[4] for f in F)); agree("Table 4, weighted average", r[3], sum(f[0] * f[4] * f[2] for f in F) / sum(f[0] * f[4] * f[1] for f in F)); agree("Table 4, equal weights", r[4], sum(f[0] * f[2] for f in F) / n / int(r[0]) / Tbar)
    for r in rows("tab:cycles", 8):
        if r[0].isdigit(): z, T, A = expansion(R, int(r[0])); [agree("Table 5, N = " + r[0], c, x) for c, x in zip(r[1:], [z, T, *A])]
        elif r[0].startswith("weights"): F = fixed_points(R, 15); w = [f[0] * f[4] for f in F]; T = sum(a * f[1] for a, f in zip(w, F)); [agree("Table 5, weights", c, x) for c, x in zip(r[2:], [T / sum(w) / 15, sum(a * f[2] for a, f in zip(w, F)) / T, *(sum(a * f[3] for a, f in zip(w, F)) / T)])]
    L = re.findall(r"(\d+) & \$\\mathtt\{((?:[ABC]|\^\{\d+\})+)\}\$ & (\d+) & \$([\d.]+)\$ & \$(-?[\d.]+)\$", TEX); expect("list of the orbits, length", sorted(int(a[0]) for a in L) == list(range(1, 382))); S = sorted(R, key=lambda r: (r["k"], r["T"]))
    for no, word, M, T, mu in L:
        r = S[int(no) - 1]; w = "".join(a * int(p or 1) for a, p in re.findall(r"([ABC])(?:\^\{(\d+)\})?", word)); expect("list, number %s: length of the word, sign, M" % no, len(w) == r["k"] and int(M) == r["M"] and (r["mu"] > 0) == ((w.count("A") + w.count("C")) % 2 == 0)); agree("list, T, number " + no, T, r["T"]); agree("list, mu_1, number " + no, mu, r["mu"])


def table_Z3(R, C):
    for r in rows("tab:Z-census", 8):
        if r[0].isdigit(): q = [a for a in R if a["k"] == int(r[0])]; expect("Table 8, orbits", len(q) == int(r[5])); span("Table 8, M, k = " + r[0], r[6], [a["M"] for a in q]); span("Table 8, mu_1, k = " + r[0], r[7], [abs(a["mu"]) for a in q])


def table_L24(R, C):
    L = {a[0]: a[1:] for a in re.findall(r"\$\\mathtt\{([LR]+)\}\$ & (\d+) & \$([\d.]+)\$ & \$([\d.]+)\$ & \$([+-][\d.]+)\$ & \$([\d.]+)\$ & \$([\d.]+)\$", TEX)}; expect("Table 10, number of words", len(L) == 39 == len(R))
    for r, c in zip(R, C):
        w = c["word"]; T, mu, wl = r["lorenz"]
        if w not in L: expect("Table 10, the word %s is missing" % w, False); continue
        M, a = L[w][0], L[w][1:]; expect("Table 10, words and M, " + w, all(len(x) == len(w) and x in w + w for x in (r["word"], wl)) and int(M) == r["M"]); [agree("Table 10, " + w, x, y) for x, y in zip(a, (r["T"], T, 100 * (r["T"] / T - 1), r["mu"], mu))]


def table_ensemble(R, C):
    for r in rows("tab:ensemble", 12):
        if r[0].isdigit():
            q = [a for a, (kind, _) in zip(R, C) if kind == (int(r[0]), int(r[1]))]; expect("Table 9, orbits", len(q) == int(r[9])); expect("Table 9, unstable", all(a["unstable"] >= 1 for a in q))
            if q: span("Table 9, M, n = %s, seed %s" % (r[0], r[1]), r[10], [a["M"] for a in q]); span("Table 9, active units", r[11], [a["used"] for a in q])


if __name__ == "__main__":
    t0 = time.time(); survey = load("results", "ensemble_survey.json"); E = [((v["n"], v["seed"]), o) for k, v in survey.items() if v["chaotic"] for o in load("results", "networks", k + "_orbits.json") if o["success"] and o["minimal_period"] and o["hyperbolic"]]
    with Pool() as pool:
        for what, J, f in (("Z3, Table 8", [("Z3", v) for v in load("results", "certified_ZN3.json").values()], table_Z3), ("L24 and the Lorenz system, Table 10 and its continuation", [("L24", v) for v in load("results", "certified_L24.json")], table_L24),
                           ("random networks, Table 9", E, table_ensemble), ("R24, Tables 2 to 5 and the list of the orbits", [("R24", v) for v in load("results", "certified_R24.json").values()], table_R24)):
            R = pool.map(job, J, chunksize=2); expect("the arcs fit together", max(r["gap"] for r in R) < 1e-6); expect("one real unstable multiplier", f is table_ensemble or all(r["one"] and r["unstable"] == 1 for r in R))
            f(R, J if f is table_ensemble else [v for _, v in J]); print("%s: %d orbits, largest gap between arcs %.0e; %d entries compared so far, %d disagreements, %.0f s" % (what, len(R), max(r["gap"] for r in R), *CHECKED, time.time() - t0), flush=True)
    sys.exit(1 if CHECKED[1] else 0)
