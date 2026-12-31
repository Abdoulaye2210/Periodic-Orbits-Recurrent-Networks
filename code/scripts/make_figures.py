"""Figures of the paper.   python3 make_figures.py [names]       names: R24 counts mult2 R24c Z3 multZ ensemble trained
In the style of pubstyle.py: every kind of curve has a colour of its own, trajectories in the background and lines of reference are gray, and the
curves have no symbols at the computed values.  Words with thin arrows say on the panels what each curve is, and every figure has a legend below
the panels."""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from config import CASES, DATA, FIG
from pubstyle import (INK, REF, BLUE, ORANGE, GREEN, PURPLE, RED, GRAY, LIGHT, FAINT, PALE, WHITE, DASH, DOT, LINE,
                      panel, tag, label, near, dot, arrow, line, mark, box, legend)
from matplotlib.transforms import ScaledTranslation
import matplotlib.pyplot as plt
from scipy.linalg import expm
from plnet.cap import Orbit
from plnet.fastsim import traj
from plnet.symbolic import curve_model
from make_tables import good, words_R24, J

ENSEMBLE_FIG = ["E24_s6", "E24_s62", "E24_s28", "E24_s17", "E24_s9", "E48_s1"]
os.makedirs(FIG, exist_ok=True)
MAIN = 2.2                                                     # width of the curves that carry the result
LETTER = [BLUE, ORANGE, GREEN]                                   # the letters A, B, C in Figure 1
ABC, LR = dict(zip("ABC", LETTER)), {"L": BLUE, "R": ORANGE}      # letters of the words of Figure 1 and of Figure 8
THRESHOLD = dict(color=RED, lw=1.5, ls=DASH)                      # the exponent lambda_1 of the attractor


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf")); fig.savefig(os.path.join(FIG, name + ".png"), dpi=160); plt.close(fig)


def orbit_points(W, b, orbj, npts=40):
    """points along a proved orbit (floating point evaluation of the exact formula)"""
    o = Orbit.from_json(orbj); n = o.n; z = np.insert(np.array(o.theta), o.kap0, float(o.s0)); pts = []
    for j in range(o.M):
        D = o.patterns[j]; A = np.zeros((n + 1, n + 1)); A[:n, :n] = -np.eye(n) + W * (D == 0)[None, :]; A[:n, n] = W @ D.astype(float) + b
        m = max(2, int(npts * o.taus[j]) + 2); E = expm(A * o.taus[j] / (m - 1)); v = np.append(z, 1.0)
        for i in range(m):
            pts.append(v[:n].copy()); v = E @ v
        z = pts[-1]
    return np.array(pts)


def loops(z, kap):
    """the closed curve z, cut at the points in which it crosses {z_kap = 1} upwards"""
    z = z[:-1]; i = np.flatnonzero((z[:, kap] >= 1) & (np.roll(z[:, kap], 1) < 1)); z = np.roll(z, -i[0], axis=0); i = np.append(i - i[0], len(z)); z = np.vstack([z, z[:1]]); return [z[a:b + 1] for a, b in zip(i[:-1], i[1:])]


def runs(on):
    """slices of consecutive points on which the condition does not change; neighbouring slices share a point"""
    i = np.concatenate([[0], np.flatnonzero(on[1:] != on[:-1]) + 1, [len(on)]]); return [(slice(a, min(b + 1, len(on))), bool(on[a])) for a, b in zip(i[:-1], i[1:])]


def attractor(net, seed, dt=0.01, n=120000, every=4, flip=None):
    z = np.random.default_rng(seed).standard_normal(net.n) * 0.5; _, z = traj(net.W, net.b, z, dt, 150000, 150000); X, _ = traj(net.W, net.b, z, dt, n, every); return X


def components(X, q=2):
    """mean and first q principal components of the points X, with the sign that makes the largest entry positive"""
    m = X.mean(0); V = np.linalg.svd(X[:: max(1, len(X) // 40000)] - m, full_matrices=False)[2][:q]; return m, V * np.sign(V[np.arange(q), np.abs(V).argmax(1)])[:, None]


def columns(ax, values, ms, lam):
    """one column of dots for each entry of the list of lists, in one colour above and in another one below the value lam: the dots of a column
    are moved sideways so that they do not overlap, and the columns are placed with equal gaps; the dots have the size ms, or the largest smaller
    size for which the columns fit; call it after the size of the panel is fixed.  Returns the centres of the columns and, for each column, the
    places of its dots"""
    height = lambda v: ax.transData.transform((0, v))[1]; width = ax.bbox.width
    while True:
        d = 1.06 * ms * ax.figure.dpi / 72; off = []
        for col in values:
            done = []
            for v in sorted(col):
                h = height(v); by = [(a, b) for a, b in done if abs(b - h) < d]; j = 0
                while True:
                    c = ((j + 1) // 2) * (1 if j % 2 else -1) * 0.2 * d; j += 1
                    if all((c - a) ** 2 + (h - b) ** 2 >= d * d for a, b in by): break
                done.append((c, h))
            off.append(np.array([c for c, _ in done]))
        half = [max(np.abs(o).max() if len(o) else 0.0, d) + d / 2 for o in off]; gap = (width - 2 * sum(half)) / (len(off) + 1)
        if gap > 0.6 * d or ms < 3: break
        ms -= 0.1
    x, centres, places = 0.0, [], []; print("size of the dots %.1f" % ms)
    for o, h, col in zip(off, half, values):
        x += gap + h; centres.append(x); places.append(np.column_stack([x + o, sorted(col)]) if len(col) else np.zeros((0, 2))); q = places[-1]; x += h
        for on, c, nm in ((q[:, 1] > lam, PURPLE, "larger exponents"), (q[:, 1] < lam, GREEN, "smaller exponents")):
            if on.any(): ax.plot(q[on, 0], q[on, 1], "o", ms=ms, mfc=c, mec=c, mew=0, zorder=3, gid=nm)
    ax.set_xlim(0, width); return centres, places


def cert(name): return sorted([v for v in J("certified_%s.json" % name).values() if good(v)], key=lambda v: (v["k"], v["period"]))


def section(name):
    d = np.load(os.path.join(DATA, "sec_%s.npz" % name)); kap = int(d["kap"]); return np.delete(d["P"], kap, axis=1), d["P"], kap


def fig_R24(words=("A", "AB", "AABAC")):
    """three proved orbits on the attractor, and the return map in the first principal component of the section points with the last orbit"""
    net = CASES["R24"]["net"](); Y, P, kap = section("R24"); C = cert("R24"); turn, gap = words_R24(C); X = attractor(net, 106)
    if not ((X[1:, kap] > 1) & (X[:-1, kap] <= 1)).any(): X = -X
    m, V = components(X); a = (X - m) @ V.T; fig, axs = plt.subplots(2, 2, figsize=(6.2, 6.0)); axs = axs.ravel(); orb = [[v for v in C if v["word"] == w][0] for w in words]
    print("part of the variance in the two components", round(float(a.var(0).sum() / X.var(0).sum()), 3))
    muY = Y.mean(0); v1 = np.linalg.svd(Y[:20000] - muY, full_matrices=False)[2][0]; s = (Y - muY) @ v1; sd = s.std(); s = s / sd; turn = np.array(turn); arcs, secs = [], []
    for ax, v, l in zip(axs, orb, "abc"):
        z = orbit_points(net.W, net.b, v["orbit"], 80); ax.plot(a[:, 0], a[:, 1], color=FAINT, lw=0.32, rasterized=True, gid="trajectory"); arcs.append([])
        for q in loops(z, kap):
            i = int(np.sum((np.delete(q[0], kap) - muY) @ v1 / sd > turn)); q = (q - m) @ V.T; arcs[-1].append((i, q)); ax.plot(q[:, 0], q[:, 1], color=LETTER[i], lw=2.1 if l == "a" else 2.0 if l == "b" else 1.7, solid_capstyle="butt", zorder=3, gid="letter " + "ABC"[i])
        secs.append((np.array(v["section_points"], float) - m) @ V.T)
        for q in secs[-1]: dot(ax, *q, "section points", ms=5.6)
        ax.set_xlabel(r"$w_1$"); ax.set_ylabel(r"$w_2$"); ax.set_xlim(-2.6, 3.95); ax.set_ylim(-1.05, 1.52); ax.set_yticks([-1, -0.5, 0, 0.5, 1]); panel(ax, "(%s) orbit" % l, v["word"], ABC, r", $k=%d$" % v["k"]); print(v["word"], round(v["period"], 3))
    ax = axs[3]; lo, hi = s.min(), s.max(); d = 0.05 * (hi - lo); u = np.searchsorted(turn, s[:-1])
    for i in range(3):
        o = np.flatnonzero(u == i); ax.plot(s[o], s[o + 1], "o", ms=3.3, mfc=LETTER[i], mec=LETTER[i], mew=0, rasterized=True, zorder=2.5, gid="branch " + "ABC"[i])
    ax.plot([lo - d, hi + d], [lo - d, hi + d], color=GRAY, lw=1.1, zorder=2, gid="diagonal")
    for t in turn: ax.axvline(t, zorder=1, gid="c_1 and c_2", **LINE)
    q = np.array(orb[-1]["u"]); n = np.roll(q, -1); top = hi + 0.21 * (hi - lo)
    for x, y in zip(q, n): ax.plot([x, x, y], [x, y, y], color=PURPLE, lw=1.5, solid_joinstyle="miter", solid_capstyle="projecting", zorder=3, gid="path")
    ax.set_xlim(lo - d, hi + d); ax.set_ylim(lo - d, top); ax.set_xticks([-1, 0, 1, 2]); ax.set_yticks([-1, 0, 1, 2]); ax.set_xlabel(r"$v_j$"); ax.set_ylabel(r"$v_{j+1}$"); panel(ax, "(d) return map")
    legend(fig, [line(c, r"letter $\mathtt{%s}$" % l, lw=2.2) for c, l in zip(LETTER, "ABC")] + [line(FAINT, "trajectory", lw=3.6),
                 mark("o", INK, "section points", ms=5.6, mew=0), mark(">", INK, "direction", ms=6.8, mew=0), line(PURPLE, r"path of $\mathtt{%s}$" % orb[-1]["word"], lw=1.5), line(GRAY, "diagonal", lw=1.1)], 4, columnspacing=1.0, handlelength=1.7)
    z = np.linspace(0, 1, 60)
    for x, y in zip(q, n):                                     # the direction of the path, on its longer parts
        for (x0, y0), (x1, y1) in (((x, x), (x, y)), ((x, y), (y, y))):
            if abs(x1 - x0) + abs(y1 - y0) > 1.2: arrow(axs[3], x0 + z * (x1 - x0), y0 + z * (y1 - y0), 0.5, PURPLE, size=13.5)
    for ax_, A in zip(axs, arcs):                              # one arrowhead on the first loop of each letter
        for i in sorted({i for i, _ in A}): q = [q for j, q in A if j == i][0]; arrow(ax_, q[:, 0], q[:, 1], 0.42, LETTER[i], size=15)
    R24_text(axs, arcs, secs, a, s, turn, q=np.array(orb[-1]["u"]), n=n, lo=lo, hi=hi, d=d, top=top); save(fig, "fig_R24")


def R24_text(axs, arcs, secs, a, s, turn, q, n, lo, hi, d, top):
    """the words on the panels of Figure 1"""
    part = lambda k, i: np.vstack([q for j, q in arcs[k] if j == i]); ax = axs[0]
    label(ax, "trajectory", "trajectory", near(ax, a[:, 0], a[:, 1], (2.45, 0.36)), (2.62, 1.30)); label(ax, r"orbit $\mathtt{A}$", "letter A", near(ax, *part(0, 0).T, (0.75, 0.55)), (-0.30, 0.18)); label(ax, "section\npoint", "section points", secs[0][0], (-1.78, 0.98))
    ax = axs[1]; label(ax, r"letter $\mathtt{A}$", "letter A", near(ax, *part(1, 0).T, (0.85, 0.45)), (-0.28, 0.12)); label(ax, r"letter $\mathtt{B}$", "letter B", near(ax, *part(1, 1).T, (1.95, 0.45)), (2.80, 1.18))
    ax = axs[2]; label(ax, r"$\mathtt{A}$", "letter A", near(ax, *part(2, 0).T, (0.72, 0.34)), (-0.16, 0.66), size=13); label(ax, r"letter $\mathtt{C}$", "letter C", near(ax, *part(2, 2).T, (2.35, 0.55)), (2.86, 1.24)); label(ax, r"$\mathtt{B}$", "letter B", near(ax, *part(2, 1).T, (-0.62, -0.12)), (-0.06, 0.27), size=13)
    ax = axs[3]
    for t, l in zip([(lo + turn[0]) / 2, (turn[0] + turn[1]) / 2, (turn[1] + hi + d) / 2], "ABC"): tag(ax, t, top - 0.38, r"$\mathtt{%s}$" % l, size=13.6, halo=0, color=ABC[l])
    o = np.argsort(s[:-1]); x, y = s[:-1][o], s[1:][o]; label(ax, "return\nmap", "branch A", near(ax, x, y, (-1.00, 1.28)), (-0.18, 1.28)); label(ax, "path", "path", (0.90, float(n.max())), (0.90, 1.33)); tag(ax, turn[0] + 0.20, 2.23, "$c_1$", size=12); tag(ax, turn[1] - 0.20, 2.23, "$c_2$", size=12)


def fig_counts():
    """numbers of proved orbits with k crossings, and the parts of them found by the searches"""
    S = J("searches_R24.json"); C = cert("R24"); fig, axs = plt.subplots(2, 2, figsize=(6.3, 5.6), gridspec_kw=dict(width_ratios=[1.5, 1])); ks = np.arange(1, 16); O = np.array([sum(v["k"] == k for v in C) for k in ks], float)
    CZ = cert("ZN3"); kz = np.arange(1, 9); Oz = np.array([sum(v["k"] == k for v in CZ) for k in kz], float); h = np.log(sum(d * O[d - 1] for d in (1, 3, 5, 15))) / 15; plain = dict(lw=MAIN, solid_capstyle="round")
    for ax, k, y, top, ti in ((axs[0, 0], ks, O, 156, r"(a) proved orbits of $\mathrm{R}_{24}$"), (axs[0, 1], kz, Oz, 44, r"(b) those of $\mathrm{Z}_3$")):
        ax.plot(k, y, color=GREEN, zorder=3, gid="proved orbits", **plain); ax.set_ylim(-0.045 * top, top); ax.set_ylabel("number of orbits"); panel(ax, ti)
    g = lambda key: np.array([S[key]["per_k"].get(str(k), {}).get("orbits", 0) for k in range(1, 14)], float); close, runs = g("close"), np.array([g("random%d" % i) for i in range(1, 6)]); rand = runs.mean(axis=0); models = g("linear")
    print("found by the one-dimensional model", models.sum(), "of", O[:13].sum(), "h", h, "values of e^{hk}/k", np.round(np.exp(h * ks) / ks, 1))
    SZ = J("searches_ZN3.json"); cz = np.array([SZ["close"][str(k)]["orbits"] for k in kz], float); lz = np.array([SZ["learned1"][str(k)]["orbits"] for k in kz], float); part = {}
    for ax, k, T, a, b, c2, n2, ti in ((axs[1, 0], ks[:13], O[:13], close, rand, BLUE, "random segments", r"(c) found by searches, $\mathrm{R}_{24}$"), (axs[1, 1], kz, Oz, cz, lz, PURPLE, "learned map", r"(d) found, $\mathrm{Z}_3$")):
        with np.errstate(invalid="ignore"): pa, pb, lo, hi = [np.where(T > 0, 100 * v / T, np.nan) for v in (a, b, runs.min(axis=0) if n2 == "random segments" else b, runs.max(axis=0) if n2 == "random segments" else b)]                 # no orbit with k = 3 for R24: the curves have a gap
        ax.axhline(100, color=GREEN, lw=1.5, ls=DASH, zorder=1, gid="all the proved orbits"); ax.plot(k, pa, color=ORANGE, zorder=4, gid="close returns", **plain); ax.plot(k, pb, color=c2, zorder=3, gid=n2, **plain)
        if n2 == "random segments": ax.fill_between(k, lo, hi, color=PALE[BLUE], lw=0, zorder=0.5, gid="range of the five runs")
        ax.set_ylim(-6, 121); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("percentage found"); ax.set_xlabel(r"number of crossings $k$"); panel(ax, ti); part[ti[1]] = (k, pa, pb); print(ti, np.round(pa), np.round(pb))
    for ax in axs[:, 0]: ax.set_xlim(0.3, 15.7 if ax is axs[0, 0] else 13.7); ax.set_xticks(ks if ax is axs[0, 0] else ks[:13]); ax.set_xticklabels([str(k) if k % 2 else "" for k in ax.get_xticks()])
    for ax in axs[:, 1]: ax.set_xlim(0.4, 8.6); ax.set_xticks(kz)
    legend(fig, [line(GREEN, "proved orbits", lw=MAIN), line(ORANGE, "close returns", lw=MAIN), line(PURPLE, "learned map", lw=MAIN),
                 line(GREEN, "all the proved orbits", lw=1.5, ls=DASH), line(BLUE, "random segments", lw=MAIN), box(PALE[BLUE], PALE[BLUE], "range of five runs", lw=0)], 3, columnspacing=1.0)
    counts_text(axs, ks, O, kz, Oz, part); save(fig, "fig_counts")


def counts_text(axs, ks, O, kz, Oz, part):
    """the numbers beside the curves, and the words on the panels of Figure 3"""
    ax = axs[0, 0]
    for k, n in zip(ks, O):                                    # above the curve, then below on the right, where it is steep
        if k == 3: continue
        if k <= 8: tag(ax, k, n + 5.0, "%d" % n, size=10.8, va="bottom")
        elif k < 15: tag(ax, k + 0.30, n - 1.5, "%d" % n, size=10.8, ha="left", va="top")
        else: tag(ax, k - 0.42, n, "%d" % n, size=10.8, ha="right")
    label(ax, "no orbit with $k=3$", "proved orbits", (3, 0), (4.6, 50)); ax = axs[0, 1]
    for k, n, (dx, dy), ha, va in zip(kz, Oz, ((0, 1.4), (0, 1.4), (-0.30, 0.6), (0, 1.4), (0.30, 0.6), (0, -1.6), (-0.42, 0.2), (-0.42, 0.8)), ("center", "center", "right", "center", "left", "center", "right", "right"), ("bottom", "bottom", "bottom", "bottom", "bottom", "top", "center", "center")): tag(ax, k + dx, n + dy, "%d" % n, size=10.8, ha=ha, va=va)
    on = lambda c, t: (t, float(np.interp(t, c[0], c[1]))); ax = axs[1, 0]; k, close, rand = part["c"]
    tag(ax, 9.6, 111.0, "all the proved orbits"); label(ax, "no orbit\nwith $k=3$", "all the proved orbits", (3.0, 100.0), (3.4, 62)); label(ax, "close\nreturns", "close returns", on((k[7:], close[7:]), 12.40), (12.15, 66)); label(ax, "random segments", "random segments", on((k[7:], rand[7:]), 12.55), (7.2, 11))
    ax = axs[1, 1]; k, close, learned = part["d"]; label(ax, "learned map", "learned map", (3, learned[2]), (2.95, 9.0)); label(ax, "close\nreturns", "close returns", on((k, close), 6.6), (6.45, 9.5))


def exponents_panels(axs, name, K, ent=None):
    """(a) the exponents of all the orbits, (b) their averages over the fixed points of the k-th iterate, (c) the sums Gamma_k; the dots
    of (a) are drawn by the function that is returned, when the size of the panel is fixed"""
    C = cert(name); A = {r["k"]: r for r in J("averages_%s.json" % name)["rows"]}; T = J("trajectory_%s.json" % name); lam = T["lyap"][0]; ks = list(range(1, K + 1)); chi = {k: sorted(float(np.log(v["mu_abs"][0])) / v["period"] for v in C if v["k"] == k) for k in ks}; plain = dict(lw=MAIN, solid_capstyle="round")
    ax = axs[0]; ax.axhline(lam, zorder=1, gid="lambda_1", **THRESHOLD); y = [c for k in ks for c in chi[k]]; d = max(y) - min(y); ax.set_ylim(min(y) - 0.08 * d, max(y) + 0.08 * d); ax.set_ylabel(r"exponent $\chi$"); ax.set_xticks([])
    ax = axs[1]; eq = [A[k]["equal"] / T["Tbar"] for k in ks]; w = [A[k]["weighted"][0] for k in ks]; ax.axhline(lam, zorder=1, gid="lambda_1", **THRESHOLD)
    if ent: ax.axhline(ent, color=INK, lw=1.5, ls=DOT, zorder=1, gid="entropy rate")
    ax.plot(ks, eq, color=ORANGE, zorder=3, gid="equal weights", **plain); ax.plot(ks, w, color=BLUE, zorder=4, gid="weights 1/|Lambda|", **plain); d = max(eq + w) - min(eq + w); ax.set_ylim(min(eq + w) - 0.23 * d, max(eq + w) + 0.1 * d); ax.set_ylabel("average")
    ax = axs[2]; g = [A[k]["Gamma"] for k in ks]; ax.axhline(1.0, zorder=1, gid="value 1", **LINE); ax.plot(ks, g, color=BLUE, zorder=3, gid="Gamma_k", **plain); ax.set_ylim(-0.05 * max(g), 1.08 * max(g)); ax.set_ylabel(r"$\Gamma_k$")
    for ax in axs[1:3]: ax.set_xlim(0.4, K + 0.6); ax.set_xticks(ks); ax.set_xticklabels([str(k) if (k % 4 == 3 or k == 1 if K > 8 else True) else "" for k in ks])
    for ax in axs[:3]: ax.set_xlabel(r"number of crossings $k$")
    axs[0].xaxis.labelpad = 18

    def symbols(ms):
        c, places = columns(axs[0], [chi[k] for k in ks], ms, lam); axs[0].set_xticks(c); axs[0].set_xticklabels(ks); axs[0].tick_params(axis="x", length=0); axs[0].xaxis.labelpad = 4; return c, places
    return symbols, lam, dict(zip(ks, eq)), dict(zip(ks, w)), dict(zip(ks, g))


def fig_mult2():
    C = cert("R24"); K = max(v["k"] for v in C); T = J("trajectory_R24.json"); O = {k: sum(v["k"] == k for v in C) for k in range(1, K + 1)}; h = np.log(sum(d * O[d] for d in O if K % d == 0)) / K; ent = h / T["Tbar"]
    fig = plt.figure(figsize=(6.7, 6.3)); gs = fig.add_gridspec(3, 2, height_ratios=[1.42, 1.05, 0.90]); axs = [fig.add_subplot(gs[0, :])] + [fig.add_subplot(gs[i, j]) for i in (1, 2) for j in (0, 1)]
    symbols, lam, eq, we, G = exponents_panels(axs, "R24", K, ent); m = np.load(os.path.join(DATA, "measure_R24.npz")); u, w, v = m["u"], m["w"], m["v"]; sc = v.std(); lo, hi = min(u.min(), v.min()) / sc, max(u.max(), v.max()) / sc; e = np.linspace(lo - 1e-9, hi + 1e-9, 21); mid = (e[1:] + e[:-1]) / 2
    H = np.histogram(v / sc, e, density=True)[0]; Hw = np.histogram(u / sc, e, weights=w, density=True)[0]; He = np.histogram(u / sc, e, density=True)[0]; print("bins", len(H), "points of the orbits", len(u), "returns", len(v), "sum of |difference| x width: weights %.3f, equal %.3f" % (np.sum(np.abs(Hw - H)) * (e[1] - e[0]), np.sum(np.abs(He - H)) * (e[1] - e[0])))
    for ax, y, c, nm, t in ((axs[3], Hw, BLUE, "weights 1/|Lambda|", r"(d) density, weights $1/|\Lambda|$"), (axs[4], He, ORANGE, "equal weights", "(e) density, equal weights")):         # the curves join the values in the 20 intervals
        ax.fill_between(mid, 0, H, color=PALE[GRAY], lw=0, zorder=1, gid="trajectory"); ax.plot(mid, H, color=LIGHT, lw=1.5, zorder=2, gid="trajectory"); ax.plot(mid, y, color=c, lw=2.1, solid_capstyle="round", zorder=3, gid=nm)
        ax.set_xlim(lo - 0.12, hi + 0.12); ax.set_ylim(0, 1.10 * max(H.max(), Hw.max(), He.max())); ax.set_xlabel(r"$v$"); ax.set_ylabel("density"); panel(ax, t); ax.set_xticks([-1, 0, 1, 2]); ax.set_yticks([0, 0.5, 1.0])
    panel(axs[0], "(a) exponents of the orbits"); panel(axs[1], "(b) average exponents"); panel(axs[2], r"(c) sums of $1/|\Lambda|$")
    legend(fig, [mark("o", PURPLE, r"exponent $\chi>\lambda_1$", ms=5.4, mew=0), line(BLUE, r"weights $1/|\Lambda|$; $\Gamma_k$", lw=MAIN), line(RED, r"$\lambda_1$", lw=1.5, ls=DASH), line(INK, r"$h/\bar T$", lw=1.5, ls=DOT),
                 mark("o", GREEN, r"exponent $\chi<\lambda_1$", ms=5.4, mew=0), line(ORANGE, "equal weights", lw=MAIN), line(REF, "value $1$", lw=1.1, ls=DASH), box(PALE[GRAY], LIGHT, "trajectory", lw=1.5)], 4, h_pad=0.8, columnspacing=1.0, handlelength=1.7)
    axs[1].set_ylim(0.0300, 0.134); axs[1].set_yticks([0.04, 0.06, 0.08, 0.10, 0.12]); c, places = symbols(5.8); mult2_text(axs, c, places, lam, ent, eq, we, G, mid, H, Hw, He); save(fig, "fig_mult2")


def average_text(axs, c, places, lam, eq, we, G, S):
    """the words on the panels (a) to (c) of Figures 2 and 6; S holds the places of the labels"""
    ax = axs[0]; inch = ax.figure.dpi; k, dx, dy = S["text"]; q = max(places[k - 1], key=lambda p: p[1]); label(ax, "one dot for each orbit", "larger exponents", q, (q[0] + dx * inch, q[1] + dy)); t, x, at, y = S["lam"]; label(ax, t, "lambda_1", (x * inch, lam), (at * inch, y), **(dict(size=13) if len(t) < 14 else {}))
    on = lambda d, t: (t, float(np.interp(t, list(d), list(d.values()))))
    ax = axs[1]; k, at = S["equal"]; label(ax, "equal weights", "equal weights", on(eq, k), at); k, at = S["weights"]; label(ax, r"weights $1/|\Lambda|$", "weights 1/|Lambda|", on(we, k), at); x, at = S["lam b"]; label(ax, r"$\lambda_1$", "lambda_1", (x, lam), at, size=13)
    ax = axs[2]; x, at = S["one"]; label(ax, "value 1", "value 1", (x, 1.0), at); k, at = S["sum"]; label(ax, r"sum $\Gamma_k$", "Gamma_k", on(G, k), at)


def mult2_text(axs, c, places, lam, ent, eq, we, G, mid, H, Hw, He):
    """the words on the panels of Figure 2"""
    average_text(axs, c, places, lam, eq, we, G, {"text": (1, 1.40, -0.0025), "lam": (r"$\lambda_1$", 0.50, 0.20, 0.0468), "equal": (10.5, (10.8, 0.1085)), "weights": (5.05, (10.3, 0.0447)), "lam b": (3.3, (1.6, 0.0435)), "one": (12.6, (12.9, 1.85)), "sum": (5.35, (8.9, 2.25))})
    label(axs[1], r"$h/\bar T$", "entropy rate", (1.4, ent), (2.75, 0.0900)); y = lambda z, t: (t, float(np.interp(t, mid, z)))
    ax = axs[3]; label(ax, "periodic orbits", "weights 1/|Lambda|", y(Hw, -0.17), (0.98, 1.06)); label(ax, "trajectory", "trajectory", (mid[13], H[13]), (1.30, 0.66))
    ax = axs[4]; label(ax, "periodic orbits", "equal weights", y(He, -0.33), (1.06, 1.06)); label(ax, "trajectory", "trajectory", y(H, 1.93), (1.42, 0.68))


def fig_multZ():
    fig = plt.figure(figsize=(6.2, 5.6)); gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1]); axs = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]; symbols, lam, eq, we, G = exponents_panels(axs, "ZN3", 8)
    panel(axs[0], "(a) exponents of the orbits"); panel(axs[1], "(b) average exponents"); panel(axs[2], r"(c) sums of $1/|\Lambda|$")
    legend(fig, [mark("o", PURPLE, r"exponent $\chi>\lambda_1$", ms=6.2, mew=0), line(BLUE, r"weights $1/|\Lambda|$; $\Gamma_k$", lw=MAIN), line(RED, r"$\lambda_1$", lw=1.5, ls=DASH), 
                 mark("o", GREEN, r"exponent $\chi<\lambda_1$", ms=6.2, mew=0), line(ORANGE, "equal weights", lw=MAIN), line(REF, "value $1$", lw=1.1, ls=DASH)], 3)
    c, places = symbols(5.8); multZ_text(axs, c, places, lam, eq, we, G); save(fig, "fig_multZ")


def multZ_text(axs, c, places, lam, eq, we, G):
    """the words on the panels of Figure 6"""
    average_text(axs, c, places, lam, eq, we, G, {"text": (5, 0.55, 0.062), "lam": (r"$\lambda_1$ of the attractor", 0.95, 0.85, 0.082), "equal": (4.1, (6.1, 0.252)), "weights": (4.0, (3.3, 0.049)), "lam b": (1.5, (1.3, 0.088)), "one": (7.6, (7.35, 1.42)), "sum": (3.72, (1.95, 1.56))})


def fig_R24c():
    """the section {z_5 = -1} of R24: the two parts of the curve of the section points, on both sides of its leftmost point"""
    Y, P, kap = section("R24c"); X = Y - Y.mean(0); Vt = np.linalg.svd(X[:20000], full_matrices=False)[2]; v = X @ Vt[0]; w = X @ Vt[1]; sc = v.std(); v, w = v / sc, w / sc; s = curve_model(X, Y)[1]; t = (s - s.min()) / (s.max() - s.min())
    j = np.argmin(v); q = t[j]; first = t < q; print("position of the leftmost point %.3f, points before it %.1f%%" % (q, 100 * first.mean())); fig = plt.figure(figsize=(6.2, 5.5)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15]); axs = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    for part, c, nm in ((~first, GREEN, "second part"), (first, PURPLE, "first part")):
        kw = dict(ms=3.2, mfc=c, mec=c, mew=0, rasterized=True, zorder=3, gid=nm); axs[0].plot(v[part], w[part], "o", **kw)
        for ax, x in ((axs[1], v), (axs[2], t)): ax.plot(x[:-1][part[:-1]], x[1:][part[:-1]], "o", **kw)
    axs[0].set_xlabel(r"first principal component $v$"); axs[0].set_ylabel("second component"); axs[0].margins(0.05); axs[0].set_xlim(-2.20, 2.40); axs[0].set_ylim(-1.12, 0.96); panel(axs[0], "(a) section points"); a, b = v.min(), v.max(); d = 0.05 * (b - a); dot(axs[0], v[j], w[j], "leftmost point", ms=7.4, zorder=6)
    for ax, lo, hi, d, l in ((axs[1], a, b, d, "v"), (axs[2], 0, 1, 0.05, "s")): ax.plot([lo - d, hi + d], [lo - d, hi + d], color=GRAY, lw=1.1, zorder=1, gid="diagonal"); ax.set_xlim(lo - d, hi + d); ax.set_ylim(lo - d, hi + d); ax.set_xlabel(r"$%s_j$" % l); ax.set_ylabel(r"$%s_{j+1}$" % l)
    axs[1].set_xticks([-1, 0, 1, 2]); axs[1].set_yticks([-1, 0, 1, 2]); panel(axs[1], "(b) return map in $v$"); panel(axs[2], "(c) return map in $s$")
    legend(fig, [line(PURPLE, "first part", lw=3.2), line(GREEN, "second part", lw=3.2), mark("o", INK, "leftmost point", ms=7.4, mew=0), line(GRAY, "diagonal", lw=1.1)], 4); R24c_text(axs, v, w, t, first, q); save(fig, "fig_R24c")


def R24c_text(axs, v, w, t, first, q):
    """the words on the panels of Figure 4"""
    one, two = first, ~first; ax = axs[0]; label(ax, "first part", "first part", near(ax, v[one], w[one], (-0.62, -0.13)), (0.02, -0.50)); label(ax, "second part", "second part", near(ax, v[two], w[two], (1.05, 0.10)), (1.55, 0.58)); j = np.argmin(v); label(ax, "leftmost\npoint", "leftmost point", (v[j], w[j]), (-1.84, -0.12))
    ax = axs[1]; a, b = v[:-1], v[1:]; one, two = one[:-1], two[:-1]; label(ax, "first\npart", "first part", near(ax, a[one], b[one], (-0.90, 0.88)), (-1.17, -0.55)); label(ax, "second part", "second part", near(ax, a[two], b[two], (-0.80, 1.15)), (0.72, 1.70)); label(ax, "diagonal", "diagonal", (0.95, 0.95), (1.45, 0.42))
    ax = axs[2]; a, b = t[:-1], t[1:]; label(ax, "first part", "first part", near(ax, a[one], b[one], (0.20, 0.70)), (0.140, 0.93)); label(ax, "second\npart", "second part", near(ax, a[two], b[two], (0.535, 0.71)), (0.665, 0.900)); label(ax, "diagonal", "diagonal", (0.20, 0.20), (0.42, 0.07))


def fig_Z3(choice=((1, 0), (2, 0), (3, 3), (5, 7))):
    """four proved orbits of Z3, given by the number of crossings and the place in the order of the periods"""
    net = CASES["ZN3"]["net"](); X = attractor(net, 7, dt=0.005, n=60000, every=2); C = cert("ZN3"); m, V = components(np.vstack([X, -X])); a = X @ V.T; fig, axs = plt.subplots(2, 2, figsize=(6.2, 5.8), sharex=True, sharey=True); print("part of the variance", round(float((a ** 2).sum() / (X ** 2).sum()), 3)); arcs, secs = [], []
    for ax, (k, i), l in zip(axs.ravel(), choice, "abcd"):
        v = [c for c in C if c["k"] == k][i]; z = orbit_points(net.W, net.b, v["orbit"], 200); o = z @ V.T; ax.plot(a[:, 0], a[:, 1], color=FAINT, lw=0.35, rasterized=True, gid="trajectory"); arcs.append([(on, o[i]) for i, on in runs(z[:, 0] > 1)])
        for on, q in arcs[-1]: ax.plot(q[:, 0], q[:, 1], color=ORANGE if on else BLUE, lw={1: 2.1, 2: 2.0, 3: 1.8, 5: 1.6}[k], solid_capstyle="butt", zorder=3, gid="z_1 > 1" if on else "z_1 < 1")
        secs.append(np.array(v["section_points"], float) @ V.T)     # the points in which z_1 grows through 1
        for q in secs[-1]: dot(ax, *q, "section points", ms=6.2)
        panel(ax, "(%s) $k=%d$" % (l, k)); print(k, round(v["period"], 3)); ax.margins(0.05)
    for ax in axs[1]: ax.set_xlabel(r"$w_1$")
    for ax in axs[:, 0]: ax.set_ylabel(r"$w_2$")
    axs[0, 0].set_ylim(-0.68, 0.80)
    legend(fig, [line(BLUE, r"orbit, $z_1<1$", lw=2.2), line(ORANGE, r"orbit, $z_1>1$", lw=2.2), mark("o", INK, "section points", ms=6.2, mew=0), line(FAINT, "trajectory", lw=3.6), mark(">", INK, "direction", ms=6.8, mew=0)], 3, w_pad=0.9)
    for ax, A in zip(axs.ravel(), arcs):                       # arrowheads near the same places in all the panels
        for on, f in ((True, (2.2, 0.0)), (False, (0.9, 0.36))):
            P = [q for o_, q in A if o_ == on and len(q) > 8]; T = ax.transData.transform; q = min(P, key=lambda q: np.hypot(*(T(q) - T(f)).T).min()); arrow(ax, q[:, 0], q[:, 1], f, ORANGE if on else BLUE, size=15)
    Z3_text(axs.ravel(), arcs, a, secs); save(fig, "fig_Z3")


def Z3_text(axs, arcs, a, secs):
    """the words on the panels of Figure 5"""
    part = lambda k, on: np.vstack([q for o, q in arcs[k] if o == on]); ax = axs[0]
    label(ax, "trajectory", "trajectory", near(ax, a[:, 0], a[:, 1], (-1.15, 0.47)), (0.02, 0.68)); label(ax, "$z_1>1$", "z_1 > 1", near(ax, *part(0, True).T, (2.15, 0.10)), (1.18, 0.0), size=12); label(ax, "$z_1<1$", "z_1 < 1", near(ax, *part(0, False).T, (0.30, -0.22)), (-0.22, -0.50), size=12)
    label(axs[1], "section\npoint", "section points", max(secs[1], key=lambda p: p[1]), (1.40, 0.02)); label(axs[2], "not counted in $k$", "z_1 < 1", near(axs[2], *part(2, False).T, (-1.15, 0.505)), (0.18, 0.69))


def ensemble_sections():
    """section points of the networks of Figure 7 on the sections of the table, in their first two principal components; on one piece, if the
    section set has several pieces.  Stored in data/sections_ensemble.npz (the simulation takes some minutes)"""
    f = os.path.join(DATA, "sections_ensemble.npz")
    if not os.path.exists(f):
        from ensemble import sim, PAR, GAIN, DIR
        from plnet.nets import random_net
        sv = J("ensemble_survey.json"); out = {}
        for nm in ENSEMBLE_FIG:
            v = sv[nm]; n = v["n"]; r = json.load(open(os.path.join(DIR, nm + ".json"))); S = sim(random_net(n, GAIN, v["seed"])); q = (r["unit"] - 1) + (0 if r["s"] == 1 else n); _, _, _, z = S.crossings(v["z"], 100.0, 100.0)
            b = r["bands"]; NM = 6000 * b; cnt, X_, T_, z = S.crossings(z, 0.0, 2 * PAR[n]["tsec"] * b, [q], NM); Y = np.delete(X_[0][:min(int(cnt[q]), NM)], r["unit"] - 1, axis=1)[::b]; m, V = components(Y); out[nm] = ((Y - m) @ V.T).astype(np.float32)
        np.savez_compressed(f, **out)
    return np.load(f)


def fig_ensemble():
    """section points of six random networks"""
    D = ensemble_sections(); fig, axs = plt.subplots(3, 2, figsize=(6.2, 6.0)); Q = {}; KIND = {l: (BLUE, "near a curve") if l in "ab" else (ORANGE, "separate groups") if l == "c" else (PURPLE, "spread over the plane") for l in "abcdef"}
    for ax, nm, l, ms in zip(axs.ravel(), ENSEMBLE_FIG, "abcdef", (3.3, 3.3, 4.8, 2.1, 1.9, 1.9)):
        w = D[nm]; n, seed = nm[1:].split("_s"); w = w[:: 2 if l in "de" else 1]; Q[l] = w; c, nm = KIND[l]; ax.plot(w[:, 0], w[:, 1], "o", ms=ms, mfc=c, mec=c, mew=0, rasterized=True, gid=nm); ax.margins(0.08); ax.locator_params(nbins=5); panel(ax, r"(%s) $n=%s$, seed %s" % (l, n, seed)); print(nm, len(w))
    for ax in axs[2]: ax.set_xlabel(r"$w_1$")
    for ax in axs[:, 0]: ax.set_ylabel(r"$w_2$")
    legend(fig, [mark("o", c, t, ms=6.8, mew=0) for c, t in ((BLUE, "near a curve"), (ORANGE, "in separate groups"), (PURPLE, "spread over the plane"))], 3, w_pad=0.9); ensemble_text(axs.ravel(), Q); save(fig, "fig_ensemble")


def ensemble_text(axs, Q):
    """the words on the panels of Figure 7"""
    on = lambda ax, l, p: near(ax, Q[l][:, 0], Q[l][:, 1], p); ax = axs[0]; label(ax, "near a\ncurve", "near a curve", on(ax, "a", (0.52, 0.010)), (0.16, -0.075)); ax = axs[1]; label(ax, "one of\nthree pieces", "near a curve", on(ax, "b", (-0.19, -0.035)), (0.02, -0.030))
    ax = axs[2]; label(ax, "separate\ngroups", "separate groups", [on(ax, "c", p) for p in ((-24.0, 1.0), (-3.0, 10.7), (19.5, 0.0))], (-3.0, -1.0))
    for ax in axs[3:]: lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.17 * (hi - lo)); tag(ax, np.mean(ax.get_xlim()), hi + 0.065 * (hi - lo), "spread over the plane", halo=0)


def fig_trained(word="LLRLR"):
    """an orbit of the Lorenz system and the orbit of L24 with the same word, and the differences of the periods for all the words"""
    from trained import load, rk4
    net, Vq, cq, Kq, kq = load(); V, K = np.array(Vq, float), np.array(Kq, float); c, k = np.array(cq, float), np.array(kq, float); G = lambda x: -x + K @ np.maximum(V @ x + c, 0) + k

    def path(step, x, h, n, skip=0):
        out = []
        for i in range(n):
            x = step(x, h)
            if i >= skip: out.append(x)
        return np.array(out)

    def rk(x, h): a = G(x); b = G(x + h / 2 * a); d = G(x + h / 2 * b); e = G(x + h * d); return x + h / 6 * (a + 2 * b + 2 * d + e)
    XN = path(rk, np.array([0.1, 0.2, 0.1]), 0.004, 30000, 4000); C = J("certified_L24.json"); L = {r["word"]: r for r in J("orbits_L24.json")["orbits"]}; O = [o for o in C if o["word"] == word][0]
    ON = ((orbit_points(net.W, net.b, O["orbit"], 600) + 1) * 2.0 - c) @ np.linalg.pinv(V).T; y = np.array(L[word]["points_lorenz"][0]); XL = path(rk4, y + np.array([0.01, 0, 0]), 0.004, 30000, 4000); OL = np.vstack([y, path(rk4, y, L[word]["tau_lorenz"] / 4000, 4000)]); print("closing error of the Lorenz orbit", np.abs(OL[-1] - OL[0]).max())
    fig = plt.figure(figsize=(6.6, 6.2)); gs = fig.add_gridspec(2, 2, height_ratios=[1.08, 1]); axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]; lim = [(min(A[:, i].min() for A in (XN, XL)), max(A[:, i].max() for A in (XN, XL))) for i in (0, 2)]; arcs = []
    for ax, X, o, t in ((axs[0], XL, OL, "(a) Lorenz,"), (axs[1], XN, ON, r"(b) network $\mathrm{L}_{24}$,")):
        ax.plot(X[:, 0], X[:, 2], color=FAINT, lw=0.35, rasterized=True, gid="trajectory"); arcs.append([(on, o[i][:, [0, 2]]) for i, on in runs(o[:, 0] > 0)])
        for on, q in arcs[-1]: ax.plot(q[:, 0], q[:, 1], color=ORANGE if on else BLUE, lw=1.8, solid_capstyle="butt", zorder=3, gid="letter R" if on else "letter L")
        ax.set_xlabel(r"$x_1$"); ax.set_ylabel(r"$x_3$"); ax.set_xlim(lim[0][0] - 0.15, lim[0][1] + 0.15); ax.set_ylim(lim[1][0] - 0.15, lim[1][1] + 0.70); panel(ax, t, word, LR)
    ax = axs[2]; C = sorted(C, key=lambda o: (len(o["word"]), o["word"].count("R"), o["word"])); y = [100 * (o["period"] / o["tau_lorenz"] - 1) for o in C]; x = range(len(C)); ax.axhline(0, color=INK, lw=1.1, zorder=1, gid="equal periods"); y = np.array(y); more = np.array([np.sign(o["word"].count("R") - o["word"].count("L")) for o in C])
    ax.vlines(x, -1.35, 1.62, color="#E8E8E8", lw=0.7, zorder=0.5, gid="grid")                 # one line for each word
    for i, c, nm in ((-1, BLUE, "more letters L"), (1, ORANGE, "more letters R"), (0, GREEN, "as many L as R")): ax.plot(np.array(x)[more == i], y[more == i], "o", ms=6.4, mfc=c, mec=c, mew=0, zorder=3, gid=nm)
    for i in x[1:]:                                                # lines between the words of different length
        if len(C[i]["word"]) != len(C[i - 1]["word"]): ax.axvline(i - 0.5, color=GRAY, lw=1, zorder=0, gid="groups")
    ax.set_xticks([]); ax.words = [o["word"] for o in C]; words_below(ax, ax.words); ax.set_xlim(-0.8, len(C) - 0.2); ax.set_ylim(-1.35, 2.05); ax.set_yticks([-1, -0.5, 0, 0.5, 1, 1.5]); ax.set_ylabel("difference (%)"); panel(ax, "(c) difference of the periods")
    legend(fig, [line(BLUE, r"letter $\mathtt{L}$", lw=2.1), line(ORANGE, r"letter $\mathtt{R}$", lw=2.1), line(FAINT, "trajectory", lw=3.6), mark(">", INK, "direction", ms=6.8, mew=0),
                 mark("o", BLUE, r"more letters $\mathtt{L}$", mew=0), mark("o", ORANGE, r"more letters $\mathtt{R}$", mew=0), mark("o", GREEN, r"as many $\mathtt{L}$ as $\mathtt{R}$", mew=0)], 4, h_pad=0.8, columnspacing=1.0)
    trained_text(axs, arcs, XL, XN, C, y); save(fig, "fig_trained")


def words_below(ax, words, size=10.4, pad=4.5):
    """the words below a panel, read upwards, each letter in its own colour; the letters of cmtt10 have the same width, 0.525 of the size"""
    step = 0.525 * size; T = ax.get_xaxis_transform()
    for x, w in enumerate(words):
        for i, c in enumerate(w):
            ax.text(x, 0, c, transform=T + ScaledTranslation(0.305 * size / 72, -(pad + (len(w) - i) * step) / 72, ax.figure.dpi_scale_trans), rotation=90, rotation_mode="anchor", ha="left", va="baseline", family="cmtt10", fontsize=size, color=LR[c], gid="word", clip_on=False)


def trained_text(axs, arcs, XL, XN, C, y):
    """the words on the panels of Figure 8"""
    for ax, A, X in zip(axs, arcs, (XL, XN)):
        part = lambda on: np.vstack([q for o, q in A if o == on]); label(ax, r"letter $\mathtt{L}$", "letter L", near(ax, *part(False).T, (-1.08, 1.30)), (-0.72, 2.12)); label(ax, r"letter $\mathtt{R}$", "letter R", near(ax, *part(True).T, (0.98, 1.18)), (0.12, 1.62)); label(ax, "trajectory", "trajectory", near(ax, X[:, 0], X[:, 2], (1.25, 1.90)), (0.78, 2.52))
        for on, f, c in ((False, (-1.28, -0.10), BLUE), (True, (1.10, -0.10), ORANGE)):
            P = [q for o, q in A if o == on and len(q) > 8]; T = ax.transData.transform; q = min(P, key=lambda q: np.hypot(*(T(q) - T(f)).T).min()); arrow(ax, q[:, 0], q[:, 1], f, c, size=15)
    ax = axs[2]; n = np.array([len(o["word"]) for o in C])
    for m in sorted(set(n)): i = np.flatnonzero(n == m); tag(ax, i.mean(), 1.83, "%d letters" % m if m > 4 else "%d" % m, halo=0)
    tag(ax, 29.3, 1.40, "longer period than in Lorenz"); tag(ax, 33.4, -1.12, "shorter period")


if __name__ == "__main__":
    allf = dict(R24=fig_R24, counts=fig_counts, mult2=fig_mult2, R24c=fig_R24c, Z3=fig_Z3, multZ=fig_multZ, ensemble=fig_ensemble, trained=fig_trained)
    for nm in (sys.argv[1:] or list(allf)): allf[nm](); print(nm, "done", flush=True)
