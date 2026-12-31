"""Audit of the figures: python3 audit_figures.py [names]        (about three minutes on two cores, not part of the proofs)

make_figures.py draws the figures once more, and this program reads every curve and point back from the finished drawings and compares them with
values that it computes itself: the periodic orbits, their periods and multipliers, trajectories, section
points and principal components come from the small simulator of audit_tables.py, which is written from the equations of the text and shares no code
with the proofs.  Principal components depend a little on the trajectory from which they are computed; for the orbits of Figures 1 and 5 the program
therefore looks for the plane of the drawing near its own principal plane, gives the angle between the two, and compares the orbits in this plane.
The numbers of orbits found by the searches (Figure 3) are compared with the stored results and with the printed tables; the searches are not run
again.  The objects of a drawing have names, and what is compared is the object with the name "letter A" and the loops of the own orbit with this
letter.  Then the program checks that the legend shows each object in its colour, line style and symbol, that the letters of the words have the
colours of their curves, that the arrow of every text ends at the object that the text names, and that the texts without an arrow stand where their
statement is true (read_figures.py).
Of the archive the program takes the starting points of the orbits, and for the random networks a point of the attractor."""
import os, re, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import audit_tables as AT
from matplotlib.colors import to_hex
from read_figures import CHECKED, areas, at, check_heads, check_legend, check_texts, curves, expect, extent, heading, heads, letters, one, points
load = AT.load
NAMES = ["R24", "mult2", "counts", "R24c", "Z3", "multZ", "ensemble", "trained"]


def far(A, B, size, q=1.0): return float(np.quantile(cKDTree(np.asarray(B) / size).query(np.asarray(A) / size)[0], q))


def signs(own, drawn, size):
    """principal components are defined up to their signs: the signs that fit best"""
    return min(((far(own * [a, b], drawn, size, 0.5) + far(drawn, own * [a, b], size, 0.5), a, b) for a in (1, -1) for b in (1, -1)))[1:]


def split(Q, P, size, step=2e-3):
    """the curve Q with more points on its chords, so that the chords of its image P in the panel are not longer than the step"""
    n = np.maximum(np.ceil(np.hypot(*(np.diff(P, axis=0) / size).T) / step), 1).astype(int); i = np.repeat(np.arange(len(n)), n); t = np.concatenate([np.arange(m) / m for m in n])[:, None]; return np.vstack([Q[i] + t * (Q[i + 1] - Q[i]), Q[-1:]])


def inner(P, size, cut=0.01):
    """the points of a curve whose distance to its ends, along the curve, is larger than the cut"""
    L = np.concatenate([[0], np.cumsum(np.hypot(*(np.diff(P, axis=0) / size).T))]); return P[(L > cut) & (L < L[-1] - cut)]


def foot(P, C, size, near=6):
    """nearest points on the polygons C: for each point of P the number of the segment, the position on it and the distance, as part of the panel"""
    S, E = np.vstack([c[:-1] for c in C]) / size, np.vstack([c[1:] for c in C]) / size; P = np.asarray(P) / size; k = cKDTree((S + E) / 2).query(P, k=near)[1]; d = (E - S)[k]
    t = np.clip(((P[:, None] - S[k]) * d).sum(2) / np.maximum((d ** 2).sum(2), 1e-300), 0, 1); e = np.sqrt(((P[:, None] - S[k] - t[..., None] * d) ** 2).sum(2)); i, j = np.arange(len(P)), e.argmin(1); return k[i, j], t[i, j], e[i, j]


def projection(pairs, V, b, size, rounds=12):
    """The panels show the orbits in two linear functions of the state.  From the own principal axes V and the shift b this looks for the
    smallest change of the axes after which the own curves lie on the drawn ones: least squares for the distances, measured along the normals.
    pairs: (own curves in the full space, drawn curves) for each orbit.  Returns the axes, the shift, the largest distance and the largest angle
    in degrees between the axes found and the own ones"""
    A, b = V.copy(), np.array(b, float); n = len(A); pairs = [([split(q, q @ A + b, size) for q in own], [split(c, c, size) for c in drawn]) for own, drawn in pairs]
    for r in range(rounds):
        R, y = [], []
        for own, drawn in pairs:
            P = [q @ A + b for q in own]; D = np.vstack(drawn); k, t, _ = foot(D, P, size); t = t[:, None]; S, E = np.vstack([p[:-1] for p in P])[k], np.vstack([p[1:] for p in P])[k]; X, Y = np.vstack([q[:-1] for q in own])[k], np.vstack([q[1:] for q in own])[k]
            g = np.column_stack([(S - E)[:, 1] / size[1], (E - S)[:, 0] / size[0]]); g /= np.maximum(np.hypot(*g.T), 1e-300)[:, None]; g = g / size          # normals in the scaled panel
            x = X + t * (Y - X); R.append(np.column_stack([g[:, :1] * x, g[:, 1:] * x, g])); y.append(((D - S - t * (E - S)) * g).sum(1))
        z = np.linalg.lstsq(np.vstack(R), np.concatenate(y), rcond=1e-7)[0]; A = A + z[:2 * n].reshape(2, n).T; b = b + z[2 * n:]
    e = max(max(foot(np.vstack(drawn), [q @ A + b for q in own], size)[2].max(), foot(np.vstack([q @ A + b for q in own]), drawn, size)[2].max()) for own, drawn in pairs)
    return A, b, e, max(np.degrees(np.arccos(min(1.0, abs(A[:, j] @ V[:, j]) / np.linalg.norm(A[:, j]) / np.linalg.norm(V[:, j])))) for j in (0, 1))


def by_colour(own, drawn, A, b, size):
    """the same distance for the curves of each colour; the points close to the ends of the curves, where the colour changes, are left out"""
    P = {z: [split(q, q @ A + b, size) @ A + b for q in own[z]] for z in own}; D = {z: [split(c, c, size) for c in drawn[z]] for z in own}
    return max(max(foot(np.vstack([inner(c, size) for c in a]), b_, size)[2].max() for a, b_ in ((D[z], P[z]), (P[z], D[z]))) for z in own)


# ------------------------------------------------------------------------------------------------ own orbits and trajectories
def orbit(a):
    """own periodic orbit: number of crossings, period, unstable multiplier, for some of them the loops between the crossings"""
    kind, v, loops = a; pts = np.array(v["section_points"]); net, i0, th0 = (AT.R24, 15, 1) if kind == "R24" else (AT.Z3, 0, 1); r = AT.follow(net, pts, i0, th0); out = dict(k=r["k"], T=r["T"], mu=r["mu"], gap=r["gap"], pts=pts)
    if loops:
        out["loops"] = []
        for p in pts: path = [p]; net.arc(p, i0, th0, h=0.004, path=path); out["loops"].append(np.array(path))
    return out


def run(a):
    """own trajectory from z: section points on {y_i0 = th0}, path at equal times, exponents of the linearized flow for each block of returns"""
    kind, z, i0, th0, n, keep, h = a; net = AT.R24 if kind == "R24" else AT.Z3 if kind == "Z3" else AT.random_network(*kind); P, path, T, G = [], [], [], []; w = np.random.default_rng(1).normal(size=net.n)
    for j in range(n):
        q = [] if j < keep else None; t, z, M = net.arc(z, i0, th0, h=h, path=q)[:3]; P.append(z.copy()); T.append(t); w = M @ w; g = np.linalg.norm(w); w /= g; G.append(np.log(g))
        if q is not None: path.append(np.array(q))
    return np.array(P), path, np.array(T), np.array(G)


def components(X, q=2): m = X.mean(0); return m, np.linalg.svd(X[:: max(1, len(X) // 30000)] - m, full_matrices=False)[2][:q].T


def exponents(o): return np.log(abs(o["mu"])) / o["T"]


def sums(O, K, Tbar):
    """Gamma_k and the averages with the weights 1/|Lambda| and with equal weights"""
    G, W, E = [], [], []
    for k in range(1, K + 1):
        q = [(o["k"], k // o["k"], o) for o in O if k % o["k"] == 0]; w = np.array([n * abs(o["mu"]) ** -float(m) for n, m, o in q]); L = np.array([m * np.log(abs(o["mu"])) for _, m, o in q]); T = np.array([m * o["T"] for _, m, o in q]); n = np.array([n for n, _, _ in q]); G.append(w.sum()); W.append(w @ L / (w @ T)); E.append(n @ L / n.sum() / k / Tbar)
    return np.array(G), np.array(W), np.array(E)


# ------------------------------------------------------------------------------------------------ the checks
def check_R24(fig):
    X = np.vstack([p for r in RUN["R24"] for p in r[1]]); m, V = components(X); Y = np.vstack([np.delete(r[0], 15, 1) for r in RUN["R24"]]); my, vy = components(Y, 1); v = (Y - my) @ vy[:, 0]; sd = v.std(); ax = fig.axes[3]; B = {l: one(ax, "branch " + l).P for l in "ABC"}; g = np.vstack(list(B.values()))
    s1 = 1 if v.max() > -v.min() else -1; scal = lambda Z: (np.delete(np.atleast_2d(Z), 15, 1) - my) @ vy[:, 0] * s1 / sd; pairs = np.vstack([np.column_stack([scal(r[0])[:-1], scal(r[0])[1:]]) for r in RUN["R24"]]); expect("Figure 1 (d): own pairs lie on the drawn return map", far(pairs, g, extent(ax)) < 0.02 and far(g[::13], pairs, extent(ax)) < 0.03, "%d own pairs, distance %.4f" % (len(pairs), far(pairs, g, extent(ax))))
    top = lambda a, b, sg: (lambda q, x: x[np.argmax(sg * np.polyval(q, x))])(np.polyfit(*pairs[(pairs[:, 0] > a) & (pairs[:, 0] < b)].T, 6), np.linspace(a, b, 20001)); own = [top(0.0, 0.8, -1), top(1.4, 2.02, 1)]; t = sorted(c.x[0] for c in curves(ax, "c_1 and c_2") if c.x[0] == c.x[1]); expect("Figure 1 (d): turning points", len(t) == 2 and np.abs(np.subtract(own, t)).max() < 0.03, "own %.3f, %.3f, drawn %.3f, %.3f" % (*own, *t)); O = {}
    letter = lambda u: "ABC"[int(np.sum(u > np.array(t)))]; expect("Figure 1 (d): the branches A, B, C are separated by the turning points", B["A"][:, 0].max() <= t[0] + 1e-9 and t[0] <= B["B"][:, 0].min() + 1e-9 and B["B"][:, 0].max() <= t[1] + 1e-9 and t[1] <= B["C"][:, 0].min() + 1e-9); d = one(ax, "diagonal"); expect("Figure 1 (d): diagonal", (d.x == d.y).all()); pairs, who = [], []
    for ax_, l in zip(fig.axes, "abc"):
        w = ax_.word; o = [o for o in ORB["R24"] if "loops" in o and o["k"] == len(w) and "".join("ABC"[int(np.sum(u > np.array(own)))] for u in scal(o["pts"])) in {w[i:] + w[:i] for i in range(len(w))}][0]; O[w] = o; D = {a: [c.P for c in curves(ax_, "letter " + a)] for a in "ABC" if curves(ax_, "letter " + a)}; S = {}; sz = extent(ax_); tr = one(ax_, "trajectory").P
        if l == "a": sg = np.array(signs((np.vstack(o["loops"]) - m) @ V, np.vstack([P for q in D.values() for P in q]), sz), float); d, e = far(tr[::7], (X[::3] - m) @ V * sg, sz, 0.995), far((X[::11] - m) @ V * sg, tr, sz, 0.995); expect("Figure 1 (a): the trajectory covers the same set as own trajectories", max(d, e) < 0.015, "99.5 percent of the distances below %.4f" % max(d, e))
        for u, q in zip(scal(o["pts"]), o["loops"]): S.setdefault("ABC"[int(np.sum(u > np.array(own)))], []).append(q)
        expect("Figure 1 (%s): orbit %s, number of crossings, every loop with its letter" % (l, w), "k=%d" % len(w) in heading(ax_) and {a: len(q) for a, q in D.items()} == {a: len(q) for a, q in S.items()} == {a: w.count(a) for a in set(w)}, "own period %.4f" % o["T"]); pairs.append((o["loops"], sum(D.values(), []))); who.append((S, D))
    A, b, e, angle = projection(pairs, V * sg, -m @ V * sg, extent(fig.axes[0])); f = max(by_colour(*q, A, b, extent(fig.axes[0])) for q in who); expect("Figure 1 (a) to (c): the own orbits lie on the drawn ones, letter by letter, in the plane of the first two principal components", max(e, f) < 1e-3 and angle < 3, "largest distance %.1e, angle between own and drawn axes %.1f degrees" % (max(e, f), angle))
    for ax_, l, w in zip(fig.axes, "abc", O): P = points(ax_, "section points"); q = O[w]["pts"] @ A + b; e = max(far(P, q, extent(ax_)), far(q, P, extent(ax_))); expect("Figure 1 (%s): %d section points" % (l, len(P)), len(P) == len(w) and e < 2e-3, "distance %.1e" % e); check_heads(ax_, "Figure 1 (%s)" % l, arcs=[z @ A + b for z in O[w]["loops"]])
    u = scal(O["AABAC"]["pts"]); pt = np.column_stack([u, np.roll(u, -1)]); st = curves(ax, "path"); P = np.array([[c.x[1], c.y[1]] for c in st]); e = max(far(pt, P, extent(ax)), far(P, pt, extent(ax))); col = {a: curves(fig.axes[2], "letter " + a)[0].color for a in "ABC"}
    expect("Figure 1 (d): the corners of the path on the thick curve are the points of the orbit AABAC", len(st) == 5 and e < 0.015, "distance %.4f" % e)
    expect("Figure 1 (d): the path leads from each point over the diagonal to the next one", all(c.x[0] == c.x[1] == c.y[0] and c.x[2] == c.y[1] == c.y[2] and np.abs(P[:, 0] - c.x[2]).min() < 1e-9 for c in st)); H = heads(ax); ok = len(H) > 0
    for p, q in H: ok &= any(abs(np.hypot(*((p + q) / 2 - A_)) + np.hypot(*((p + q) / 2 - B_)) - np.hypot(*(B_ - A_))) < 1e-2 and (q - p) @ (B_ - A_) > 0.99 * np.hypot(*(q - p)) * np.hypot(*(B_ - A_)) for c in st for A_, B_ in zip(c.P[:-1], c.P[1:]))
    expect("Figure 1 (d): the %d arrowheads have the direction of the path" % len(H), bool(ok)); lt = lambda a: r"$\mathtt{%s}$" % a
    expect("Figure 1: a letter has one colour in all the panels", len(set(col.values())) == 3 and all({c.color for x in fig.axes for c in curves(x, "letter " + a, "branch " + a)} == {col[a]} for a in "ABC") and all("".join(c for c, _ in letters(x)) == x.word and all(k == col[c] for c, k in letters(x)) for x in fig.axes[:3]) and all(to_hex(t_.get_color()) == col[t_.get_text()[9]] for t_ in ax.texts if t_.get_gid() is None and t_.get_text() in map(lt, "ABC")))
    check_legend(fig, "Figure 1", {**{r"letter $\mathtt{%s}$" % a: "letter " + a for a in "ABC"}, "section points": "section points", "direction": None, r"path of $\mathtt{AABAC}$": "path", "trajectory": "trajectory", "diagonal": "diagonal"})
    check_texts(fig, "Figure 1", [(0, "trajectory", "trajectory"), (0, "orbit " + lt("A"), "letter A"), (0, "section\npoint", "section points"), (1, "letter " + lt("A"), "letter A"), (1, "letter " + lt("B"), "letter B"), (2, lt("A"), "letter A"), (2, lt("B"), "letter B"), (2, "letter " + lt("C"), "letter C"), (3, "return\nmap", "branch A"), (3, "path", "path")],
                [(3, lt(a), lambda x, y, a=a: letter(x) == a) for a in "ABC"] + [(3, "$c_%d$" % (i + 1), lambda x, y, i=i: abs(x - t[i]) < 0.3) for i in (0, 1)])


def exponent_panels(axs, fig, number, name, K, Tbar, lam):
    O = ORB[name]; tk = np.array(axs[0].get_xticks()); D = curves(axs[0], "larger exponents", "smaller exponents"); at_k = lambda c: int(np.argmin(np.abs(tk - c.x.mean()))); C = [np.vstack([np.zeros((0, 2))] + [c.P for c in D if at_k(c) == k]) for k in range(len(tk))]; own = [np.sort([exponents(o) for o in O if o["k"] == k]) for k in range(1, K + 1)]; expect("Figure %d (a): %d exponents" % (number, len(O)), len(C) == K and all(len(c) == len(w) and (len(w) == 0 or np.abs(np.sort(c[:, 1]) - w).max() < 2e-6) for c, w in zip(C, own)))
    lab = [int(t.get_text()) for t in axs[0].get_xticklabels()]; full = [c for c in C if len(c)]; expect("Figure %d (a): the numbers k stand below their columns, and the columns do not meet" % number, lab == list(range(1, K + 1)) and all(len(c) == 0 or c[:, 0].min() - 15 < t < c[:, 0].max() + 15 for c, t in zip(C, tk)) and all(a[:, 0].max() < b[:, 0].min() for a, b in zip(full[:-1], full[1:]))); Q = axs[0].transData.transform(np.vstack(full)); d = cKDTree(Q).query(Q, k=2)[0][:, 1].min(); expect("Figure %d (a): no two dots overlap, and all of them lie inside the panel" % number, d >= 0.999 * D[0].ms * fig.dpi / 72 and Q[:, 0].min() > axs[0].bbox.x0 + D[0].ms / 2 and Q[:, 0].max() < axs[0].bbox.x1 - D[0].ms / 2)
    y = one(axs[0], "lambda_1").y[0]; expect("Figure %d (a): one colour above the dashed line and another one below it" % number, all((c.y > y).all() if c.name == "larger exponents" else (c.y < y).all() for c in D) and len({c.face for c in D if c.name == "larger exponents"}) == 1 == len({c.face for c in D if c.name == "smaller exponents"}) and len({c.face for c in D}) == 2)
    G, W, E = sums(O, K, Tbar); w, e = one(axs[1], "weights 1/|Lambda|"), one(axs[1], "equal weights"); expect("Figure %d (b): averages with the weights 1/|Lambda|" % number, list(w.x) == list(range(1, K + 1)) and np.abs(w.y - W).max() < 2e-6); expect("Figure %d (b): averages with equal weights" % number, list(e.x) == list(w.x) and np.abs(e.y - E).max() < 2e-5)
    for ax in axs[:2]: y = one(ax, "lambda_1").y; expect("Figure %d: dashed line at the exponent of the attractor" % number, y[0] == y[1] and abs(y[0] - lam[0]) < 4 * lam[1], "own value %.4f +/- %.4f, drawn %.4f" % (*lam, y[0]))
    g = one(axs[2], "Gamma_k"); expect("Figure %d (c): sums Gamma_k, and the dashed line at one" % number, list(g.x) == list(w.x) and np.abs(g.y - G).max() < 1e-5 * G.max() and (one(axs[2], "value 1").y == 1).all())


AVERAGES = {r"exponent $\chi>\lambda_1$": "larger exponents", r"exponent $\chi<\lambda_1$": "smaller exponents", r"weights $1/|\Lambda|$; $\Gamma_k$": ("weights 1/|Lambda|", "Gamma_k"), "equal weights": "equal weights", r"$\lambda_1$": "lambda_1", "value $1$": "value 1"}
AVERAGE_TEXTS = [(0, "one dot for each orbit", "larger exponents"), (1, "equal weights", "equal weights"), (1, r"weights $1/|\Lambda|$", "weights 1/|Lambda|"), (1, r"$\lambda_1$", "lambda_1"), (2, "value 1", "value 1"), (2, r"sum $\Gamma_k$", "Gamma_k")]


def lyapunov(R): b = np.array([g.sum() / t.sum() for r in R for g, t in zip(np.array_split(r[3][20:], 10), np.array_split(r[2][20:], 10))]); return b.mean(), max(b.std() / len(b) ** 0.5, 2e-4)


def check_mult2(fig):
    Tb = float(re.match(r"[\d.]+", AT.rows("tab:exponents", 6)[1][5]).group()); own = np.mean(np.concatenate([r[2] for r in RUN["R24"]])); expect("mean return time", abs(own / Tb - 1) < 0.02, "own %.3f, printed %.4f" % (own, Tb)); exponent_panels(fig.axes[:3], fig, 2, "R24", 15, Tb, lyapunov(RUN["R24"]))
    N = sum(o["k"] for o in ORB["R24"] if 15 % o["k"] == 0); y = one(fig.axes[1], "entropy rate").y; expect("Figure 2 (b): entropy rate", y[0] == y[1] and abs(y[0] - np.log(N) / 15 / Tb) < 1e-5, "%.5f" % y[0])
    Y = np.vstack([np.delete(r[0], 15, 1) for r in RUN["R24"]]); my, vy = components(Y, 1); v = (Y - my) @ vy[:, 0]; s1 = 1 if v.max() > -v.min() else -1; sd = v.std(); v *= s1 / sd; Q = [o for o in ORB["R24"] if 15 % o["k"] == 0]; u = np.concatenate([(np.delete(o["pts"], 15, 1) - my) @ vy[:, 0] * s1 / sd for o in Q]); w = np.concatenate([np.full(o["k"], abs(o["mu"]) ** -(15.0 // o["k"])) for o in Q])
    for ax, l, ww, nm in ((fig.axes[3], "d", w, "weights 1/|Lambda|"), (fig.axes[4], "e", None, "equal weights")):
        t, c = one(ax, "trajectory"), one(ax, nm); d = np.diff(t.x).mean(); e = np.append(t.x - d / 2, t.x[-1] + d / 2); h, q = np.histogram(v, e)[0] / len(v) / d, np.histogram(u, e, weights=ww, density=True)[0]; area = areas(ax, "trajectory")[0].get_paths()[0].vertices
        expect("Figure 2 (%s): both densities, in the middles of 20 intervals" % l, len(t.x) == 20 and np.allclose(np.diff(t.x), d) and np.array_equal(t.x, c.x) and abs((t.y * d).sum() - 1) < 1e-3 and abs((c.y * d).sum() - 1) < 1e-9 and (np.abs(t.y - h) * d).sum() < 0.08 and (np.abs(c.y - q) * d).sum() < 0.08, "area between own and drawn density: trajectory %.3f, orbits %.3f" % ((np.abs(t.y - h) * d).sum(), (np.abs(c.y - q) * d).sum()))
        expect("Figure 2 (%s): the gray area lies below the density of the trajectory" % l, far(t.P, area, extent(ax)) < 1e-9 and far(area[area[:, 1] > 0], t.P, extent(ax)) < 1e-9 and area[:, 1].min() == 0)
    check_legend(fig, "Figure 2", {**AVERAGES, r"$h/\bar T$": "entropy rate", "trajectory": "trajectory"}); check_texts(fig, "Figure 2", AVERAGE_TEXTS + [(0, r"$\lambda_1$", "lambda_1"), (1, r"$h/\bar T$", "entropy rate"), (3, "periodic orbits", "weights 1/|Lambda|"), (3, "trajectory", "trajectory"), (4, "periodic orbits", "equal weights"), (4, "trajectory", "trajectory")])


def check_counts(fig):
    T2 = {int(r[0]): r for r in AT.rows("tab:R-census", 6) if r[0].isdigit()}; T8 = {int(r[0]): r for r in AT.rows("tab:Z-census", 8) if r[0].isdigit()}; numbers = []
    for j, (name, T, c, l) in enumerate((("R24", T2, 2, "a"), ("Z3", T8, 5, "b"))):
        ax = fig.axes[j]; n = {k: sum(o["k"] == k for o in ORB[name]) for k in T}; q = one(ax, "proved orbits"); expect("Figure 3 (%s): numbers of proved orbits, own count and table" % l, dict(zip(q.x, q.y)) == n == {k: int(r[c]) for k, r in T.items()}, "sum %d" % sum(n.values())); numbers.append(n)
        t = [t for t in ax.texts if t.get_text().isdigit() and t.get_gid() != "halo"]; T = lambda z: ax.transData.transform(z) * 72 / fig.dpi; best = [int(np.argmin(np.hypot(*(T(q.P) - T(z.get_position())).T))) for z in t]; d = [np.hypot(*(T(q.P[i]) - T(z.get_position()))) for z, i in zip(t, best)]
        expect("Figure 3 (%s): each number stands beside its point" % l, sorted(best) == [i for i, y in enumerate(q.y) if y] and all(int(z.get_text()) == q.y[i] for z, i in zip(t, best)) and max(d) < 24, "largest distance %.0f pt" % max(d))
    P = lambda ax, nm: {int(x): y for x, y in one(ax, nm).P if np.isfinite(y)}; A, R = P(fig.axes[2], "close returns"), P(fig.axes[2], "random segments"); expect("Figure 3 (c): close returns as in Table 2", sorted(A) == [k for k in range(1, 14) if k != 3] and all(abs(A[k] - 100 * int(T2[k][5]) / int(T2[k][2])) < 1e-9 for k in A)); S = load("results", "searches_R24.json"); m = {k: np.mean([S["random%d" % i]["per_k"].get(str(k), dict(orbits=0))["orbits"] for i in range(1, 6)]) for k in R}
    p = [S["random%d" % i]["per_k"] for i in range(1, 6)]; q, last = [sum(v["orbits"] for v in p_.values()) for p_ in p], [p_["13"]["orbits"] for p_ in p]; r = [r for r in AT.rows("tab:R-compare", 9) if r[0] == "random segments"][0]; ends = lambda c: tuple(int(v) for v in c.split("--"))
    expect("Figure 3 (c): random segments, mean of five runs; ranges of the runs as in Table 6", sorted(R) == sorted(A) and all(abs(R[k] - 100 * m[k] / int(T2[k][2])) < 1e-9 for k in R) and ends(r[5]) == (min(q), max(q)) and ends(r[6]) == (min(last), max(last)), "%d to %d orbits, %d to %d with k = 13" % (min(q), max(q), min(last), max(last)))
    V = np.vstack([q_.vertices for q_ in areas(fig.axes[2], "range of the five runs")[0].get_paths()]); runs = {k: [100 * v.get(str(k), dict(orbits=0))["orbits"] / int(T2[k][2]) for v in p] for k in R}; band = {k: V[np.abs(V[:, 0] - k) < 1e-9, 1] for k in R}; expect("Figure 3 (c): the light band goes from the smallest to the largest value of the five runs", all(len(band[k]) and abs(band[k].min() - min(runs[k])) < 1e-9 and abs(band[k].max() - max(runs[k])) < 1e-9 for k in R))
    for nm, c in (("close returns", 2), ("learned map", 4)): D = P(fig.axes[3], nm); expect("Figure 3 (d): %s, as in Table 8" % nm, sorted(D) == list(range(1, 9)) and all(abs(D[k] - 100 * int(T8[k][c]) / int(T8[k][5])) < 1e-9 for k in D))
    expect("Figure 3 (c), (d): dashed lines at 100 percent", all((one(ax, "all the proved orbits").y == 100).all() for ax in fig.axes[2:]))
    check_legend(fig, "Figure 3", {"proved orbits": "proved orbits", "close returns": "close returns", "random segments": "random segments", "learned map": "learned map", "all the proved orbits": "all the proved orbits", "range of five runs": lambda h: to_hex(h.get_facecolor()) == to_hex(areas(fig.axes[2], "range of the five runs")[0].get_facecolor()[0])})
    check_texts(fig, "Figure 3", [(0, "no orbit with $k=3$", "proved orbits", at(3, 0)), (2, "no orbit\nwith $k=3$", "all the proved orbits", at(3, 100)), (2, "close\nreturns", "close returns"), (2, "random segments", "random segments"), (3, "learned map", "learned map"), (3, "close\nreturns", "close returns")],
                [(2, "all the proved orbits", lambda x, y: y > 100)] + [(j, str(v), lambda x, y: True) for j in (0, 1) for v in set(numbers[j].values()) if v])


def check_R24c(fig):
    R = RUN["R24c"]; Y = np.vstack([np.delete(r[0], 4, 1) for r in R]); S = np.delete(np.load(os.path.join(AT.ROOT, "data", "sec_R24c.npz"))["P"], 4, 1); m, V = components(S); a, b, c = fig.axes; first, second = "first part", "second part"; D, E, G = [{z: one(ax, z).P for z in (first, second)} for ax in fig.axes]; al = np.vstack(list(D.values())); sc = ((S - m) @ V[:, 0]).std(); w = (Y - m) @ V / sc; sg = signs(w, al, extent(a)); w = w * sg
    expect("Figure 4 (a): own section points, in the projection of the stored ones, lie on the drawn curve", far(w, al, extent(a)) < 0.005 and far(al[::7], w, extent(a)) < 0.03, "%d own points, distance %.4f" % (len(w), far(w, al, extent(a)))); left = al[np.argmin(al[:, 0])]; expect("Figure 4 (a): the two parts meet at the leftmost point, which is marked", max(far([left], D[first], extent(a)), far([left], D[second], extent(a))) < 0.01 and np.array_equal(one(a, "leftmost point").P[0], left))
    u = [(np.delete(r[0], 4, 1) - m) @ V[:, 0] / sc * sg[0] for r in R]; p = np.vstack([np.column_stack([z[:-1], z[1:]]) for z in u]); q = np.vstack([np.column_stack([(np.delete(r[0], 4, 1) - m) @ V / sc * sg])[:-1] for r in R]); lab = np.where(cKDTree(D[first] / extent(a)).query(q / extent(a))[0] < cKDTree(D[second] / extent(a)).query(q / extent(a))[0], first, second)
    far_from_cut = np.abs(q[:, 0] - left[0]) > 0.05; cross = np.hypot(*((q - [-0.28, 0.27]) / extent(a)).T) > 0.03; e = max(far(p[(lab == z) & far_from_cut & cross], E[z], extent(b)) for z in (first, second)); expect("Figure 4 (b): own pairs lie on the drawn part to which their first point belongs", e < 0.015, "distance %.4f" % e)
    expect("Figure 4 (c): the two parts lie side by side", G[first][:, 0].max() <= G[second][:, 0].min() + 1e-9 and abs(G[first][:, 0].min()) < 1e-9 and abs(G[second][:, 0].max() - 1) < 1e-9, "they meet at s = %.3f" % G[second][:, 0].min()); expect("Figure 4 (b), (c): diagonals", all((d.x == d.y).all() for d in (one(b, "diagonal"), one(c, "diagonal"))))
    # position along the curve from the drawn points of (a): length of the polygon through their order in s
    ok = [np.abs(np.diff(D[z][:len(G[z])][np.argsort(G[z][:, 0])] / extent(a), axis=0)).max() for z in (first, second)]; expect("Figure 4 (c): points with neighbouring positions are neighbours on the curve", max(ok) < 0.02, "largest step %.4f" % max(ok))
    colour = lambda z: lambda h: {q_.color for ax in fig.axes for q_ in curves(ax, z)} == {h.color}; check_legend(fig, "Figure 4", {"first part": colour(first), "second part": colour(second), "leftmost point": "leftmost point", "diagonal": "diagonal"})
    check_texts(fig, "Figure 4", [(0, first, first), (0, second, second), (1, "first\npart", first), (1, second, second), (2, first, first), (2, "second\npart", second), (0, "leftmost\npoint", "leftmost point"), (1, "diagonal", "diagonal"), (2, "diagonal", "diagonal")])


def check_Z3(fig):
    col = {"z_1 < 1": False, "z_1 > 1": True}; found = []; X = np.vstack([p for r in RUN["Z3"] for p in r[1]]); X = np.vstack([X, -X]); V = np.linalg.svd(X[::7], full_matrices=False)[2][:2].T; sg = None; pairs, who = [], []
    for ax, l in zip(fig.axes, "abcd"):
        k = int(re.search(r"k=(\d+)", ax.get_title(loc="left")).group(1)); sz = extent(ax); D = {True: [], False: []}; tr = one(ax, "trajectory").P
        for c in curves(ax, *col):
            if len(c.x) > 1: D[col[c.name]].append(c.P)
        al = np.vstack(D[True] + D[False]); best = None
        for o in ORB["Z3"]:
            if o["k"] != k: continue
            Z = np.vstack([o["loops"][0]] + [q[1:] for q in o["loops"][1:]])
            for s in ([sg] if sg is not None else [np.array([a, b]) for a in (1, -1) for b in (1, -1)]):
                e = max(far(Z @ V * s, al, sz), far(al, Z @ V * s, sz))
                if best is None or e < best[0]: best = e, o, s, Z
        e, o, sg, Z = best; own = {z: [Z[a] for a in np.split(np.arange(len(Z)), np.flatnonzero(np.diff(Z[:, 0] > 1 + 1e-12)) + 1) if len(a) > 1 and (Z[a[0], 0] > 1 + 1e-12) == z] for z in (True, False)}; arcs = len(D[True]); expect("Figure 5 (%s): orbit with %d crossings, %d arcs with z_1 > 1" % (l, k, k), e < 0.02 and arcs == k, "own period %.4f, distance %.4f in own components" % (o["T"], e)); pairs.append(([Z], D[True] + D[False])); who.append((own, D)); found.append((o, Z))
        if l == "a": Q = X @ V * sg; expect("Figure 5: the trajectory covers the same set as own trajectories and their mirror images", far(tr[::7], Q[::3], sz, 0.995) < 0.02, "99.5 percent of the distances below %.4f" % far(tr[::7], Q[::3], sz, 0.995))
    A, b, e, angle = projection(pairs, V * sg, np.zeros(2), extent(fig.axes[0])); f = max(by_colour(*q, A, b, extent(fig.axes[0])) for q in who); expect("Figure 5: the own orbits lie on the drawn ones, z_1 > 1 and z_1 < 1 in their colours, in the plane of the first two principal components", max(e, f) < 1e-3 and angle < 3 and np.abs(b).max() < 1e-2, "largest distance %.1e, angle between own and drawn axes %.1f degrees" % (max(e, f), angle))
    for ax, l, (o, Z) in zip(fig.axes, "abcd", found): P = points(ax, "section points"); q = o["pts"] @ A + b; e = max(far(P, q, extent(ax)), far(q, P, extent(ax))); expect("Figure 5 (%s): %d section points" % (l, len(P)), len(P) == o["k"] and e < 2e-3, "distance %.1e" % e); check_heads(ax, "Figure 5 (%s)" % l, arcs=[Z @ A + b])
    check_legend(fig, "Figure 5", {r"orbit, $z_1<1$": "z_1 < 1", r"orbit, $z_1>1$": "z_1 > 1", "section points": "section points", "trajectory": "trajectory", "direction": None})
    check_texts(fig, "Figure 5", [(0, "trajectory", "trajectory"), (0, "$z_1>1$", "z_1 > 1"), (0, "$z_1<1$", "z_1 < 1"), (1, "section\npoint", "section points"), (2, "not counted in $k$", "z_1 < 1", lambda x, y: x < -1)])


def check_multZ(fig):
    check_legend(fig, "Figure 6", AVERAGES); check_texts(fig, "Figure 6", AVERAGE_TEXTS + [(0, r"$\lambda_1$ of the attractor", "lambda_1")]); exponent_panels(fig.axes, fig, 6, "Z3", 8, load("results", "trajectory_ZN3.json")["Tbar"], lyapunov(RUN["Z3"])); own = np.mean(np.concatenate([r[2] for r in RUN["Z3"]])); expect("mean return time of Z3", abs(own / load("results", "trajectory_ZN3.json")["Tbar"] - 1) < 0.03, "own %.3f, used %.3f" % (own, load("results", "trajectory_ZN3.json")["Tbar"]))


def check_ensemble(fig):
    for ax, l in zip(fig.axes, "abcdef"):
        n, seed = map(int, re.search(r"n=(\d+)\$, seed (\d+)", ax.get_title(loc="left")).groups()); r = load("results", "networks", "E%d_s%d.json" % (n, seed)); c = curves(ax)[0]; sz = extent(ax); Y = np.delete(RUN[n, seed][0][0], r["unit"] - 1, 1); best = None
        for p in range(r["bands"]):
            Z = Y[p::r["bands"]]; m, V = components(Z); w = (Z - m) @ V
            for a in (1, -1):
                for b in (1, -1):
                    q = w * [a, b]; e = far(q, c.P, sz, 0.95) + far(c.P, q, sz, 0.5)
                    if best is None or e < best[0]: best = e, q
        q = best[1]; d95, d50, back = far(q, c.P, sz, 0.95), far(q, c.P, sz, 0.5), far(c.P, q, sz, 0.95); curve = c.name == "near a curve"; expect("Figure 7 (%s): own section points and drawn points form the same set" % l, d95 < (0.01 if curve else 0.06) and back < (0.03 if curve else 0.15), "%d own points, 95 percent within %.4f, half within %.4f of the panel" % (len(q), d95, d50))
        # near a curve: most points have their neighbours on a line
        P = c.P[:3000] / sz; nb = cKDTree(P).query(P, k=9)[1]; flat = np.median([np.linalg.svd(P[i] - P[i].mean(0), compute_uv=False)[1] / max(np.linalg.svd(P[i] - P[i].mean(0), compute_uv=False)[0], 1e-15) for i in nb[::10]]); expect("Figure 7 (%s): %s" % (l, c.name), c.name == {"a": "near a curve", "b": "near a curve", "c": "separate groups"}.get(l, "spread over the plane") and bool(r["near_curve"]) == curve, "median flatness of the neighbourhoods %.3f" % flat)
        Q = c.P / sz; near = connected_components(cKDTree(Q).sparse_distance_matrix(cKDTree(Q), 0.05), directed=False)
        if l in "bc": expect("Figure 7 (%s): %s" % (l, "one of three pieces" if l == "b" else "separate groups"), (r["bands"], near[0]) == (3, 1) if l == "b" else near[0] >= 3, "the points form %d groups" % near[0])
        if l in "def": big = np.bincount(near[1]).max() / len(Q); expect("Figure 7 (%s): most of the points form one group" % l, big > 0.8, "%.0f percent" % (100 * big))
    check_legend(fig, "Figure 7", {"near a curve": "near a curve", "in separate groups": "separate groups", "spread over the plane": "spread over the plane"}); check_texts(fig, "Figure 7", [(0, "near a\ncurve", "near a curve"), (1, "one of\nthree pieces", "near a curve"), (2, "separate\ngroups", "separate groups")], [(k, "spread over the plane", lambda x, y: True) for k in (3, 4, 5)])


def check_trained(fig):
    W = [v["word"] for v in load("results", "certified_L24.json")]; T = dict(zip(W, ORB["L24"])); word = "LLRLR"
    f = lambda t, y: [10 * (y[1] - y[0]), 3 * y[0] - y[1] - 10 * y[0] * y[2], 10 * y[0] * y[1] - 8 / 3 * y[2] - 20 / 3]; g = [g for g in load("results", "orbits_L24.json")["orbits"] if g["word"] == word][0]; Lz = solve_ivp(f, (0, T[word]["lorenz"][0]), g["points_lorenz"][0], method="DOP853", rtol=1e-12, atol=1e-12, max_step=0.002).y.T; expect("Figure 8 (a): own closing error of the orbit of the Lorenz system", np.abs(Lz[-1] - Lz[0]).max() < 1e-6, "%.0e" % np.abs(Lz[-1] - Lz[0]).max())
    for ax, l, Z in ((fig.axes[0], "a", Lz[:-1]), (fig.axes[1], "b", T[word]["path"][:-1])):        # the last point is the first one
        sz = extent(ax); D = {a: [c.P for c in curves(ax, "letter " + a) if len(c.x) > 1] for a in "LR"}; expect("Figure 8 (%s): the word above the panel, in the colours of its letters" % l, ax.word == word == "".join(c for c, _ in letters(ax)) and all({c.color for c in curves(ax, "letter " + a)} == {k} for a, k in letters(ax))); check_heads(ax, "Figure 8 (%s)" % l, arcs=[np.vstack([Z, Z[:3]])[:, [0, 2]]])
        mx = AT.maxima(Z); P = np.vstack([Z, Z[:1]])[:, [0, 2]]; C = D["L"] + D["R"]; P, C = split(P, P, sz), [split(c, c, sz) for c in C]; e = max(foot(P, C, sz)[2].max(), foot(np.vstack(C), [P], sz)[2].max()); ok = max(p[:, 0].max() for p in D["L"]) < 0.02 and min(p[:, 0].min() for p in D["R"]) > -0.02; expect("Figure 8 (%s): orbit with the word %s, letter L for x_1 < 0 and R for x_1 > 0" % (l, word), e < 1e-3 and ok and mx in {word[i:] + word[:i] for i in range(len(word))}, "distance %.1e, own word %s" % (e, mx))
        tr = one(ax, "trajectory").P; y = solve_ivp(f, (0, 250), Lz[7], method="DOP853", rtol=1e-9, atol=1e-9, max_step=0.005).y.T[:, [0, 2]] if l == "a" else RUN["L24"]; d = max(far(tr[::7], y, sz, 0.99), far(y[::7], tr, sz, 0.99)); expect("Figure 8 (%s): the trajectory covers the same set as an own trajectory" % l, d < 0.03, "99 percent of the distances below %.4f" % d)
    ax = fig.axes[2]; majority = {"more letters L": lambda w: w.count("L") > w.count("R"), "more letters R": lambda w: w.count("R") > w.count("L"), "as many L as R": lambda w: w.count("L") == w.count("R")}; P = points(ax, "more letters L"), points(ax, "more letters R"), points(ax, "as many L as R"); Q = np.vstack(P); Q = Q[np.argsort(Q[:, 0])]; lab, ink = [], []; fig.canvas.draw(); below = [(t.get_window_extent(), t) for t in ax.texts if t.get_gid() == "word"]
    for x in Q[:, 0]: q = sorted([(b.y0, t) for b, t in below if t.get_position()[0] == x], key=lambda z: z[0]); lab.append("".join(t.get_text() for _, t in q)); ink += [(t.get_text(), to_hex(t.get_color())) for _, t in q]                # the letters below a point, read upwards
    own = [100 * (o["T"] / o["lorenz"][0] - 1) for o in (ORB["L24"][W.index(w)] for w in lab)]; expect("Figure 8 (c): %d differences of the periods, above their words" % len(lab), sorted(lab) == sorted(W) and list(Q[:, 0]) == list(range(len(W))) and np.abs(Q[:, 1] - own).max() < 1e-6, "between %.2f and %.2f percent" % (min(own), max(own))); expect("Figure 8 (c): order of the words", lab == sorted(lab, key=lambda w: (len(w), w.count("R"), w)))
    expect("Figure 8 (c): the colour of a point says which letter is more frequent, and the letters have the colours of (a) and (b)", all(all(f(lab[int(x)]) for x in p[:, 0]) for p, f in zip(P, majority.values())) and set(ink) == {(a, curves(fig.axes[0], "letter " + a)[0].color) for a in "LR"} and all(one(ax, "more letters " + a).face == curves(fig.axes[0], "letter " + a)[0].color for a in "LR"), "%d, %d and %d words" % tuple(map(len, P)))
    v = sorted(c.x[0] for c in curves(ax, "groups") if c.x[0] == c.x[1]); expect("Figure 8 (c): lines between the lengths of the words", v == [i - 0.5 for i in range(1, len(lab)) if len(lab[i]) != len(lab[i - 1])]); seg = areas(ax, "grid")[0].get_segments(); expect("Figure 8 (c): one vertical line of the grid for each word, and the horizontal line at zero", [q[0][0] for q in seg] == list(Q[:, 0]) and all(q[0][0] == q[1][0] for q in seg) and (one(ax, "equal periods").y == 0).all())
    check_legend(fig, "Figure 8", {r"letter $\mathtt{L}$": "letter L", r"letter $\mathtt{R}$": "letter R", "trajectory": "trajectory", "direction": None, r"more letters $\mathtt{L}$": "more letters L", r"more letters $\mathtt{R}$": "more letters R", r"as many $\mathtt{L}$ as $\mathtt{R}$": "as many L as R"})
    check_texts(fig, "Figure 8", [(k, r"letter $\mathtt{%s}$" % a, "letter " + a) for k in (0, 1) for a in "LR"] + [(k, "trajectory", "trajectory") for k in (0, 1)],
                [(2, str(m) if m < 5 else "%d letters" % m, lambda x, y, m=m: len(lab[int(round(x))]) == m) for m in range(2, 8)] + [(2, "longer period than in Lorenz", lambda x, y: y > 0), (2, "shorter period", lambda x, y: y < 0)])


def l24_path(_):
    """own trajectory of the trained network by the fourth order Runge-Kutta method"""
    d = load("data", "net_L24.json"); q = lambda M: np.array([[float(x) for x in r] for r in M]); V, K, c, k = q(d["V"]), q(d["K"]), np.array(d["c"], float), np.array(d["k"], float); f = lambda x: -x + K @ np.maximum(V @ x + c, 0) + k; x = np.array([0.3, -0.2, 0.4]); out = []; h = 0.005
    for i in range(50000):
        a = f(x); b = f(x + h / 2 * a); e = f(x + h / 2 * b); g = f(x + h * e); x = x + h / 6 * (a + 2 * b + 2 * e + g)
        if i > 4000: out.append(x)
    return np.array(out)[:, [0, 2]]


def trained(v):
    r = AT.job(("L24", v))
    if v["word"] == "LLRLR":
        q = lambda M: np.array([[float(x) for x in s] for s in M]); d = load("data", "net_L24.json"); net = AT.Network(q(d["K"]), np.array(d["k"], float), q(d["V"]), np.array(d["c"], float)); o = v["orbit"]; z = np.insert(np.array([float.fromhex(h) for h in o["theta_hex"]]), o["kap0"], float(o["s0"])); path = [np.linalg.pinv(net.L) @ (2 * (z + 1) - net.l)]; AT.follow(net, [path[0]], o["kap0"], 0, h=0.002, path=path); r["path"] = np.array(path)
    return r


if __name__ == "__main__":
    t0 = time.time(); names = sys.argv[1:] or NAMES; ORB, RUN = {}, {}; good = lambda n: list(load("results", "certified_%s.json" % n).values()); C, Z = good("R24"), good("ZN3"); need = lambda *a: any(n in names for n in a)
    with Pool() as pool:
        if need("R24", "mult2", "counts"): ORB["R24"] = pool.map(orbit, [("R24", v, v["k"] in (1, 2, 5)) for v in C], chunksize=4); RUN["R24"] = pool.map(run, [("R24", np.array(C[i]["section_points"][0]) * (1 + 1e-6), 15, 1, 1500, 300, 0.02) for i in (0, 40, 90, 200)], chunksize=1)
        if need("Z3", "multZ", "counts"): ORB["Z3"] = pool.map(orbit, [("Z3", v, v["k"] in (1, 2, 3, 5)) for v in Z], chunksize=4); RUN["Z3"] = pool.map(run, [("Z3", np.array(Z[i]["section_points"][0]) * (1 + 1e-6), 0, 1, 1500, 60, 0.02) for i in (0, 20, 40, 60)], chunksize=1)
        if need("R24c"): P = np.load(os.path.join(AT.ROOT, "data", "sec_R24c.npz"))["P"]; RUN["R24c"] = pool.map(run, [("R24", P[i], 4, -1, 1000, 0, 0.02) for i in (0, 9000)], chunksize=1)
        if need("ensemble"):
            sv = load("results", "ensemble_survey.json"); J = []
            for n, seed in ((24, 6), (24, 62), (24, 28), (24, 17), (24, 9), (48, 1)):
                nm = "E%d_s%d" % (n, seed); r = load("results", "networks", nm + ".json"); net = AT.random_network(n, seed); z = np.array(sv[nm]["z"], float); i, s = r["unit"] - 1, r["s"]; H = 0.005; f = net.field
                for m in range(400000):                             # Runge-Kutta steps from a point of the attractor to a crossing of the section
                    a = f(z); b = f(z + H / 2 * a); c = f(z + H / 2 * b); d = f(z + H * c); y = z + H / 6 * (a + 2 * b + 2 * c + d)
                    if m > 4000 and z[i] < s <= y[i]: break
                    z = y
                x = z + (s - z[i]) / (y[i] - z[i]) * (y - z); x[i] = s; J.append(((n, seed), x, i, s, 900 * r["bands"] if n == 24 else 500, 0, 0.01))
            for j, r in zip(J, pool.map(run, J, chunksize=1)): RUN[j[0]] = [(r[0][20 * load("results", "networks", "E%d_s%d.json" % j[0])["bands"]:],) + r[1:]]
        if need("trained"): L = load("results", "certified_L24.json"); a = pool.map_async(l24_path, [0]); ORB["L24"] = pool.map(trained, L, chunksize=1); RUN["L24"] = a.get()[0]
    print("own orbits and trajectories: %.0f s" % (time.time() - t0), flush=True)
    import make_figures as mf, matplotlib.pyplot as plt
    F = {}; mf.save = lambda fig, name: (F.__setitem__(name, fig), plt.close(fig))
    for g in (ORB.get("R24"), ORB.get("Z3")):
        if g: expect("%d own orbits close" % len(g), max(o["gap"] for o in g) < 1e-6, "largest gap %.0e" % max(o["gap"] for o in g))
    for n in names: out = getattr(mf, "fig_" + n)(); print("%s (%.0f s)" % (n, time.time() - t0), flush=True); globals()["check_" + n](F["fig_" + n])
    print("%d checks, %d wrong, %.0f s" % (*CHECKED, time.time() - t0)); sys.exit(1 if CHECKED[1] else 0)
