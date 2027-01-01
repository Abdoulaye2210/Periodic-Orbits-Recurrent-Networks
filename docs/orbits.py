"""Draws docs/orbits.png, the picture at the head of the README: three proved periodic orbits of the random network
with 24 units on two principal components, over a simulated trajectory, and the return map of the section.

    python3 docs/orbits.py
"""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[1]
COLOR = ("#56B4E9", "#F28C6A", "#7CC47F")     # letters A, B, C
PURPLE, PALE, DASH = "#B79AD6", "#DADFE2", (0, (5, 2.6))
INK, DARK = "#3A3F44", "#667077"                        # letters; reference lines and marks
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 12, "axes.labelsize": 13, "axes.titlesize": 12.5, "legend.fontsize": 11.5, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
    "axes.linewidth": 0.7, "axes.edgecolor": "#8A9095", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": "#8A9095", "ytick.color": "#8A9095", "xtick.labelcolor": INK, "ytick.labelcolor": INK, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "axes.grid": True, "grid.color": "#E9ECEE", "grid.linewidth": 0.7, "axes.axisbelow": True, "lines.solid_capstyle": "round", "legend.frameon": False})


def panel(fig, left, bottom, width, height):
    """Axes at a place given in inches."""
    w, h = fig.get_size_inches()
    return fig.add_axes([left / w, bottom / h, width / w, height / h])


def legend(fig, handles, y, **options):
    """Legend below the axes; y is its upper side in inches."""
    w, h = fig.get_size_inches()
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.515, y / h), ncols=len(handles), borderaxespad=0, borderpad=0.5, **options)


def direction(ax, x, y, at, color, size=12):
    """Arrow head on the path (x, y), at the point closest to `at`."""
    d = ax.transData.transform(np.column_stack([x, y])) - ax.transData.transform(at)
    i = int(np.clip(np.hypot(*d.T).argmin(), 1, len(x) - 3)); j = min(i + max(2, len(x) // 150), len(x) - 1)
    ax.annotate("", (x[j], y[j]), xytext=(x[i], y[i]), zorder=8, arrowprops=dict(arrowstyle="-|>,head_length=0.72,head_width=0.34", mutation_scale=size, color=color, lw=0, shrinkA=0, shrinkB=0))


def read(path):
    return json.loads((ROOT / path).read_text())


network = read("data/net_R24.json")
W, b = (np.array([[float(Fraction(v)) for v in row] for row in rows]) for rows in (network["W"], [network["b"]])); b = b[0]
with np.load(ROOT / "data" / "sec_R24.npz") as z:
    P, unit = z["P"], int(z["kap"])                       # points of the section {z_unit = 1}
turn = np.array(read("results/searches_R24.json")["linear15"]["turning"])
center = np.delete(P, unit, axis=1).mean(0)
first = np.linalg.svd((np.delete(P, unit, axis=1) - center)[:20000], full_matrices=False)[2][0]


def coordinate(z):
    """First principal coordinate of points of the section."""
    return (np.delete(np.atleast_2d(z), unit, axis=1) - center) @ first


v = coordinate(P)
if abs(v[v[1:].argmin()] - turn[0]) > 0.1:                # the return map has its minimum at the first turning point
    first, v = -first, -v


def word(points):
    w = "".join("ABC"[k] for k in np.searchsorted(turn, coordinate(np.array(points))))
    return min(w[i:] + w[:i] for i in range(len(w)))


def loops(proved):
    """The orbit between its points of the section, computed with the matrix exponential in each region."""
    o = proved["orbit"]; n = o["n"]
    z = np.insert(np.array([float.fromhex(h) for h in o["theta_hex"]]), o["kap0"], float(o["s0"])); path = []
    for pattern, tau in zip(o["patterns"], o["taus_hex"]):
        D, T = np.array([{"-": -1, "0": 0, "+": 1}[c] for c in pattern]), float.fromhex(tau)
        A = np.zeros((n + 1, n + 1)); A[:n, :n] = W * (D == 0) - np.eye(n); A[:n, n] = W @ D + b
        m = max(2, int(80 * T) + 2); E = expm(A * T / (m - 1)); u = np.append(z, 1.0)
        for _ in range(m):
            path.append(u[:n]); u = E @ u
        z = path[-1]
    z = np.array(path)[:-1]; i = np.flatnonzero((z[:, unit] >= 1) & (np.roll(z[:, unit], 1) < 1))
    z = np.roll(z, -i[0], axis=0); i = np.append(i - i[0], len(z)); z = np.vstack([z, z[:1]])
    return [z[p:q + 1] for p, q in zip(i[:-1], i[1:])]


def trajectory(z, steps=62000, dt=0.01):
    f = lambda z: -z + W @ np.clip(z, -1, 1) + b; out = []
    for i in range(steps):
        k1 = f(z); k2 = f(z + dt / 2 * k1); k3 = f(z + dt / 2 * k2); k4 = f(z + dt * k3); z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if i >= 2000 and i % 3 == 0:
            out.append(z)
    return np.array(out)


Z = trajectory(P[100])
mean = Z.mean(0); V = np.linalg.svd(Z - mean, full_matrices=False)[2][:2]; V *= np.sign(V[np.arange(2), np.abs(V).argmax(1)])[:, None]
plane = lambda z: (np.asarray(z) - mean) @ V.T
proved = {word(o["section_points"]): o for o in read("results/certified_R24.json").values() if o["k"] in (1, 2, 5)}

fig = plt.figure(figsize=(7.0, 7.55))
a = plane(Z); dx, dy = np.ptp(a, axis=0) * (0.05, 0.06)
for n, w in enumerate(("A", "AB", "AABAC")):
    row, column = divmod(n, 2)
    ax = panel(fig, 0.72 + 3.3 * column, 4.55 - 3.35 * row, 2.85, 2.6)
    ax.plot(*a.T, color=PALE, lw=0.35, zorder=1, rasterized=True)
    seen = {}
    for z in loops(proved[w]):
        l = int(np.searchsorted(turn, coordinate(z[0])[0])); q = plane(z); ax.plot(*q.T, color=COLOR[l], lw=2.0, zorder=3); seen.setdefault(l, q)
    ax.plot(*plane(proved[w]["section_points"]).T, "o", color=DARK, ms=5.5, zorder=6)
    ax.set(xlim=(a[:, 0].min() - dx, a[:, 0].max() + dx), ylim=(a[:, 1].min() - dy, a[:, 1].max() + dy), xlabel="first component", yticks=[-0.5, 0, 0.5, 1])
    ax.set_ylabel("second component" if column == 0 else "", labelpad=1)
    for l, q in seen.items():
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(ax.transData.transform(q), axis=0).T))]; direction(ax, *q.T, q[np.searchsorted(s, 0.42 * s[-1])], COLOR[l])
    ax.set_title(f"({'abc'[n]}) orbit {w}", loc="left")

ax = panel(fig, 4.02, 1.2, 2.85, 2.6)
size = v.std(); x, y, (c1, c2) = v[:-1] / size, v[1:] / size, turn / size
for l, i in enumerate((x < c1, (x >= c1) & (x < c2), x >= c2)):
    ax.plot(x[i], y[i], ".", color=COLOR[l], ms=4.2, mew=0, zorder=3, rasterized=True)
ax.plot([-2, 3], [-2, 3], color=DARK, lw=1.0, zorder=1)
for c in (c1, c2):
    ax.axvline(c, color=DARK, lw=1.0, ls=DASH, zorder=1)
w = coordinate(proved["AABAC"]["section_points"]) / size; w = np.r_[w, w[0]]
path = np.array([(w[0], w[0])] + [p for q, r in zip(w[:-1], w[1:]) for p in ((q, r), (r, r))])
ax.plot(*path.T, color=PURPLE, lw=1.5, zorder=4)
for p, q in zip(path[:-1], path[1:]):
    if np.hypot(*(q - p)) > 0.7:
        ax.annotate("", (p + q) / 2 + 1e-3 * (q - p), xytext=p, zorder=7, arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.28", mutation_scale=11, color=PURPLE, lw=0, shrinkA=0, shrinkB=0))
top = y.max() + 0.55
ax.set(xlim=(x.min() - 0.15, x.max() + 0.15), ylim=(y.min() - 0.15, top), xlabel="$v_j$", xticks=[-1, 0, 1, 2], yticks=[-1, 0, 1, 2])
ax.set_ylabel("$v_{j+1}$", labelpad=-2)
for letter, p, c in zip("ABC", ((x.min() + c1) / 2, (c1 + c2) / 2, (c2 + x.max()) / 2), COLOR):
    ax.text(p, top - 0.27, letter, color=c, ha="center", va="center", fontsize=13)
ax.set_title("(d) return map", loc="left")
line = lambda color, label, width=2.2, **more: Line2D([], [], color=color, lw=width, label=label, **more)
legend(fig, [line(c, f"loop {n}") for c, n in zip(COLOR, "ABC")] + [line(DARK, "section", 0, marker="o", ms=5.5), line(PURPLE, "path of AABAC", 1.5), line(PALE, "attractor", 3)],
       0.5, columnspacing=0.85, handlelength=1.5, handletextpad=0.4)
fig.savefig(ROOT / "docs" / "orbits.png", dpi=240)
