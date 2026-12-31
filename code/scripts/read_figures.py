"""Reading a finished drawing, for audit_figures.py (the same file for both papers).

Every object of a drawing has a name (its gid).  The functions give the points and the style of the objects with a name, and check three things that
do not depend on the mathematics: the legend shows each object in its colour, line style and symbol, the arrow of every text ends at the object that
the text names, and the arrowheads on the curves have the direction of the motion."""
import re
import numpy as np
from matplotlib.colors import to_hex
from matplotlib.patches import Rectangle
from matplotlib.path import Path
from matplotlib.text import Text
CHECKED = [0, 0]                                                  # number of checks, number of wrong ones


def expect(what, ok, info=""):
    CHECKED[0] += 1; CHECKED[1] += not ok; print("  %s %s%s" % ("ok   " if ok else "WRONG", what, (": " + info) if info else ""), flush=True)


class Curve:
    """a curve or a set of symbols: its name, its points and its style"""
    def __init__(s, l):
        s.name, s.x, s.y = l.get_gid(), np.asarray(l.get_xdata(), float), np.asarray(l.get_ydata(), float); s.P = np.column_stack([s.x, s.y]); s.marker = l.get_marker() if l.get_marker() not in ("None", None, "") else ""; s.ls = l.get_linestyle(); s.lw = l.get_linewidth(); s.ms = l.get_markersize()
        s.dash = tuple(l._unscaled_dash_pattern[1] or ()); s.color = to_hex(l.get_color()) if s.ls != "None" else to_hex(l.get_markeredgecolor()); s.face = to_hex(l.get_markerfacecolor())


def curves(ax, *names): return [c for c in map(Curve, ax.lines) if not names or c.name in names]


def one(ax, name):
    """the only curve with this name"""
    c = curves(ax, name)
    if len(c) != 1: raise ValueError("%d curves with the name %s" % (len(c), name))
    return c[0]


def points(ax, *names): return np.vstack([c.P for c in curves(ax, *names)])
def letters(ax):
    """the letters of the word above the panel, with their colours"""
    T = [t for b in ax.get_children() if b.get_gid() == "word" for t in b.findobj(Text)]; return [(m.group(1), to_hex(t.get_color())) for t in T for m in [re.fullmatch(r"\$\\mathtt\{(\w)\}\$", t.get_text())] if m]


def heading(ax):
    """the text above the panel: its title, or the words in several colours that stand in its place"""
    return ax.get_title(loc="left") or "".join(t.get_text() for b in ax.get_children() if b.get_gid() == "word" for t in b.findobj(Text))


def areas(ax, name): return [c for c in ax.collections if c.get_gid() == name]
def bounds(p): return p.get_x(), p.get_x() + p.get_width(), p.get_y(), p.get_y() + p.get_height()
def boxes(ax, *names): return [p for p in ax.patches if isinstance(p, Rectangle) and p.get_gid() in names]
def extent(ax): return np.array([ax.get_xlim()[1] - ax.get_xlim()[0], ax.get_ylim()[1] - ax.get_ylim()[0]])
def at(x, y, eps=1e-6): return lambda a, b: abs(a - x) < eps * max(1, abs(x)) and abs(b - y) < eps * max(1, abs(y))


# ------------------------------------------------------------------------------------------------ legends
def key(fig, leg=None):
    """the legend: text -> curve or patch"""
    return {t.get_text(): (Curve(h) if hasattr(h, "get_xdata") else h) for g in (fig.legends if leg is None else [leg]) for t, h in zip(g.get_texts(), g.legend_handles)}


def filled(ax, name):
    """colours of the inside and of the edge of the filled objects with a name: areas, curves drawn as bands, boxes"""
    L = [l for l in ax.lines if l.get_gid() == name]; out = [(to_hex(c.get_facecolor()[0]), to_hex(c.get_edgecolor()[0]) if len(c.get_edgecolor()) else None) for c in areas(ax, name)]
    if out and L: return [(f, to_hex(l.get_color())) for f, _ in out for l in L]                      # an area under a curve
    if L: same = [l for l in ax.lines if np.array_equal(l.get_xydata(), L[-1].get_xydata())]; out.append((to_hex(L[-1].get_color()), to_hex(max(same, key=lambda l: l.get_linewidth()).get_color())))
    return out + [(to_hex(q.get_facecolor()), to_hex(p.get_edgecolor())) for p in boxes(ax, name) for q in boxes(ax, None) if q.get_fill() and bounds(q) == bounds(p)]


def check_legend(fig, what, E, axes=None, leg=None):
    """E: entry of the legend -> names of the objects that it stands for, None for the arrowheads, or a function that compares the entry itself"""
    K = key(fig, leg); bad = sorted(set(K) ^ set(E)); axes = axes or fig.axes; m = 0
    for t, names in E.items():
        if t not in K or names is None: continue
        if callable(names): m += 1; bad += [] if names(K[t]) else [t]; continue
        for nm in (names,) if isinstance(names, str) else names:
            h = K[t]
            if isinstance(h, Curve): ok = [c.color == h.color and (c.ls, c.dash, c.marker) == (h.ls, h.dash, h.marker) and (not h.marker or c.face == h.face) for ax in axes for c in curves(ax, nm)] + [to_hex(c.get_color()[0]) == h.color for ax in axes for c in areas(ax, nm) if hasattr(c, "get_segments")]
            else: ok = [q == (to_hex(h.get_facecolor()), to_hex(h.get_edgecolor())) for ax in axes for q in filled(ax, nm)]
            m += len(ok); bad += [] if ok and all(ok) else [t]
    expect("%s: the %d entries of the legend have the colours, line styles and symbols of the objects that they name" % (what, len(K)), not bad and m > 0, "%d objects" % m if not bad else str(bad))


# ------------------------------------------------------------------------------------------------ texts and arrows
def on_paper(ax, name):
    """the objects with a name, in points on the paper: vertices, half of the width, and whether the object is a line, a set of symbols or an area"""
    f = 72.0 / ax.figure.dpi; line = lambda l: l.get_linestyle() != "None"; out = [(l.get_transform().transform(l.get_xydata()) * f, l.get_linewidth() / 2 if line(l) else l.get_markersize() / 2, "line" if line(l) else "symbols") for l in ax.lines if l.get_gid() == name and len(l.get_xdata())]
    out += [(p.get_transform().transform_path(p.get_path()).vertices * f, p.get_linewidth() / 2, "line") for p in ax.patches if p.get_gid() == name]
    return out + [(ax.transData.transform(q.vertices) * f, 0.0, "area" if len(q.vertices) > 2 else "line") for c in areas(ax, name) for q in c.get_paths()]


def distance(q, P, r, kind):
    """distance of the point q from an object of on_paper"""
    if kind == "area" and Path(P).contains_point(q): return 0.0
    if kind == "symbols" or len(P) == 1: return np.nanmin(np.hypot(*(P - q).T)) - r
    A, D = P[:-1], np.diff(P, axis=0); t = np.clip(((q - A) * D).sum(1) / np.maximum((D * D).sum(1), 1e-30), 0, 1); return np.nanmin(np.hypot(*(A + t[:, None] * D - q).T)) - r


def check_texts(fig, what, E, free=()):
    """E: (panel, text, name of the object) and possibly a condition on the end of the arrow; free: (panel, text, condition) for the texts without an arrow"""
    A = [(k, t) for k, ax in enumerate(fig.axes) for t in ax.texts if (t.get_gid() or "").startswith("label:")]; T = [(k, t) for k, ax in enumerate(fig.axes) for t in ax.texts if t.get_text() and t.get_gid() is None]; bad, worst, used = [], 0.0, set()
    for k, t in A:
        ax = fig.axes[k]; rows = [e for e in E if e[0] == k and e[1] == t.get_text()]; O = on_paper(ax, rows[0][2]) if rows else []
        if not O: bad.append((k, t.get_text())); continue
        d = min(distance(ax.transData.transform(t.xy) * 72.0 / ax.figure.dpi, *o) for o in O); worst = max(worst, d); used |= {id(e) for e in rows}; ok = t.get_gid() == "label:" + rows[0][2] and d < 1.0 and t.arrow_patch.shrinkB < max(r for _, r, _ in O) + 3.0
        if not ok or (len(rows[0]) > 3 and not any(e[3](*t.xy) for e in rows)): bad.append((k, t.get_text()))
    bad += [e[:2] for e in E if id(e) not in used]; expect("%s: the %d arrows of the texts end at the objects that the texts name" % (what, len(A)), len(A) > 0 and not bad, "largest distance %.1f pt" % max(worst, 0) if not bad else str(bad))
    if free or T:
        rows = {(k, s): c for k, s, c in free}; bad = sorted({(k, t.get_text()) for k, t in T} ^ set(rows)) + [(k, t.get_text()) for k, t in T if (k, t.get_text()) in rows and not rows[k, t.get_text()](*t.get_position())]; expect("%s: the %d texts without an arrow stand where their statement is true" % (what, len(T)), not bad, str(bad) if bad else "")


def heads(ax): return [(np.array(a.xyann, float), np.array(a.xy, float)) for a in ax.texts if a.get_text() == "" and getattr(a, "arrow_patch", None) is not None]


def check_heads(ax, name, field=None, arcs=None):
    """every arrowhead has the direction of the motion, given by a field, or by own arcs that are run through in this direction, in the coordinates of the panel"""
    T = ax.transData.transform; bad = 0; H = heads(ax); own = [T(P) for P in arcs or []]
    for p, q in H:
        m = (p + q) / 2; e = T(q) - T(p)
        if own: P, i = min(((P, int(np.argmin(np.hypot(*(P - T(m)).T)))) for P in own), key=lambda z: np.hypot(*(z[0][z[1]] - T(m)))); i = min(max(i, 2), len(P) - 3); d = P[i + 2] - P[i - 2]; bad += np.hypot(*(P[i] - T(m))) > 2.5 * ax.figure.dpi / 72
        else: f = np.array(field(m)); d = T(m + 1e-6 * f / np.abs(f).max() * extent(ax)[np.argmax(np.abs(f))]) - T(m)
        bad += d @ e < 0.9 * np.hypot(*d) * np.hypot(*e)
    expect("%s: %d arrowheads have the direction of the motion" % (name, len(H)), len(H) > 0 and bad == 0)
