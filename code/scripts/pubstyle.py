"""Common style of the figures of both papers, in the manner of a plot made for a mathematics journal: white background, boxed axes with ticks
inside, and Computer Modern letters, as in the text of the papers.  Every kind of curve has a soft colour of its own, neither dark nor pale.
Trajectories in the background are light gray, diagonals and other lines of reference are gray.  Curves are plain lines, without symbols at the
computed values.  Words with thin gray arrows say on the panels what each curve is, and the tip of every arrow touches the curve or the symbol that
the words name.  The legend stands below the panels, outside the plotting areas, so that it covers no curve.
The papers print the figures at 85 percent of the size at which they are drawn, so that the letters there are a little smaller than the text."""
import logging
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.patches import Patch
from matplotlib.patheffects import Stroke
from matplotlib.text import Annotation
from matplotlib.transforms import IdentityTransform, ScaledTranslation
for m in ("fontTools", "matplotlib.font_manager"):                  # no messages about the dates and the weights in the font files
    logging.getLogger(m).setLevel(logging.ERROR)

for f in ("cmunrm.ttf", "cmunti.ttf", "cmunbx.ttf"):                # CMU Serif (package fonts-cmu); without it matplotlib takes its own cmr10
    p = os.path.join("/usr/share/fonts/truetype/cmu", f)
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)

TEXT, ARROW, FRAME = "#262626", "#5A5A5A", "#7D7D7D"   # text; arrows of the words; frames and ticks
WORDS = 11.4                         # size of the words on the panels
matplotlib.rcParams.update({
    "font.family": "serif", "font.serif": ["CMU Serif", "cmr10", "DejaVu Serif"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 11.4, "axes.labelsize": 12.8, "xtick.labelsize": 10.8, "ytick.labelsize": 10.8, "legend.fontsize": 11.2, "axes.titlesize": 12.0,
    "axes.linewidth": 0.8, "lines.linewidth": 1.6, "lines.solid_joinstyle": "round", "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 4.2, "ytick.major.size": 4.2, "xtick.minor.size": 2.6, "ytick.minor.size": 2.6, "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
    "axes.edgecolor": FRAME, "xtick.color": FRAME, "ytick.color": FRAME, "xtick.labelcolor": TEXT, "ytick.labelcolor": TEXT, "text.color": TEXT, "axes.labelcolor": TEXT, "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42,
})

# The colours have about the same brightness, in the middle between dark and pale.  Curves that meet in a panel also differ by the words beside them,
# by the line style or by their place, so that the figures can be read in a copy without colours.
BLUE, ORANGE, GREEN, PURPLE, RED, YELLOW = "#3F8FD2", "#E97A35", "#43A660", "#A06CC8", "#E0525F", "#F0BC48"
INK = "#5A5A5A"                      # marked points
REF = "#8A8A8A"                      # dashed and dotted lines of reference
GRAY = "#9A9A9A"                     # diagonals and other auxiliary lines
LIGHT = "#B4B4B4"                    # density of a trajectory
FAINT = "#D9D9D9"                    # trajectories in the background
PALE = {BLUE: "#D8E9F7", ORANGE: "#FCE4D5", GREEN: "#DFF1E3", PURPLE: "#EEE3F6", RED: "#FADDE0", YELLOW: "#FCEFC9", GRAY: "#EEEEEE"}      # small filled areas
WASH = {BLUE: "#F1F7FD", ORANGE: "#FEF5EF", YELLOW: "#FFFAEB", GRAY: "#F7F7F7"}      # large filled areas
WHITE = "#FFFFFF"
DASH = (0, (4.5, 2.6))
DOT = (0, (1.2, 1.4))
LINE = dict(color=REF, lw=1.1, ls=DASH)                             # switching lines, thresholds, reference values
HEAD = "-|>,head_length=0.55,head_width=0.26"                       # head of an arrow on a curve: direction of the motion
LEAD = "-|>,head_length=0.52,head_width=0.21"                       # head of the arrow that belongs to words


def panel(ax, label, word="", colours=None, after=""):
    """panel label above the axes, on the left, outside the plotting area; the letters of the word that follows it, if there is one, have the
    colours of the curves that belong to them"""
    if not word: ax.set_title(label, loc="left", pad=5); return
    size = matplotlib.rcParams["axes.titlesize"]; ax.word = word; parts = [TextArea(label + " ", textprops=dict(fontsize=size))] + [TextArea(r"$\mathtt{%s}$" % c, textprops=dict(fontsize=size * 1.04, color=colours[c])) for c in word] + ([TextArea(after, textprops=dict(fontsize=size))] if after else [])
    b = AnchoredOffsetbox(loc="lower left", child=HPacker(children=parts, align="baseline", pad=0, sep=0), pad=0, borderpad=0, frameon=False, bbox_to_anchor=(0, 1), bbox_transform=ax.transAxes + ScaledTranslation(0, (5 - 0.25 * size) / 72, ax.figure.dpi_scale_trans))
    b.set_gid("word"); b.set_clip_on(False); ax.add_artist(b)


# ---------------------------------------------------------------- words and arrows on the panels
def tag(ax, x, y, text, size=WORDS, ha="center", va="center", z=20, halo=2.8, back=WHITE, color=TEXT, **kw):
    """words at the point (x, y); an edge in the colour of the background keeps the letters readable over a trajectory"""
    kw = dict(dict(ha=ha, va=va, fontsize=size), **kw)
    if halo:
        ax.text(x, y, text, color=back, zorder=z - 0.2, path_effects=[Stroke(linewidth=halo, foreground=back)], gid="halo", **kw)
    return ax.text(x, y, text, color=color, zorder=z, **kw)


class Lead(Annotation):
    """a further arrow of a label: drawn from the edge of its words, without repeating the words"""
    def draw(self, renderer):
        self.update_positions(renderer); self.arrow_patch.draw(renderer)


def half_width(ax, name):
    """half of the width of the lines, or the radius of the symbols, with this name, in points: there the arrow of a label ends"""
    for l in ax.lines:
        if l.get_gid() == name:
            return l.get_linewidth() / 2 if l.get_linestyle() != "None" else (l.get_markersize() + l.get_markeredgewidth()) / 2
    for p in ax.patches:
        if p.get_gid() == name: return p.get_linewidth() / 2
    return 0.0


def label(ax, text, name, tip, at, size=WORDS, ha="center", va="center", rad=0.0, z=20, halo=2.8, back=WHITE, gap=None):
    """words at the point `at` with an arrow that ends at the point `tip` of the curve or symbol with the gid `name`, so that it touches its edge;
    tip may be a list of points, for the same words with several arrows.  audit_figures.py checks where the arrows end"""
    kw = dict(ha=ha, va=va, fontsize=size); tips = tip if np.ndim(tip) > 1 else [tip]; rads = rad if np.ndim(rad) else [rad] * len(tips); gap = max(half_width(ax, name) - 0.3, 0.0) if gap is None else gap
    if halo:
        ax.text(*at, text, color=back, zorder=z - 0.2, path_effects=[Stroke(linewidth=halo, foreground=back)], gid="halo", **kw)
    for i, (t, r) in enumerate(zip(tips, rads)):
        style = dict(arrowstyle=LEAD, mutation_scale=12.5, lw=1.0, color=ARROW, shrinkA=1.5, shrinkB=gap, connectionstyle="arc3,rad=%g" % r)
        a = (Annotation if i == 0 else Lead)(text, xy=t, xytext=at, xycoords="data", textcoords="data", arrowprops=style, zorder=z, color=TEXT, gid="label:" + name, **kw)
        a.set_transform(IdentityTransform()); ax.add_artist(a); a.set_clip_path(None)


def near(ax, x, y, p):
    """the point of the curve (x, y) that is nearest to p on the panel"""
    T = ax.transData.transform; i = int(np.argmin(np.hypot(*(T(np.column_stack([x, y])) - T(p)).T))); return float(x[i]), float(y[i])


def dot(ax, x, y, name="switching points", **kw):
    """one symbol, by default a filled circle"""
    kw = dict(dict(ms=6.2, mfc=INK, mec=INK, mew=0, zorder=9), **kw); ax.plot([x], [y], kw.pop("marker", "o"), ls="none", gid=name, **kw)


def across(ax, x, y, i, name, length=12.0, lw=1.9, color=INK, z=9):
    """a short bar across the curve (x, y) at its point number i; call it after the size and the limits of the axes are fixed"""
    P = ax.transData.transform(np.column_stack([x[i - 3:i + 4], y[i - 3:i + 4]])); d = P[-1] - P[0]
    ax.plot([x[i]], [y[i]], ls="none", marker=(2, 2, float(np.degrees(np.arctan2(d[1], d[0])))), ms=length, mew=lw, color=color, zorder=z, gid=name)


def arrow(ax, x, y, f, color=BLUE, size=15, z=8):
    """arrowhead on a curve at the fraction f of its length on the paper, or at its point nearest to f, if f is a point of the panel; call
    it after the limits of the axes are fixed"""
    P = ax.transData.transform(np.column_stack([x, y])); L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    i = np.argmin(np.hypot(*(P - ax.transData.transform(f)).T)) if np.ndim(f) else np.searchsorted(L, f * L[-1]); i = int(np.clip(i, 3, len(L) - 4)); inv = ax.transData.inverted().transform; d = P[i + 2] - P[i - 2]
    d = d / np.hypot(*d) * 0.275 * size * ax.figure.dpi / 72
    ax.annotate("", xy=inv(P[i] + d), xytext=inv(P[i] - d), zorder=z, arrowprops=dict(arrowstyle=HEAD, color=color, lw=0, mutation_scale=size, shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------- legends
def line(color, label, lw=2.1, ls="-"):
    return Line2D([], [], color=color, lw=lw, ls=ls, label=label)


def mark(marker, color, label, ms=6.4, face=None, mew=1.1):
    return Line2D([], [], ls="none", marker=marker, ms=ms, mfc=face or color, mec=color, mew=mew, label=label)


def box(face, edge, label, lw=1.1):
    return Patch(facecolor=face, edgecolor=edge, lw=lw, label=label)


STYLE = dict(frameon=False, borderaxespad=0.0, borderpad=0.0, columnspacing=1.4, handlelength=2.0, handletextpad=0.5, labelspacing=0.42)


def by_rows(items, ncol):
    """the order in which matplotlib must get the entries, so that they are read row by row"""
    return [items[i] for c in range(ncol) for i in range(c, len(items), ncol)]


def legend(fig, items, ncol, pad=0.35, w_pad=1.2, h_pad=1.0, gap=0.10, foot=0.03, **kw):
    """one legend for all the panels, centred below them; the panels are fitted into the rest of the figure"""
    H = fig.get_figheight(); leg = fig.legend(handles=by_rows(items, ncol), ncol=ncol, loc="lower center", bbox_to_anchor=(0.5, foot / H), **dict(STYLE, **kw))
    fig.canvas.draw(); b = leg.get_window_extent(); h = b.height / fig.dpi
    if b.width > fig.bbox.width: print("   LEGEND TOO WIDE by %.2f inches" % ((b.width - fig.bbox.width) / fig.dpi))
    fig.tight_layout(pad=pad, w_pad=w_pad, h_pad=h_pad, rect=(0, (foot + h + gap) / H, 1, 1)); return leg
