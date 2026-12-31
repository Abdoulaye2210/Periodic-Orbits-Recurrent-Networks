"""Tables, numbers and figure of the comparison of the searches for R24 (results/search_stats_R24.json,
written by compare_search.py and adaptive_search.py), with the certified orbits of results/certified_R24.json.
Run after analyze.py (it replaces the figure fig_counts)."""
import os, sys, json, pickle, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE); sys.path.insert(0, HERE)
from config import RES
TEX = os.path.join(ROOT, "tables"); FIG = os.path.join(ROOT, "figs")
from pubstyle import BLACK, GRAY, LIGHT, WHITE, BLUE, ORANGE, PURPLE, GREEN, panel
from matplotlib.lines import Line2D

ROWS = [("close", "close returns"), ("c_random", "random segments"), ("pca1", "linear coordinate"),
        ("c_pc1nn1", "linear coordinate, neural map"), ("c_kpca1", "kernel principal component"),
        ("c_learned1", "learned latent map"), ("c_rollout1_S4", "learned, rollout loss"),
        ("adaptive1", "learned, adaptive training")]
OOS = [("c_pca1@B", "linear coordinate"), ("c_learned1@B", "learned latent map")]


def good(v):
    return v["success"] and v.get("minimal_period") and v.get("hyperbolic") and v.get("itinerary_ok")


def key_of(o):
    return "%d:%.9f:%.9f" % (o["k"], o["T"], o["Y"][0][0])


def main():
    st = json.load(open(os.path.join(RES, "search_stats_R24.json")))
    store = pickle.load(open(os.path.join(RES, "orbits_R24.pkl"), "rb")); OS = store["OS"]
    cert = json.load(open(os.path.join(RES, "certified_R24.json")))
    certified = {k for k, v in cert.items() if good(v)}
    # sets of orbits found by each search (close and pca1 are deterministic: their sets are those of the store)
    sets = {}
    for lab, _ in ROWS + OOS:
        if lab not in st:
            continue
        if "found" in st[lab]:
            sets[lab] = set(st[lab]["found"])
        else:
            sets[lab] = {key_of(o) for o in OS.orbits if lab in o["methods"]}
    allk = set().union(*sets.values())
    assert allk <= certified, sorted(allk - certified)[:5]
    union_main = set().union(*[sets[l] for l, _ in ROWS + OOS if l in sets])
    kmap = {k: int(k.split(":")[0]) for k in allk | certified}
    rows = []; nums = {}
    def total(lab, f):
        t = st[lab]["total"]
        return t.get(f, 0)
    for lab, name in ROWS + [("", "")] + OOS:
        if lab == "":
            rows.append(r"\midrule")
            rows.append(r"\multicolumn{8}{@{}l}{\emph{fitted to the second trajectory}}\\")
            continue
        if lab not in st:
            continue
        S = sets[lab]; t = st[lab]["total"]
        others = set().union(*[sets[l] for l, _ in ROWS + OOS if l in sets and l != lab])
        only = len(S - others)
        k13 = sum(1 for k in S if kmap[k] == 13)
        tr = t.get("train_time", 0.0)
        if lab == "adaptive1":      # round 0 starts from the model of the search "learned latent map"
            tr += st["c_learned1"]["total"].get("train_time", 0.0)
        cells = [name, ("%.0f" % tr) if tr > 0.5 else "--", "%d" % t["runs"], "%d" % t["converged"], "%d" % len(S),
                 "%d" % k13, "%d" % t["iters"], "%d" % t["evals"]]
        rows.append(" & ".join(cells) + r" \\")
        nums[lab] = dict(runs=t["runs"], conv=t["converged"], orbits=len(S), k13=k13, iters=t["iters"],
                         evals=t["evals"], time=t["time"], train=tr, only=only)
    rows.append(r"\midrule")
    k13u = sum(1 for k in union_main if kmap[k] == 13)
    rows.append(" & ".join(["all searches", "", "", "", "%d" % len(union_main), "%d" % k13u, "", ""]) + r" \\")
    open(os.path.join(TEX, "tab_R_compare.tex"), "w").write("\n".join(rows) + "\n")
    # ---------------- numbers for the text
    def mac(name, val):
        return "\\newcommand{\\%s}{%s}\n" % (name, val)
    out = ""
    short = {"close": "Close", "c_random": "Rand", "pca1": "Lin", "c_pc1nn1": "LinNN", "c_kpca1": "Kpca",
             "c_learned1": "Learn", "c_rollout1_S4": "Roll", "adaptive1": "Adapt", "c_pca1@B": "LinB",
             "c_learned1@B": "LearnB"}
    for lab, d in nums.items():
        s = short[lab]
        out += mac("Cmp%sRuns" % s, d["runs"]) + mac("Cmp%sOrbits" % s, d["orbits"]) + mac("Cmp%sThirteen" % s, d["k13"])
        out += mac("Cmp%sTime" % s, "%.0f" % d["time"]) + mac("Cmp%sEvals" % s, d["evals"])
        out += mac("Cmp%sConv" % s, d["conv"]) + mac("Cmp%sFail" % s, d["runs"] - d["conv"])
        out += mac("Cmp%sIters" % s, d["iters"])
        if d["only"] is not None:
            out += mac("Cmp%sOnly" % s, d["only"])
        if d["train"] > 0.5:
            out += mac("Cmp%sTrain" % s, "%.0f" % d["train"])
    out += mac("CmpUnion", len(union_main)) + mac("CmpUnionThirteen", k13u)
    # learned map: which orbits does it miss among those of the linear coordinate, and conversely
    if "c_learned1" in sets and "pca1" in sets:
        out += mac("CmpLinNotLearn", len(sets["pca1"] - sets["c_learned1"]))
        out += mac("CmpLearnNotLin", len(sets["c_learned1"] - sets["pca1"]))
    if "c_learned1@B" in sets and "c_learned1" in sets:
        out += mac("CmpLearnBsame", len(sets["c_learned1@B"] & sets["c_learned1"]))
        out += mac("CmpLearnBnew", len(sets["c_learned1@B"] - sets["c_learned1"]))
    if "c_pca1@B" in sets and "pca1" in sets:
        out += mac("CmpLinBsame", len(sets["c_pca1@B"] & sets["pca1"]))
        out += mac("CmpLinBnew", len(sets["c_pca1@B"] - sets["pca1"]))
        out += mac("CmpLinAnotB", len(sets["pca1"] - sets["c_pca1@B"]))
        onlyB = sets["c_pca1@B"] - set().union(*[sets[l] for l, _ in ROWS + OOS if l in sets and l != "c_pca1@B"])
        out += mac("CmpLinBonly", len(onlyB))
        if onlyB:
            kk = sorted(onlyB)[0]
            out += mac("CmpLinBonlyK", kk.split(":")[0]) + mac("CmpLinBonlyT", "%.2f" % float(kk.split(":")[1]))
    if "adaptive1" in st:
        rr = st["adaptive1"]["rounds"]
        for i, r in enumerate(rr):
            out += mac("Adapt%sRuns" % "ABC"[i], r["runs"]) + mac("Adapt%sNew" % "ABC"[i], r["new_orbits"])
            out += mac("Adapt%sFailed" % "ABC"[i], r["failed"]) + mac("Adapt%sPairs" % "ABC"[i], r["new_pairs"])
    foos = os.path.join(RES, "oos_R24.json")
    if os.path.exists(foos):
        oo = json.load(open(foos))
        for lab, s in (("pca1", "Lin"), ("c_learned1", "Learn"), ("c_rollout1_S4", "Roll")):
            if lab in oo:
                out += mac("Oos%sA" % s, "%.4f" % oo[lab]["err_A"]) + mac("Oos%sB" % s, "%.4f" % oo[lab]["err_B"])
    # one-step errors of the binned maps in the first principal component and in the first kernel component
    import compare_search as CS
    from eval_oos import binned_errors
    from sklearn.decomposition import KernelPCA
    Y, kap = CS.load_sec("R24", "A"); mu = Y.mean(0); X = Y - mu
    U_, S_v, Vt = np.linalg.svd(X[:20000], full_matrices=False)
    size = float(np.sqrt(np.mean(np.sum(X ** 2, 1))))
    e1, e2 = binned_errors(X @ Vt[0], Y, X @ Vt[0], Y)
    out += mac("ErrLinA", "%.3f" % (e2 / size))
    r = min(X.shape[1], 8); Zr = (X @ Vt[:r].T) / (S_v[0] / np.sqrt(min(len(X), 20000)))
    rng = np.random.default_rng(1); sub = Zr[rng.choice(len(Zr), 3000, replace=False)]
    errs = []
    for f in (1.0, 0.5, 0.25):
        sig = st["c_kpca1"]["extra"]["sigma"] * f
        kp = KernelPCA(n_components=1, kernel="rbf", gamma=1.0 / (2 * sig ** 2), random_state=1).fit(sub)
        v = kp.transform(Zr)[:, 0]
        errs.append(binned_errors(v, Y, v, Y)[1] / size)
    out += mac("ErrKpcaA", "%.2f" % errs[0]) + mac("ErrKpcaMin", "%.2f" % min(errs))
    open(os.path.join(TEX, "numbers3.tex"), "w").write(out)
    print(out)
    # ---------------- figure: distinct orbits per k for four searches, R24 (a) and Z3 (b)
    sZ = pickle.load(open(os.path.join(RES, "orbits_ZN3.pkl"), "rb"))
    certZ = json.load(open(os.path.join(RES, "certified_ZN3.json")))
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.1))
    marks = [("close", "close returns", dict(marker="s", mfc="none", mec=BLUE, ms=6, ls="none", mew=1.1)),
             ("c_random", "random segments", dict(marker="^", mfc="none", mec=GREEN, ms=6, ls="none", mew=1.1)),
             ("pca1", "linear coordinate", dict(marker="x", color=ORANGE, ms=6.5, ls="none", mew=1.3)),
             ("c_learned1", "learned latent map", dict(marker="o", mfc=PURPLE, mec=PURPLE, ms=4.0, ls="none"))]
    ax = axs[0]
    cu = {}
    for k in union_main:
        cu[kmap[k]] = cu.get(kmap[k], 0) + 1
    ks = sorted(cu); ax.semilogy(ks, [cu[k] for k in ks], color=LIGHT, lw=1.4, zorder=0, label="all searches")
    # prime orbit growth e^{hk}/k with the entropy estimate h = (1/13) log N_13 of Section 5.3
    Nk = {k: sum(d * cu.get(d, 0) for d in range(1, k + 1) if k % d == 0) for k in range(1, 14)}
    h = math.log(Nk[13]) / 13
    kk = np.linspace(4.5, 13.5, 50)
    ax.semilogy(kk, np.exp(h * kk) / kk, color=BLACK, lw=0.9, ls=(0, (6, 3)), zorder=0,
                label=r"$e^{hk}/k$, $h=%.2f$" % h)
    for lab, name, sty in marks:
        if lab not in sets:
            continue
        c = {}
        for k in sets[lab]:
            c[kmap[k]] = c.get(kmap[k], 0) + 1
        ks = sorted(c)
        ax.semilogy(ks, [c[k] for k in ks], label=name, **sty)
    ax.set_xlabel(r"number of crossings $k$"); ax.set_xlim(0.5, 13.5); ax.set_xticks(range(1, 14, 2))
    ax.set_ylim(0.7, 150)
    ax.set_ylabel("distinct orbits")
    panel(ax, r"(a) $\mathrm{R}_{24}$")
    ax.legend(loc="upper left", labelspacing=0.35, handlelength=1.8)
    ax = axs[1]
    OSZ = sZ["OS"]
    call = OSZ.count(); ks = [k for k in range(1, 9) if call.get(k, 0) > 0]
    ax.semilogy(ks, [call[k] for k in ks], color=LIGHT, lw=1.4, zorder=0, label="all searches")
    for lab, name, sty in (("close", "close returns", marks[0][2]), ("learned1", "learned map, $p=2$", marks[3][2])):
        c = OSZ.count(lab); ks = [k for k in range(1, 9) if c.get(k, 0) > 0]
        ax.semilogy(ks, [c[k] for k in ks], label=name, **sty)
    ax.set_xlabel(r"number of crossings $k$"); ax.set_xlim(0.5, 8.5); ax.set_xticks(range(1, 9))
    ax.set_ylim(0.7, 150)
    panel(ax, r"(b) $\mathrm{Z}_3$")
    ax.legend(loc="upper left", labelspacing=0.35, handlelength=1.8)
    fig.tight_layout(pad=0.5, w_pad=1.6)
    fig.savefig(os.path.join(FIG, "fig_counts.pdf")); fig.savefig(os.path.join(FIG, "fig_counts.png"), dpi=150)
    plt.close(fig)


def section_c():
    """the same network with the section {z_5 = -1}: one-step errors of the coordinates and search results"""
    fst = os.path.join(RES, "search_stats_R24c.json")
    if not os.path.exists(fst):
        return
    import compare_search as CS
    from eval_oos import binned_errors
    st = json.load(open(fst))
    store = pickle.load(open(os.path.join(RES, "orbits_R24c.pkl"), "rb")); OS = store["OS"]
    cert = json.load(open(os.path.join(RES, "certified_R24.json")))
    periods = np.array(sorted(v["period"] for v in cert.values() if good(v)))
    Y, kap = CS.load_sec("R24c", "A"); mu = Y.mean(0); X = Y - mu
    U_, S_v, Vt = np.linalg.svd(X[:20000], full_matrices=False)
    size = float(np.sqrt(np.mean(np.sum(X ** 2, 1))))
    err = {}
    e1, e2 = binned_errors(X @ Vt[0], Y, X @ Vt[0], Y); err["pca1"] = e2 / size
    for lab in ("c_learned1", "c_learned2"):
        f = os.path.join(RES, "model_R24c_%s.pkl" % lab)
        if os.path.exists(f):
            d = pickle.load(open(f, "rb"))
            Z = ((Y - d["mu"]) @ d["Vt"].T) / d["scale"]
            rec, pred, lat = d["M"].errors(Z[:-1], Z[1:])
            err[lab] = pred * d["scale"] / size
    if "c_kpca1" in st:
        # the binned map of the kernel coordinate, as in compare_search.py
        from sklearn.decomposition import KernelPCA
        r = min(X.shape[1], 8); Zr = (X @ Vt[:r].T) / (S_v[0] / np.sqrt(min(len(X), 20000)))
        sig = st["c_kpca1"]["extra"]["sigma"]
        rng = np.random.default_rng(1); sub = Zr[rng.choice(len(Zr), 3000, replace=False)]
        kp = KernelPCA(n_components=1, kernel="rbf", gamma=1.0 / (2 * sig ** 2), random_state=1).fit(sub)
        v = kp.transform(Zr)[:, 0]
        e1, e2 = binned_errors(v, Y, v, Y); err["c_kpca1"] = e2 / size
    K = 10
    rows = []; out = ""
    names = [("close", "close returns"), ("pca1", "linear coordinate"), ("c_kpca1", "kernel principal component"),
             ("c_learned1", "learned latent map, $s=1$"), ("c_learned2", "learned latent map, $s=2$")]
    sets = {}
    for lab, name in names:
        if lab not in st:
            continue
        S = set(st[lab]["found"]) if "found" in st[lab] else {key_of(o) for o in OS.orbits if lab in o["methods"]}
        sets[lab] = S
        t = st[lab]["total"]
        Ts = [float(k.split(":")[1]) for k in S]
        matched = sum(1 for T in Ts if np.min(np.abs(periods - T)) < 1e-6 * T)
        kmax = sum(1 for k in S if int(k.split(":")[0]) == K)
        e = err.get(lab)
        rows.append(" & ".join([name, ("%.3f" % e) if e is not None else "--", "%d" % t["runs"], "%d" % t["converged"],
                                "%d" % len(S), "%d" % kmax, "%d" % matched, "%d" % t["evals"]]) + r" \\")
        sh = {"close": "Close", "pca1": "Lin", "c_kpca1": "Kpca", "c_learned1": "Learn", "c_learned2": "LearnTwo"}[lab]
        out += "\\newcommand{\\Sec%sOrbits}{%d}\n\\newcommand{\\Sec%sRuns}{%d}\n" % (sh, len(S), sh, t["runs"])
        out += "\\newcommand{\\Sec%sTen}{%d}\n\\newcommand{\\Sec%sMatched}{%d}\n" % (sh, kmax, sh, matched)
        if e is not None:
            out += "\\newcommand{\\Sec%sErr}{%.2f}\n" % (sh, e)
    allS = set().union(*sets.values()) if sets else set()
    rows.append(r"\midrule")
    Ts = [float(k.split(":")[1]) for k in allS]
    matched = sum(1 for T in Ts if np.min(np.abs(periods - T)) < 1e-6 * T)
    rows.append(" & ".join(["all searches", "", "", "", "%d" % len(allS),
                            "%d" % sum(1 for k in allS if int(k.split(":")[0]) == K), "%d" % matched, ""]) + r" \\")
    out += "\\newcommand{\\SecAllOrbits}{%d}\n\\newcommand{\\SecAllMatched}{%d}\n" % (len(allS), matched)
    out += "\\newcommand{\\SecTbar}{%.2f}\n" % float(np.mean(np.diff(np.load(os.path.join(
        os.path.dirname(RES), "data", "sec_R24c.npz"))["T"])))
    out += "\\newcommand{\\SecRatio}{%.2f}\n" % (S_v[1] / S_v[0])
    out += "\\newcommand{\\SecRefTen}{%d}\n" % sum(1 for k, v in cert.items() if good(v) and int(k.split(":")[0]) <= K)
    open(os.path.join(TEX, "tab_R24c.tex"), "w").write("\n".join(rows) + "\n")
    # figure: the section points (a), the return map in the first principal component (b), and in the learned
    # latent coordinate (c)
    f = os.path.join(RES, "model_R24c_c_learned1.pkl")
    if os.path.exists(f):
        d = pickle.load(open(f, "rb"))
        Z = ((Y - d["mu"]) @ d["Vt"].T) / d["scale"]
        u = d["M"].E(Z)[:, 0]
        w = X @ Vt[:2].T
        fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.6))
        ax = axs[0]; ax.plot(w[::2, 0], w[::2, 1], "o", ms=1.2, mfc=GRAY, mec=GRAY, mew=0, rasterized=True)
        ax.set_xlabel(r"$w_1$"); ax.set_ylabel(r"$w_2$")
        panel(ax, "(a) section points")
        ax = axs[1]; v = w[:, 0]
        ax.plot(v[:-1:2], v[1::2], "o", ms=1.2, mfc=GRAY, mec=GRAY, mew=0, rasterized=True)
        ax.plot([v.min(), v.max()], [v.min(), v.max()], color=BLACK, lw=0.8, ls=(0, (5, 3)))
        ax.set_xlabel(r"$v_j$"); ax.set_ylabel(r"$v_{j+1}$")
        panel(ax, "(b) first principal component")
        ax = axs[2]
        g = np.linspace(u.min(), u.max(), 600)[:, None]
        ax.plot(u[:-1:2], u[1::2], "o", ms=2.0, mfc=LIGHT, mec=LIGHT, mew=0, rasterized=True)
        ax.plot(g[:, 0], d["M"].Phi(g)[:, 0], color=BLUE, lw=1.1)
        ax.plot([u.min(), u.max()], [u.min(), u.max()], color=BLACK, lw=0.8, ls=(0, (5, 3)))
        ax.set_xlabel(r"$u_j$"); ax.set_ylabel(r"$u_{j+1}$")
        panel(ax, r"(c) learned coordinate, $\Phi$")
        fig.tight_layout(pad=0.4, w_pad=1.0)
        fig.savefig(os.path.join(FIG, "fig_R24c.pdf")); fig.savefig(os.path.join(FIG, "fig_R24c.png"), dpi=150)
        plt.close(fig)
    open(os.path.join(TEX, "numbers3.tex"), "a").write(out)
    print(out)


if __name__ == "__main__":
    main()
    section_c()
