"""Tables, numbers and figures of the paper, from the stored search results and certificates."""
import os, sys, json, pickle, re, math
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN
from config import CASES, DATA, RES, FIG, TEX
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pubstyle import BLACK, GRAY, LIGHT, WHITE, BLUE, ORANGE, PURPLE, GREEN, DARKRED, panel
from matplotlib.lines import Line2D
GRAY = "0.6"


def sci(x, digits=1, up=True):
    if x == 0:
        return "0"
    d = Decimal(x); e = d.adjusted()
    q = (d / (Decimal(10) ** e)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_CEILING if up else ROUND_FLOOR)
    if q >= 10:
        q = (q / 10).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_CEILING if up else ROUND_FLOOR); e += 1
    return r"%s\cdot 10^{%d}" % (q, e)


def parse_ball(s):
    """'[m +/- r]' (real part only) -> (Decimal m, Decimal r)"""
    mm = re.match(r"\[([-+0-9.e]+) \+/- ([0-9.e+-]+)\]", s.strip())
    return Decimal(mm.group(1)), Decimal(mm.group(2))


def rounded(s, sig=8):
    """a rigorous short decimal enclosure 'x \\pm e' of the ball printed by Arb"""
    m, r = parse_ball(s)
    e = m.adjusted() - sig + 1
    pm = m.quantize(Decimal(1).scaleb(e), rounding=ROUND_HALF_EVEN)
    err = abs(m - pm) + r
    return "%s" % pm, err


def load(name):
    store = pickle.load(open(os.path.join(RES, "orbits_%s.pkl" % name), "rb"))
    cert = json.load(open(os.path.join(RES, "certified_%s.json" % name)))
    return store, cert


def good(v):
    return v["success"] and v.get("minimal_period") and v.get("hyperbolic") and v.get("itinerary_ok")


def cycle_stats(cert, K):
    """Periodic orbit averages over the periodic points of P^k, k = 1..K, from the certified orbits.
    A point of an orbit with d crossings (period T, multiplier mu) is a fixed point of P^k when d divides k, with
    multiplier mu^(k/d) and return time (k/d) T.  Returns, for each k: the sum rule Gamma_k = sum 1/|Lambda|,
    the weighted exponent lam_k = sum log|Lambda| / |Lambda| / sum tau / |Lambda|, the mean eq_k of
    log|Lambda| / k over Fix P^k with equal weights (exponent per return), the number N_k of these points,
    and the exponents chi = log|mu| / T of the orbits with k crossings."""
    orb = [(v["k"], v["period"], v["mu_abs"][0]) for v in cert.values() if good(v)]
    out = {}
    for k in range(1, K + 1):
        num = den = gam = slog = 0.0; npts = 0
        for d, T, m in orb:
            if k % d:
                continue
            r = k // d; w = m ** (-r)
            num += d * r * math.log(m) * w; den += d * r * T * w; gam += d * w
            slog += math.log(m); npts += d          # d points, each with log|Lambda| / k = log|mu| / d
        out[k] = dict(Gamma=gam, lam=num / den if den > 0 else float("nan"),
                      eq=slog / npts if npts else float("nan"), N=npts,
                      chi=[math.log(m) / T for d, T, m in orb if d == k])
    return out


def distinct_checks(cert):
    """rigorous distinctness of the certified orbits and of their mirror images"""
    items = [v for v in cert.values() if good(v)]
    def per(v):
        m, r = parse_ball(v["period_str"]); return float(m) - float(r), float(m) + float(r)
    def boxes_meet(p, q, rad):
        return np.max(np.abs(np.array(p) - np.array(q))) <= 2 * rad
    nondistinct = 0; mirror_hits = 0
    for a in range(len(items)):
        A = items[a]; la, ha = per(A)
        za = A["section_points"][0]
        for b in range(len(items)):
            B = items[b]; lb, hb = per(B)
            if hb < la or ha < lb:
                continue
            rad = max(A["point_rad"], B["point_rad"])
            if b > a and A["k"] == B["k"]:
                if any(boxes_meet(za, q, rad) for q in B["section_points"]):
                    nondistinct += 1
            # B = mirror image of A only if -za is one of the points where B enters z_kap < -1
            if any(boxes_meet([-x for x in za], q, rad) for q in B.get("mirror_section_points", [])):
                mirror_hits += 1
    return len(items), nondistinct, mirror_hits


def census_rows(name, store, cert, cols, Kmax):
    """cols: list of (tag, show_runs); a column of Newton runs is printed before the count when show_runs"""
    OS = store["OS"]; st = store["stats"]
    byk = {}
    for v in cert.values():
        byk.setdefault(v["k"], []).append(v)
    rows = []
    for k in range(1, Kmax + 1):
        cells = ["%d" % k]
        for tag, show_runs in cols:
            if show_runs:
                cells.append("%d" % st.get(tag, {}).get("per_k", {}).get(k, {}).get("candidates", 0))
            cells.append("%d" % OS.count(tag).get(k, 0))
        vs = [v for v in byk.get(k, []) if good(v)]
        cells.append("%d" % len(vs))
        if vs:
            Ms = [v["M"] for v in vs]; mus = [v["mu_abs"][0] for v in vs]
            cells.append("%d--%d" % (min(Ms), max(Ms)) if min(Ms) != max(Ms) else "%d" % Ms[0])
            lo, hi = min(mus), max(mus)
            def f3(x):
                if x < 1000:
                    return "%.3g" % x
                e = int(math.floor(math.log10(x))); m = x / 10 ** e
                if round(m, 2) >= 10:
                    m /= 10; e += 1
                return r"%.2f\cdot10^{%d}" % (m, e)
            cells.append("$%s$" % f3(lo) if abs(hi - lo) < 1e-9 * hi else "$%s$--$%s$" % (f3(lo), f3(hi)))
        else:
            cells += ["", ""]
        rows.append(" & ".join(cells) + r" \\")
    # totals
    tot = ["total"]
    for tag, show_runs in cols:
        if show_runs:
            tot.append("%d" % sum(v.get("candidates", 0) for kk, v in st.get(tag, {}).get("per_k", {}).items() if int(kk) <= Kmax))
        tot.append("%d" % sum(c for kk, c in OS.count(tag).items() if kk <= Kmax))
    tot.append("%d" % sum(1 for v in cert.values() if good(v) and v["k"] <= Kmax))
    tot += ["", ""]
    rows.append("\\midrule")
    rows.append(" & ".join(tot) + r" \\")
    return rows


def main():
    out_numbers = {}
    # ------------------------------------------------------------------ R24
    sR, cR = load("R24"); sZ, cZ = load("ZN3")
    seedsR = [sd for sd in ("learned1", "learned2", "learned3") if sd in sR["stats"]]
    rows = census_rows("R24", sR, cR, [("close", True), ("learned1", True), ("learned2", False), ("learned3", False),
                                       ("pca1", True)], 13)
    open(os.path.join(TEX, "tab_R_census.tex"), "w").write("\n".join(rows) + "\n")
    rowsZ = census_rows("ZN3", sZ, cZ, [("close", True), ("learned1", True)], 8)
    open(os.path.join(TEX, "tab_Z_census.tex"), "w").write("\n".join(rowsZ) + "\n")
    have16 = os.path.exists(os.path.join(RES, "certified_R16.json"))
    if have16:
        s16, c16 = load("R16")
        rows16 = census_rows("R16", s16, c16, [("close", True), ("learned1", True), ("pca1", True)], CASES["R16"]["K"])
        open(os.path.join(TEX, "tab_R16_census.tex"), "w").write("\n".join(rows16) + "\n")
        n16, nd16, mh16 = distinct_checks(c16)
        print("R16: certified %d (of %d), not separated pairs %d, mirror coincidences %d" % (n16, len(c16), nd16, mh16))
        assert nd16 == 0
    nR, ndR, mhR = distinct_checks(cR); nZ, ndZ, mhZ = distinct_checks(cZ)
    print("R24: certified %d (of %d), not separated pairs %d, mirror coincidences %d" % (nR, len(cR), ndR, mhR))
    print("ZN3: certified %d (of %d), not separated pairs %d, mirror coincidences %d" % (nZ, len(cZ), ndZ, mhZ))
    assert ndR == 0 and ndZ == 0
    OSR = sR["OS"]
    # seeds agree?
    sets = [set(i for i, o in enumerate(OSR.orbits) if sd in o["methods"]) for sd in seedsR]
    same = all(s == sets[0] for s in sets)
    closeset = set(i for i, o in enumerate(OSR.orbits) if "close" in o["methods"])
    print("R24 seeds identical: %s; close subset of learned1: %s" % (same, closeset <= sets[0]))
    # entropy estimate from the counts
    cnt = {}
    for v in cR.values():
        if good(v):
            cnt[v["k"]] = cnt.get(v["k"], 0) + 1
    Nk = {k: sum(d * cnt.get(d, 0) for d in range(1, k + 1) if k % d == 0) for k in range(1, 14)}
    hk = {k: math.log(Nk[k]) / k for k in Nk if Nk[k] > 0}
    secR = np.load(os.path.join(DATA, "sec_R24.npz")); secZ = np.load(os.path.join(DATA, "sec_ZN3.npz"))
    TbarR = float(np.mean(np.diff(secR["T"]))); TbarZ = float(np.mean(np.diff(secZ["T"])))
    LY = json.load(open(os.path.join(RES, "lyapunov.json")))      # scripts/lyapunov_spectrum.py
    lamR = np.array(LY["R24"]["lyap"]); lamZ = np.array(LY["ZN3"]["lyap"])
    print("R24 periodic point counts N_k:", Nk); print("  log(N_k)/k:", {k: round(h, 3) for k, h in hk.items()})
    print("  lambda1 * mean return time = %.3f" % (lamR[0] * TbarR))
    # discovery numbers at k = 13
    fd = os.path.join(RES, "discovery_R24.json")
    disc = json.load(open(fd)) if os.path.exists(fd) else {}
    # ------------------------------------------------------------------ numbers
    statsR = sR["stats"]; statsZ = sZ["stats"]
    ncl13 = statsR["close"]["per_k"][13]["candidates"]; ocl13 = OSR.count("close").get(13, 0)
    nle13 = statsR["learned1"]["per_k"][13]["candidates"]; ole13 = OSR.count("learned1").get(13, 0)
    def rate(d):
        return d["time"] if isinstance(d, dict) and "time" in d else 0.0
    goodR = [v for v in cR.values() if good(v)]; goodZ = [v for v in cZ.values() if good(v)]
    nums = dict(NcertR=nR, NcertRmirror=2 * nR if mhR == 0 else nR, NcertZ=nZ,
                CloseRthirteen=ocl13, CloseRunsthirteen=ncl13, LearnRthirteen=ole13, LearnRunsthirteen=nle13,
                LyapRone="%.3f" % lamR[0], LyapRtwo="10^{%d}" % math.ceil(math.log10(abs(lamR[1]))),
                LyapRthree="%.3f" % lamR[2],
                LyapZone="%.3f" % lamZ[0], LyapZtwo="10^{%d}" % math.ceil(math.log10(abs(lamZ[1]))),
                LyapZthree="%.3f" % lamZ[2], DkyR="%.2f" % LY["R24"]["kaplan_yorke"], DkyZ="%.2f" % LY["ZN3"]["kaplan_yorke"],
                TbarR="%.2f" % TbarR, TbarZ="%.2f" % TbarZ, LamTR="%.2f" % (lamR[0] * TbarR),
                LamTZ="%.2f" % (lamZ[0] * TbarZ), HtopR="%.2f" % hk[13], HtopRtwelve="%.2f" % hk[12],
                MaxMR=max(v["M"] for v in goodR), MaxMZ=max(v["M"] for v in goodZ),
                MaxMuR="%.0f" % max(v["mu_abs"][0] for v in goodR), MaxMuZ="%.0f" % max(v["mu_abs"][0] for v in goodZ),
                MaxTR="%.1f" % max(v["period"] for v in goodR), MaxTZ="%.1f" % max(v["period"] for v in goodZ),
                TimeCertR="%.0f" % sum(v["time"] for v in goodR), TimeCertZ="%.0f" % sum(v["time"] for v in goodZ),
                MaxRR=sci(max(v["r"] for v in goodR)), MaxRZ=sci(max(v["r"] for v in goodZ)),
                MaxTimeR="%.0f" % max(v["time"] for v in goodR),
                BoxesR="%d" % sum(v["n_boxes"] for v in goodR), MaxActR="%d" % max(v["n_active"] for v in goodR),
                MinActR="%d" % min(v["n_active"] for v in goodR),
                TrainR="%.0f" % statsR["learned1"]["train_time"], TrainZ="%.0f" % statsZ["learned1"]["train_time"],
                SearchCloseR="%.0f" % statsR["close"]["time"], SearchLearnR="%.0f" % statsR["learned1"]["time"],
                RmsPredR=sci(statsR["learned1"]["rms_pred"], 1), RmsPredZ="%.2f" % statsZ["learned1"]["rms_pred"],
                NcloseR=len(closeset), NcloseZ=sum(OSZ for OSZ in sZ["OS"].count("close").values()),
                NlearnZ=sum(sZ["OS"].count("learned1").values()))
    csR = cycle_stats(cR, 13); csZ = cycle_stats(cZ, 8)
    lamRk = [csR[k]["lam"] for k in range(9, 14)]; gamRk = [csR[k]["Gamma"] for k in range(9, 14)]
    lamZk = [csZ[k]["lam"] for k in range(5, 9)]; gamZk = [csZ[k]["Gamma"] for k in range(4, 9)]
    nums.update(CycRlo="%.3f" % min(lamRk), CycRhi="%.3f" % max(lamRk), SumRlo="%.2f" % min(gamRk),
                SumRhi="%.2f" % max(gamRk), ChiRmean="%.3f" % np.mean(csR[13]["chi"]),
                ChiRmin="%.3f" % min(csR[13]["chi"]), ChiRmax="%.3f" % max(csR[13]["chi"]),
                EntRateR="%.3f" % (hk[13] / TbarR),
                CycZlo="%.3f" % min(lamZk), CycZhi="%.3f" % max(lamZk), SumZlo="%.2f" % min(gamZk),
                SumZhi="%.2f" % max(gamZk), ChiZmean="%.3f" % np.mean(csZ[8]["chi"]),
                ChiZmin="%.3f" % min(csZ[8]["chi"]), ChiZmax="%.3f" % max(csZ[8]["chi"]),
                PerRetR="%.2f" % csR[13]["eq"], PerRetRT="%.3f" % (csR[13]["eq"] / TbarR),
                PerRetZ="%.2f" % csZ[8]["eq"], PerRetZT="%.3f" % (csZ[8]["eq"] / TbarZ),
                NZeight="%d" % csZ[8]["N"], GrowZ="%.2f" % (math.log(csZ[8]["N"]) / 8))
    print("equal-weight exponents per return R24:", {k: round(v["eq"], 4) for k, v in csR.items()})
    print("equal-weight exponents per return ZN3:", {k: round(v["eq"], 4) for k, v in csZ.items()},
          "N_k:", {k: v["N"] for k, v in csZ.items()})
    print("cycle averages R24:", {k: (round(v["Gamma"], 3), round(v["lam"], 4)) for k, v in csR.items()})
    print("cycle averages ZN3:", {k: (round(v["Gamma"], 3), round(v["lam"], 4)) for k, v in csZ.items()})
    nums["Nunstneg"] = sum(1 for v in goodR if v["multipliers"][0].strip().startswith("[-"))
    nums["NpcaR"] = sum(sR["OS"].count("pca1").values())
    nums["CloseRunsAll"] = sum(v["candidates"] for v in statsR["close"]["per_k"].values())
    nums["LearnRunsAll"] = sum(v["candidates"] for v in statsR["learned1"]["per_k"].values())
    nums["PcaRthirteen"] = sR["OS"].count("pca1").get(13, 0)
    nums["NlearnR"] = sum(sR["OS"].count("learned1").values())
    nums["RmsPredZone"] = "%.2f" % statsZ.get("learned1_d1", {}).get("rms_pred", float("nan"))
    if have16:
        g16 = [v for v in c16.values() if good(v)]
        st16 = s16["stats"]; OS16 = s16["OS"]
        nums.update(NcertS=n16, NcertSmirror=(2 * n16 if mh16 == 0 else n16),
                    NcloseS=sum(OS16.count("close").values()), NlearnS=sum(OS16.count("learned1").values()),
                    NpcaS=sum(OS16.count("pca1").values()), RmsPredS=sci(st16["learned1"]["rms_pred"], 1),
                    MaxMS=max(v["M"] for v in g16), MaxMuS="%.0f" % max(v["mu_abs"][0] for v in g16),
                    TimeCertS="%.0f" % sum(v["time"] for v in g16), KmaxS=CASES["R16"]["K"],
                    MirrorS=mh16)
        sec16 = np.load(os.path.join(DATA, "sec_R16.npz"))
        nums.update(LyapSone="%.3f" % sec16["lyap"][0], LyapStwo="%.3f" % sec16["lyap"][1],
                    LyapSthree="%.3f" % sec16["lyap"][2], TbarS="%.2f" % float(np.mean(np.diff(sec16["T"]))))
    nums["MinMRthirteen"] = min(v["M"] for v in goodR if v["k"] == 13)
    nums["ExtraR"] = nR - len(closeset)
    nums["NcloseRall"] = len(closeset)
    nums["PrecMaxR"] = max(v.get("prec", 512) for v in goodR)
    nums["PrecMaxZ"] = max(v.get("prec", 512) for v in goodZ)
    nums["NprecR"] = sum(1 for v in goodR if v.get("prec", 512) > 512)
    nums["NprecZ"] = sum(1 for v in goodZ if v.get("prec", 512) > 512)
    with open(os.path.join(TEX, "numbers2.tex"), "w") as f:
        for k, v in nums.items():
            f.write("\\newcommand{\\%s}{%s}\n" % (k, v))
    print(nums)
    # entropy table row
    open(os.path.join(TEX, "tab_entropy.tex"), "w").write(
        " & ".join(["$k$"] + ["%d" % k for k in range(1, 14)]) + r" \\" + "\n\\midrule\n" +
        " & ".join(["$O_k$"] + ["%d" % cnt.get(k, 0) for k in range(1, 14)]) + r" \\" + "\n" +
        " & ".join(["$N_k$"] + ["%d" % Nk[k] for k in range(1, 14)]) + r" \\" + "\n" +
        " & ".join([r"$\frac1k\log N_k$"] + ["%.2f" % hk[k] for k in range(1, 14)]) + r" \\" + "\n")
    # ------------------------------------------------------------------ list of the R24 orbits (appendix)
    rows = []
    allv = sorted(goodR, key=lambda v: (v["k"], v["period"]))
    for idx, v in enumerate(allv):
        per, perr = rounded(v["period_str"], 10)
        mu, merr = rounded(v["multipliers"][0], 7)
        assert perr < Decimal("1e-8") and merr < Decimal(10) ** (Decimal(mu).adjusted() - 5)
        rows.append("%d & %d & %d & $%s$ & $%s$ \\\\" % (idx + 1, v["k"], v["M"], per, mu))
    open(os.path.join(TEX, "tab_R_list.tex"), "w").write("\n".join(rows) + "\n")
    # the same list on two columns, in blocks of 2 x 38 orbits
    cells = [r.rstrip("\\ ").rstrip() for r in rows]
    blocks = []
    B = int(math.ceil(len(cells) / 4))
    for b0 in range(0, len(cells), 2 * B):
        left = cells[b0:b0 + B]; right = cells[b0 + B:b0 + 2 * B]
        lines = []
        for i in range(len(left)):
            rgt = right[i] if i < len(right) else "& & & &"
            lines.append(left[i] + " & " + rgt + r" \\")
        blocks.append("\\begin{tabular}{@{}rrrll@{\\hspace{1.6em}}rrrll@{}}\n\\toprule\n"
                      "no. & $k$ & $M$ & \\multicolumn{1}{c}{$T$} & \\multicolumn{1}{c}{$\\mu_1$} & "
                      "no. & $k$ & $M$ & \\multicolumn{1}{c}{$T$} & \\multicolumn{1}{c}{$\\mu_1$}\\\\\n\\midrule\n"
                      + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(TEX, "tab_R_list2.tex"), "w").write("\n\\bigskip\n\n".join(blocks))
    # ------------------------------------------------------------------ weights of R24 (appendix)
    net = json.load(open(os.path.join(DATA, "net_R24.json")))
    W = [[float(eval(x.replace("/", "/"))) if "/" not in x else float(int(x.split("/")[0])) / int(x.split("/")[1]) for x in row] for row in net["W"]]
    for part, (c0, c1) in enumerate(((0, 12), (12, 24))):
        rr = []
        for i in range(24):
            rr.append("%d & " % (i + 1) + " & ".join("%.3f" % W[i][j] if W[i][j] != 0 else "0" for j in range(c0, c1)) + r" \\")
        open(os.path.join(TEX, "tab_W%d.tex" % (part + 1)), "w").write("\n".join(rr) + "\n")
    panels = [("R24", sR, 13, "(a)")]
    if have16:
        panels.append(("R16", s16, CASES["R16"]["K"], "(b)"))
    panels.append(("ZN3", sZ, 8, "(c)" if have16 else "(b)"))
    figures(sR, cR, sZ, cZ, disc, lamR, lamZ, csR, csZ, hk[13] / TbarR, (TbarR, TbarZ))


def orbit_points(net, orbj, npts=40):
    """points along a certified orbit (floating point evaluation of the exact formula)"""
    from scipy.linalg import expm
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from plnet.cap import Orbit
    orb = Orbit.from_json(orbj)
    z = np.insert(np.array(orb.theta), orb.kap0, float(orb.s0))
    pts = []
    for j in range(orb.M):
        D = orb.patterns[j]
        A = np.zeros((net.n + 1, net.n + 1)); E = (D == 0)
        A[:net.n, :net.n] = -np.eye(net.n) + net.W * E[None, :]; A[:net.n, net.n] = net.W @ D.astype(float) + net.b
        for t in np.linspace(0, orb.taus[j], max(2, int(npts * orb.taus[j]) + 2)):
            v = expm(A * t) @ np.append(z, 1.0); pts.append(v[:net.n])
        z = (expm(A * orb.taus[j]) @ np.append(z, 1.0))[:net.n]
    return np.array(pts)


def figures(sR, cR, sZ, cZ, disc, lamR, lamZ, csR, csZ, entrate, tbars):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from plnet.fastsim import traj
    # ---------------- Figure: attractor of R24 with a long orbit, and the learned latent map
    netR = CASES["R24"]["net"](); netZ = CASES["ZN3"]["net"]()
    rng = np.random.default_rng(106); z = rng.standard_normal(24) * 0.5
    _, z = traj(netR.W, netR.b, z, 0.01, 150000, 150000)
    X, _ = traj(netR.W, netR.b, z, 0.01, 120000, 4)
    secR = np.load(os.path.join(DATA, "sec_R24.npz"))
    kap = int(secR["kap"])
    P = secR["P"] - secR["P"].mean(0)
    U_, S_, Vt = np.linalg.svd(P[:20000], full_matrices=False)
    goodR = sorted([v for v in cR.values() if good(v)], key=lambda v: (v["k"], v["period"]))
    long = [v for v in goodR if v["k"] == 13][0]
    O = orbit_points(netR, long["orbit"])
    mu = secR["P"].mean(0)
    pa = (X - mu) @ Vt[:2].T; po = (O - mu) @ Vt[:2].T
    m = pickle.load(open(os.path.join(RES, "model_R24_learned1.pkl"), "rb"))
    M = m["M"]; Ul = m["U"][:, 0]
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.2))
    ax = axs[0]
    ax.plot(pa[:, 0], pa[:, 1], "-", color=LIGHT, lw=0.2, rasterized=True)
    ax.plot(po[:, 0], po[:, 1], "-", color=BLUE, lw=1.0)
    ax.set_xlabel(r"$w_1$"); ax.set_ylabel(r"$w_2$")
    y0, y1 = ax.get_ylim(); ax.set_ylim(y0, y1 + 0.32 * (y1 - y0))
    panel(ax, "(a) attractor and an orbit with $k=13$")
    ax.legend(handles=[Line2D([], [], color=LIGHT, lw=1.0, label="trajectory"),
                       Line2D([], [], color=BLUE, lw=1.2, label=r"certified orbit, $k=13$")], loc="upper left")
    ax = axs[1]
    lo, hi = Ul.min(), Ul.max()
    ax.plot(Ul[:-1:2], Ul[1::2], "o", ms=2.8, mfc=LIGHT, mec=LIGHT, mew=0, rasterized=True)
    g = np.linspace(lo, hi, 600)[:, None]
    ax.plot(g[:, 0], M.Phi(g)[:, 0], color=BLUE, lw=1.1)
    ax.plot([lo, hi], [lo, hi], color=BLACK, lw=0.8, ls=(0, (5, 3)))
    ax.set_xlim(lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo)); ax.set_ylim(lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo))
    ax.set_xlabel(r"$u_j$"); ax.set_ylabel(r"$u_{j+1}$")
    panel(ax, r"(b) learned latent map $\Phi$")
    ax.legend(handles=[Line2D([], [], color=LIGHT, ls="none", marker="o", ms=4, label=r"data $(u_j,u_{j+1})$"),
                       Line2D([], [], color=BLUE, lw=1.2, label=r"$\Phi$"),
                       Line2D([], [], color=BLACK, lw=0.8, ls=(0, (5, 3)), label="diagonal")], loc="upper center")
    fig.tight_layout(pad=0.5, w_pad=1.8)
    fig.savefig(os.path.join(FIG, "fig_R24.pdf")); fig.savefig(os.path.join(FIG, "fig_R24.png"), dpi=150); plt.close(fig)
    # ---------------- Figure: Z3 attractor and two orbits
    rng = np.random.default_rng(7); z = rng.standard_normal(3) * 0.5
    _, z = traj(netZ.W, netZ.b, z, 0.005, 200000, 200000)
    XZ, _ = traj(netZ.W, netZ.b, z, 0.005, 40000, 2)
    goodZ = sorted([v for v in cZ.values() if good(v)], key=lambda v: (v["k"], v["period"]))
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.2), sharex=True, sharey=True)
    for ax, v, lab in zip(axs, [goodZ[0], [w for w in goodZ if w["k"] == 8][0]],
                          ["(a) orbit with $k=1$", "(b) an orbit with $k=8$"]):
        O = orbit_points(netZ, v["orbit"], 200)
        ax.plot(XZ[:, 0], XZ[:, 1], "-", color=LIGHT, lw=0.3, rasterized=True)
        ax.plot(O[:, 0], O[:, 1], "-", color=BLUE, lw=1.2)
        ax.set_xlabel(r"$z_1$")
        panel(ax, lab)
    axs[0].set_ylabel(r"$z_2$")
    axs[0].legend(handles=[Line2D([], [], color=LIGHT, lw=1.0, label="trajectory"),
                           Line2D([], [], color=BLUE, lw=1.2, label="certified orbit")], loc="upper left")
    fig.tight_layout(pad=0.5, w_pad=1.2)
    fig.savefig(os.path.join(FIG, "fig_Z3.pdf")); fig.savefig(os.path.join(FIG, "fig_Z3.png"), dpi=150); plt.close(fig)
    # ---------------- Figure: exponents of the orbits, periodic orbit averages and the sum rule
    fig, axs = plt.subplots(2, 2, figsize=(6.5, 5.6))
    for row, (cs, lam, K, name, ent, tb) in enumerate(((csR, lamR[0], 13, r"\mathrm{R}_{24}", entrate, tbars[0]),
                                                       (csZ, lamZ[0], 8, r"\mathrm{Z}_3", None, tbars[1]))):
        ax = axs[row, 0]
        ks = np.arange(1, K + 1)
        for k in ks:
            ch = cs[k]["chi"]
            ax.plot([k] * len(ch), ch, "o", ms=4.2, mfc="none", mec=BLUE, mew=0.9)
        eqk = [cs[k]["eq"] / tb for k in ks]
        ax.plot(ks, eqk, "-D", color=ORANGE, ms=3.8, lw=1.1, mfc=ORANGE, mec=ORANGE)
        ax.plot(ks, [cs[k]["lam"] for k in ks], "-s", color=DARKRED, ms=4.2, lw=1.1, mfc=DARKRED, mec=DARKRED)
        ax.axhline(lam, color=BLACK, lw=1.0, ls=(0, (6, 3)))
        hand = [Line2D([], [], ls="none", marker="o", ms=4.5, mfc="none", mec=BLUE, mew=0.9,
                       label=r"orbits: $\log|\mu_1|/T$"),
                Line2D([], [], color=ORANGE, marker="D", ms=3.8, lw=1.1, label=r"equal weights"),
                Line2D([], [], color=DARKRED, marker="s", ms=4.2, lw=1.1, label=r"weights $1/|\Lambda|$"),
                Line2D([], [], color=BLACK, lw=1.0, ls=(0, (6, 3)), label=r"Lyapunov exponent $\lambda_1$")]
        if ent is not None:
            ax.axhline(ent, color=GREEN, lw=1.2, ls=(0, (1.5, 1.5)))
            hand.append(Line2D([], [], color=GREEN, lw=1.2, ls=(0, (1.5, 1.5)), label=r"entropy rate $h/\bar T$"))
        ymax = max(max(max(cs[k]["chi"]) for k in ks if cs[k]["chi"]), max(cs[k]["lam"] for k in ks), max(eqk))
        ymin = min(min(min(cs[k]["chi"]) for k in ks if cs[k]["chi"]), min(cs[k]["lam"] for k in ks), lam,
                   min(eqk))
        ax.set_ylim(max(0.0, ymin - 0.15 * (ymax - ymin)), ymax + 0.75 * (ymax - ymin))
        ax.set_xlim(0.4, K + 0.6); ax.set_xticks(ks if K <= 8 else [1, 3, 5, 7, 9, 11, 13])
        ax.set_xlabel(r"number of crossings $k$"); ax.set_ylabel("exponent")
        ax.legend(handles=hand, loc="upper right", ncol=2 if ent is not None else 1, fontsize=7.6,
                  columnspacing=1.0, handlelength=2.0)
        panel(ax, r"(%s) $%s$: exponents" % ("ac"[row], name))
        ax = axs[row, 1]
        g = [cs[k]["Gamma"] for k in ks]
        ax.axhline(1.0, color=BLACK, lw=1.0, ls=(0, (6, 3)))
        ax.plot(ks, g, "-o", color=BLUE, ms=4.2, lw=1.1)
        ax.set_xlim(0.4, K + 0.6); ax.set_xticks(ks if K <= 8 else [1, 3, 5, 7, 9, 11, 13])
        ax.set_ylim(0, max(g) * 1.35)
        ax.set_xlabel(r"number of crossings $k$"); ax.set_ylabel(r"$\Gamma_k$")
        ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", ms=4.2, lw=1.1,
                                  label=r"$\Gamma_k=\sum 1/|\Lambda|$ over $\mathrm{Fix}\,P^k$"),
                           Line2D([], [], color=BLACK, lw=1.0, ls=(0, (6, 3)), label=r"$\Gamma=1$")],
                  loc="upper left", fontsize=7.6)
        panel(ax, r"(%s) $%s$: sum rule" % ("bd"[row], name))
    fig.tight_layout(pad=0.5, w_pad=1.4, h_pad=1.2)
    fig.savefig(os.path.join(FIG, "fig_mult2.pdf")); fig.savefig(os.path.join(FIG, "fig_mult2.png"), dpi=150); plt.close(fig)
    if disc:
        fig, axs = plt.subplots(1, len(disc), figsize=(5.8, 2.6), squeeze=False)
        for ax, (k, d), lab in zip(axs[0], sorted(disc.items(), key=lambda t: int(t[0])), ["(a)", "(b)", "(c)"]):
            for key, st in (("close", dict(color=GRAY, lw=1.1)), ("random", dict(color="k", lw=0.8, ls=(0, (4, 2)))),
                            ("learned", dict(color="k", lw=1.1))):
                cum = d[key]["cum"]
                if cum:
                    ax.step(np.arange(1, len(cum) + 1), cum, where="post", **st)
            ax.set_xlabel("Newton runs"); ax.set_xlim(0, max(len(d["close"]["cum"]), len(d["random"]["cum"])))
            ax.text(0.04, 0.93, "%s  $k=%s$" % (lab, k), transform=ax.transAxes, va="top")
        axs[0][0].set_ylabel("distinct orbits")
        fig.tight_layout(pad=0.5, w_pad=1.2)
        fig.savefig(os.path.join(FIG, "fig_discovery.pdf")); fig.savefig(os.path.join(FIG, "fig_discovery.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
