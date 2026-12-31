"""Tables and numbers of the paper, from the stored results.   python3 make_tables.py      (output directory: TEX_OUT or tables/)"""
import os, sys, json, re, math, pickle
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN
import numpy as np
from config import CASES, DATA, RES, TEX
OUT = os.environ.get("TEX_OUT", TEX); N = {}
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from distinct import distinct_checks                                       # comparisons in rational arithmetic
J = lambda f: json.load(open(os.path.join(RES, f)))
W_ = lambda f, rows: open(os.path.join(OUT, f), "w").write("\n".join(rows) + "\n")


def sci(x, digits=1, up=True):
    d = Decimal(x); e = d.adjusted(); r = ROUND_CEILING if up else ROUND_FLOOR
    q = (d / (Decimal(10) ** e)).quantize(Decimal(1).scaleb(-digits), rounding=r)
    if q >= 10: q = (q / 10).quantize(Decimal(1).scaleb(-digits), rounding=r); e += 1
    return r"%s\cdot 10^{%d}" % (q, e)


dn = lambda x, n: "%.*f" % (n, math.floor(x * 10 ** n) / 10 ** n)          # lower and upper bounds quoted in the text are
up = lambda x, n: "%.*f" % (n, math.ceil(x * 10 ** n) / 10 ** n)           # rounded outwards


def f3(x):
    if x < 1000: return "%.3g" % x
    e = int(math.floor(math.log10(x))); m = x / 10 ** e
    if round(m, 2) >= 10: m /= 10; e += 1
    return r"%.2f\cdot10^{%d}" % (m, e)


def paren(m, e, sign=False):
    """value with its standard error in units of the last digit, e.g. 0.0627(3)"""
    if e <= 0: return "%.4f" % m
    d = max(0, -int(math.floor(math.log10(e)))); q = int(round(e * 10 ** d))
    if q >= 10: d -= 1; q = int(math.ceil(e * 10 ** d))
    v = "%.*f" % (d, m); return "%s(%d)" % (v.lstrip("-") if float(v) == 0 else v, q)


def ball(s):
    m = re.match(r"\[([-+0-9.e]+) \+/- ([0-9.e+-]+)\]", s.strip()); return Decimal(m.group(1)), Decimal(m.group(2))


def rounded(s, sig):
    m, r = ball(s); e = m.adjusted() - sig + 1; p = m.quantize(Decimal(1).scaleb(e), rounding=ROUND_HALF_EVEN); return str(p), abs(m - p) + r


def good(v):
    return v["success"] and v.get("minimal_period") and v.get("hyperbolic") and v.get("itinerary_ok")


def words_R24(items):
    """The word of an orbit is the word of the cycle of the one-dimensional map from which it was found.  It is compared with
    the letters read off the section points (first principal component against the turning points); they may differ only at a
    point that is closer to a turning point than the accuracy of the fit."""
    d = np.load(os.path.join(DATA, "sec_R24.npz")); kap = int(d["kap"]); Y = np.delete(d["P"], kap, axis=1); mu = Y.mean(0); X = Y - mu; v = np.linalg.svd(X[:20000], full_matrices=False)[2][0]
    L = J("searches_R24.json")["linear15"]; c = L["turning"]; sc = (X @ v).std(); can = lambda w: min(w[i:] + w[:i] for i in range(len(w))); found = {}; close = []
    for key, w in L["words"].items():
        k, T, y = key.split(":"); found.setdefault((int(k), round(float(T), 6)), []).append(w)
    for o in items:
        u = (np.delete(np.array(o["section_points"]), kap, axis=1) - mu) @ v; o["u"] = u / sc; r = can("".join("ABC"[int(np.searchsorted(c, t))] for t in u)); w = found[(o["k"], round(o["period"], 6))]
        if len(w) == 1: o["word"] = w[0]
        else: assert r in w; o["word"] = r
        if r != o["word"]: close.append((o["word"], r, min(np.min(np.abs(u - t)) for t in c) / sc)); assert close[-1][2] < 0.005
    return [t / sc for t in c], close


def main():
    # ------------------------------------------------------------------------------------------------ R24
    C = [v for v in J("certified_R24.json").values() if good(v)]; C.sort(key=lambda v: (v["k"], v["period"])); K = max(v["k"] for v in C); nd, mh = distinct_checks(C); assert nd == 0 and mh == 0, (nd, mh)
    turn, amb = words_R24(C); assert len({v["word"] for v in C}) == len(C); print("words decided against the reading at a turning point:", amb)
    S = J("searches_R24.json"); L = S["linear15"]; cnt = {k: sum(v["k"] == k for v in C) for k in range(1, K + 1)}; wl = {w for w in L["words"].values()}; cyc = {k: L["per_k"][str(k)]["runs"] for k in range(1, K + 1)}
    print("orbits", cnt, "cycles", cyc, "words of the orbits not among the cycles that converged", {v["word"] for v in C} - wl, "")
    sg = lambda v: -1 if v["multipliers"][0].strip().startswith("[-") else 1; dec = set("AC"); assert all(sg(v) == (-1) ** sum(l in dec for l in v["word"]) for v in C)
    close = S["close"]["per_k"]; rows = []
    for k in range(1, K + 1):
        vs = [v for v in C if v["k"] == k]; Ms = [v["M"] for v in vs]; mu = [v["mu_abs"][0] for v in vs]
        rows.append("%d & %d & %d & %s & %s & %s \\\\" % (k, cyc[k], len(vs), "" if not vs else ("%d" % Ms[0] if min(Ms) == max(Ms) else "%d--%d" % (min(Ms), max(Ms))), "" if not vs else ("$%s$" % f3(mu[0]) if len(vs) == 1 else "$%s$--$%s$" % (f3(min(mu)), f3(max(mu)))), close[str(k)]["orbits"] if str(k) in close else "--"))
    rows += [r"\midrule", "total & %d & %d & & & %d \\\\" % (sum(cyc.values()), len(C), sum(p["orbits"] for p in close.values()))]; W_("tab_R_census.tex", rows)
    top = [v for v in C if v["k"] == K]; w13 = sum(cyc[k] for k in range(1, 14))
    N.update(NcertR=len(C), NcertRmirror=2 * len(C), NwordsThirteen=w13, NwordsFourteen=cyc[14], NwordsFifteen=cyc[15], NorbFourteen=cnt[14], NorbFifteen=cnt[15], NmissFifteen={4: "four", 3: "three", 2: "two", 1: "one"}.get(cyc[15] - cnt[15], cyc[15] - cnt[15]),
             MinMuTop=f3(min(v["mu_abs"][0] for v in top)), MaxMuTop=f3(max(v["mu_abs"][0] for v in top)), MaxTR="%.1f" % max(v["period"] for v in C), MinMRtop=min(v["M"] for v in top), MaxMR=max(v["M"] for v in C), MinActR={7: "seven"}.get(min(v["n_active"] for v in C), min(v["n_active"] for v in C)), MaxActR={8: "eight", 9: "nine"}.get(max(v["n_active"] for v in C), max(v["n_active"] for v in C)),
             MaxRR=sci(max(v["r"] for v in C)), TimeCertR="%.0f" % sum(v["time"] for v in C), MaxTimeR=up(max(v["time"] for v in C), 0), BoxesR=sum(v["n_boxes"] for v in C), Nunstneg=sum(sg(v) < 0 for v in C), NambR=len(amb), MaxSimR={5: "five", 6: "six", 7: "seven"}.get(max(D.count("0") for v in C for D in v["orbit"]["patterns"])), TimeLongMean="%.1f" % np.mean([v["time"] for v in C if v["M"] > 100]), TurnOne="%.2f" % turn[0], TurnTwo="%.2f" % turn[1], ErrLinPct="%.1f\\%%" % (100 * L["error"]))
    # ---- entropy
    Nk = {k: sum(d * cnt[d] for d in range(1, k + 1) if k % d == 0) for k in range(1, K + 1)}; laps = L["laps"]; rat = [laps[i + 1] / laps[i] for i in range(6, len(laps) - 1)]
    W_("tab_entropy.tex", [" & ".join(["$k$"] + ["%d" % k for k in Nk]) + r" \\", r"\midrule", " & ".join(["$O_k$"] + ["%d" % cnt[k] for k in Nk]) + r" \\", " & ".join(["$N_k$"] + ["%d" % Nk[k] for k in Nk]) + r" \\", " & ".join([r"$\frac1k\log N_k$"] + ["%.2f" % (math.log(Nk[k]) / k) for k in Nk]) + r" \\"])
    N.update(HtopR="%.2f" % (math.log(Nk[K]) / K), LapList=", ".join(str(x) for x in laps), LapRatioMin=dn(min(rat), 3), LapRatioMax=up(max(rat), 3), HlapLo="%.2f" % math.log(min(rat)), HlapHi="%.2f" % math.log(max(rat)))
    # ---- trajectories
    rows = []
    for nm, lab in (("R24", r"$\Rnet$"), ("ZN3", r"$\Znet$")):
        T = J("trajectory_%s.json" % nm); rows.append("%s & $%s$ & $%s$ & $%s$ & $%.2f$ & $%s$ \\\\" % (lab, *[paren(a, b) for a, b in list(zip(T["lyap"], T["err"]))[:3]], T["D"], paren(T["Tbar"], T["Tbar_err"])))
    W_("tab_exponents.tex", rows); TR, TZ = J("trajectory_R24.json"), J("trajectory_ZN3.json"); N.update(LamTR="%.2f" % (TR["lyap"][0] * TR["Tbar"]), LamTZ="%.2f" % (TZ["lyap"][0] * TZ["Tbar"]), LyapRone="%.4f" % TR["lyap"][0], LyapZone="%.3f" % TZ["lyap"][0])
    # ---- sums and cycle expansions
    for nm, f1 in (("R24", "tab_sums.tex"), ("ZN3", "tab_sums_Z.tex")):
        A = J("averages_%s.json" % nm); T = J("trajectory_%s.json" % nm); rows = []
        for r in A["rows"]:
            if r["N"]: rows.append("%d & %d & %.3f & %.4f & %.4f & %.3f & %.3f \\\\" % (r["k"], r["N"], r["Gamma"], r["weighted"][0], r["equal"] / T["Tbar"], r["ks_weighted"], r["ks_equal"]))
        W_(f1, rows)
    A = J("averages_R24.json"); kap = 15; rows = []
    for c in A["cycles"]:
        if c["N"] in (5, 8, 10, 11, 12, 13, 14, 15): rows.append("%d & $%.4f$ & $%.4f$ & $%.4f$ & $%.4f$ & $%.4f$ & $%.4f$ & $%.4f$ \\\\" % (c["N"], c["zeta"], c["Tbar"], *c["avg"]))
    r = A["rows"][-1]; rows += [r"\midrule", "weights, $k=%d$ & -- & $%.4f$ & $%.4f$ & $%.4f$ & $%.4f$ & $%.4f$ & $%.4f$ \\\\" % (r["k"], r["Tbar"], *r["weighted"]),
             "trajectory & -- & $%s$ & $%s$ & $%s$ & $%s$ & $%s$ & $%s$ \\\\" % (paren(TR["Tbar"], TR["Tbar_err"]), paren(TR["lyap"][0], TR["err"][0]), paren(TR["mean_z"][kap], TR["mean_z_err"][kap]), *[paren(a, b) for a, b in zip(TR["mean_2"], TR["mean_2_err"])])]; W_("tab_cycles.tex", rows)
    rr = {r["k"]: r for r in A["rows"]}; ks = range(9, K + 1); N.update(SumRlo=dn(min(rr[k]["Gamma"] for k in ks), 2), SumRhi=up(max(rr[k]["Gamma"] for k in ks), 2), CycRlo=dn(min(rr[k]["weighted"][0] for k in ks), 3), CycRhi=up(max(rr[k]["weighted"][0] for k in ks), 3), PerRetR="%.2f" % rr[K]["equal"], GammaTop="%.3f" % rr[K]["Gamma"], NorbNine=sum(cnt[k] for k in range(1, 10)), KsW="%.3f" % rr[K]["ks_weighted"], KsE="%.3f" % rr[K]["ks_equal"])
    z = {r["k"]: r for r in J("averages_ZN3.json")["rows"]}; N.update(SumZlo=dn(min(z[k]["Gamma"] for k in range(4, 9)), 2), SumZhi=up(max(z[k]["Gamma"] for k in range(4, 9)), 2), CycZlo=dn(min(z[k]["weighted"][0] for k in range(5, 9)), 3), CycZhi=up(max(z[k]["weighted"][0] for k in range(5, 9)), 3), PerRetZ="%.2f" % z[8]["equal"], NZeight=z[8]["N"], GrowZ="%.2f" % (math.log(z[8]["N"]) / 8))
    # ---- comparison of the searches
    def rng(vals, fmt="%d"):
        a, b = min(vals), max(vals); return fmt % a if fmt % a == fmt % b else (fmt % a) + "--" + (fmt % b)
    lab = [("close returns", ["close"]), ("random segments", ["random%d" % i for i in range(1, 6)]), ("linear coordinate", ["linear"]), ("position along the curve", ["curve"]), ("kernel principal component", ["kernel%d" % i for i in (1, 2, 3)]), ("linear coordinate, neural map", ["linear_nn%d" % i for i in (1, 2, 3)]), ("learned latent map", ["learned%d" % i for i in (1, 2, 3)]), ("learned, rollout loss", ["rollout%d" % i for i in (1, 2, 3)])]
    L13 = J("searches_R24.json")
    lab_ = lab
    rows = []
    def add(A, Kmax, items):
        for name, keys in items:
            keys = [k for k in keys if k in A]
            if not keys: continue
            q = lambda f: [sum(f(A[k]["per_k"][str(i)]) for i in range(1, Kmax + 1)) for k in keys]
            rows.append("%s & %s & %s & %s & %s & %s & %s & %s & %s \\\\" % (name, rng([100 * A[k]["error"] for k in keys], "%.1f") if "error" in A[keys[0]] else "--", rng([A[k]["train"] for k in keys], "%.0f") if "train" in A[keys[0]] and max(A[k]["train"] for k in keys) >= 2.5 else "--", rng(q(lambda p: p["runs"])), rng(q(lambda p: p["converged"])), rng(q(lambda p: p["orbits"])), rng([A[k]["per_k"][str(Kmax)]["orbits"] for k in keys]), rng(q(lambda p: p["evals"])), rng([A[k]["total"]["wall"] for k in keys], "%.0f")))
    add(L13, 13, lab); rows.append(r"\midrule"); rows.append(r"\multicolumn{9}{@{}l}{\emph{fitted to the second trajectory}}\\"); add(L13, 13, [("linear coordinate", ["linear@B"]), ("learned latent map", ["learned1@B"])]); W_("tab_R_compare.tex", rows)
    rows.clear(); Sc = J("searches_R24c.json"); add(Sc, 10, lab); W_("tab_R24c.tex", rows)
    s13 = lambda k, f: sum(f(L13[k]["per_k"][str(i)]) for i in range(1, 14)); rd = [s13("random%d" % i, lambda p: p["orbits"]) for i in range(1, 6) if "random%d" % i in L13]
    med = lambda ks, v: "%.0f" % np.median(v); mu13 = {round(v["period"], 6): v["mu_abs"][0] for v in C if v["k"] == 13}; f13 = {round(float(q.split(":")[1]), 6) for q in L13["close"]["found"] if q.startswith("13:")}
    roll = [s13("rollout%d" % i, lambda p: p["orbits"]) for i in (1, 2, 3)]; allw = {round(float(q.split(":")[1]), 6) for m, a in L13.items() if m != "linear15" for q in a["found"]}; assert allw == {round(v["period"], 6) for v in C if v["k"] <= 13}, "a search has found another orbit"
    N.update(CmpCloseRuns=s13("close", lambda p: p["runs"]), CmpCloseOrbits=s13("close", lambda p: p["orbits"]), CmpCloseThirteen=L13["close"]["per_k"]["13"]["orbits"], CmpRandRuns=s13("random1", lambda p: p["runs"]), CmpRandMin=min(rd), CmpRandMax=max(rd), CmpLinEvals=s13("linear", lambda p: p["evals"]), CmpCloseEvals=s13("close", lambda p: p["evals"]), SecRefTen=sum(cnt[k] for k in range(1, 11)),
             CmpMedFound=med(13, [m for T, m in mu13.items() if T in f13]), CmpMedMissed=med(13, [m for T, m in mu13.items() if T not in f13]), CmpRollMax=max(roll), CmpRollMin=min(roll), CmpRollMid=sorted(roll)[1])
    # every orbit crosses the section z_5 = -1 upwards as often as z_16 = 1 (read off the certified itineraries)
    assert all(sum(tuple(e) == (4, -1) and v["orbit"]["patterns"][(j + 1) % v["M"]][4] == "0" for j, e in enumerate(v["orbit"]["events"])) == v["k"] for v in C)
    allc = {round(float(q.split(":")[1]), 6) for a in Sc.values() for q in a["found"]}; assert allc == {round(v["period"], 6) for v in C if v["k"] <= 10}, "a search on the second section has found another orbit"
    pct = lambda x, d=0: "%.*f\\%%" % (d, 100 * x); three = lambda m: [Sc["%s%d" % (m, i)] for i in (1, 2, 3)]; O_ = lambda A: sorted(a["total"]["orbits"] for a in A); E_ = lambda A: sorted(a["error"] for a in A); span = lambda v: "%s\\%% and %s\\%%" % (dn(100 * v[0], 0), up(100 * v[-1], 0)); lo_hi = lambda v: "%d" % v[0] if v[0] == v[-1] else "between %d and %d" % (v[0], v[-1])
    N.update(SecLinOrbits=Sc["linear"]["total"]["orbits"], SecCurveOrbits=Sc["curve"]["total"]["orbits"], SecCurveCycles=Sc["curve"]["total"]["runs"], SecCurveTime={2: "two", 3: "three", 4: "four"}.get(round(Sc["curve"]["total"]["wall"]), "?"), SecLinErr=pct(Sc["linear"]["error"]), SecCurveErr=pct(Sc["curve"]["error"], 1), SecCloseOrbits=Sc["close"]["total"]["orbits"],
             SecRandOrbits=lo_hi(O_([Sc["random%d" % i] for i in range(1, 6)])), SecLearnErr=span(E_(three("learned"))), SecLearnOrbits=lo_hi(O_(three("learned"))), SecRollErr=span(E_(three("rollout"))), SecRollLo=O_(three("rollout"))[0], SecRollHi=O_(three("rollout"))[-1], SecKerOrbits=Sc["kernel1"]["total"]["orbits"], SecKerRuns=Sc["kernel1"]["total"]["runs"])
    sh = {k: v["changes_of_direction"] for k, v in J("second_trajectory.json")["coordinate"].items()}; assert [sh["R24 learned%d" % i] for i in (1, 2, 3)] == [0, 0, 0] and [sh["R24 rollout%d" % i] for i in (1, 2, 3)] == [0, 1, 1] and all(v in (2, 3) for k, v in sh.items() if k.startswith("R24c")), sh
    D2 = J("second_trajectory.json")["errors"]; p1 = lambda x: "%.2f\\%%" % (100 * x); N.update(OosLinA=p1(D2["R24 linear"][0]), OosLinB=p1(D2["R24 linear"][1]), OosLearnA=p1(D2["R24 learned1"][0]), OosLearnB=p1(D2["R24 learned1"][1]))
    # ------------------------------------------------------------------------------------------------ Z3
    CZ = [v for v in J("certified_ZN3.json").values() if good(v)]; nd, mh = distinct_checks(CZ); assert nd == 0; N.update(NcertZ=len(CZ), MaxRZ=sci(max(v["r"] for v in CZ)), TimeCertZ="%.0f" % sum(v["time"] for v in CZ), MaxMuZ=f3(max(v["mu_abs"][0] for v in CZ)))
    SZ = J("searches_ZN3.json"); rows = []
    for k in range(1, 9):
        vs = [v for v in CZ if v["k"] == k]; Ms = [v["M"] for v in vs]; mu = [v["mu_abs"][0] for v in vs]; rows.append("%d & %d & %d & %d & %d & %d & %s & %s \\\\" % (k, SZ["close"][str(k)]["runs"], SZ["close"][str(k)]["orbits"], SZ["learned1"][str(k)]["runs"], SZ["learned1"][str(k)]["orbits"], len(vs), "%d" % Ms[0] if min(Ms) == max(Ms) else "%d--%d" % (min(Ms), max(Ms)), "$%s$" % f3(mu[0]) if len(vs) == 1 else "$%s$--$%s$" % (f3(min(mu)), f3(max(mu)))))
    t = lambda m, q: sum(SZ[m][str(k)][q] for k in range(1, 9)); rows += [r"\midrule", "total & %d & %d & %d & %d & %d & & \\\\" % (t("close", "runs"), t("close", "orbits"), t("learned1", "runs"), t("learned1", "orbits"), len(CZ))]; W_("tab_Z_census.tex", rows)
    # ------------------------------------------------------------------------------------------------ list of the orbits of R24
    def short(w):
        return re.sub(r"A{4,}", lambda m: "A^{%d}" % len(m.group(0)), w)
    rows = []
    for i, v in enumerate(C):
        T, e1 = rounded(v["period_str"], 9); mu, e2 = rounded(v["multipliers"][0], 6); assert e1 < Decimal(10) ** (Decimal(T).adjusted() - 8) and e2 < Decimal(10) ** (Decimal(mu).adjusted() - 5); rows.append("%d & $\\mathtt{%s}$ & %d & $%s$ & $%s$" % (i + 1, short(v["word"]), v["M"], T, mu))
    out = []; b = 0; hd = "no. & word & $M$ & \\multicolumn{1}{c}{$T$} & \\multicolumn{1}{c}{$\\mu_1$}"
    while b < len(rows):                                          # the first page also contains the heading of the appendix
        B = 50 if b == 0 else 58; q = rows[b:b + 2 * B]; b += 2 * B; m = (len(q) + 1) // 2; l, r = q[:m], q[m:]; r += ["& & & &"] * (len(l) - len(r))
        out.append("\\begin{tabular}{@{}rlrll@{\\hspace{1.8em}}rlrll@{}}\n\\toprule\n%s & %s\\\\\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}\n" % (hd, hd, "\n".join(a + " & " + b_ + r" \\" for a, b_ in zip(l, r))))
    open(os.path.join(OUT, "tab_R_list.tex"), "w").write("\n\\newpage\n\n".join(out))
    # ------------------------------------------------------------------------------------------------ random networks
    d = os.path.join(RES, "networks"); E = [json.load(open(os.path.join(d, f))) for f in sorted(os.listdir(d)) if f.endswith(".json") and not f.endswith("_orbits.json")]; sv = J("ensemble_survey.json"); E = [e for e in E if sv[e["name"]]["chaotic"]]; E.sort(key=lambda e: (e["n"], e["seed"])); rows = []; last = None
    LX = J("ensemble_exponents.json"); [e.update({k: LX[e["name"]][k] for k in ("lyap", "err", "D", "D_err")}) for e in E]              # exponents and dimensions from the longer trajectories
    for e in E:
        if last and e["n"] != last: rows.append(r"\midrule")
        last = e["n"]; best = min([m[0] for m in e["models"]] or [9]); w = e["search"].get("words"); c = e["search"]["close"]
        rows.append("%d & %d & $%s$ & $%s$ & $z_{%d}=%d$ & %d & %s & %s & %d & %d & %s & %s \\\\" % (e["n"], e["seed"], paren(e["lyap"][0], e["err"][0]), paren(e["D"], e["D_err"]), e["unit"], e["s"], e["bands"], ("%.2f" if best < 0.001 else "%.1f") % (100 * best) if best < 1 else "--", "%d / %d" % (sum(w["cycles"].values()), sum(w["orbits"].values())) if w else "--", sum(c["orbits"].values()), e["certified"], "--" if not e["M"] else "%d" % e["M"][0] if e["M"][0] == e["M"][1] else "%d--%d" % tuple(e["M"]), "--" if not e["active"] else "%d" % e["active"][0] if e["active"][0] == e["active"][1] else "%d--%d" % tuple(e["active"])))
    for e in E:                                                 # the proved orbits of one network are distinct
        items = [c for c in json.load(open(os.path.join(d, e["name"] + "_orbits.json"))) if c["success"] and c.get("minimal_period") and c.get("hyperbolic")]; assert len(items) == e["certified"] and distinct_checks(items)[0] == 0 and all(c["n_unstable"] >= 1 for c in items), e["name"]
        e["max_r"] = max([c["r"] for c in items] or [0]); e["times"] = [c["time"] for c in items]; e["n_uns"] = sorted({c["n_unstable"] for c in items}); e["bits"] = sorted({c.get("prec") for c in items})
    print("ensemble: largest radius", max(e["max_r"] for e in E), "numbers of unstable multipliers", {e["name"]: e["n_uns"] for e in E}, "bits", {e["name"]: e["bits"] for e in E}, "mean time of a proof", {e["name"]: round(float(np.mean(e["times"])), 1) for e in E if e["times"]})
    assert all("late" in v for v in sv.values() if v["chaotic"]) and {e["name"] for e in E} == {k for k, v in sv.items() if v["chaotic"]}
    of = lambda n: [e for e in E if e["n"] == n]; near = [e for e in E if e["near_curve"]]; far = [e for e in E if not e["near_curve"]]; Dr = lambda q: (dn(min(e["D"] for e in q), 1), up(max(e["D"] for e in q), 1)); wds = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
    print("near a curve:", [(e["name"], round(e["D"], 3), round(min(m[0] for m in e["models"]), 4)) for e in near]); print("others:", [(e["name"], round(e["D"], 3), round(min(m[0] for m in e["models"]), 3), e["bands"], e["unstable"]) for e in far]); print("orbits tried", sum(e["attempted"] for e in E), "not proved", [(e["name"], e["attempted"] - e["certified"]) for e in E if e["attempted"] > e["certified"]]); assert [(e["name"], e["attempted"] - e["certified"]) for e in E if e["attempted"] > e["certified"]] == [("E48_s8", 1)]
    assert all(sum(e["search"]["words"]["cycles"].values()) == sum(e["search"]["words"]["orbits"].values()) for e in near); assert max(e["D"] for e in near) < min(e["D"] for e in far); assert [(e["seed"], sum(e["search"]["words"]["orbits"].values()), sum(e["search"]["close"]["orbits"].values())) for e in near] == [(6, 46, 24), (62, 20, 13)]
    for n, a in ((24, "A"), (48, "B"), (96, "C")):
        if not of(n): continue
        far_n = [e for e in of(n) if not e["near_curve"]]; cl = [sum(e["search"]["close"]["orbits"].values()) for e in far_n]; tt = [c for e in of(n) for c in e["times"]]
        N.update({"EnsDraws" + a: max(v["seed"] for v in sv.values() if v["n"] == n), "EnsDlo" + a: Dr(of(n))[0], "EnsDhi" + a: Dr(of(n))[1], "EnsCloseLo" + a: min(cl), "EnsCloseHi" + a: max(cl), "EnsMhi" + a: max([e["M"][1] for e in of(n) if e["M"]] or [0]), "EnsProved" + a: sum(e["certified"] for e in of(n)), "EnsTime" + a: "%.0f" % np.mean(tt) if tt else "--"})
    lost = [c for c in json.load(open(os.path.join(d, "E48_s8_orbits.json"))) if not (c["success"] and c.get("hyperbolic"))][0]; assert [sum(e["search"]["close"]["orbits"].values()) for e in of(96)] == [0, 0, 4]; N.update(EnsTried=sum(e["attempted"] for e in E), EnsLostM=lost["M"])
    N.update(EnsFarErr="%.1f\\%%" % (100 * min(min(m[0] for m in e["models"]) for e in far)), EnsNearW=wds.get(len(near)), EnsUnsMax=wds.get(max(max(e["unstable"]) for e in E if e["unstable"])), EnsSimA=max(D.count("0") for e in of(24) for c in json.load(open(os.path.join(d, e["name"] + "_orbits.json"))) for D in c["orbit"]["patterns"]), EnsSimB=max(D.count("0") for e in of(48) for c in json.load(open(os.path.join(d, e["name"] + "_orbits.json"))) for D in c["orbit"]["patterns"]), EnsSimC=max(D.count("0") for e in of(96) for c in json.load(open(os.path.join(d, e["name"] + "_orbits.json"))) for D in c["orbit"]["patterns"]))
    W_("tab_ensemble.tex", rows); N.update(MaxREns=sci(max(e["max_r"] for e in E)), MaxActEns=max(e["active"][1] for e in E if e["active"]), NEns=len(E), NEnsCert=sum(e["certified"] for e in E), NEnsNear=sum(e["near_curve"] for e in E))
    # ------------------------------------------------------------------------------------------------ trained network
    O = J("certified_L24.json"); assert all(o["success"] for o in O); O.sort(key=lambda o: (o["k"], o["word"])); net = json.load(open(os.path.join(DATA, "net_L24.json")))
    dev = [100 * (o["period"] / o["tau_lorenz"] - 1) for o in O]; N.update(NcertL=len(O), MaxDevL="%.1f\\%%" % (math.ceil(10 * max(abs(x) for x in dev)) / 10), ErrL="%.1f\\%%" % (100 * net["error"]), MaxML=max(o["M"] for o in O), MaxRL=sci(max(o["r"] for o in O)))
    LY = J("trained_survey.json"); sel = [q for q in LY if q["n"] == net["n"] and q["seed"] == net["seed"]][0]; Lo = J("lorenz_exponent.json"); w = {o["word"]: o for o in O}
    N.update(LyapL=paren(sel["lyap"][0], sel["lyap_err"][0]), LyapLor=paren(Lo["lam"], Lo["err"]), NchaosL={5: "five", 6: "six", 7: "seven", 8: "eight"}.get(sum(q["bounded"] and q["lyap"][0] - 10 * q["lyap_err"][0] > 0.5 for q in LY)), TLLR="%.4f" % w["LLR"]["period"], TLRR="%.4f" % w["LRR"]["period"])
    def row(o):
        T, e1 = rounded(o["period_str"], 7); mu, e2 = rounded(o["mu1_str"], 5); return "$\\mathtt{%s}$ & %d & $%s$ & $%.5f$ & $%+.2f$ & $%s$ & $%.2f$" % (o["word"], o["M"], T, o["tau_lorenz"], 100 * (o["period"] / o["tau_lorenz"] - 1), mu, o["mu_lorenz"])
    W_("tab_trained.tex", [row(o) + r" \\" for o in O if o["k"] <= 5]); W_("tab_trained_all.tex", [row(o) + r" \\" for o in O if o["k"] > 5])
    s3 = lambda a: a if not a.startswith("-") else a
    W_("tab_L_weights.tex", ["%d & " % (i + 1) + " & ".join("$%s$" % x for x in net["V"][i] + [net["c"][i]] + [net["K"][a][i] for a in range(3)]) + r" \\" for i in range(net["n"])]); N.update(LkVec="(" + ",\\,".join(net["k"]) + ")")
    # ------------------------------------------------------------------------------------------------ weights of R24
    q = json.load(open(os.path.join(DATA, "net_R24.json"))); W = [[Decimal(x.split("/")[0]) / Decimal(x.split("/")[1]) if "/" in x else Decimal(x) for x in r] for r in q["W"]]
    for part, (c0, c1) in enumerate(((0, 12), (12, 24))): W_("tab_W%d.tex" % (part + 1), ["%d & " % (i + 1) + " & ".join("%.3f" % W[i][j] if W[i][j] != 0 else "0" for j in range(c0, c1)) + r" \\" for i in range(24)])
    N["RadExp"] = -math.ceil(math.log10(max([v["r"] for v in C + CZ + O] + [e["max_r"] for e in E])))
    for k in ("KmaxR",): N[k] = K
    with open(os.path.join(OUT, "numbers.tex"), "w") as f:
        for k, v in N.items(): f.write("\\newcommand{\\%s}{%s}\n" % (k, v))
    print(N)


if __name__ == "__main__":
    main()
