"""The finite comparisons in the proofs of Theorems 1.1, 1.2, 1.3 and 5.2, in rational arithmetic:   python3 distinct.py

The stored certificates contain, for every orbit, an enclosure of the minimal period (a decimal ball), the points at which the
orbit crosses the section in the direction considered (binary numbers) and a number that bounds their errors.  All these numbers
are converted to fractions, so that no rounding error enters the comparisons.
   1. Two orbits of the same network are distinct if they have different numbers k of crossings, or disjoint enclosures of the
      periods, or if the enclosure of the first section point of one of them is disjoint from those of all the section points of
      the other one.
   2. The periods of the orbits of R24 are pairwise different.  The mirror image -G of an orbit G is no orbit of the list, G itself
      included: whenever the enclosures of the periods meet, which happens only for G itself, the enclosure of -z_0 is disjoint from
      those of the points where the orbit crosses {z_16 = -1} downwards.
   3. The numbers of multipliers outside the unit circle: one for R24, Z3 and L24, at least one for the random networks.
   4. The words of the orbits of L24 are all the primitive cyclic words of length two to seven in two letters.
   5. The 24 x 3 matrix V of L24 has rank three: the determinant of V^T V is not zero.
The exit code is 0 if and only if all the comparisons succeed."""
import os, sys, re, json, itertools
from fractions import Fraction as Fr
from config import RES, DATA


def ball(s):
    m = re.match(r"\[([-+0-9.e]+) \+/- ([0-9.e+-]+)\]", s.strip()); return Fr(m.group(1)), Fr(m.group(2))


def proved(v):
    return v["success"] and v.get("minimal_period") and v.get("hyperbolic") and v.get("itinerary_ok")


def disjoint(p, q, rad):
    """the boxes of radius rad_1 and rad_2, with the sum rad, about the points p and q do not meet"""
    return any(abs(a - b) > rad for a, b in zip(p, q))


def distinct_checks(items, count=None):
    """numbers of pairs of orbits that are not shown to be distinct, and of mirror images that are not shown to be new"""
    per = [ball(v["period_str"]) for v in items]; P = [[[Fr(x) for x in p] for p in v["section_points"]] for v in items]; Q = [[[Fr(x) for x in p] for p in v.get("mirror_section_points", [])] for v in items]; R = [Fr(v["point_rad"]) for v in items]; nd = mh = np_ = nm = 0
    for a in range(len(items)):
        neg = [-x for x in P[a][0]]
        for b in range(len(items)):
            if abs(per[a][0] - per[b][0]) > per[a][1] + per[b][1]: continue
            rad = R[a] + R[b]; nm += 1
            if b > a and items[a]["k"] == items[b]["k"]: np_ += 1; nd += not all(disjoint(P[a][0], q, rad) for q in P[b])
            mh += not all(disjoint(neg, q, rad) for q in Q[b])
    if count is not None: count.update(points=np_, mirror=nm)
    return nd, mh


def primitive_words(k, letters="LR"):
    can = lambda w: min(w[i:] + w[:i] for i in range(len(w)))
    return {can("".join(t)) for t in itertools.product(letters, repeat=k) if not any(k % d == 0 and t == t[:d] * (k // d) for d in range(1, k))}


def main():
    J = lambda f: json.load(open(os.path.join(RES, f))); ok = True
    def expect(what, value, more=""):
        nonlocal ok
        ok = ok and bool(value); print("%-90s %s %s" % (what, "ok" if value else "FAILED", more), flush=True)
    for name, ks in (("R24", [1, 2] + list(range(4, 16))), ("ZN3", list(range(1, 9)))):
        C = [v for v in J("certified_%s.json" % name).values() if proved(v)]; c = {}; nd, mh = distinct_checks(C, c)
        expect("%s: %d orbits, numbers of crossings" % (name, len(C)), sorted({v["k"] for v in C}) == ks and all(len(v["section_points"]) == v["k"] for v in C))
        expect("%s: the orbits are distinct" % name, nd == 0, "(%d pairs with the same k and periods that are not separated)" % c["points"])
        if name == "R24":
            p = sorted(ball(v["period_str"]) for v in C); expect("R24: the enclosures of the periods are pairwise disjoint", c["mirror"] == len(C) and min(b[0] - a[0] for a, b in zip(p, p[1:])) > Fr(5, 10 ** 5) and max(r for _, r in p) < Fr(1, 10 ** 100))
            expect("R24: no mirror image of an orbit is in the list", mh == 0, "(%d comparisons by points)" % c["mirror"])
        expect("%s: exactly one multiplier outside the unit circle" % name, all(v["n_unstable"] == 1 and v["n_enclosed"] == 2 for v in C))
    d = os.path.join(RES, "networks"); sv = J("ensemble_survey.json"); total = 0; bad = []; pairs = 0
    for f in sorted(os.listdir(d)):
        if f.endswith("_orbits.json") and sv[f[:-12]]["chaotic"]:
            C = [v for v in json.load(open(os.path.join(d, f))) if proved(v)]; total += len(C); c = {}; nd, _ = distinct_checks(C, c); pairs += c["points"]; bad += [f] if nd or not all(v["n_unstable"] >= 1 for v in C) else []
    expect("random networks: %d orbits, distinct for each network, each with an unstable multiplier" % total, not bad, "(%d pairs compared by points)" % pairs)
    L = [v for v in J("certified_L24.json") if v["success"]]; W = set().union(*(primitive_words(k) for k in range(2, 8))); expect("L24: the words are all the %d primitive cyclic words of length 2 to 7" % len(W), len(L) == len(W) and {v["word_proved"] for v in L} == W and all(v["minimal_period"] for v in L))
    expect("L24: |mu_1| > 1 > |mu_2| and e^{-T} < 1", all(abs(ball(v["mu1_str"])[0]) - ball(v["mu1_str"])[1] > 1 > abs(ball(v["mu3_str"])[0]) + ball(v["mu3_str"])[1] and ball(v["period_str"])[0] > ball(v["period_str"])[1] for v in L))
    V = [[Fr(x) for x in row] for row in json.load(open(os.path.join(DATA, "net_L24.json")))["V"]]; g = [[sum(r[a] * r[b] for r in V) for b in range(3)] for a in range(3)]
    det = sum(g[0][a] * (g[1][(a + 1) % 3] * g[2][(a + 2) % 3] - g[1][(a + 2) % 3] * g[2][(a + 1) % 3]) for a in range(3)); expect("L24: the matrix V has rank three", len(V) == 24 and all(len(r) == 3 for r in V) and det != 0, "(det V^T V = %.6g)" % float(det))
    print("all comparisons succeed" if ok else "SOME COMPARISONS FAIL"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
