"""Out-of-sample errors of the reduced return maps: models fitted on the first trajectory (A) are evaluated on
the second, independent trajectory (B), and conversely.  All errors are root mean square errors of one-step
predictions, in the coordinates of the section, divided by the root mean square distance of the data to their
mean.  Usage: python3 eval_oos.py NAME   ->  results/oos_NAME.json"""
import sys, os, json, pickle
import numpy as np
from config import RES
import compare_search as CS


def binned_errors(vtr, Ytr, v, Y, nbins=400):
    """one-step errors of the binned map of PC1 fitted on (vtr, Ytr), evaluated on (v, Y): in PC1 and in the
    section, the predicted section point being the bin average at the predicted value of PC1"""
    bm = CS.BinnedMap(vtr, Ytr, nbins=nbins)
    pv = bm(v[:-1, None])[:, 0]
    e1 = float(np.sqrt(np.mean((pv - v[1:]) ** 2)))
    pred = np.stack([np.interp(pv, bm.cen, bm.ys[:, c]) for c in range(Y.shape[1])], 1)
    e2 = float(np.sqrt(np.mean(np.sum((pred - Y[1:]) ** 2, 1))))
    return e1, e2


def main(name):
    YA, kap = CS.load_sec(name, "A"); YB, _ = CS.load_sec(name, "B")
    out = {}
    for lab, Ytr in (("A", YA), ("B", YB)):
        mu = Ytr.mean(0); X = Ytr - mu
        U_, S_v, Vt = np.linalg.svd(X[:20000], full_matrices=False)
        size = float(np.sqrt(np.mean(np.sum(X ** 2, 1))))
        # one-dimensional linear reduction: binned map of the first principal coordinate
        vtr = X @ Vt[0]; sd = float(np.std(vtr))
        r = {}
        for dl, Y in (("A", YA), ("B", YB)):
            e1, e2 = binned_errors(vtr, Ytr, (Y - mu) @ Vt[0], Y)
            r["pc1_" + dl] = e1 / sd; r["err_" + dl] = e2 / size
        r["train"] = lab
        out["pca1" + ("" if lab == "A" else "@B")] = r
    for f in sorted(os.listdir(RES)):
        if f.startswith("model_%s_" % name) and f.endswith(".pkl"):
            lab = f[len("model_%s_" % name):-4]
            d = pickle.load(open(os.path.join(RES, f), "rb"))
            M, mu, Vt, scale = d["M"], d["mu"], d["Vt"], d["scale"]
            size = np.sqrt(np.mean(np.sum((YA - mu) ** 2, 1)))
            res = {}
            for dl, Y in (("A", YA), ("B", YB)):
                Z = ((Y - mu) @ Vt.T) / scale
                rec, pred, lat = M.errors(Z[:-1], Z[1:])
                # back to section coordinates: Z has the scale of the data divided by `scale`
                res["err_" + dl] = float(pred * scale / size)
                res["rec_" + dl] = float(rec * scale / size)
            res["train"] = "B" if lab.endswith("@B") else "A"
            out[lab] = res
    json.dump(out, open(os.path.join(RES, "oos_%s.json" % name), "w"), indent=1)
    for k, v in out.items():
        print("%-16s %s" % (k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()}))


if __name__ == "__main__":
    main(sys.argv[1])
