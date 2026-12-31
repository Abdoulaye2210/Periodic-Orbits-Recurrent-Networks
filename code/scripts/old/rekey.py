"""convert the keys of certified_NAME.json from 'k:T' to 'k:T:y0' (the format of certify_all.py)"""
import sys, os, json, pickle
from config import RES
name = sys.argv[1]
OS = pickle.load(open(os.path.join(RES, "orbits_%s.pkl" % name), "rb"))["OS"]
f = os.path.join(RES, "certified_%s.json" % name)
done = json.load(open(f)); new = {}
for key, v in done.items():
    if key.count(":") == 2:
        new[key] = v; continue
    k, T = int(key.split(":")[0]), float(key.split(":")[1])
    cands = [o for o in OS.orbits if o["k"] == k and abs(o["T"] - T) < 1e-8 * max(1, T)]
    assert len(cands) == 1, (key, len(cands))
    o = cands[0]
    new["%d:%.9f:%.9f" % (o["k"], o["T"], o["Y"][0][0])] = v
json.dump(new, open(f, "w"))
print(name, len(done), "->", len(new), "entries")
