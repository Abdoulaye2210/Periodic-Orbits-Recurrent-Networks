"""The networks studied in the paper and the parameters of the searches."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)
from plnet.nets import zou_nossek, random_net

DATA = os.path.join(ROOT, "data"); RES = os.path.join(ROOT, "results"); FIG = os.path.join(ROOT, "figs")
TEX = os.path.join(ROOT, "tables")

# name: network, section unit (0-based), seed of the initial point, step of the event search, number of returns
#       of the training trajectory, largest number of returns K of the orbits, dimension of the latent space
CASES = {
    "R24": dict(net=lambda: random_net(24, 6.0, 6, 0.0, name="R24"), kap=15, seed0=106, h=0.004, nret=30000,
                K=13, dlat=1, epochs=150),
    "ZN3": dict(net=zou_nossek, kap=0, seed0=7, h=0.01, nret=30000, K=8, dlat=2, epochs=200),
    # the same network as R24 with another section, {z_5 = -1}, on which the section points lie close to a
    # curve that folds over its first principal component (used only to compare the coordinates of the search)
    "R24c": dict(net=lambda: random_net(24, 6.0, 6, 0.0, name="R24"), kap=4, s=-1.0, seed0=106, h=0.004,
                 nret=30000, K=10, dlat=1, epochs=150),
}
