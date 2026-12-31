"""The networks  z' = -z + W sigma(z) + b,  sigma(u) = (|u+1| - |u-1|)/2,  with rational weights."""
from fractions import Fraction as Fr
import numpy as np


class Net:
    def __init__(self, name, Wq, bq, info=None):
        self.name = name
        self.Wq = [[Fr(x) for x in row] for row in Wq]
        self.bq = [Fr(x) for x in bq]
        self.n = len(self.bq)
        self.W = np.array([[float(x) for x in row] for row in self.Wq])
        self.b = np.array([float(x) for x in self.bq])
        self.info = info or {}
        self.fac = None                 # optional factors (V, K) of a weight matrix of low rank, W = V K, rational entries

    def to_json(self):
        return dict(name=self.name, n=self.n, W=[[str(x) for x in row] for row in self.Wq],
                    b=[str(x) for x in self.bq], info=self.info)

    @staticmethod
    def from_json(d):
        return Net(d["name"], d["W"], d["b"], d.get("info"))


def zou_nossek():
    """three-cell network of Zou and Nossek: p1 = 1.25, p2 = 1.1, p3 = 1, s = 3.2, r = 4.4"""
    p1, p2, p3, s, r = Fr(5, 4), Fr(11, 10), Fr(1), Fr(16, 5), Fr(22, 5)
    W = [[p1, -s, -s], [-s, p2, -r], [-s, r, p3]]
    return Net("ZN3", W, [0, 0, 0], dict(kind="Zou-Nossek", p1="5/4", p2="11/10", p3="1", s="16/5", r="22/5"))


def random_net(n, g, seed, p=0.0, name=None):
    """W = round(g J + p I, 3 decimals), J_ij ~ N(0, 1/n) off the diagonal (numpy default_rng(seed)), J_ii = 0"""
    rng = np.random.default_rng(seed)
    J = rng.standard_normal((n, n)) / np.sqrt(n)
    np.fill_diagonal(J, 0.0)
    Wf = np.round(g * J + p * np.eye(n), 3)
    W = [[Fr(int(round(float(x) * 1000)), 1000) for x in row] for row in Wf]
    return Net(name or "R%d" % n, W, [0] * n, dict(kind="random", n=n, g=g, seed=seed, p=p))
