"""Small multilayer perceptrons in NumPy (tanh units, Adam) and the return-map model:
an encoder E: R^r -> R^d, a decoder Dn: R^d -> R^r and a latent map Phi: R^d -> R^d trained on pairs
(y_k, y_{k+1}) of consecutive points of a Poincare section with the loss
      | Dn(E(y_k)) - y_k |^2  +  | Dn(Phi(E(y_k))) - y_{k+1} |^2  +  w_lat | Phi(E(y_k)) - E(y_{k+1}) |^2
plus a term that keeps the mean square of each latent coordinate close to one."""
import numpy as np


class MLP:
    def __init__(self, sizes, rng, out_scale=1.0):
        self.sizes = sizes
        self.W = [rng.standard_normal((a, b)) * np.sqrt(1.0 / a) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.W[-1] *= out_scale
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.t = 0

    def forward(self, x, store=True):
        acts = [x]
        for l, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if l < len(self.W) - 1:
                x = np.tanh(x)
            acts.append(x)
        if store:
            self.acts = acts
        return x

    __call__ = lambda self, x: self.forward(x, store=False)

    def backward(self, g):
        """g = dL/d(output) for the last stored forward pass; returns dL/d(input) and stores the gradients"""
        gW = [None] * len(self.W); gb = [None] * len(self.b)
        for l in range(len(self.W) - 1, -1, -1):
            if l < len(self.W) - 1:
                g = g * (1.0 - self.acts[l + 1] ** 2)
            gW[l] = self.acts[l].T @ g
            gb[l] = g.sum(0)
            g = g @ self.W[l].T
        self.grads = gW + gb
        return g

    def step(self, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        params = self.W + self.b
        for i, (p, g) in enumerate(zip(params, self.grads)):
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            p -= lr * (self.m[i] / (1 - b1 ** self.t)) / (np.sqrt(self.v[i] / (1 - b2 ** self.t)) + eps)

    def fwd(self, x):
        """forward pass returning the activations (for repeated applications of the same network)"""
        acts = [x]
        for l, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if l < len(self.W) - 1:
                x = np.tanh(x)
            acts.append(x)
        return x, acts

    def bwd(self, acts, g):
        """backward pass for stored activations; returns (dL/dinput, list of gradients)"""
        L = len(self.W)
        gW = [None] * L; gb = [None] * L
        for l in range(L - 1, -1, -1):
            if l < L - 1:
                g = g * (1.0 - acts[l + 1] ** 2)
            gW[l] = acts[l].T @ g
            gb[l] = g.sum(0)
            g = g @ self.W[l].T
        return g, gW + gb

    def jac_batch(self, X):
        """Jacobian matrices at the rows of X: array (N, out, in)"""
        a = X; J = None
        for l, (W, b) in enumerate(zip(self.W, self.b)):
            a = a @ W + b
            J = np.broadcast_to(W.T, (len(X),) + W.T.shape) if J is None else np.einsum('oh,nhi->noi', W.T, J)
            if l < len(self.W) - 1:
                a = np.tanh(a)
                J = J * (1.0 - a ** 2)[:, :, None]
        return J

    def jac(self, x):
        """Jacobian matrix of the network at a single point x"""
        J = np.eye(len(x)); a = x
        for l, (W, b) in enumerate(zip(self.W, self.b)):
            a = a @ W + b
            J = J @ W
            if l < len(self.W) - 1:
                a = np.tanh(a)
                J = J * (1.0 - a ** 2)[None, :]
        return J.T


class Identity:
    def __call__(self, x):
        return x


class ReturnMapModel:
    """identity=True: no encoder and no decoder (d = r), only the map Phi is learned."""
    def __init__(self, r, d, width=64, depth=2, seed=0, identity=False):
        rng = np.random.default_rng(seed)
        self.r, self.d, self.identity = r, d, identity
        self.Phi = MLP([d] + [width] * depth + [d], rng)
        if identity:
            assert r == d
            self.E = Identity(); self.Dn = Identity()
        else:
            self.E = MLP([r] + [width] * depth + [d], rng)
            self.Dn = MLP([d] + [width] * depth + [r], rng)

    def fit(self, Y0, Y1, epochs=300, batch=256, lr=2e-3, seed=0, verbose=False, w_lat=1.0, w_scale=1.0):
        rng = np.random.default_rng(seed)
        N = len(Y0); hist = []
        nb = max(1, N // batch)
        for ep in range(epochs):
            lr_e = lr * 0.5 * (1 + np.cos(np.pi * ep / epochs)) + 1e-5
            perm = rng.permutation(N); tot = 0.0
            for bi in range(nb):
                idx = perm[bi * batch:(bi + 1) * batch]
                y0, y1 = Y0[idx], Y1[idx]; B = len(idx)
                if self.identity:
                    r2 = self.Phi.forward(y0) - y1
                    self.Phi.backward(2 * r2 / B); self.Phi.step(lr_e)
                    tot += np.sum(r2 ** 2) / B
                    continue
                Uall = self.E.forward(np.concatenate([y0, y1], 0))
                u, u1 = Uall[:B], Uall[B:]
                v = self.Phi.forward(u)
                out = self.Dn.forward(np.concatenate([u, v], 0))
                r1 = out[:B] - y0; r2 = out[B:] - y1; r3 = v - u1
                sc = np.mean(u ** 2, axis=0) - 1.0
                loss = (np.sum(r1 ** 2) + np.sum(r2 ** 2) + w_lat * np.sum(r3 ** 2)) / B + w_scale * np.sum(sc ** 2)
                g = self.Dn.backward(np.concatenate([2 * r1 / B, 2 * r2 / B], 0))
                gv = g[B:] + 2 * w_lat * r3 / B
                gu = g[:B] + self.Phi.backward(gv) + w_scale * 4 * sc[None, :] * u / B
                gu1 = -2 * w_lat * r3 / B
                self.E.backward(np.concatenate([gu, gu1], 0))
                for net in (self.E, self.Dn, self.Phi):
                    net.step(lr_e)
                tot += loss
            hist.append(tot / nb)
            if verbose and (ep % max(1, epochs // 10) == 0 or ep == epochs - 1):
                print("      epoch %4d  loss %.3e" % (ep, hist[-1]), flush=True)
        return hist

    def fit_rollout(self, Z, S=4, epochs=150, batch=256, lr=2e-3, seed=0, w_scale=1.0):
        """training with an S-step rollout of the latent map: for consecutive data points z_j, ..., z_{j+S}
        the loss is the mean of |G(u_j) - z_j|^2 + (1/S) sum_s ( |G(Phi^s(u_j)) - z_{j+s}|^2 + |Phi^s(u_j) - E(z_{j+s})|^2 )
        with u_j = E(z_j), plus the normalization of the latent scale."""
        assert not self.identity
        rng = np.random.default_rng(seed)
        Nn = len(Z) - S; hist = []
        nb = max(1, Nn // batch)
        for ep in range(epochs):
            lr_e = lr * 0.5 * (1 + np.cos(np.pi * ep / epochs)) + 1e-5
            perm = rng.permutation(Nn); tot = 0.0
            for bi in range(nb):
                idx = perm[bi * batch:(bi + 1) * batch]; B = len(idx)
                ys = [Z[idx + s] for s in range(S + 1)]
                Uall, actsE = self.E.fwd(np.concatenate(ys, 0))
                u0 = Uall[:B]
                targ = [Uall[s * B:(s + 1) * B] for s in range(S + 1)]
                us = [u0]; actsP = []
                for s in range(S):
                    u, a = self.Phi.fwd(us[-1]); us.append(u); actsP.append(a)
                out, actsD = self.Dn.fwd(np.concatenate(us, 0))
                res = [out[s * B:(s + 1) * B] - ys[s] for s in range(S + 1)]
                lat = [us[s] - targ[s] for s in range(1, S + 1)]
                sc = np.mean(u0 ** 2, axis=0) - 1.0
                loss = (np.sum(res[0] ** 2) + sum(np.sum(r ** 2) for r in res[1:]) / S
                        + sum(np.sum(l ** 2) for l in lat) / S) / B + w_scale * np.sum(sc ** 2)
                gout = np.concatenate([2 * res[0] / B] + [2 * r / (S * B) for r in res[1:]], 0)
                gU, gradD = self.Dn.bwd(actsD, gout)
                gus = [gU[s * B:(s + 1) * B].copy() for s in range(S + 1)]
                for s in range(1, S + 1):
                    gus[s] += 2 * lat[s - 1] / (S * B)
                gradP = None
                for s in range(S, 0, -1):
                    gprev, gp = self.Phi.bwd(actsP[s - 1], gus[s])
                    gus[s - 1] += gprev
                    gradP = gp if gradP is None else [a + b for a, b in zip(gradP, gp)]
                gus[0] += w_scale * 4 * sc[None, :] * u0 / B
                gE_in = [gus[0]] + [-2 * lat[s - 1] / (S * B) for s in range(1, S + 1)]
                _, gradE = self.E.bwd(actsE, np.concatenate(gE_in, 0))
                for net, gr in ((self.E, gradE), (self.Dn, gradD), (self.Phi, gradP)):
                    net.grads = gr; net.step(lr_e)
                tot += loss
            hist.append(tot / nb)
        return hist

    def errors(self, Y0, Y1):
        """rms errors: reconstruction, one-step prediction (both in the data space), latent consistency"""
        u = self.E(Y0)
        return (float(np.sqrt(np.mean(np.sum((self.Dn(u) - Y0) ** 2, 1)))),
                float(np.sqrt(np.mean(np.sum((self.Dn(self.Phi(u)) - Y1) ** 2, 1)))),
                float(np.sqrt(np.mean(np.sum((self.Phi(u) - self.E(Y1)) ** 2, 1)))))


def latent_cycles(Phi, U0, k, iters=40, tol=1e-10, chunk=1000, maxstep=None):
    """periodic points of period k of the learned map Phi by Newton's method on Phi^k(u) - u started at the rows
    of U0.  Returns the converged points (one per row that converged)."""
    out = []
    d = U0.shape[1]
    span = U0.max(0) - U0.min(0)
    maxstep = 0.2 * span if maxstep is None else maxstep
    I = np.eye(d)
    for c0 in range(0, len(U0), chunk):
        u = U0[c0:c0 + chunk].copy()
        ok = np.ones(len(u), bool)
        for it in range(iters):
            x = u; J = None
            for s in range(k):
                Jx = Phi.jac_batch(x)
                J = Jx if J is None else Jx @ J
                x = Phi(x)
            G = x - u
            A = J - I
            det_ok = np.abs(np.linalg.det(A)) > 1e-12
            du = np.zeros_like(u)
            if det_ok.any():
                du[det_ok] = np.linalg.solve(A[det_ok], -G[det_ok][:, :, None])[:, :, 0]
            ok &= det_ok
            du = np.clip(du, -maxstep, maxstep)
            u = u + du
        x = u
        for s in range(k):
            x = Phi(x)
        res = np.abs(x - u).max(1)
        good = ok & (res < tol) & np.all(u > U0.min(0) - 0.05 * span, 1) & np.all(u < U0.max(0) + 0.05 * span, 1)
        out.append(u[good])
    return np.concatenate(out) if out else np.zeros((0, d))


def distinct_cycles(Phi, pts, k, tol):
    """orbits of the periodic points pts under Phi, without repetitions and without cycles of smaller period"""
    cycles = []; keys = []
    for u0 in pts:
        orb = [u0]; x = u0[None, :]
        for _ in range(k - 1):
            x = Phi(x); orb.append(x[0])
        orb = np.array(orb)
        prim = True
        for i in range(k):
            for j in range(i + 1, k):
                if np.abs(orb[i] - orb[j]).max() < tol:
                    prim = False
        if not prim:
            continue
        i0 = int(np.lexsort(orb.T[::-1])[0])
        key = np.roll(orb, -i0, axis=0)
        if any(np.abs(key - q).max() < tol for q in keys):
            continue
        keys.append(key); cycles.append(orb)
    return cycles
