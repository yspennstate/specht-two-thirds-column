"""Young orthogonal form for S_n and Laplacians L(G,rho)=sum w_ij (I - rho((ij))).
Controls: unit star (Alon Thm 4.5): lam_min(2^m)=3m-3, lam_min(2,1^(2m-2))=2m-2.
K_(1,5): 6 and 4. K_(2,4): min ratio over dominance pairs = 3/4.
Then: one-sided first-order perturbation of the ratio at the star equality case."""
import itertools, sys
import numpy as np

def partitions(n, maxp=None):
    if maxp is None: maxp = n
    if n == 0: yield (); return
    for k in range(min(n, maxp), 0, -1):
        for p in partitions(n - k, k): yield (k,) + p

def syt(shape):
    n = sum(shape); res = []
    def rec(rows, k, pos):
        if k > n: res.append(dict(pos)); return
        for r in range(len(shape)):
            c = rows[r]
            if c < shape[r] and (r == 0 or rows[r-1] > c):
                rows[r] += 1; pos[k] = (r, c)
                rec(rows, k + 1, pos)
                rows[r] -= 1; del pos[k]
    rec([0]*len(shape), 1, {})
    return res

class Rep:
    def __init__(self, shape):
        self.shape = shape; self.T = syt(shape); self.n = sum(shape)
        self.key = {tuple(sorted(t.items())): a for a, t in enumerate(self.T)}
        d = len(self.T); self.d = d
        self.s = {}
        for i in range(1, self.n):
            M = np.zeros((d, d))
            for a, t in enumerate(self.T):
                (r1, c1), (r2, c2) = t[i], t[i+1]
                if r1 == r2: M[a, a] = 1.0
                elif c1 == c2: M[a, a] = -1.0
                else:
                    r = (c2 - r2) - (c1 - r1)
                    M[a, a] = 1.0 / r
                    t2 = dict(t); t2[i], t2[i+1] = t[i+1], t[i]
                    b = self.key[tuple(sorted(t2.items()))]
                    M[b, a] = np.sqrt(1 - 1.0 / r**2)
            self.s[i] = M
        self.tr = {}
        for a in range(1, self.n + 1):
            for b in range(a + 1, self.n + 1):
                # (a b) = s_a s_{a+1} ... s_{b-2} s_{b-1} s_{b-2} ... s_a
                seq = list(range(a, b - 1)) + [b - 1] + list(range(b - 2, a - 1, -1))
                M = np.eye(d)
                for i in seq: M = M @ self.s[i]
                self.tr[(a, b)] = M
    def lap(self, W):
        L = np.zeros((self.d, self.d))
        for (a, b), w in W.items():
            if w: L += w * (np.eye(self.d) - self.tr[(min(a, b), max(a, b))])
        return (L + L.T) / 2

def lam_min(rep, W): return np.linalg.eigvalsh(rep.lap(W))[0]

def dominates(s, t):
    ps = pt = 0
    for k in range(max(len(s), len(t))):
        ps += s[k] if k < len(s) else 0; pt += t[k] if k < len(t) else 0
        if ps < pt: return False
    return True

def check_rep(rep):
    # sanity: transpositions square to I and are symmetric; s_i braid
    for M in rep.tr.values():
        assert np.allclose(M @ M, np.eye(rep.d)) and np.allclose(M, M.T)

if __name__ == "__main__":
    out = []
    # controls: star
    for m in (2, 3, 4):
        n = 2*m; W = {(i, n): 1.0 for i in range(1, n)}
        rs, rt = Rep((2,)*m), Rep((2,) + (1,)*(2*m-2))
        check_rep(rs); check_rep(rt)
        ls, lt = lam_min(rs, W), lam_min(rt, W)
        out.append(f"star n={n}: sigma=(2^{m}) {ls:.6f} (expect {3*m-3}), tau=(2,1^{2*m-2}) {lt:.6f} (expect {2*m-2}), ratio {lt/ls:.6f}")
    # control K_(2,4): min ratio over dominance pairs, nontrivial
    n = 6; W = {(a, b): 1.0 for a in (1, 2) for b in range(3, 7)}
    reps = {p: Rep(p) for p in partitions(n) if p not in ((n,), (1,)*n)}
    lm = {p: lam_min(r, W) for p, r in reps.items()}
    best = min((lm[t]/lm[s], s, t) for s in reps for t in reps if s != t and dominates(s, t))
    out.append(f"K_(2,4) min ratio {best[0]:.6f} at sigma={best[1]} tau={best[2]} (expected 3/4)")
    print("\n".join(out))
