"""General weighted graphs: check (i) per-pair bound lam_min(G,mu) <= c_mu*A + c'_mu*D for every vertex pair uv
(A = weight on edges meeting uv in one vertex, D = weight on edges disjoint from uv), (ii) weighted Anderson-Morley
lam_max(L_G) <= max_{uv in E}(d_u+d_v), (iii) lam_min(G,(2,1^(n-2))) >= (2/3) lam_min(G,mu) for every mu != (n),(1^n).
Random sparse/dense/exponential weights, n=4..8. Seconds."""
import itertools, numpy as np
from fractions import Fraction as F
from math import comb
from yof import partitions, Rep, lam_min

def chars(p):
    n = sum(p); cs = [j - i for i, r in enumerate(p) for j in range(r)]
    return F(sum(cs), comb(n, 2)), F(sum(c*c for c in cs) - comb(n, 2), 2*comb(n, 3))

rng = np.random.default_rng(17)
viol = {'pair': 0.0, 'am': 0.0}; worst_ratio = (9, None)
for n in (4, 5, 6, 7, 8):
    edges = list(itertools.combinations(range(1, n+1), 2))
    sh = [p for p in partitions(n) if p not in ((n,), (1,)*n)]
    nu = (2,) + (1,)*(n-2)
    reps = {p: Rep(p) for p in sh}
    # c' from the representation directly: 1 - tr(P+ rho(f))/dim P+ for f disjoint from (1 2)
    cpr = {}
    for p, r in reps.items():
        if n < 4 or p == nu: continue
        Pp = (np.eye(r.tr[(1, 2)].shape[0]) + r.tr[(1, 2)]) / 2
        cpr[p] = 1 - np.trace(Pp @ r.tr[(3, 4)]) / np.trace(Pp)
    trials = 60 if n < 8 else 25
    for _ in range(trials):
        kind = rng.integers(3)
        w = rng.exponential(size=len(edges)) ** (1 + 2*kind)
        w *= rng.random(len(edges)) < (0.35 + 0.3*kind)
        if w.sum() == 0: continue
        W = dict(zip(edges, w)); tot = w.sum()
        deg = np.zeros(n+1)
        for (u, v), x in W.items(): deg[u] += x; deg[v] += x
        Lg = np.diag(deg[1:])
        for (u, v), x in W.items(): Lg[u-1, v-1] -= x; Lg[v-1, u-1] -= x
        mu_max = np.linalg.eigvalsh(Lg)[-1]
        am = max((deg[u]+deg[v] for (u, v), x in W.items() if x > 0), default=0)
        viol['am'] = max(viol['am'], mu_max - am)
        lm = {p: lam_min(r, W) for p, r in reps.items()}
        for p in sh:
            if p == nu: continue
            ct, c3 = chars(p); c = float(1 - (ct + c3)/(1 + ct))
            for (u, v) in edges:
                A = sum(x for f, x in W.items() if len(set(f) & {u, v}) == 1)
                D = sum(x for f, x in W.items() if not set(f) & {u, v})
                viol['pair'] = max(viol['pair'], lm[p] - (c*A + cpr[p]*D))
            if lm[p] > 1e-9:
                r_ = lm[nu]/lm[p]
                if r_ < worst_ratio[0]: worst_ratio = (r_, (n, p))
print(f"max violation of per-pair bound {viol['pair']:.2e}; of Anderson-Morley {viol['am']:.2e} (both must be <= ~1e-12)")
print(f"min lam(2,1^(n-2))/lam(mu) over samples {worst_ratio[0]:.6f} at {worst_ratio[1]} (must be >= 2/3)")
