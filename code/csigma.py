"""Test-state bound on weighted stars. For a leaf j, R = projector onto {v: rho((j n))v = v}, normalised.
tr(R L) = sum_{i != j} a_i * c_sigma with c_sigma = 1 - (chi_t + chi_3)/(d + chi_t)  (normalised characters),
so lam_min(G,sigma) <= c_sigma*(W - a_max). With lam_min(G,(2,1^(n-2))) = 2W - mu >= W - a_max (Anderson-Morley)
this gives ratio >= 1/c_sigma for every pair (sigma, (2,1^(n-2))).
Normalised characters from contents: chi_t = sum c / C(n,2); chi_3 = (sum c^2 - C(n,2)) / (2 C(n,3)).
Part 1: exact c_sigma (Fractions) for every shape, n<=24. Part 2: check the bound against yof at random weights."""
from fractions import Fraction as F
from math import comb
import sys, numpy as np
from yof import partitions, Rep, lam_min

def csig(p):
    n = sum(p); cs = [j - i for i, r in enumerate(p) for j in range(r)]
    ct = F(sum(cs), comb(n, 2)); c3 = F(sum(c*c for c in cs) - comb(n, 2), 2*comb(n, 3))
    return 1 - (ct + c3)/(1 + ct)

for n in range(4, 25):
    sh = [p for p in partitions(n) if p not in ((n,), (1,)*n, (2,) + (1,)*(n-2))]
    vals = sorted(((csig(p), p) for p in sh), reverse=True)
    m2 = [(v, p) for v, p in vals if set(p) == {2} or p == (2,)*(n//2) + (1,)*(n % 2)]
    top = vals[:3]
    print(f"n={n}: max c = {top[0][0]} ({float(top[0][0]):.4f}) at {top[0][1]}; next {[(str(v), p) for v, p in top[1:3]]}"
          + (f"; c(2^m[,1]) = {m2[0][0]}" if m2 else ""))
    if n > 12: continue
rng = np.random.default_rng(5)
worst = 0
for n in (5, 6, 7, 8):
    sh = [p for p in partitions(n) if p not in ((n,), (1,)*n)]
    reps = {p: Rep(p) for p in sh}
    for _ in range(40):
        a = rng.exponential(size=n-1) ** 2
        W = {(i, n): a[i-1] for i in range(1, n)}
        for p, r in reps.items():
            if p == (2,) + (1,)*(n-2): continue
            lm = lam_min(r, W); bd = float(csig(p))*(a.sum() - a.max())
            worst = max(worst, lm - bd)
print(f"max over samples of lam_min(sigma) - c_sigma*(W - a_max) = {worst:.3e} (must be <= 0)")
