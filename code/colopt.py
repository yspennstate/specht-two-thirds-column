"""Exhaustive unweighted check of Alon's Conjecture 1.5 for n = 4..7: every graph in the networkx atlas
(all graphs up to isomorphism), every pair sigma dominating tau, sigma != [n], sigma != tau.
Ratio r = lam(G,tau)/lam(G,sigma), skipped when lam(G,sigma) = 0 (exactly when sigma dominates the
component-size partition, asserted). Also an exhaustive check of the PROOF_tau21 bound
lam(G,mu) <= (3/2)(2W - max_{uv in E}(d_u+d_v)). Seconds."""
import itertools, numpy as np, networkx as nx
from yof import partitions, Rep, lam_min, dominates

assert dominates((2, 2, 2), (2, 2, 1, 1)) and not dominates((2, 2, 1, 1), (2, 2, 2))
atlas = nx.graph_atlas_g()
expect = {4: 11, 5: 34, 6: 156, 7: 1044}
out = []
def say(s): print(s); out.append(s)

for n in (4, 5, 6, 7):
    gs = [g for g in atlas if g.number_of_nodes() == n]
    assert len(gs) == expect[n], (n, len(gs))
    sh = [p for p in partitions(n) if p != (n,)]
    reps = {p: Rep(p) for p in sh}
    pairs = [(s, t) for s in sh for t in sh if s != t and dominates(s, t)]
    best = {pr: (9.0, None) for pr in pairs}
    bound_viol = 0.0; zero_bad = 0
    for g in gs:
        if g.number_of_edges() == 0: continue
        W = {tuple(sorted((a+1, b+1))): 1.0 for a, b in g.edges()}
        deg = dict(g.degree())
        am = max(deg[a] + deg[b] for a, b in g.edges())
        comp = tuple(sorted((len(c) for c in nx.connected_components(g)), reverse=True))
        lm = {p: lam_min(r, W) for p, r in reps.items()}
        for p in sh:
            if p == (1,)*n: continue
            bound_viol = max(bound_viol, lm[p] - 1.5*(2*len(W) - am))
            if (lm[p] < 1e-9) != dominates(p, comp): zero_bad += 1
        for s, t in pairs:
            if lm[s] < 1e-9: continue
            r = lm[t]/lm[s]
            if r < best[(s, t)][0]: best[(s, t)] = (r, g)
    say(f"n={n}: graphs {len(gs)}, pairs {len(pairs)}, zero-pattern mismatches {zero_bad}, "
        f"max violation of (3/2)(2W-max(du+dv)) bound {bound_viol:.2e}")
    for (s, t), (r, g) in sorted(best.items(), key=lambda kv: kv[1][0]):
        if g is None: continue
        degs = sorted((d for _, d in g.degree()), reverse=True)
        tag = 'conn' if nx.is_connected(g) else 'disc'
        flag = '  <-- BELOW 2/3' if r < 2/3 - 1e-9 else ''
        say(f"  sigma={s} tau={t}: min {r:.6f}  m={g.number_of_edges()} {tag} deg={degs} "
            f"edges={sorted(g.edges())}{flag}")

# controls
K24 = {(a, b): 1.0 for a in (1, 2) for b in (3, 4, 5, 6)}
c = lam_min(Rep((2, 2, 1, 1)), K24) / lam_min(Rep((2, 2, 2)), K24)
say(f"control K_(2,4) ([2,2,2],[2,2,1,1]) = {c:.6f} (expect 0.75)")
open('colopt_out.txt', 'w').write('\n'.join(out) + '\n')
