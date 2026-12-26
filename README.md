# Alon's two-thirds conjecture for the representation [2,1^{n-2}] of the symmetric group

Zenodo: [doi:10.5281/zenodo.24899457](https://doi.org/10.5281/zenodo.24899457) (all versions).

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem). Work done while in research partnership with Axia (BRAG Research Partnership).

For a weighted graph G on n vertices and an irreducible representation of S_n indexed by a partition mu, let lambda(G, mu) be the smallest eigenvalue of the sum over edges ij of w_ij (I - rho_mu((i j))). Alon (arXiv:2610.22151, Conjecture 1.5) conjectured that lambda(G, tau) >= (2/3) lambda(G, sigma) whenever sigma dominates tau and sigma is not the one-row partition. The paper proves the conjecture for tau = [2,1^{n-2}] and every weighted graph, by bounding both sides with 2W - max(d_u + d_v), the maximum taken over edges uv, where W is the total weight and d_u the weighted degree. For even n the constant 2/3 is attained (Alon, Theorem 4.5).

## Contents

- `main.tex`, [`main.pdf`](main.pdf): the paper.
- `code/`: the programs behind the numerical checks mentioned in the paper. They are not part of the proofs.
  - `yof.py`: Young's orthogonal form and the smallest eigenvalue of L(G, mu).
  - `csigma.py`: the constant c_mu in exact rational arithmetic for every partition of n <= 24.
  - `colopt.py`: every unweighted graph with 4 <= n <= 7 (the NetworkX graph atlas), every pair of Conjecture 1.5, and the bound (3/2)(2W - max(d_u + d_v)).
  - `genchk.py`: random weighted graphs with 4 <= n <= 8 (fixed seed).
- `expected/`: the outputs of the three programs.

## Running the checks

Python 3 with NumPy and NetworkX (checked with NumPy 2.4.6 and NetworkX 3.6.1). From `code/`:

```
python csigma.py > csigma_out.txt
python genchk.py > genchk_out.txt
python colopt.py            # writes colopt_out.txt
```

Each takes a few seconds. `csigma_out.txt` and `genchk_out.txt` agree with `expected/` byte for byte. `colopt_out.txt` has the same pairs, minima and maximum violations as `expected/colopt_out.txt`. Pairs with equal minima can be listed in a different order, and where several graphs attain a minimum the graph printed can differ; both depend on floating-point rounding.

## License

The paper is distributed under CC BY 4.0 and the code under the MIT License.
