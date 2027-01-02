# Speed

How long the analyses take on models of the size of design work, where the time goes, and how this compares with flat shell elements at equal accuracy.

## What takes the time

A linear analysis has three parts: the matrices of the elements, the factorisation of the reduced stiffness {math}`Z^T K Z`, and solutions with the factors. A shell with {math}`n` free unknowns costs {math}`O(n)` for the first,
{math}`O(n^{3/2})` for the second and {math}`O(n \log n)` for each of the third, so the factorisation decides for large models. A buckling analysis needs two factorisations, as does one of vibrations, a nonlinear path one for each iteration.

- **Factorisation** ({class}`structiga.sparse.Factor`): multifrontal, in the order of a nested dissection. Large dense blocks are divided into tiles, which the threads take as soon as they are ready. The order is kept for matrices with the same pattern, so Newton's method pays for it once. Memory of the size of the last factors is kept for the next factorisation.
- **Eigenvalues** ({mod}`structiga.eigen`): the method of Lanczos with four vectors at a time, which go through the factors together. Buckling uses the factors of the static solution; only load factors that are very close to each other need a shift and one more factorisation. The number of negative pivots of a last factorisation proves that no eigenvalue was missed; without this proof structsolve takes over.
- **Matrices, forces and gradients**: the operations at a point are recorded once and then followed for four points at a time; the points of an element are multiplied as one dense block. Surfaces and joints use all threads.
- **Number of variables**: one evaluation gives the derivatives for all variables, so 1000 variables cost as much as 10. The terms of a gradient are added before they are led back through the laminate.
- **Contacts** with automatic density: when points are added, each state of a path under load control is corrected where it is. The path is followed again only if that fails.

{func}`structiga.threads` sets the number of threads. At the start it is that of `STRUCTIGA_THREADS`, else of `OMP_NUM_THREADS`, else the number of processors, at most 4. On one computer the matrices, factors, solutions and gradients are equal to
the last bit for any number of threads (`tests/test_sparse.py`). Another processor may have other instructions and then other last digits.

SuperLU of SciPy remains for complex matrices (harmonic vibration) and where the pivots on the diagonal are too small; every solution is checked by its backward error.

On a stiffened panel with 31 302 unknowns and one thread, half of a nonlinear path of ten steps goes into the tangents and internal forces, and a third into the factorisations. With 88 725 unknowns it is the other way round: 46 % for the factorisations, 37 % for the tangents and forces. In a buckling analysis with 31 302 unknowns the factorisations take 30 %, two thirds of this for the order, the products of the eigenvalue method 24 % and its solutions with the factors 17 %.

With 8 threads the tangents and forces of such a path are 5 times as fast as with one, and the factorisations of the larger panel 4 to 5 times. The solutions for the eigenvalues gain a factor of 3, the products of the eigenvalue method only 2: they wait for the memory. A whole buckling analysis with 88 725 unknowns takes 16 s with one thread and 7 s with 8.

## Times

Seconds for the whole task without making the model, and the largest memory of the process in GB, with the default joints (Nitsche's method) and 4 threads. The tasks: `assembly`: internal force, {math}`K_0`, {math}`K_T`, {math}`K_G` and {math}`M`, twice each; `static`; five `frequencies`; `buckling`: static solution and five load factors;
`nonlinear`: a path of four steps; `contact`: the same onto a round support, with automatic density; `gradient`: a buckling analysis, a static one, and the derivatives of the load factor and of the compliance by 10 or 1000 control values of a thickness field.

| model, free unknowns | task | time, s | memory, GB |
|---|---|---:|---:|
| stiffened panel, 7 680 | assembly | 0.4 | 0.2 |
|  | static | 0.4 | 0.2 |
|  | frequencies | 0.6 | 0.3 |
|  | buckling | 0.9 | 0.3 |
|  | nonlinear | 1.2 | 0.3 |
|  | contact | 11.3 | 1.9 |
|  | gradient10 | 1.6 | 0.4 |
|  | gradient1000 | 1.6 | 0.4 |
| stiffened panel, 32 634 | assembly | 1.3 | 0.4 |
|  | static | 1.1 | 0.5 |
|  | frequencies | 2.1 | 0.8 |
|  | buckling | 3.2 | 0.8 |
|  | nonlinear | 5.1 | 1.1 |
|  | contact | 15.8 | 1.9 |
|  | gradient10 | 5.1 | 1.4 |
|  | gradient1000 | 5.0 | 1.4 |
| stiffened panel, 220 275 | assembly | 5.9 | 1.2 |
|  | static | 6.8 | 3.4 |
|  | frequencies | 15.4 | 5.5 |
|  | buckling | 22.5 | 6.0 |
|  | nonlinear | 46.7 | 7.7 |
|  | contact | 97.5 | 4.9 |
|  | gradient10 | 37.6 | 8.8 |
|  | gradient1000 | 36.5 | 9.0 |
| trimmed panel, 10 065 | assembly | 0.3 | 0.2 |
|  | static | 0.2 | 0.2 |
|  | frequencies | 0.4 | 0.3 |
|  | buckling | 0.8 | 0.3 |
|  | nonlinear | 2.2 | 0.4 |
|  | contact | 5.0 | 1.2 |
|  | gradient10 | 1.5 | 0.5 |
|  | gradient1000 | 1.4 | 0.5 |
| trimmed panel, 53 997 | assembly | 1.2 | 0.6 |
|  | static | 1.0 | 0.9 |
|  | frequencies | 2.5 | 1.3 |
|  | buckling | 3.7 | 1.4 |
|  | nonlinear | 13.5 | 1.9 |
|  | contact | 14.8 | 2.0 |
|  | gradient10 | 7.0 | 2.2 |
|  | gradient1000 | 7.1 | 2.2 |
| trimmed panel, 207 195 | assembly | 4.0 | 1.7 |
|  | static | 5.3 | 3.3 |
|  | frequencies | 11.8 | 5.1 |
|  | buckling | 18.1 | 5.5 |
|  | nonlinear | 68.1 | 7.6 |
|  | contact | 115.6 | 8.3 |
|  | gradient10 | 31.4 | 8.2 |
|  | gradient1000 | 31.7 | 8.2 |
| wing box, 10 911 | assembly | 0.7 | 0.5 |
|  | static | 0.4 | 0.5 |
|  | frequencies | 0.7 | 0.7 |
|  | buckling | 1.4 | 0.7 |
|  | nonlinear | 2.8 | 0.9 |
|  | gradient10 | 3.9 | 1.1 |
|  | gradient1000 | 4.1 | 1.1 |
| wing box, 47 346 | assembly | 2.3 | 1.7 |
|  | static | 1.7 | 1.9 |
|  | frequencies | 3.8 | 2.7 |
|  | buckling | 6.2 | 2.6 |
|  | nonlinear | 18.1 | 3.1 |
|  | gradient10 | 12.7 | 3.9 |
|  | gradient1000 | 13.0 | 4.0 |
| wing box, 167 055 | assembly | 6.8 | 5.3 |
|  | static | 6.8 | 6.6 |
|  | frequencies | 15.8 | 9.6 |
|  | buckling | 23.6 | 9.0 |
|  | nonlinear | 78.3 | 10.8 |
|  | gradient10 | 42.2 | 13.1 |
|  | gradient1000 | 43.9 | 13.3 |

| | |
|---|---|
| processor | AMD EPYC 9354P 32-Core Processor, 4 threads for each process |
| system | Linux-3.10.0-1160.119.1.el7.x86_64-x86_64-with-glibc2.17, shared computer, two such processes side by side, load average 8 to 24 of 64 |
| versions | structiga `6d98a91`; GCC 11.2.1 `-O3`; Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, structsolve 0.15.1 |
| date | 27 December 2026 |
| measured | wall clock, a process of its own for each run; the shortest of three runs, one run for the largest models |

`verification/speed.py` makes these numbers:

    python verification/speed.py run --threads 4 --repeat 3 --out after.json

The wing box has no contact case.

**The look at the mesh** behind an {class}`~structiga.AccuracyWarning` is not in the table: `speed.py` ignores the warnings, and then it is left out. With `--checks` it is measured. In the three models of about 10 000 unknowns, with one thread, a static analysis takes 1.3 to 1.7 times as long with it, five frequencies or load factors 1.4 to 1.9 times;
with about 50 000 unknowns the static analysis takes up to 1.2 times. In an optimisation, where the mesh was judged before, leave it out with `warnings.simplefilter("ignore", si.AccuracyWarning)` or inside `with si.checks.quiet():`.

**What the default joints cost** against penalties (`coupling="penalty"`) depends on the share of the points at joints. In the smallest stiffened panel, with four joint lines in few elements, one thread takes 1.3 times as long for the internal force, 1.5 times for a tangent, and 1.26 times for a static analysis or for the gradients. In larger models this is less.

## Against flat shell elements at equal accuracy

The panel with three blades of `tests/test_structure_linear.py` (0.5 x 0.45 m, skin 2 mm, blades 30 x 3 mm), shortened until it buckles. The other tool is the four-node element Quad4 of structfea, version 0.12.4. Made by
`verification/speed_structfea.py`, 4 threads. The error is that against the limit of the same tool, from its three finest meshes. The limits differ, 72 035 N here and 71 356 N for Quad4, because of the
theories, see [](verification.md): with transverse shear structiga gives 71 521 N.

| tool | free unknowns | buckling load, N | error | matrices, s | solution, s | with SuperLU and structsolve, s |
|---|---:|---:|---:|---:|---:|---:|
| structiga, degree 4 | 1 402 | 72 275 | 3.3e-3 | | 0.23 in all | |
| | 3 018 | 72 139 | 1.4e-3 | | 0.32 in all | |
| | 8 650 | 72 087 | 7.1e-4 | | 0.9 in all | |
| | 28 554 | 72 060 | 3.4e-4 | | 2.7 in all | |
| Quad4 | 2 650 | 75 954 | 6.4e-2 | 0.06 | 0.07 | 0.20 |
| | 11 070 | 72 894 | 2.2e-2 | 0.24 | 0.27 | 1.8 |
| | 43 738 | 71 923 | 7.9e-3 | 0.95 | 1.1 | 14 |
| | 173 874 | 71 565 | 2.9e-3 | 4.1 | 4.2 | not run |

For an error of 0.3 to 0.4 % structiga needs 1 402 unknowns and 0.23 s, Quad4 173 874 unknowns and 8.3 s, of which 4.2 s are solutions, although Quad4 got the faster solver of structiga here. At equal numbers of unknowns Quad4 is the faster one: its matrices have fewer
entries in a row. The loop over the elements of Quad4 is written in Python in this comparison. The error of structiga only halves with the size of the elements here, because of the singular corners at the free ends of the blades. Meshes graded towards them remove this, see [](refinement.md).
