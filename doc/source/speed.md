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

On the stiffened panel with 32 634 unknowns and one thread the factorisations take half of a nonlinear path, the tangents more than a quarter and the internal forces a tenth. In a buckling analysis the factorisations take 40 %, two fifths of this for the order, and the solutions for the eigenvalues 25 %.

With 8 threads the matrices, forces and gradients of this panel are 4 to 6 times as fast as with one, the factorisation and the eigenvalues only twice. The last dense blocks of a factorisation depend on each other, and the many solutions of the eigenvalues go through the factors one after the other. More than 4 threads help little.

## Times

Seconds for the whole task without making the model, and the largest memory of the process in GB, with the default joints (Nitsche's method) and 4 threads. The tasks: `assembly`: internal force, {math}`K_0`, {math}`K_T`, {math}`K_G` and {math}`M`, twice each; `static`; five `frequencies`; `buckling`: static solution and five load factors;
`nonlinear`: a path of four steps; `contact`: the same onto a round support, with automatic density; `gradient`: a buckling analysis, a static one, and the derivatives of the load factor and of the compliance by 10 or 1000 control values of a thickness field.

| model, free unknowns | task | time, s | memory, GB |
|---|---|---:|---:|
| stiffened panel, 7 680 | assembly | 0.5 | 0.2 |
|  | static | 0.5 | 0.3 |
|  | frequencies | 0.6 | 0.3 |
|  | buckling | 1.2 | 0.3 |
|  | nonlinear | 1.4 | 0.3 |
|  | contact | 11.6 | 1.9 |
|  | gradient10 | 1.9 | 0.4 |
|  | gradient1000 | 2.0 | 0.5 |
| stiffened panel, 32 634 | assembly | 1.5 | 0.4 |
|  | static | 1.7 | 0.8 |
|  | frequencies | 2.4 | 1.0 |
|  | buckling | 5.6 | 1.4 |
|  | nonlinear | 6.8 | 1.2 |
|  | contact | 19.8 | 1.9 |
|  | gradient10 | 6.9 | 1.6 |
|  | gradient1000 | 7.1 | 1.6 |
| stiffened panel, 220 275 | assembly | 5.9 | 1.2 |
|  | static | 13.6 | 4.8 |
|  | frequencies | 24.1 | 6.7 |
|  | buckling | 48.0 | 9.4 |
|  | nonlinear | 82.4 | 8.8 |
|  | contact | 164.1 | 5.4 |
|  | gradient10 | 63.0 | 11.2 |
|  | gradient1000 | 63.4 | 11.6 |
| trimmed panel, 10 065 | assembly | 0.3 | 0.2 |
|  | static | 0.3 | 0.3 |
|  | frequencies | 0.5 | 0.3 |
|  | buckling | 1.3 | 0.4 |
|  | nonlinear | 2.5 | 0.4 |
|  | contact | 5.7 | 1.2 |
|  | gradient10 | 1.9 | 0.6 |
|  | gradient1000 | 2.0 | 0.6 |
| trimmed panel, 53 997 | assembly | 1.3 | 0.6 |
|  | static | 2.1 | 1.2 |
|  | frequencies | 3.4 | 1.5 |
|  | buckling | 7.0 | 2.0 |
|  | nonlinear | 19.0 | 2.1 |
|  | contact | 18.4 | 2.1 |
|  | gradient10 | 11.4 | 2.8 |
|  | gradient1000 | 11.7 | 2.8 |
| trimmed panel, 207 195 | assembly | 4.1 | 1.7 |
|  | static | 11.0 | 4.7 |
|  | frequencies | 20.8 | 6.3 |
|  | buckling | 37.6 | 8.7 |
|  | nonlinear | 110.3 | 8.4 |
|  | contact | 144.5 | 8.8 |
|  | gradient10 | 53.4 | 10.4 |
|  | gradient1000 | 54.6 | 10.4 |
| wing box, 10 911 | assembly | 0.7 | 0.5 |
|  | static | 0.7 | 0.8 |
|  | frequencies | 1.0 | 0.8 |
|  | buckling | 2.6 | 0.9 |
|  | nonlinear | 4.5 | 0.9 |
|  | gradient10 | 5.9 | 1.2 |
|  | gradient1000 | 5.5 | 1.3 |
| wing box, 47 346 | assembly | 2.3 | 1.7 |
|  | static | 4.4 | 2.7 |
|  | frequencies | 5.5 | 2.9 |
|  | buckling | 12.4 | 3.3 |
|  | nonlinear | 32.0 | 3.4 |
|  | gradient10 | 21.0 | 4.5 |
|  | gradient1000 | 20.9 | 4.6 |
| wing box, 167 055 | assembly | 7.0 | 5.3 |
|  | static | 19.3 | 9.5 |
|  | frequencies | 30.6 | 11.0 |
|  | buckling | 57.6 | 12.6 |
|  | nonlinear | 161.1 | 11.5 |
|  | gradient10 | 87.9 | 16.0 |
|  | gradient1000 | 85.6 | 15.9 |

| | |
|---|---|
| processor | AMD EPYC 9354P 32-Core Processor, 4 threads for each process |
| system | Linux-3.10.0-1160.119.1.el7.x86_64-x86_64-with-glibc2.17, shared computer, three such processes side by side, load average 11 to 19 of 64 |
| versions | structiga `8e36288`; GCC 11.2.1 `-O3`; Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, structsolve 0.15.1 |
| date | 26 December 2026 |
| measured | wall clock, a process of its own for each run; the shortest of three runs, one run for the largest models |

`verification/speed.py` makes these numbers:

    python verification/speed.py run --threads 4 --repeat 3 --out after.json

The wing box has no contact case.

**What the default joints cost** against penalties (`coupling="penalty"`) depends on the share of the points at joints. In the smallest stiffened panel, with four joint lines in few elements, one thread takes 1.26 times as long for the internal force, 1.4 times for a tangent and 1.3 to 1.5 times for whole analyses. In larger models this is less: 1.15 and 1.25 times for the force and the tangent of the panel with 32 634 unknowns.

## Against flat shell elements at equal accuracy

The panel with three blades of `tests/test_structure_linear.py` (0.5 x 0.45 m, skin 2 mm, blades 30 x 3 mm), shortened until it buckles. The other tool is the four-node element Quad4 of structfea, version 0.12.4. Made by
`verification/speed_structfea.py`, 4 threads. The error is that against the limit of the same tool, from its three finest meshes. The limits differ, 72 035 N here and 71 356 N for Quad4, because of the
theories, see [](verification.md): with transverse shear structiga gives 71 521 N.

| tool | free unknowns | buckling load, N | error | matrices, s | solution, s | with SuperLU and structsolve, s |
|---|---:|---:|---:|---:|---:|---:|
| structiga, degree 4 | 1 402 | 72 275 | 3.3e-3 | | 0.20 in all | |
| | 3 018 | 72 139 | 1.4e-3 | | 0.41 in all | |
| | 8 650 | 72 087 | 7.1e-4 | | 1.3 in all | |
| | 28 554 | 72 060 | 3.4e-4 | | 4.5 in all | |
| Quad4 | 2 650 | 75 954 | 6.4e-2 | 0.06 | 0.07 | 0.20 |
| | 11 070 | 72 894 | 2.2e-2 | 0.24 | 0.29 | 1.8 |
| | 43 738 | 71 923 | 7.9e-3 | 0.98 | 1.3 | 14 |
| | 173 874 | 71 565 | 2.9e-3 | 4.1 | 6.2 | not run |

For an error of 0.3 to 0.4 % structiga needs 1 402 unknowns and 0.20 s, Quad4 173 874 unknowns and 10.3 s, of which 6.2 s are solutions, although Quad4 got the faster solver of structiga here. At equal numbers of unknowns Quad4 is the faster one: its matrices have fewer
entries in a row. The loop over the elements of Quad4 is written in Python in this comparison. The error of structiga only halves with the size of the elements here, because of the singular corners at the free ends of the blades. Meshes graded towards them remove this, see [](refinement.md).
