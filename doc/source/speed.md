# Speed

How long the analyses take on models of the size of design work, where the time goes, and how this compares with flat shell elements at equal accuracy.

## What takes the time

A linear analysis has three parts: the matrices of the elements, the factorisation of the reduced stiffness {math}`Z^T K Z`, and solutions with the factors. A shell with {math}`n` free unknowns costs {math}`O(n)` for the first,
{math}`O(n^{3/2})` for the second and {math}`O(n \log n)` for each of the third, so the factorisation decides for large models. A buckling analysis needs three factorisations, one of vibrations two, a nonlinear path one for each iteration.

- **Factorisation** ({class}`structiga.sparse.Factor`): multifrontal, in the order of a nested dissection, with dense blocks that fit the caches. The order is kept for matrices with the same pattern, so Newton's method pays for it once.
- **Eigenvalues** ({mod}`structiga.eigen`): Lanczos iterations near a shift just below the lowest value. The number of negative pivots of a last factorisation proves that no eigenvalue was missed; without this proof structsolve takes over.
- **Matrices**: the points of an element are collected and multiplied as dense blocks. Joints and small meshes use all threads too.
- **Gradients**: one evaluation gives the derivatives for all variables, so 1000 variables cost as much as 10. The terms of a gradient are added before they are led back through the laminate.
- **Contacts** with automatic density: when points are added, each state of a path under load control is corrected where it is. The path is followed again only if that fails.

{func}`structiga.threads` sets the number of threads. At the start it is that of `STRUCTIGA_THREADS`, else of `OMP_NUM_THREADS`, else the number of processors, at most 4. On one computer the matrices, factors, solutions and gradients are equal to
the last bit for any number of threads (`tests/test_sparse.py`). Another processor may have other instructions and then other last digits.

SuperLU of SciPy remains for complex matrices (harmonic vibration) and where the pivots on the diagonal are too small; every solution is checked by its backward error.

## Before and after


`verification/speed.py` makes these numbers:

    python verification/speed.py run --threads 4 --out after.json
    python verification/speed.py table before.json after.json

## Against flat shell elements at equal accuracy

The panel with three blades of `tests/test_structure_linear.py` (0.5 x 0.45 m, skin 2 mm, blades 30 x 3 mm), shortened until it buckles. The other tool is the four-node element Quad4 of structfea, version 0.12.4. Made by
`verification/speed_structfea.py`, 4 threads. The error is that against the limit of the same tool, from its three finest meshes. This matters: the limits are 72 036 N here and 71 356 N for Quad4, 0.9 % apart. Quad4 has transverse shear and a
drilling stiffness, structiga is here the theory of thin shells. How much of the difference belongs to the theories was not separated, so errors below 1 % say how well a tool approaches its own limit, not which load is right.

| tool | free unknowns | buckling load, N | error | matrices, s | solution, s | with SuperLU and structsolve, s |
|---|---:|---:|---:|---:|---:|---:|
| structiga, degree 4 | 1 402 | 72 293 | 3.6e-3 | | 0.19 in all | |
| | 3 018 | 72 136 | 1.4e-3 | | 0.48 in all | |
| | 8 650 | 72 084 | 6.6e-4 | | 1.5 in all | |
| | 28 554 | 72 058 | 3.1e-4 | | 5.8 in all | |
| Quad4 | 2 650 | 75 954 | 6.4e-2 | 0.06 | 0.07 | 0.20 |
| | 11 070 | 72 894 | 2.2e-2 | 0.24 | 0.27 | 1.9 |
| | 43 738 | 71 923 | 7.9e-3 | 0.98 | 1.2 | 14 |
| | 173 874 | 71 565 | 2.9e-3 | 4.0 | 6.5 | not run |

For an error of 0.3 to 0.4 % structiga needs 1 402 unknowns and 0.19 s, Quad4 173 874 unknowns and 10.5 s, although Quad4 got the faster solver of structiga here. At equal numbers of unknowns Quad4 is the faster one: its matrices have fewer
entries in a row. The loop over the elements of Quad4 is written in Python in this comparison. The convergence of structiga is only of first order in this example (the error halves with the size of the elements), so its lead shrinks when more digits are wanted.
