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

Seconds for the whole task without making the model, before and after the work of 26 December 2026, and the largest memory of the process in GB. The tasks: `assembly`: internal force, {math}`K_0`, {math}`K_T`, {math}`K_G` and {math}`M`, twice each; `static`; five `frequencies`; `buckling`: static solution and five load factors; `nonlinear`: a path of four steps; `contact`: the same onto a round support, with automatic density; `gradient`: a buckling analysis, a static one, and the derivatives of the load factor and of the compliance by 10 or 1000 control values of a thickness field. A case was stopped after 280 s.

| model, free unknowns | task | before, s | after, s | ratio | before, GB | after, GB |
|---|---|---:|---:|---:|---:|---:|
| stiffened panel, 7 680 | assembly | 0.9 | 0.4 | 2.0 | 0.1 | 0.2 |
|  | static | 0.3 | 0.4 | 0.9 | 0.2 | 0.2 |
|  | frequencies | 1.6 | 0.6 | 2.9 | 0.2 | 0.3 |
|  | buckling | 3.1 | 1.1 | 2.9 | 0.3 | 0.3 |
|  | nonlinear | 4.9 | 1.8 | 2.8 | 0.4 | 0.3 |
|  | contact | 21.6 | 16.6 | 1.3 | 1.8 | 1.9 |
|  | gradient10 | 3.7 | 1.6 | 2.2 | 0.3 | 0.4 |
|  | gradient1000 | 3.9 | 1.5 | 2.6 | 0.3 | 0.4 |
| stiffened panel, 32 634 | assembly | 2.7 | 1.7 | 1.6 | 0.2 | 0.4 |
|  | static | 1.7 | 1.4 | 1.2 | 0.6 | 0.7 |
|  | frequencies | 22.0 | 2.4 | 9.0 | 0.9 | 0.9 |
|  | buckling | 40.3 | 5.3 | 7.6 | 1.4 | 1.2 |
|  | nonlinear | 167.9 | 9.3 | 18.0 | 4.2 | 1.1 |
|  | contact | > 280 | 47.2 | > 6 |  | 2.2 |
|  | gradient10 | 48.6 | 7.5 | 6.5 | 1.7 | 1.4 |
|  | gradient1000 | 52.6 | 7.2 | 7.3 | 1.7 | 1.4 |
| stiffened panel, 220 275 | assembly | 13.8 | 7.7 | 1.8 | 1.0 | 1.0 |
|  | static | 21.9 | 13.8 | 1.6 | 3.6 | 4.4 |
|  | frequencies | 276.3 | 25.2 | 11.0 | 6.6 | 6.1 |
|  | buckling | > 280 | 51.7 | > 5 |  | 8.7 |
|  | nonlinear | > 280 | 87.0 | > 3 |  | 8.2 |
|  | contact | > 280 | > 280 |  |  |  |
|  | gradient10 | > 280 | 66.4 | > 4 |  | 10.1 |
|  | gradient1000 | > 280 | 63.2 | > 4 |  | 10.0 |
| trimmed panel, 10 065 | assembly | 0.7 | 0.3 | 2.1 | 0.2 | 0.2 |
|  | static | 0.3 | 0.4 | 0.7 | 0.2 | 0.3 |
|  | frequencies | 2.7 | 0.7 | 4.0 | 0.3 | 0.3 |
|  | buckling | 4.4 | 1.1 | 3.9 | 0.4 | 0.5 |
|  | nonlinear | 17.4 | 3.1 | 5.7 | 0.8 | 0.4 |
|  | contact | 64.6 | 13.0 | 5.0 | 1.1 | 1.2 |
|  | gradient10 | 5.3 | 2.0 | 2.7 | 0.5 | 0.5 |
|  | gradient1000 | 5.4 | 2.1 | 2.6 | 0.5 | 0.5 |
| trimmed panel, 53 997 | assembly | 2.7 | 1.6 | 1.7 | 0.5 | 0.5 |
|  | static | 3.1 | 2.4 | 1.3 | 1.0 | 1.2 |
|  | frequencies | 48.4 | 3.7 | 13.1 | 1.6 | 1.4 |
|  | buckling | 76.6 | 8.0 | 9.6 | 2.4 | 2.0 |
|  | nonlinear | > 280 | 19.9 | > 14 |  | 2.0 |
|  | contact | > 280 | > 280 |  |  |  |
|  | gradient10 | 78.4 | 13.0 | 6.0 | 2.8 | 2.5 |
|  | gradient1000 | 86.3 | 13.4 | 6.5 | 2.9 | 2.5 |
| trimmed panel, 207 195 | assembly | 9.7 | 5.6 | 1.8 | 1.6 | 1.7 |
|  | static | 20.8 | 10.9 | 1.9 | 4.0 | 4.3 |
|  | frequencies | 258.4 | 19.2 | 13.5 | 6.6 | 5.6 |
|  | buckling | > 280 | 41.7 | > 7 |  | 8.5 |
|  | nonlinear | > 280 | 97.7 | > 3 |  | 8.3 |
|  | contact | > 280 | > 280 |  |  |  |
|  | gradient10 | > 280 | 63.3 | > 4 |  | 10.2 |
|  | gradient1000 | > 280 | 60.6 | > 5 |  | 9.9 |
| wing box, 10 911 | assembly | 1.9 | 0.8 | 2.2 | 0.4 | 0.4 |
|  | static | 1.1 | 0.7 | 1.5 | 0.6 | 0.7 |
|  | frequencies | 7.5 | 1.1 | 6.6 | 0.6 | 0.7 |
|  | buckling | 13.2 | 2.6 | 5.2 | 0.7 | 0.8 |
|  | nonlinear | 31.3 | 4.8 | 6.5 | 1.4 | 0.8 |
|  | gradient10 | 16.3 | 5.1 | 3.2 | 0.9 | 1.1 |
|  | gradient1000 | 16.4 | 4.9 | 3.4 | 0.9 | 1.1 |
| wing box, 47 346 | assembly | 6.1 | 3.1 | 2.0 | 1.4 | 1.5 |
|  | static | 12.0 | 4.5 | 2.7 | 2.4 | 2.6 |
|  | frequencies | 141.9 | 6.2 | 22.8 | 3.5 | 2.9 |
|  | buckling | 188.9 | 13.1 | 14.4 | 4.0 | 3.3 |
|  | nonlinear | > 280 | 34.0 | > 8 |  | 3.2 |
|  | gradient10 | 203.7 | 21.3 | 9.5 | 4.6 | 4.3 |
|  | gradient1000 | 208.1 | 21.6 | 9.7 | 4.6 | 4.2 |
| wing box, 167 055 | assembly | 15.5 | 9.6 | 1.6 | 4.9 | 4.9 |
|  | static | 80.1 | 19.1 | 4.2 | 9.2 | 9.1 |
|  | frequencies | > 280 | 26.8 | > 10 |  | 10.3 |
|  | buckling | > 280 | 57.3 | > 5 |  | 12.0 |
|  | nonlinear | > 280 | 157.4 | > 2 |  | 10.9 |
|  | gradient10 | > 280 | 86.2 | > 3 |  | 14.9 |
|  | gradient1000 | > 280 | 85.0 | > 3 |  | 15.2 |

Where both ended, the results agree to 9e-07 or better; the largest differences belong to eigenvalues of fine meshes. For the buckling of the middle trimmed panel both were compared with quotients of Rayleigh: the values from before were wrong by up to 5.8e-7, those of now by 1.5e-8. The other cases were not examined in this way.

| | |
|---|---|
| processor | AMD EPYC 9354P 32-Core Processor, 4 threads for each process |
| system | Linux-3.10.0-1160.119.1.el7.x86_64-x86_64-with-glibc2.17, shared computer, three such processes side by side, load average 12 to 30 of 64 |
| versions | structiga before: commit `fecdc59`, after: `e2701a2`; GCC 11.2.1 `-O3`; Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, structsolve 0.15.1 |
| date | 25 and 26 December 2026 |
| measured | wall clock, one run of each case in a process of its own |

`verification/speed.py` makes these numbers:

    python verification/speed.py run --threads 4 --out after.json
    python verification/speed.py table before.json after.json

The wing box has no contact case. The static solution of the smallest models became slower: the nested dissection costs more than it gains there, and only repeated factorisations get it back. The contact on the two finest trimmed panels and on the finest stiffened panel still does not end in 280 s.

### Notebooks

Execution of the three longest notebooks with 4 threads on the same loaded computer. The times before are those from before the work, not measured again side by side.

| notebook | before, s | after, s |
|---|---:|---:|
| `knockdown_cylinder` | 224 | 86 |
| `steered_panel` | 160 | 71 |
| `sized_panel` | 236 | 94 to 109 |

`sized_panel` misses the aim of 90 s; with 8 threads it took 91 s, with one 138 s. It is a long row of small analyses, and its time is now in the gradients of the energy and the tangents, not in the solver. `knockdown_cylinder` and `sized_panel` print the same results as before.
In `steered_panel` the optimiser stops after 35 steps before it has converged, so the last digits depend on the rounding: the mass of the best design is 560.3 g instead of 561.1 g, both for a load factor of 1.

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
