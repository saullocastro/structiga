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

## Times

**One thread, joints of the default and penalties**, the shortest of three runs (small models) or two (`python verification/speed.py run stiffened-s --threads 1 --repeat 3 --coupling penalty`), on a shared computer. The tasks are explained below.

| model, free unknowns | task | default, s | penalties, s | ratio |
|---|---|---:|---:|---:|
| stiffened panel, 7 680 | assembly | 2.0 | 1.1 | 1.86 |
|  | static | 0.8 | 0.5 | 1.45 |
|  | frequencies | 1.0 | 0.7 | 1.44 |
|  | buckling | 2.0 | 1.5 | 1.36 |
|  | nonlinear | 4.7 | 2.5 | 1.85 |
|  | contact | 21.2 | 14.3 | 1.48 |
|  | gradient10 | 4.7 | 2.4 | 2.01 |
| trimmed panel, 10 065 | assembly | 1.5 | 0.9 | 1.61 |
|  | static | 0.5 | 0.5 | 1.00 |
|  | frequencies | 0.8 | 0.8 | 0.97 |
|  | buckling | 1.9 | 1.8 | 1.09 |
|  | nonlinear | 7.2 | 4.4 | 1.63 |
|  | contact | 10.0 | 7.1 | 1.41 |
|  | gradient10 | 5.0 | 3.2 | 1.55 |
| stiffened panel, 32 634 | assembly | 6.0 | 3.8 | 1.60 |
|  | static | 3.0 | 2.3 | 1.35 |
|  | frequencies | 4.7 | 3.5 | 1.33 |
|  | buckling | 9.9 | 8.2 | 1.20 |
|  | nonlinear | 19.8 | 13.6 | 1.46 |
|  | contact | 61.0 | 39.9 | 1.53 |
|  | gradient10 | 18.2 | 12.6 | 1.45 |
| trimmed panel, 53 997 | assembly | 5.8 | 4.4 | 1.30 |
|  | static | 3.3 | 3.3 | 1.00 |
|  | frequencies | 5.9 | 5.8 | 1.02 |
|  | buckling | 12.1 | 12.4 | 0.98 |
|  | nonlinear | 43.1 | 31.5 | 1.37 |
|  | contact | 40.1 | 32.9 | 1.22 |
|  | gradient10 | 27.6 | 22.6 | 1.22 |

What the default costs depends on the share of the points at joints: in the smaller stiffened panel, with four joint lines in few elements, a tangent takes 1.7 times as long and the internal force 4.6 times, in larger models less. Static solutions, frequencies and buckling loads of the trimmed panel take the same time.

**Four threads, penalties.** The table below is older. It belongs to joints that are penalties (`coupling="penalty"`) and was not measured again; it shows the largest models and the memory.

Seconds for the whole task without making the model, and the largest memory of the process in GB. The tasks: `assembly`: internal force, {math}`K_0`, {math}`K_T`, {math}`K_G` and {math}`M`, twice each; `static`; five `frequencies`; `buckling`: static solution and five load factors; `nonlinear`: a path of four steps; `contact`: the same onto a round support, with automatic density; `gradient`: a buckling analysis, a static one, and the derivatives of the load factor and of the compliance by 10 or 1000 control values of a thickness field.

| model, free unknowns | task | time, s | memory, GB |
|---|---|---:|---:|
| stiffened panel, 7 680 | assembly | 0.4 | 0.2 |
|  | static | 0.4 | 0.2 |
|  | frequencies | 0.6 | 0.3 |
|  | buckling | 1.1 | 0.3 |
|  | nonlinear | 1.8 | 0.3 |
|  | contact | 13.2 | 1.9 |
|  | gradient10 | 1.6 | 0.4 |
|  | gradient1000 | 1.5 | 0.4 |
| stiffened panel, 32 634 | assembly | 1.7 | 0.4 |
|  | static | 1.4 | 0.7 |
|  | frequencies | 2.4 | 0.9 |
|  | buckling | 5.3 | 1.2 |
|  | nonlinear | 9.3 | 1.1 |
|  | contact | 27.4 | 1.8 |
|  | gradient10 | 7.5 | 1.4 |
|  | gradient1000 | 7.2 | 1.4 |
| stiffened panel, 220 275 | assembly | 7.7 | 1.0 |
|  | static | 13.8 | 4.4 |
|  | frequencies | 25.2 | 6.1 |
|  | buckling | 51.7 | 8.7 |
|  | nonlinear | 87.0 | 8.2 |
|  | contact | 190.9 | 5.3 |
|  | gradient10 | 66.4 | 10.1 |
|  | gradient1000 | 63.2 | 10.0 |
| trimmed panel, 10 065 | assembly | 0.3 | 0.2 |
|  | static | 0.4 | 0.3 |
|  | frequencies | 0.7 | 0.3 |
|  | buckling | 1.1 | 0.5 |
|  | nonlinear | 3.1 | 0.4 |
|  | contact | 6.1 | 1.2 |
|  | gradient10 | 2.0 | 0.5 |
|  | gradient1000 | 2.1 | 0.5 |
| trimmed panel, 53 997 | assembly | 1.6 | 0.5 |
|  | static | 2.4 | 1.2 |
|  | frequencies | 3.7 | 1.4 |
|  | buckling | 8.0 | 2.0 |
|  | nonlinear | 19.9 | 2.0 |
|  | contact | 24.8 | 2.1 |
|  | gradient10 | 13.0 | 2.5 |
|  | gradient1000 | 13.4 | 2.5 |
| trimmed panel, 207 195 | assembly | 5.6 | 1.7 |
|  | static | 10.9 | 4.3 |
|  | frequencies | 19.2 | 5.6 |
|  | buckling | 41.7 | 8.5 |
|  | nonlinear | 97.7 | 8.3 |
|  | contact | 159.6 | 8.7 |
|  | gradient10 | 63.3 | 10.2 |
|  | gradient1000 | 60.6 | 9.9 |
| wing box, 10 911 | assembly | 0.8 | 0.4 |
|  | static | 0.7 | 0.7 |
|  | frequencies | 1.1 | 0.7 |
|  | buckling | 2.6 | 0.8 |
|  | nonlinear | 4.8 | 0.8 |
|  | gradient10 | 5.1 | 1.1 |
|  | gradient1000 | 4.9 | 1.1 |
| wing box, 47 346 | assembly | 3.1 | 1.5 |
|  | static | 4.5 | 2.6 |
|  | frequencies | 6.2 | 2.9 |
|  | buckling | 13.1 | 3.3 |
|  | nonlinear | 34.0 | 3.2 |
|  | gradient10 | 21.3 | 4.3 |
|  | gradient1000 | 21.6 | 4.2 |
| wing box, 167 055 | assembly | 9.6 | 4.9 |
|  | static | 19.1 | 9.1 |
|  | frequencies | 26.8 | 10.3 |
|  | buckling | 57.3 | 12.0 |
|  | nonlinear | 157.4 | 10.9 |
|  | gradient10 | 86.2 | 14.9 |
|  | gradient1000 | 85.0 | 15.2 |

| | |
|---|---|
| processor | AMD EPYC 9354P 32-Core Processor, 4 threads for each process |
| system | Linux-3.10.0-1160.119.1.el7.x86_64-x86_64-with-glibc2.17, shared computer, three such processes side by side, load average 12 to 30 of 64 |
| versions | structiga `e2701a2`; GCC 11.2.1 `-O3`; Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, structsolve 0.15.1 |
| date | 25 and 26 December 2026 |
| measured | wall clock, one run of each case in a process of its own |

`verification/speed.py` makes these numbers:

    python verification/speed.py run --threads 4 --out after.json

The wing box has no contact case. The three longest notebooks, `knockdown_cylinder`, `steered_panel` and `sized_panel`, take 86, 71 and 94 to 109 s with 4 threads on the same loaded computer.

## Against flat shell elements at equal accuracy

The panel with three blades of `tests/test_structure_linear.py` (0.5 x 0.45 m, skin 2 mm, blades 30 x 3 mm), shortened until it buckles. The other tool is the four-node element Quad4 of structfea, version 0.12.4. Made by
`verification/speed_structfea.py`, 4 threads. The error is that against the limit of the same tool, from its three finest meshes. The limits differ, 72 036 N here and 71 356 N for Quad4, because of the
theories, see [](verification.md): with transverse shear structiga gives 71 521 N.

| tool | free unknowns | buckling load, N | error | matrices, s | solution, s | with SuperLU and structsolve, s |
|---|---:|---:|---:|---:|---:|---:|
| structiga, degree 4 | 1 402 | 72 296 | 3.6e-3 | | 0.19 in all | |
| | 3 018 | 72 136 | 1.4e-3 | | 0.48 in all | |
| | 8 650 | 72 084 | 6.6e-4 | | 1.5 in all | |
| | 28 554 | 72 058 | 3.1e-4 | | 5.8 in all | |
| Quad4 | 2 650 | 75 954 | 6.4e-2 | 0.06 | 0.07 | 0.20 |
| | 11 070 | 72 894 | 2.2e-2 | 0.24 | 0.27 | 1.9 |
| | 43 738 | 71 923 | 7.9e-3 | 0.98 | 1.2 | 14 |
| | 173 874 | 71 565 | 2.9e-3 | 4.0 | 6.5 | not run |

For an error of 0.3 to 0.4 % structiga needs 1 402 unknowns and 0.19 s, Quad4 173 874 unknowns and 10.5 s, although Quad4 got the faster solver of structiga here. At equal numbers of unknowns Quad4 is the faster one: its matrices have fewer
entries in a row. The loop over the elements of Quad4 is written in Python in this comparison. The error of structiga only halves with the size of the elements here, because of the singular corners at the free ends of the blades. Meshes graded towards them remove this, see [](refinement.md).
