# Verification

Each value below is computed by a test in `tests/`, whose docstring gives the source. Properties that must hold are tested as well: six rigid motions and no other
modes of zero energy, no strain for a rotation by 200 degrees, constant strain states, force = derivative of the energy, tangent = derivative of the force, quadratic convergence of
Newton's method, orders of convergence, and all gradients against central differences with several steps.

| Problem | structiga | Reference |
|---|---|---|
| Scordelis-Lo roof, deflection of the free edge | 0.30059 | 0.300592 (Fourier series); the usual 0.3024 is a number to normalise with, see below |
| Pinched cylinder, deflection under the load, 48 x 48 elements of degree 4 | 1.8274e-5, rising | 1.82820e-5 (Fourier series); the usual 1.8248e-5 is not the limit of thin shells |
| Pinched hemisphere, linear | 0.09350 | 0.09352 (Fourier series, shell of revolution); 0.093 and 0.094 in the literature |
| Cylinder between diaphragms, R/h = 20, frequencies n = 2, 3 | 0.12111, 0.12998 | 0.121249, 0.129881 (three-dimensional) |
| [0/90] plate, frequencies | within 4e-6 | Navier solution |
| Partly clamped hyperbolic paraboloid, own weight, t / L = 1/1000 | -6.3923e-3 | -6.3956e-3 (elements MITC9 with shear) |
| Twisted beam, t = 0.0032, two forces | 5.2494e-3, 1.2928e-3 | 5.256e-3, 1.294e-3 |
| Clamped square plate, heated, {math}`k = N a^2 / (\pi^2 D)` | 5.30364 | 5.303626 (Ritz) |
| Slit ring, lifted end, points A, B | 13.833, 17.468 | 13.835, 17.473 (Kirchhoff-Love, PENGoLINS) |
| Hemisphere, forces 200, outwards, inwards | 3.407, 5.863 | 3.427, 5.952, within 2 % (NAFEMS R0024) |
| Hinged roof, h = 12.7, limits / 3000 | 0.7415, 0.1703 | 0.7421, 0.1729 (S4R, Sze et al.); 0.7425, 0.1706 (structfea) |
| Hinged roof, h = 6.35, limits / 3000 | 0.1948, -0.1284 | 0.1953, -0.1288 (S4R, Sze et al.) |

`verification/problems/run.py` solves thirty problems with the public interface only: plates, laminates, a sandwich, shells, a tank, large displacements, contact, flutter, a stiffened panel and a box. Each has two references that do not depend on each other, most of them computed there from
series, polynomials or differential equations. It prints the errors on several meshes, the estimated error over the true one, and the largest deviation of the derivatives with respect to a length, a thickness and a modulus from differences.

## Sources of the benchmarks

Every number from the literature was traced on 27 December 2026. "Opened" names what was read; "not opened" means that the page was refused or has to be paid, so the number is a quotation by others and rests on the second confirmation. The deviation is that of structiga from the published value.

| Benchmark, published value | Opened | Deviation | Second confirmation |
|---|---|---|---|
| Scordelis-Lo roof 0.3024 | MacNeal and Harder [s1]: a number "for normalization", the theoretical value they quote is 0.3086; [s2] | -0.60 % | |
| the same, thin shells 0.3006 | arXiv:2007.00075, Table 1: 0.30059; arXiv:2311.00101: 0.30059 | < 0.01 % | Fourier series 0.300592 |
| Pinched cylinder 1.8248e-5 | [s2]; [Abaqus benchmarks 2.3.2](https://ceae-server.colorado.edu/v2016/books/bmk/ch02s03ach148.html): 1.825e-5 of Lindberg, Olson and Cowper after a series of Flügge. Belytschko et al. 1985 not opened | +0.14 % | Fourier series 1.82820e-5: the published series is not converged |
| Hemisphere with hole 0.0940; 0.093 | [s1]: a number "for normalization"; [s2] quotes 0.093 of Simo, Fox and Rifai 1989 (not opened) and gets 0.0935 | -0.5 %; +0.5 % | Fourier series 0.09352 |
| Hemisphere without hole 0.0924 | [s1]; arXiv:2007.00075, Table 2: 0.09241 | +0.01 % | Fourier series 0.09241 |
| Partly clamped hyperbolic paraboloid, t / L = 1/1000, -6.3941e-3 | -2.8780e-4 for the weight 360 in [s2], so -6.3956e-3 for 8000; arXiv:1906.06136, Table 22: -2.8783e-4. Bathe, Iosilevich and Chapelle 2000 not opened | -0.05 % | energy of a half 5.486e-3 in [s3], here 5.505e-3 |
| Twisted beam, t = 0.32: 5.424e-3, 1.754e-3 | [s1], Table 3 | -0.46 %, -0.19 % (no shear strains) | beam: 5.426e-3, 1.746e-3 |
| Twisted beam, t = 0.0032: 5.256e-3, 1.294e-3 | not in [s1]; [s2] and arXiv:1904.04714 after Belytschko, Wong and Stolarski 1989 (not opened) | -0.13 %, -0.09 % | beam 5.316e-3, 1.296e-3; the shell elements of [s2] go to 5.245e-3 to 5.250e-3, 1.292e-3 to 1.293e-3 |
| Clamped square plate heated, k = 5.3036 | arXiv:1207.2062, Table 9; arXiv:1905.02030. Timoshenko and Gere not opened | < 0.01 % | Ritz 5.303626 |
| Slit ring 13.891, 17.528 | quoted by [PENGoLINS](https://hanzhao2020.github.io/PENGoLINS/docs/benchmarks/slit_annular_plate), which gets 13.8346, 17.4726. Sze, Liu and Lo 2004 not opened | -0.42 %, -0.34 %; to PENGoLINS -0.01 %, -0.03 % | two codes without shear strains agree |
| Hinged roof, limits over 3000: 0.7421, 0.1729; 0.1953, -0.1288 | Sze, Liu and Lo not opened, numbers as recorded in structfea. [Leahu-Aluas and Abed-Meraim 2011](https://hal.science/hal-01206153), Tables 7 and 9, points of the path: 2220, 518; 586, -383 N | -0.1 %, -1.5 %; -0.3 %, -0.3 % | structfea 0.7425, 0.1706; here 2224, 511; 584, -385 N |
| The same: 2208.5 N at 10.5; about 600 N at 14.4 | Radioss example RD-E 0201, 72 triangles, explicit; Abaqus benchmarks 1.1.6 | +0.7 %; -2.6 % | rough values |
| Hemisphere, forces 200: 3.427, 5.952 | COMSOL documentation, "Pinched Hemispherical Shell": bounds of 2 % by NAFEMS R0024, own result 3.407, 5.862 | -0.6 %, -1.5 % | the result of COMSOL |
| Cylinder, frequencies 0.121249, 0.129881 | Leissa, NASA SP-288, Table 2.8 | -0.11 %, +0.08 % | own solution in three dimensions, six digits |
| Square plates, centre: 4.062, 11.60 supported; 1.26, 5.60 clamped | [s1], Table 4 | < 0.01 %, -0.14 %; +0.4 %, -0.1 % | series of Navier; Ritz 1.265319 |
| Clamped plate 0.00126532 | Taylor and Govindjee 2004 not opened | < 0.01 % | Ritz 0.0012653191 |
| Clamped plate, frequency 35.992 | Leissa as quoted in the thesis of [Narita 1980](https://hdl.handle.net/2115/32630), Table 2-3, with bounds of others 35.98518 to 35.98521 | -0.02 % | Ritz 35.98519 |
| Cantilever plate, second frequency 8.5246 | Leissa as quoted in arXiv:2102.05088: 8.525 | -0.2 % | Ritz 8.5063, an upper bound |
| Clamped plate, compression 10.07 | NACA Report 848: 10.074 of Levy | < 0.1 % | Ritz 10.0739 |
| Supported plate, shear 9.34 | NACA TN 1222: 9.35. Timoshenko and Gere not opened | -0.2 % | Ritz 9.3245 |
| Cantilever under a large force 0.81061 | Mattiasson 1981 not opened | < 0.1 % | elastica |
| Frame of Lee 1.8559, 48.74 | arXiv:2005.10192, section 3.3: data and a figure only | -0.1 % | the number is an own elastica |
| Beck's column 20.05; 10.94 with small damping | arXiv:1611.03886; arXiv:0906.1650 | < 0.01 % | integration and collocation |
| Leipholz' column 40.05 | no source opened | < 0.01 % | integration and collocation |
| Strip on two supports | arXiv:1408.3094, Tables 1 and 4 | | own elastica, equal digits |
| Imperfect cylinder, law of Koiter | Hutchinson and Koiter 1970, equation (7) | | |
| Steered plates 3.067, 3.077; 45.33, 45.64 | accepted manuscript of [2], Table 1 | see below | structfea |
| Steered plates with a free edge 168.47, 309.78 | accepted manuscript of [3], Table 3 | -0.2 %, -0.3 % | |
| Laminate, Tsai and Wu 7.276559802, 13.39441731; 4.278762324 | files 7.1 and 7.3 of [4] | < 1e-8 | |
| Tumbling cylinder, 435 and 88 read from figure 3 | preprint of [5] | see below | own solution by series |
| Panel flutter 512.651; 853.80 | [6], Table 1; 850.418 is quoted there from Olson 1970 (not opened) | < 0.01 %; -0.3 % | Galerkin |
| Long panel 342, 639 | [7]; its programs print 342.3 and 636.4 | +0.3 %, -0.4 % | Galerkin |
| Impact of a ball, equation of Zener | Akay and Latcha 1983 not opened | | series of Navier |

[s1] R. H. MacNeal and R. L. Harder, "A proposed standard set of problems to test finite element accuracy", *Finite Elements in Analysis and Design* 1 (1985) 3-20, doi:10.1016/0168-874X(85)90003-4, Tables 3 to 5.
[s2] Y. Ko, Y. Lee, P. S. Lee and K. J. Bathe, "Performance of the MITC3+ and MITC4+ shell elements in widely-used benchmark problems", *Computers and Structures* 193 (2017) 187-206, doi:10.1016/j.compstruc.2017.08.003.
[s3] P. S. Lee and K. J. Bathe, "On the asymptotic behavior of shell structures and the evaluation in finite element solutions", *Computers and Structures* 80 (2002) 235-255, Table 7: 0.0548614 for a load that is scaled by 0.1.

Tests: `tests/test_benchmarks.py`, `tests/test_linear.py`, `tests/test_nonlinear.py`. arXiv:1904.04714 gives other numbers for a slit ring, 13.74 at a load of 4.034; that is another problem, not a contradiction.

**The warning at the slit ring.** With four sectors of 6 x 3 elements the end is right and still structiga warns that the shell probably jumped. The warning is right: the path of this mesh has a limit point at the load factor 0.996, and there are two states under the same load. With 8 x 4 elements neither is there. A limit point that vanishes on a finer mesh belongs to the mesh.

Structures of several patches, with different meshes on the two sides of each joint:

| Problem | structiga | Reference |
|---|---|---|
| Scordelis-Lo roof, 2 x 2 patches | error 5e-5 | 0.300592, one patch |
| Pinched cylinder, 2 x 2 patches | 1.8252e-5 | one patch of the same size 1.8249e-5; limit 1.82820e-5 |
| Slit ring, 4 patches, points A, B | 13.812, 17.448 | 13.833, 17.468, one patch |
| Box beam, twist | 0.9995 | Bredt with the torsion of the walls = 1 |
| Box beam and T beam, bending | 0.9992, 1.0050 | beam with shear of the web = 1; T beam: without shear, whose share is 0.0055 |
| Right angle frame, corner turned by 110 degrees, end | -1.15295, -16.81335 | -1.15253, -16.81109 (two elasticas) |
| Frame of Lee, limit load and deflection | 1.8543, 48.69 | 1.8559, 48.74 (elastica) |
| Folded plate, 90 degrees, first two frequencies | 8.911, 17.752 | 8.884, 17.725 (Quad4, structfea) |
| Panel with three blades, buckling (N) | 72172, 2316 unknowns | 71923, 44226 unknowns (Quad4, still falling) |
| The same at twice the buckling shortening, load (N), deflection (mm) | 128448, 3.042 | 128931, 3.035 (Quad4) |

The values of Quad4 come from `verification/structfea_reference.py`.

Shells with transverse shear, laminates and sandwiches (`tests/test_shear.py`, closed solutions in `tests/exact.py`):

| Problem | structiga | Reference |
|---|---|---|
| Square plates, four sections, a / h = 4 to 1000, deflection and frequency | within 1e-4 for all | Navier solution with shear |
| The same, 0/90/0 and sandwich, a / h = 4 and 10 | within 2e-4 | Quad4 (structfea), extrapolated |
| Thin plate, a / h = 1e4, against the thin theory | 5e-8, falls with h^2 | 0 |
| Cylindrical roof, R / h = 2e4, hinged; clamped, 32 x 32 elements of degree 5 | 2e-11; 1.2e-6 | 0 |
| Isotropic plate, a / h = 5, frequency | -0.4 %; thin theory +13 % | three-dimensional elasticity |
| Cylinder between diaphragms, L = 2 R, three waves, R / h = 10 and 5 | -0.6 %, -2.1 % | three-dimensional elasticity |
| Interlaminar stresses of 0/90/0 and sandwich, a / h = 100 | within 0.05 %; from the thin theory within 1 % | three-dimensional elasticity |
| Sandwich cantilever bent by a third of its length, shear angle 0.2 | within 1e-10 | beam with the same strains, integrated numerically |
| Sandwich column, buckling | within 1e-7 | {math}`N_E / (1 + N_E / H)` |
| Hinged roof, h = 12.7, limits / 3000 with shear | 0.7405, 0.1687 | 0.7421, 0.1729 (S4R, Sze et al.) |

The three-dimensional solutions transfer the state through the layers, as Pagano (1970) and Srinivas, Joga Rao and Rao (1970) did for plates. The one for the cylinder returns the values of Leissa above to six digits.

Trimmed shells (`tests/test_trimmed.py`, `verification/trimmed.py`). The first four are closed solutions:

| Problem | structiga | Reference |
|---|---|---|
| Plate with a hole (Kirsch), stresses, error in the norm of the energy, 8, 16, 32 elements per side | p = 3: 16 %, 4.0 %, 0.18 %; p = 4: 11 %, 3.6 %, 0.08 % | 0 |
| The same, largest stress | 2.970, 3.022 | 3 |
| Clamped disk cut from a square, degree 3, 16 elements: deflection, frequencies | 1.000005, 10.2159, 21.2615 | 1, 10.2158, 21.2604 |
| Supported square cut obliquely, 16 elements, degree 3: deflection, frequency, buckling | 2e-5, -9e-6, -6e-5 | 0 |
| Thick circular plate with a pole, load x, degree 4, 8 elements, deflection | 6e-8 | closed Reissner-Mindlin solution |
| Cantilever 4 m long with an I section of 50 mm, compliance | 4.70174e-5 | beam: 4.6999e-5 without, 4.7032e-5 with shear of the web |
| Strip pressed on a floor by contact, 32 elements | 2e-5 | beam with one free contact length |
| Belt on a drum, exponent of the tension, 32 elements, h/R = 0.01 and 0.04 | 6e-4, 1e-3 | exp(mu angle R / (R + h/2)), friction at the face |
| Strip pressed between round supports to half the span, mu = 0 and 0.3, 80 elements, density 64 | 2e-4 | own elastica (`verification/three_point_bending.py`), equal to table 1 of [arXiv:1408.3094](https://arxiv.org/abs/1408.3094) for sharp supports |
| Block that slides down an incline, acceleration, from the first step on | 1e-9 | g (sin a - mu cos a) |
| Bar that moves and turns against a strip, or the strip with its pins against the bar, with friction | 1e-7 | each other |
| Impact of a stiff ball on a thin plate, speed of the ball relative to the first, 16 x 16 elements | 0.01 | Zener's equation for large plates, as printed by Akay and Latcha, J. Acoust. Soc. Am. 74 (1983) 641, with the stiffness of this contact in the place of Hertz's; its impedance 8 sqrt(D rho h) also from an own series of Navier. On 10 x 10 elements 0.04 |
| Impact with friction of a ball with spin: momentum, angular momentum, energy | 1e-9, 1e-7, 6e-4 | balances with the constant force on the ball |
| Estimate of the error of a narrow contact, line and point | within 10 % of the error if this is above 0.1 | solution with many points (`tests/test_resolution.py`) |
| Strip wrapped around a cylinder, tip | -0.09428611 | elastica, equal digits |
| Cone up to its tip under its weight, both membrane forces | within 1e-4 | membrane theory |
| Cantilevers with blade, T and hat stiffeners of structCAD, deflection | within 3 % | beam theory; the webs overlap with the skin |

Shapes with cutouts against Quad4 elements of structfea on the structCAD mesh of the same shape (`verification/trimmed_reference.py`). The finite elements contain transverse shear, so `theory="shear"` is the one to compare. Their values are
extrapolated from two meshes with the error {math}`h^2`; for the wing the two extrapolations differ as shown. Work means the work of the loads:

| Shape | | work | frequencies | load factors |
|---|---|---|---|---|
| Perforated plate | finite elements | 0.23288 | 313.12, 671.13 | 18.963, 32.97 |
| | shear | 0.232885 | 312.98, 670.36 | 18.944, 32.905 |
| | thin | 0.232885 | 314.88, 676.78 | 19.167, 33.485 |
| Pinched cylinder with windows | finite elements | 1.59118 | 1794.6, 1916.6 | 16.173, 16.177 |
| | shear | 1.59357 | 1793.8, 1899.7 | 16.166, 16.173 |
| | thin | 1.57117 | 1794.9, 1900.9 | 16.268, 16.276 |
| Panel with cutout and three blades | finite elements | 0.99921 | 578.85, 971.87 | 2.3828, 2.7439 |
| | shear | 0.99908 | 578.84, 972.09 | 2.3693, 2.7137 |
| | thin | 0.99873 | 581.48, 975.81 | 2.3933, 2.7361 |
| Wing box with two ribs and a spar | finite elements | 0.7354 to 0.7357 | 212.14, 488.33 | 11.78 to 11.85, 14.05 |
| | shear | 0.73604 | 212.10, 487.74 | 11.843, 14.028 |
| | thin | 0.73571 | 212.12, 488.04 | 11.875, 14.038 |

The largest differences, 1.1 % in the second load factor of the panel and 0.9 % in the second frequency of the cylinder, have two causes (`verification/structfea_modes.py`):

- **Load factors of stiffened shells.** The geometric stiffness of Quad4 contains only the displacement normal to each element. A blade that bends in its own plane with the skin does not lose stiffness by its compression there, so the loads come out too high. The closed solution decides: a T-shaped cantilever 4.8 m long, against Euler's load.
- **A support at one point.** The cylinder is held along its axis at one point. In a membrane the displacement under a single force grows with the logarithm of the mesh size, so this support gets softer with every mesh and the second frequency has no limit. Neither program is wrong; the model has no answer. Halved elements at the point add
  the same compliance each time, {math}`(3 - \nu)(1 + \nu) \ln 2 / (2 \pi E h)` from Kelvin's solution, within 1 %.

| | structiga | Quad4 as it is | Quad4 with all displacements in {math}`K_G` |
|---|---|---|---|
| T-shaped column, load over Euler's | 0.99967 | 1.5993 (A / A of the flange = 1.6) | 0.99968 |
| the same in structiga with the normal displacement only | 1.5994 | | |
| Panel, first two load factors, shear | 2.376, 2.717 | 2.384 to 2.391, 2.745 to 2.760 | 2.371 to 2.378, 2.718 to 2.720 |
| the same in structiga with the normal displacement only | 2.390, 2.751 | | |
| Cylinder free along its axis, frequencies 1 to 3 | 1795.1, 1954.2, 1955.5 | 1794.6, 1953.7, 1954.0 | |
| Cylinder held at a point, second frequency, halved 0 to 5 times there | 1936, 1927, 1916, 1899, 1876, 1848 | 1944, 1933, 1926 on three meshes | |

The values of Quad4 are extrapolated from pairs of meshes, except in the last row.

A cut line that wanders through the elements: clamped plate, degree 3, whose loaded side lies at different places inside a row of elements (`verification/trimmed.py cut`). All results change smoothly with the length of the plate. Without the
remedies of {func}`structiga.supports.condition` the condition number has no limit, and scaling alone leaves false buckling modes:

| Part of the elements inside | condition number | frequency 1, 2 | load factor | condition number without scaling | load factor without extension |
|---|---|---|---|---|---|
| 1e-7 | 2.1e4 | 80.417, 190.40 | 31779 | > 1e15 | 355 |
| 1e-5 | 2.1e4 | 80.417, 190.40 | 31779 | > 1e15 | 3540 |
| 1e-3 | 2.1e4 | 80.415, 190.36 | 31771 | > 1e15 | 31399 |
| 0.01 | 2.1e4 | 80.400, 189.95 | 31692 | 4e13 | 31683 |
| 0.1 | 1.5e4 | 80.208, 186.00 | 30919 | 5e8 | 30919 |
| 0.5 | 1.5e4 | 78.654, 171.76 | 27780 | 3e6 | 27780 |
| 0.999 | 1.4e4 | 74.959, 159.23 | 24468 | 3e6 | 24468 |

All gradients are compared with structures built again (`tests/test_trimmed_gradients.py`): a hole that moves and grows, a blade that slides over a skin, a blade on arms, a curved panel whose weights change, and a wing box with moving ribs, spar and
hole. The differences are 1e-5 to 1e-9 of the results, down to the precision of the linear equations.

A cantilever rolled up
by the moment {math}`2 \pi EI/L` does not close exactly with Green strains: the axis shortens by {math}`(h k)^2/12`, and the end stays
0.0055 away from the clamp for {math}`L = 12`, {math}`h = 0.1`. The test compares with this closed solution, not with the ideal circle.

Times: [](speed.md).

## Why structiga and Quad4 differ for the panel with three blades

The buckling loads of the shortened panel had the limits 72 036 N (structiga, thin) and 71 356 N (Quad4), 0.9 % apart. The panel with diaphragms at its ends has an exact solution in both theories (`verification/strips.py theories` and `quad4`):

| Panel with diaphragms, end force at buckling, N | |
|---|---|
| exact, thin theory; structiga, thin, corrected for the penalty | 73 413.0; within 1e-8 of it |
| exact, shear theory | 73 060.8 |
| exact, shear theory without a condition on the shear strain along the joints | 72 671.4 |
| Quad4, 20 x 18, 40 x 36, 80 x 72, 160 x 144 elements | 78 770, 74 386, 73 392, 73 065 |

- **Transverse shear** makes 0.5 % here and 0.7 % in the panel with free blades (structiga with shear: 71 521 N). It is large for such thin plates because the free edge of a blade twists: thin theory overrates the torsional stiffness of a strip of the width b by about {math}`0.63\, h / b`, 6 % for these blades. Shear theory has this term.
- **The turning of a director along a joint** is the likely cause of the remaining 0.2 %. In structiga each shell holds the director of the other one by its stiffness in its plane. In Quad4 only a drilling stiffness does. Its values pass 73 061 N with a slope that does not end there, towards the case without the condition. On meshes graded towards the corners Quad4 falls as well: 72 171, 71 578, 71 355 N. Three-dimensional elasticity is on the side of the condition: `verification/director_3d.py`, see [Structures](structures.md).
- The geometric stiffness of Quad4, which leaves out displacements in the plane, makes 0.004 %.

The exact values come from polynomials of degree 16 in every strip and from the exponential of the differential equations, equal to 1e-11 or better; the plate also from the closed formula.

## Eigenvalues of the largest panel, old against new solver

Stiffened panel with 220 275 unknowns, frequencies: the solvers differ by 9e-7. Inverse iteration with residuals in 64 bits of mantissa (`verification/eigen_accuracy.py l`) shows the present solver right to 4e-9, 6e-9, 1e-9, 2e-10 and 1e-11 for the first five, and the former values wrong by 9e-7, 6e-7, 3e-7, 1e-7 and 1e-8.
The rounding of the entries of K alone may change them by up to 2e-6 for the first, so more than five or six digits of the lowest frequencies mean nothing on this mesh.

## Post-buckling, loaded states, temperature

| Problem | structiga | reference |
|---|---|---|
| Hinged strip, b for the deflection in lengths | 1.23369 | 1.23370, {math}`\pi^2 / 8` (elastica) |
| Hinged square plate, straight edges that can move, {math}`\nu = 0.3`, b for thicknesses, a / h = 500 | 0.34124 | 0.34125, {math}`3 (1 - \nu^2) / 8`, derived from the equations of von Karman; the nonlinear branch gives the same |
| Ring under pressure that follows it, b for radii | 0.84376 | 0.84375 = 27/32, confirmed by a boundary value problem for the elastica |
| Cylinder R / t = 4000, axisymmetric imperfection t / 1000, knock-down factor | 0.9505 (path), 0.9514 (two modes) | 0.9514, {math}`(1 - \Lambda)^2 = \tfrac32 \sqrt{3 (1 - \nu^2)}\, \lvert \delta / t \rvert\, \Lambda` [1] |
| The same, t / 100 | 0.848, 0.855 | 0.854 |
| Held plate, temperature at buckling | within 1e-6 | {math}`\alpha T = \pi^2 h^2 / (6 (1 + \nu) a^2)` |
| Free strip of two metals, curvature | within 1e-8 | Timoshenko's formula |
| Closed cylinder R / t = 100, eighth, pattern of buckles of 0.3 t, limit | 0.4284, 0.4280 (both signs) | 0.4287 (Quad4, structfea, extrapolated) |
| The same with windows of 50 mm | 0.351, 0.288 | 0.355 to 0.359, 0.288 to 0.292 (Quad4) |
| Plate bent by 1.12 h, frequencies about this state | 52.83, 74.36, 101.43 | 52.81, 74.32, 101.40 (Quad4, extrapolated) |
| Free folded plate with inertia relief, work | 0.1589, rising | 0.1594 (Quad4, extrapolated) |

[1] J. W. Hutchinson and W. T. Koiter, ["Postbuckling theory"](https://groups.seas.harvard.edu/hutchinson/papers/317.pdf), 1970, equation (7), asymptotic for small imperfections. The path leaves the law with growing amplitude, as it must; the two modes follow it longer because they are the same approximation.

With windows the finite elements converge only in proportion to their size, as the buckle sits at the edge of the window; the two numbers are extrapolations with h and with {math}`h^2`. Their agreement is not better than 1 to 2 %.
Values of the finite elements: `verification/knockdown_reference.py` and `verification/structfea_reference.py relief | state`. structfea has no thermal loads, so these are compared with closed solutions only.

Derivatives of limit points, branch points, buckling loads and frequencies about loaded states, with and without temperature, in both theories, agree with shells built again for several step sizes to 1e-7 or better (`tests/test_postbuckling.py`, `tests/test_thermal_relief.py`).

Times on the same computer with one thread: on 100 x 100 cubic elements the third and fourth derivatives of the energy along three vectors with the derivatives for all control points 0.9 s, against 0.7 s for one tangent stiffness; an imperfect copy of the shell 0.1 s. For a plate with 5547 unknowns: a branch point
4 s, its coefficients a and b 0.8 s, its gradient 0.8 s, Koiter's method with one mode 2.4 s and with three 4.2 s.

## Loads that stay constant, elastic foundation, moments at clamps

| Problem | structiga | reference |
|---|---|---|
| Column with a constant pull of 0.4 of Euler's load, load factor for the pressure | 1.40003 | 1.4 |
| Plate on four supports, constant force along one side, buckling along the other | within 2e-4 | {math}`N_x (m/a)^2 + N_y (n/b)^2 = \pi^2 D\, ((m/a)^2 + (n/b)^2)^2`, from the differential equation |
| Cylinder with constant pressure inside, axial force; without pressure and with it | within 2e-3 | own solution by single waves with the exact change of the curvature; its limit is the axisymmetric mode, which no pressure moves [8] |
| Beck's column with a constant dead force at its tip | within 1e-3 | own beam elements, which give 20.051 without that force |
| Long beam on a foundation, force at a free end, deflection; energy of the foundation | within 2e-4 of the largest; 3/4 of the whole to 1e-3 | {math}`w = 2 P \beta / k\; e^{-\beta x} \cos \beta x`, from {math}`E I\, w'''' + k w = 0` [9] |
| Its bending moment | within 1 % of the largest, but 8 % at the free end, where it should be zero | the same |
| Plate on a foundation, deflection, frequencies, buckling load | within 1e-5, 1e-3, 2e-3 | Navier's solutions of {math}`D \nabla^4 w + k w = p` |
| Strip pulled along its bed, displacement of the end | within 1e-6 | {math}`F / (E h c)\, \coth c L` with {math}`c^2 = k_t / (E h)` |
| Beck's column on a foundation: critical force, square of the frequency | the same to 1e-4; larger by {math}`k / m` to 1e-3 | Smith and Herrmann [10]: the foundation does not change the critical force |
| Open tank full of water, degree 4, moment at the base as read; with the error from the reactions | about -4 %; within 0.4 % | Timoshenko's formula for a long wall |

[8] NACA Report 1027, opened: the buckling stress never exceeds {math}`0.605\, E h / R`, whatever the pressure. [9] The equation and the solution for the infinite beam were read in lecture notes of NPTEL (lecture 11); the solution for the beam that begins at the force was derived for the test. Hetenyi's book was not opened.
[10] T. E. Smith and G. Herrmann, "Stability of a beam on an elastic foundation subjected to a follower force", 1972; only the abstract was read.

Derivatives of buckling loads, frequencies, limit points, states and stresses by the constant loads, the stiffnesses of the foundation, the shape and the thickness agree with models built again (`tests/test_hold_loads.py`, `tests/test_foundation.py`). The errors of moments at clamps: `tests/test_support_moments.py`.

## Laminates that vary, loads without a potential, symmetry classes

| Problem | structiga | reference |
|---|---|---|
| Square plate `[90 +- <0/75>]3s`, side to side, buckling coefficient | 3.071 | 3.067 (finite elements), 3.077 (differential quadrature) [2] |
| The same with the ratio of the sides 4, coefficient of [2] | 45.57 | 45.33, 45.64 [2] |
| The same plate with transverse shear | 3.0675 | 3.0674 (Quad4 of structfea, one property per element, extrapolated) |
| Its first frequency, rad/s | 945.09 | 945.08 (the same) |
| Plate with the thickness of steered tows, buckling, frequency | 21.747, 1710.38 | 21.746, 1710.38 (the same) |
| Long plates with one free side, angles 45 and from 80 at the free side to 10, `[+-T]2s`, N | 168.08, 308.83 | 168.47 and 168.32, 309.78 and 309.53 [3] |
| Segment of a ring on two hinges with free ends, pressure that follows it, branch point | 14.9763 | 14.9766 (differential equations of the rod, `verification/overhang_ring.py`) |
| The same with one free end, limit point | 10.0835 | 10.0837 (the same) |
| Flat arch pushed through at its middle, thrust at both branch points | within 2e-4 | {math}`4 \pi^2 E I / L^2` |
| Closed cylinder R / t = 100, lowest modes with an odd and an even number of waves | 0.928, 0.975 | 0.929, 0.972 (Fourier solution, Sanders' strains, no bending before buckling) |

[2] G. Raju, Z. Wu, B. C. Kim, P. M. Weaver, "Prebuckling and buckling analysis of variable angle tow plates with general boundary conditions", *Composite Structures* 94 (2012) 2961-2970, doi:10.1016/j.compstruct.2012.04.002, Table 1.
[3] Z. Wu, P. M. Weaver, G. Raju, B. C. Kim, "Buckling analysis and optimisation of variable angle tow composite plates", *Thin-Walled Structures* 60 (2012) 163-172, doi:10.1016/j.tws.2012.07.008, Table 3: the published method and finite elements.

The finite elements of structfea give 0.970 for the first of the two modes of the cylinder, on all meshes: their geometric stiffness leaves out the displacements in the surface. The Fourier solution without them gives 0.968.
The effect grows as the number of waves m around falls, with the factor {math}`1 + 1 / m^2`. A long tube that buckles as a column (m = 1, `verification/tube_column.py`) gives 0.988 of Euler's load with structiga, as the Fourier solution, and 1.98 with structfea.
With hard simple supports, where the rotation along the edge is held, both programs agree to 3e-5; with soft ones a boundary layer slows down the convergence of both.

Constant fields give the matrices of constant laminates to 1e-16 and all results to 1e-8 or better. Gradients of 17 results with respect to the geometry, the control values and the numbers of functions agree with differences of several step sizes in both theories, also for trimmed structures with
a moving hole and a moving blade (`tests/test_varying.py`).

## Strength, stresses between plies, flutter

| Problem | structiga | reference |
|---|---|---|
| Laminate of T300/5208, worked example of a university course, reserve factors of Tsai and Wu | 7.2765598, 13.3944173; 4.2787623 with cooling | 7.276559802, 13.39441731; 4.278762324 [4] |
| All criteria, 200 random plane stresses each, and the laminate of [4] | index 1 on the surface of failure to 1e-12 and 1e-7 | the conditions as they are written in the sources, with laminate theory written out for the test |
| Simply supported plate, sinusoidal pressure, largest stresses | within 4.3e-4, third order | closed solution |
| Clamped laminate [30/-45/90/0], stresses at three points | within 1.5e-3 of the largest | Quad4 of structfea on 16, 32 and 64 elements a side, extrapolated |
| Means over a disk and values outside a zone, bent plate | within 3e-3 and 1e-2 | integrals of the closed solution |
| Reserve factor with loads that stay | index of the combined state 1 to 1e-9 | definition |
| First failure on a path with different steps | the same to 1e-13 | |
| Wedge with a force and a moment at its tip, stresses between the plies | within the square of the angle | exact solution of Michell |
| One laminate written in constant and in polar axes | difference 0.29, 0.027, 4e-4 with 6, 12 and 24 elements | |
| Beck's column, critical load, frequency | 20.05095, 11.0156 | 20.050954, 11.015558 |
| Leipholz' column | 40.05374 | 40.053737 |
| Beck's column with b = 1e-4 | 10.93885 | 10.938852 |

[4] S. Dag, course ME 451 of the Middle East Technical University, files 7.1 and 7.3. The values of the columns: `verification/follower_columns.py`, which solves the equation of the beam by integration and by collocation; both agree to 3e-6 or better. The value 20.05 and the fall to 10.94 are those of the literature
(references in {class}`~structiga.flutter.Flutter`); for 40.05 no source could be opened. With transverse shear and a length of 100 thicknesses, the load of Beck's column is lower by 7e-4.

Published first ply failure loads of plates that could be read in full were all for a force at a point. The stress of plate theory is infinite there, so such a load depends on the mesh, and none is used here.

Largest indices next to corners and joints on finer and finer meshes: [](strength.md).

Gradients agree with central differences of several step sizes: reserve factors to 2e-6 (whole shells) and 2e-5 (moving outlines), means over disks to 2e-3, first failure on a path to 1e-5, stresses between plies of laminates that vary to 3e-6, contact with such laminates on a path to 1e-4, critical loads of flutter to 1e-5 and of a structure to
1e-4 (`tests/test_strength.py`, `tests/test_interlaminar_varying.py`, `tests/test_contact.py`, `tests/test_flutter.py`).

Times with one thread, 60 x 60 cubic elements with four plies, 11907 unknowns, 57600 points with three heights in each ply (static analysis 0.8 s):

| Bound over all places with its gradient | constant laminate | with fields |
|---|---|---|
| Tsai and Wu | 0.6 s | 1.2 s |
| Hashin, four modes | 0.7 s | 1.3 s |
| Tsai and Wu without the neighbourhood of the supports | 0.8 s | 1.2 s |
| Tsai and Wu, means over disks | 4.9 s | 5.6 s |
| stresses between the plies | 1.0 s | 3.1 s |

The critical load of a column by flutter takes 0.1 s.

## Dynamics

| Problem | structiga | reference |
|---|---|---|
| Square plate under a pulse, deflection | second order in the step, down to 1.2e-4 of the mesh | Navier's series with the exact solution in time |
| Free piece of a tube, some turns: momentum, angular momentum, energy (energy-momentum scheme) | constant to 1e-12 | conservation laws |
| Tumbling flexible cylinder: total energy after the loads | 438.6 to 438.9 | 438.660 (Fourier and Legendre series, explicit steps, `verification/tumbling_cylinder.py 10 4`) |
| Its strain energy at 0.83 s, 1 s, 1.25 s | 93.7, and within 1 % | 93.614, 73.626, 4.322 (the same; 93.50 to 93.62, 73.6 to 73.9 and 4.3 to 4.5 with more waves or a higher degree) |
| The same on 32 x 3 cubic elements: total and strain energy at 0.83 s | 434.1, 88.3 | about 435 and 88, read from a figure [5] |
| Plate under a harmonic pressure, direct and with 8 modes | within 2.4e-5 and 1.5e-4 | Navier's series |
| Plate under white noise, root mean square | within 4e-5 | {math}`\pi S / (2 c k)` for each mode |
| Square panel, simple supports, {math}`\Lambda a^3 / D` and frequency at flutter | 512.64, 42.99 | 512.633, 42.990 (Galerkin, `verification/panel_flutter.py`); 512.651, 42.99 [6] |
| Square panel, clamped | 851.11, 65.50 | 851.149, 65.499 (Galerkin); 850.418, 65.43 and 853.80, 65.504 [6] |
| Very long panel across the flow, simple supports and clamped | 343.13, 636.6 | 342, 639 [7] |
| Limit cycle of a strip at {math}`\Lambda` = 420, deflection by thickness | 0.4263 and 0.4269 (two schemes) | 0.4268 (Galerkin with 8 modes) |
| Pressures on a mesh that does not fit, resultant and moment | within 1e-12 | sums over the source |

[5] Y. Guo, M. Pan, X. Wei, F. Luo, F. Sun and M. Ruess, "Implicit dynamic buckling analysis of thin-shell isogeometric structures considering geometric imperfections", *International Journal for Numerical Methods in Engineering* 124 (2023) 1055-1088, doi:10.1002/nme.7150. Its mesh bends too stiffly by about 5 %, a case of membrane locking
(see [](shell.md)); on finer meshes and with a higher degree the energies go to those of the own solution.
[6] C. Pany, "Panel flutter numerical study of thin isotropic flat plates and curved plates with various edge boundary conditions", *Politeknik Dergisi* 26 (2023) 1467-1473, doi:10.2339/politeknik.1139958, Table 1. For the ratio of the sides 0.5 it gives 387 to 392, and the Galerkin solution 384.17.
[7] C. L. Woolley and J. T. Batina, "User's guide to a system of finite-element supersonic panel flutter programs", NASA Technical Memorandum 104109, 1991.

Derivatives agree with central differences of several step sizes: response in time to 1e-7 or better for shells and to 1e-4 for a trimmed stiffened panel, for both schemes, thin and thick shells, with heat, flow, contact, lumped mass, and from loaded states; harmonic response to 1e-8; random response and flutter to 2e-6 or better
(`tests/test_dynamics.py`, `tests/test_vibration.py`, `tests/test_panel_flutter.py`, `tests/test_transfer.py`).

Times with one thread, plate with 60 x 60 cubic elements and 11907 unknowns, on a shared computer:

| Part | Time |
|---|---|
| mass matrix, forces, tangent stiffness | 0.14 s, 0.02 s, 0.23 s |
| mean forces and their matrix (energy-momentum) | 0.03 s, 0.28 s |
| ten steps with large displacements, 38 iterations | 16 s |
| gradient of a displacement or of a bound of the stresses over all steps | 12 s, 14 s |
| harmonic response, for each frequency | 0.45 s |
| random response with 20 modes; bound of the stresses with its gradient | 4.2 s, 4.9 s |
| flutter of the panel, its gradient | 9 s, 2.7 s |

Most of the time goes into the factors of the matrices.
