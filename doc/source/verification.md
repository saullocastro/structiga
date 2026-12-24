# Verification

Each value below is computed by a test in `tests/`, whose docstring gives the source. Properties that must hold are tested as well: six rigid motions and no other
modes of zero energy, no strain for a rotation by 200 degrees, constant strain states, force = derivative of the energy, tangent = derivative of the force, quadratic convergence of
Newton's method, orders of convergence, and all gradients against central differences with several steps.

| Problem | structiga | Reference |
|---|---|---|
| Scordelis-Lo roof, deflection of the free edge | 0.30059 | 0.3024 (deep shell theory, includes other terms) |
| Pinched cylinder, deflection under the load | 1.8249e-5 | 1.8248e-5 |
| Pinched hemisphere, linear | 0.0935 | 0.0924 and 0.094 in the literature |
| Cylinder between diaphragms, R/h = 20, frequencies n = 2, 3 | 0.12111, 0.12998 | 0.121249, 0.129881 (three-dimensional) |
| [0/90] plate, frequencies | within 4e-6 | Navier solution |
| Slit ring, lifted end, points A, B | 13.833, 17.468 | 13.835, 17.473 (Kirchhoff-Love, PENGoLINS) |
| Hemisphere, forces 200, outwards, inwards | 3.407, 5.863 | 3.427, 5.952, within 2 % (NAFEMS R0024) |
| Hinged roof, h = 12.7, limits / 3000 | 0.7415, 0.1703 | 0.7421, 0.1729 (S4R, Sze et al.); 0.7425, 0.1706 (structfea) |
| Hinged roof, h = 6.35, limits / 3000 | 0.1948, -0.1284 | 0.1953, -0.1288 (S4R, Sze et al.) |

Structures of several patches, with different meshes on the two sides of each joint:

| Problem | structiga | Reference |
|---|---|---|
| Scordelis-Lo roof, 2 x 2 patches | error 5e-5 | 0.300592, one patch |
| Pinched cylinder, 2 x 2 patches | 1.8252e-5 | 1.8248e-5; one patch 1.8249e-5 |
| Slit ring, 4 patches, points A, B | 13.812, 17.448 | 13.833, 17.468, one patch |
| Box beam, twist | 0.9995 | Bredt with the torsion of the walls = 1 |
| Box beam and T beam, bending | 0.9992, 1.0050 | beam with shear of the web = 1; T beam: without shear, whose share is 0.0055 |
| Right angle frame, corner turned by 110 degrees, end | -1.15295, -16.81335 | -1.15253, -16.81109 (two elasticas) |
| Frame of Lee, limit load and deflection | 1.8543, 48.69 | 1.8559, 48.74 (elastica) |
| Folded plate, 90 degrees, first two frequencies | 8.911, 17.752 | 8.884, 17.725 (Quad4, structfea) |
| Panel with three blades, buckling (N) | 72172, 2316 unknowns | 71923, 44226 unknowns (Quad4, still falling) |
| The same at twice the buckling shortening, load (N), deflection (mm) | 128448, 3.042 | 128931, 3.035 (Quad4) |

The values of Quad4 come from `verification/structfea_reference.py`.

Two remarks. The value 0.3024 of the Scordelis-Lo roof belongs to another theory; refined Kirchhoff-Love solutions converge to 0.3006. A cantilever rolled up
by the moment {math}`2 \pi EI/L` does not close exactly with Green strains: the axis shortens by {math}`(h k)^2/12`, and the end stays
0.0055 away from the clamp for {math}`L = 12`, {math}`h = 0.1`. The test compares with this closed solution, not with the ideal circle.

Times on one core of an AMD EPYC 9354P for degree 3, 100 x 100 elements and 31827 unknowns, from `verification/timing.py`: {math}`f_{int}` 0.07 s, {math}`K` 0.74 s,
{math}`K_G` 0.95 s, {math}`M` 0.38 s, {math}`a^T (\partial K/\partial P)\, b` for all control points 0.45 s, the same for {math}`K_G` 0.75 s, {math}`\partial K/\partial p` for one parameter 1.0 s. With three threads
all these times are 2.5 to 2.7 times shorter, with eight threads 4.5 to 6 times.
