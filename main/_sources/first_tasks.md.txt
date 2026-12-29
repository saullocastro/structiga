# First tasks

Three complete tasks with their checks, and short ways for things that most models need. The page is a test: all blocks run as they stand, one after the other.

## Short ways

| Wish | Way |
|---|---|
| a result at a point in space | `s.displacement(d, (x, y, z))`; the same for stresses, resultants, gradients and estimates. At a joint stresses need `shell="skin"` |
| a rib or a skin that `fragment` has cut into several faces | `s.shells_at("skin")` gives the numbers of all; do not count on `shell=0` |
| forces or stresses along a line through several shells, as up a tank of several courses | `s.resultants(d, points)` with points (x, y, z) beside the joints, if the axes and normals of the shells agree: give the sections `direction=` |
| several edges of a `Shell` | `s.clamp(["u0", "u1"])` |
| a total force on an edge, also if its length depends on the design | `s.add_edge_force(edge, (0, 0, -1000), total=True)`: spread evenly over all given edges |
| a pressure or a force that changes from place to place | a function of the positions in the place of the number: `s.add_pressure(lambda x: 9810 * (H - x[:, 2]))`, `s.add_edge_force(edge, (0, 0, lambda x: 50 * x[:, 0]))`; with `si.FunctionField(f, H=2.0)` H is a design parameter |
| a thickness that changes from place to place | the same: `si.isotropic(E, nu, si.FunctionField(lambda x, t: t * (2 - x[:, 0]), t=0.01))` |
| pressure to one side, although the normals of the faces differ | `s.add_pressure(faces, p, along=(0, 0, -1))` |
| a design with other values of its parameters | `new = shape.rebuild(H=0.5)`, and its thicknesses with `si.cad.value(new.model, t)` |
| an elastic foundation | `s.add_foundation(k)`, stiffness per area along the normal; the second number is that along the surface |
| a constant load while another one grows, also to buckling | add the constant ones, `s.hold_loads()`, then the others, see [Analyses](analyses.md) |
| a load measured at points | {class}`structiga.transfer.PressurePoints`, {class}`structiga.transfer.ForcePoints` |
| an edge that stays round but may turn, or slides on an oblique face | `s.fix(edge, "normal")`; also `"across"` and `"along"` the edge |
| a spring to the ground, a mass that is carried | `s.add_spring(place, k, "z")`, `s.add_mass(place, m)` |
| the force of the supports | `static.support_force()`, or of a part of them `static.support_force(lambda x: x[:, 0] < 0.5)` |
| a picture, a file for ParaView | `static.scene("von_mises_top").render()`, `static.show()`, `static.save("a.vtu")`, see {mod}`structiga.view` |
| a tube in torsion whose end stays round but turns | close it with a disc 20 times as thick, joined by `hinges=`, and put the forces around its edge |
| the edge of a sandwich as in handbooks | `fix(edges, "z", hard=True)`. Otherwise the support is soft: a sandwich of 0.8 x 1 m was 14 % softer. A warning says how much it is |
| edges that are pushed but stay straight | `s.straight(edge, "x")` with the force `total=True`; or a given displacement, `fix(edge, "x", value=-1e-3)`, whose reactions are the load |
| the stress at the rim of a small hole in a bent plate | `theory="shear"` if the radius is only a few thicknesses: with 2.5 thicknesses the thin theory gave 4 % less than it and than shear deformable finite elements |
| may I trust the linear result? | look at `s.buckling(1).values[0]` for thin walls: a wing box whose skin buckles at 0.4 of the load twists by a third more at the full load, `s.nonlinear()` |
| is the mesh fine enough? | {func}`structiga.refinement.estimate`; quote its `margin`. The errors of the shell theory are not in it |

## A bracket from a solid

A bent strip of 4 mm, drawn as a solid. Its mid-surface is the shell. A solid itself would give its outer faces as a hollow box, and a warning says so. The thickness and the width are design parameters, and the load of 100 N belongs to the edge whatever its width.

```python
import structcad as sc
import structiga as si
from structcad.structural import midsurface

L, H, E, F = 0.12, 0.08, 200e9, 100.0
m = sc.Model(t=0.004, b=0.04)
solid = m.polyline([(0, 0, 0), (L, 0, 0), (L, 0, H)]).thicken(m["t"]).extrude((0, m["b"], 0))
section = si.isotropic(E, 0.0, si.cad.value(m, m["t"]), 7800)
bracket = si.Structure.from_shape(midsurface(solid), section, size=0.02)
bracket.clamp(lambda e: abs(e.midpoint[0]) < 1e-9)
bracket.add_edge_force(lambda e: abs(e.midpoint[2] - H) < 1e-9, (0, 0, si.cad.value(m, F / m["b"])))

static, tip = bracket.static(), (L, 0.02, H)
w = bracket.displacement(static.d, tip)[0, 2]
g = static.displacement_gradient(tip, "z").parameters
beam = F * L**3 / (3 * E * 0.04 * 0.004**3 / 12)
print(f"{w:.6f} {beam:.6f}")                                    # 0.001350 0.001350
assert abs(w / beam - 1) < 1e-3                                 # the upright leg only moves with the corner
assert abs(g["t"] / (-3 * beam / 0.004) - 1) < 1e-3 and abs(g["b"] / (-beam / 0.04) - 1) < 1e-3
```

## A standing tank with a liquid

A cylinder with half spheres, full of water up to its top, under 0.2 MPa of gas, on a skirt that holds the lower edge of the cylinder. In the wall the hoop force per length is {math}`N_\theta = p R` with the pressure at that height, and the upper half sphere pulls with {math}`N_z = p_0 R / 2 + \gamma R^2 / 6`.
The membrane theory gives the change of the diameter, {math}`2 R\, (N_\theta - \nu N_z) / (E h)`, away from the ends. `PressurePoints` keeps a linear pressure exactly, so four points that do not lie in a plane say all.

```python
import numpy as np
from structiga import measures, transfer

R, L, h, gas, weight = 0.5, 1.5, 0.004, 2e5, 9810.0
m = sc.Model()
low, high, c = (0, 0, -R), (0, 0, L + R), R * np.sqrt(0.5)
profile = m.wire(m.arc3(low, (c, 0, -c), (R, 0, 0)), m.line((R, 0, 0), (R, 0, L)), m.arc3((R, 0, L), (c, 0, L + c), high))
steel = si.isotropic(200e9, 0.3, h, 7800, limit=250e6)          # no direction=(0, 0, 1): it has no projection at the poles
tank = si.Structure.from_shape(profile.revolve(axis=(0, 0, 1)), steel, size=0.1)
assert all(np.dot(f.normal, np.subtract(f.centroid, (0, 0, L / 2))) > 0 for f in tank.faces)     # a pressure pushes along the normals: outwards
tank.fix(lambda e: abs(e.midpoint[2]) < 1e-9, "z"), tank.fix(high, "xy"), tank.fix((R, 0, 0), "y")
places = np.array([(R, 0, 0), (0, R, 0), (-R, 0, L), high])
tank.add_transfer(transfer.PressurePoints(places), gas + weight * (L + R - places[:, 2]))

static = tank.static()
for z in (0.5, 0.75, 1.0):
    y = tank.displacement(static.d, [(0, R, z), (0, -R, z)])[:, 1]
    hoop, axial = (gas + weight * (L + R - z)) * R, gas * R / 2 + weight * R**2 / 6
    ring = 2 * R * (hoop - 0.3 * axial) / (200e9 * h)
    print(f"{z}: {y[0] - y[1]:.4e} {ring:.4e}")
    assert abs((y[0] - y[1]) / ring - 1) < 5e-3
strength = static.strength(measures.von_mises())
print(strength.reserve_factor, strength.place["X"])             # lowest beside the skirt, where the wall bends
```

## The best hole

A plate is pulled along x with twice the stress that pulls along y. Which elliptic hole of a given area is the best? In a large plate the stress at the ends of the half axes a and b is {math}`\sigma_y (1 + 2 a / b) - \sigma_x` and {math}`\sigma_x (1 + 2 b / a) - \sigma_y`. For {math}`a / b = \sigma_x / \sigma_y`, here 2 to 1, both are {math}`\sigma_x + \sigma_y`: 3 in place of 5 at a round hole.
The energy that the hole adds has the part {math}`\sigma_x^2 b^2 + \sigma_y^2 a^2` that depends on the shape, which is smallest for the same ellipse. So the compliance, which is smooth and cheap, can be made small, and the stress is checked at the end.

```python
from scipy.optimize import minimize

W, A = 1.0, np.pi * 0.04**2
m = sc.Model(a=0.04)
sheet = m.rect(W, W) - m.face(m.ellipse(m["a"], A / np.pi / m["a"], center=(W / 2, W / 2, 0)))
at = lambda i, x: lambda e: abs(e.midpoint[i] - x) < 1e-9


def plate(a, like=None):
    s = si.Structure.from_shape(sheet.rebuild(a=a), si.isotropic(70e9, 0.3, 0.002, direction=(1, 0, 0)), size=0.05)
    s.fix(at(0, 0), "xz"), s.fix(at(1, 0), "y"), s.fix(at(0, W), "z")
    s.add_edge_force(at(0, W), (2.0 * 0.002, 0, 0)), s.add_edge_force(at(1, W), (0, 1.0 * 0.002, 0))
    return s.refined(like=like) if like else s.refined("holes", distance=0.02, levels=4)


def rim(a):
    return plate(a).static().strength(measures.von_mises(1.0)).index       # von_mises(1.0) is the stress itself


mesh = plate(0.04)                                              # the same elements for all designs
start = mesh.static().compliance


def objective(x):
    r = plate(0.04 * x[0], mesh).static()
    return 1e3 * (r.compliance / start - 1), [1e3 * r.compliance_gradient().parameters["a"] * 0.04 / start]


best = minimize(objective, [1.0], jac=True, method="L-BFGS-B", bounds=[(0.8, 2.0)])
a = 0.04 * best.x[0]
print(f"axes {a**2 * np.pi / A:.2f} to 1, stress {rim(0.04):.2f} -> {rim(a):.2f}")
assert abs(a**2 * np.pi / A - 2) < 0.05 and abs(rim(0.04) - 5) < 0.1 and abs(rim(a) - 3) < 0.15
```

The largest stress itself is needed where no such formula exists. Take its mean of a high order over the area, `static.measure_gradient(measures.von_mises(1.0), how="integral", parameter=20)`: its integral follows the rim, so it is smooth and has an exact derivative. For a hole of the area {math}`\pi\, 0.05^2` and starts on both sides, a = 0.04 and 0.078, it gave the axes 2.15 to 1 and a stress of 3.28 after 7 steps each, about 3 s per step. The bound `strength(...).bound` costs less. It is taken at points that stay where they are while the rim moves over them, which gives it small waves in which a line search can stop: use it for constraints, or start from several designs. In both ways keep the mesh (`like=`), and refine it wherever the rim may go. A sharp ellipse on elements that are too large shows a stress that is too low, and the optimisation finds this false optimum.