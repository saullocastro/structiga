# Dynamics

This page is about loads that change in time: the response in time with large displacements, steady and random vibration, panels in supersonic flow, and loads that are measured or come from another program. The equations are in the Notes of the classes.

| Method | Question | Result |
|---|---|---|
| {meth}`~structiga.Shell.transient` | motion under loads that are functions of time, with large displacements and rotations | {class}`~structiga.dynamics.Transient` |
| {meth}`~structiga.Shell.harmonic` | steady vibration under harmonic loads | {class}`~structiga.vibration.Harmonic` |
| {meth}`~structiga.Shell.random` | root mean squares under loads with a given spectrum | {class}`~structiga.vibration.Random` |
| {meth}`~structiga.Shell.panel_flutter` | pressure of a supersonic flow at which a panel flutters or diverges | {class}`~structiga.flutter.PanelFlutter` |

A load case is a copy of the model without its loads, `model.without_loads()`, to which loads are added. So one model can have a compression that stays and a pressure that changes. All results have gradients with respect to the geometry, the laminates, the fields and the loads.

## Response in time

```python
from structiga.dynamics import Bound, Point

blast = panel.without_loads()
blast.add_pressure("skin", 1.0)
run = panel.transient([0, 0.005, 0.01], loads=[(blast, lambda t: 3e4 * np.exp(-t / 0.002))], start=panel.static(), step=1e-4)
tip = Point((0.5, 0.5), (0, 0, 1), shell=2)
run.history(tip), run.value(tip, time=0.005)
g = run.gradient(Bound(si.measures.von_mises(300e6), how="cells", parameter=40))     # over all points and all steps
g.parameters, g.loads, run.load_times
```

`run.d` has the states at the times that were asked for, here three, and `run.history` all steps: for the largest stress over the time ask for many times or take a `Bound`. The motion starts at rest, at a loaded state or at given displacements and velocities. Loads of the model itself, like the compression here, act all the time. Without `step` the size of the steps follows from an estimate of the error.

**Two schemes.** The *generalized-alpha* scheme is the default: it damps vibrations that the steps cannot follow and leaves the others alone. In a linear system it is stable with any step. With large rotations this is not proven, and with long steps the energy can grow. The *energy-momentum* scheme
(`scheme="energy-momentum"`) keeps the momentum, the angular momentum and the energy of a free shell to rounding with steps of any size, thin shells included. It does not damp fast vibrations and refuses contact. Joints by Nitsche's method, the default, hinder it no more than penalties: a tumbling ring of four shells takes the same steps and iterations with both, and 1.3 to 1.5 times as long.

| Bent piece of a tube thrown with a spin and a blow | momentum, angular momentum | energy |
|---|---|---|
| energy-momentum | within 1e-12 | within 1e-12 |
| generalized-alpha | momentum within 1e-11 | falls by 3 % with 80 steps |

**Damping** has a part proportional to the mass and one proportional to the strain rates, `damping=(a, b)`. The second follows the rotation of the shell, so a rigid motion is not damped. **Lumped mass** is possible for thin and for thick shells. It has the total of the consistent mass and is less accurate.

**A step** starts either from the last state or from the one predicted by velocity and acceleration, whichever leaves the smaller unbalanced force. For a thin stiffened panel under a blast the predicted state stretches the skin; with the choice the number of iterations falls to less than half.

**Gradients** come from the adjoint equations of the discrete steps, solved from the end to the start. The states in between are kept or, if they need too much memory (`memory=`), computed again from those that are kept, with the same bits. The derivative is that for fixed steps: give the steps of one result to the next in an optimisation or a
comparison, `step=run.steps`. A largest value over time has no derivative where two times are equal, so bounds over time are p-norms, KS functions, means and integrals.

Contacts with large sliding and friction work with the generalized-alpha scheme, and their gradients too; `energies()` then contains the energy lost by friction. Rigid bodies may move on a given way or fly freely with a mass, for impacts, see [Structures](structures.md) and the [impact on a panel](notebooks/impact_on_panel). Refused with a message: the energy-momentum scheme with contact, rotary inertia with large displacements, prescribed displacements that are not constant.

## Harmonic loads

```python
h = panel.harmonic(np.linspace(100, 2000, 200), loads=[(shaker, 1.0)], structural=0.02, state=panel.static())
abs(h.amplitude(tip)), h.gradient(tip, how="ks").parameters
```

The equations are solved directly at every frequency, or with `modes=20` in the space of the natural modes. Modes that are left out then answer like springs: this static correction removes most of the error far from the resonances. The gradients by modes contain the same approximation, and agree with differences to 1e-3 to 1e-6;
those of the direct solution to 1e-8. Structural damping multiplies the stiffness of the material by {math}`1 + i \eta`. It has no meaning in time and does not exist there.

The amplitude of an equivalent stress is that of {class}`~structiga.dynamics.Bound`: the root of the sum of squares of the real and the imaginary part, which is never below the largest value during a cycle.

## Random loads

```python
r = panel.random(lambda w: 1e3 / (1 + (w / 2000)**2), loads=[pressure], band=(50, 5000), damping=(10, 1e-5))
r.value(tip)                                             # root mean square
r.value(Bound(si.measures.von_mises(1.0), how="largest"))
```

The spectrum is one-sided and belongs to the angular frequency: its integral from 0 on is the mean square of the load. For several loads it is a Hermitian matrix. A spectrum per Hz is divided by {math}`2 \pi`. The points of the integral are placed around the resonances and need no choice, but a damping is needed: without it the integral has
no value. For the criterion of von Mises the result is the root mean square of the equivalent stress. Its largest value in time is higher; how much depends on the duration and is not computed.

## Panels in supersonic flow

```python
from structiga.flutter import piston_theory

flow = panel.without_loads()
flow.add_flow("skin", (1, 0, 0), *piston_theory(pressure=1e5, mach=2.0, speed=600.0))
f = panel.panel_flutter(flow, state=panel.static(), damping=(20, 2e-5))
f.load_factor, f.frequency, f.kind, f.gradient().parameters
```

First-order piston theory gives a pressure that depends on the slope in the direction of the flow and on the velocity, {math}`\Delta p = -(\beta\, \partial w / \partial x + g\, \partial w / \partial t)`. The flow is a load like others: it acts on curved, trimmed and stiffened shells, along any direction, about any
loaded or heated state, and in time as well. `panel_flutter` finds the factor of its density at which a vibration grows; with `vary="slope"` the damping of the flow stays. The factor is refined with the matrices of the whole model and confirmed by the eigenvalues just below it.

**Compression lowers the pressure of flutter, and so does the choice of no damping.** In stiffened panels many frequencies lie close together, and without damping two of them can meet at a small pressure, although the vibration would grow very slowly. The factor then jumps from one design to the next. With a damping of 1 to 2 % it is a much
smoother function. See the [worked example](notebooks/flutter_and_blast_panel).

**Beyond the critical pressure** the vibration grows until the stretching of the panel limits it. Such limit cycles are computed in time only: add the flow to the loads of `transient`.

Piston theory holds for Mach numbers well above 1 and slow vibrations. The steady pressure of the flow on a curved or bent panel is not part of the state for `panel_flutter`; if it matters, add it as a pressure to the loads of the state.

## Loads from measurements and other programs

```python
from structiga.transfer import ForcePoints, PressureMesh, PressurePoints, d_values

wing.add_transfer(PressurePoints(taps), measured)                 # smooth function through measured pressures
wing.add_transfer(PressureMesh(nodes, triangles), pressures)      # of a mesh that need not fit
wing.add_transfer(ForcePoints(nodes), forces)
```

| Given | What is kept |
|---|---|
| Pressures at some points | the values at the points; constant and linear pressures exactly |
| Pressures on a mesh | the resultant and the moment of the mesh, and the work of its pressures for displacements that follow the shell |
| Forces at points | resultant, moment and work |

The last two hold to rounding for any two meshes, because every point of the source follows the closest point of the shell and its rotation. The source stays in its place when a design parameter moves the shell. `d_values` gives the derivative with respect to every given number from one adjoint solution. The values can also be functions of
time or complex amplitudes, as `g.loads` returns their derivatives.
