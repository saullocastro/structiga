"""Structures of several shells that are joined along curves."""
import weakref

import numpy as np
import scipy.sparse as sp

from . import _core
from ._fixed import spelled
from .checks import read
from .varying import _Beside
from .joints import Curve, Joint, _Line, _normals, _ending, _flux, _more, _stiff, _size, _soft, _tree, find_joint, find_joints
from .model import LinearState, Model, _exact, _flat, _force, _linear, _own, recorded, unrecorded
from .placed import Spread, _Spread, _steady, components, force as _any_force
from .patch import EDGES, _filled, _number, _place, _plain, _vector
from .shell import Shell

_FUNCTIONS = weakref.WeakKeyDictionary()                       # the functions at the points of the joints of a model, see Structure._joint_functions


def _projector(directions):
    """Projector on the directions x, y, z given by letters, or on a vector."""
    if isinstance(directions, str):
        if set(directions) - set("xyz"):
            raise ValueError(f"directions {directions!r}: use the letters x, y, z or a vector")
        return np.diag([float(c in directions) for c in "xyz"])
    n = np.array(_plain(directions, "the direction"), float).reshape(3)
    if not np.linalg.norm(n) > 0:
        raise ValueError("the direction is zero")
    n = n / np.linalg.norm(n)
    return np.outer(n, n)

LINEAR = 1e-4                                                   # displacement, as a part of the size, for which the joints of a linear solution are evaluated


class Structure(Model):
    r"""Several shells joined along curves: folded plates, boxes, stiffened panels.

    Parameters
    ----------
    shells : sequence of Shell
        The shells, each with its patch, section, loads and supports. Loads and supports can also be added to them later.
    joints : str, optional
        ``"auto"``, the default: find all joints at common edges and at edges that lie on another patch (:func:`structiga.joints.find_joints`).
        ``"none"``: joints are added by :meth:`join` or :meth:`add_joint`.
    penalty : float, optional
        Factor :math:`\alpha` of the coupling, 1000 by default. If it is given and `coupling` is not, all joints are penalties.
    tol : float, optional
        Largest distance between shells that are joined. By default 1e-6 of the size of the two patches.
    coupling : str, optional
        ``"nitsche"``, the default: the forces and the moment of one shell at its edge act on the opening of the joint (Nitsche's method), so that the results have the full order 2 (p - 1) and `penalty` has no
        influence there. This is used where one of the two shells ends at the line, with no other joint, load or support of its own there.
        Supports hold the rotation in the same way. Other joints, joints and supports with a factor of their own, and the displacements of supports keep the penalty; :meth:`nitsche_joints` tells which. If three or more shells end at one line, the first of them takes the forces of the others, so the result depends on their order, by less than the error of the mesh; a shell that is much softer than the others should not be the first. ``"penalty"``: all joints are penalties, which take less time but open under load and make
        buckling loads on coarse meshes too high. See Notes.

    Attributes
    ----------
    shells : list of Shell
        The shells.
    joints : list of structiga.joints.Joint
        The joints in the order in which they were added.

    Raises
    ------
    ValueError
        If there is no shell or an option is unknown.

    See Also
    --------
    Shell : One patch.
    structiga.threads : Number of threads for the assembly.

    Notes
    -----
    Displacements are ordered shell after shell, then the shear variables of the shells that have them; :meth:`split` separates the shells. Thin shells and shells with transverse shear can be
    joined to each other. Trimmed shells take part in the same way. Along a joint of the sides a and b the energy

    .. math::

        \Pi = \frac12 \int \left\{ (u_a - u_b)^T K_d\, (u_a - u_b) + k_r \left[ (c - C)^2 + (s - S)^2 \right] \right\} dL, \qquad
        c = a_3^a \cdot a_3^b, \quad s = t \cdot (a_3^a \times a_3^b),

    is added to that of the shells [1]_. The cosine and sine of the angle between the normals about the tangent :math:`t` of the joint are compared with those of the
    reference, :math:`C, S`. The second bracket is :math:`4 \sin^2(\delta / 2)` for a change :math:`\delta` of the angle: it vanishes for rotations of any
    size in which the angle is kept, for smooth joints as for kinks, and neither the first nor the second derivative degenerates at any angle. The factors follow from the
    stiffness of the two sides as springs in series,

    .. math::

        K_d^{-1} = \frac{1}{2 \alpha} \sum_{s = a, b} \left[ \frac{h_s}{\bar A_s} I + \left( \frac{h_s^3}{f \bar D_s} + \frac{h_s}{\bar H_s} \right) a_3^s a_3^{s\,T} \right], \qquad
        k_r = \frac{2 \alpha}{h_a / \bar D_a + h_b / \bar D_b},

    with :math:`\bar A = (A_{11} + A_{22}) / 2`, :math:`\bar D = (D_{11} + D_{22}) / 2`, the mean transverse shear stiffness :math:`\bar H` for ``theory="shear"`` only, and the width :math:`h` of the elements across the joint.
    Across the shell a side is as soft as an element in bending. With :math:`\bar A / h` in all directions, as in [1]_, meshes of low degree lock along oblique lines. The number f = 0.1, 10, 1000 for the degrees 2, 3 and 4 or more is
    measured. A side gets the second term only if no other shell at the same line hands over forces along its normal: every shell connected behind it must continue it. Else it has the stiffness of the plane in all directions.
    All factors are smooth functions of the geometry and the sections, so the gradients contain them.

    With transverse shear the directors take the place of the normals, which may form a kink where the shear strains jump. The tilts :math:`z = \gamma_\alpha r^\alpha / |T|` of the directors along the
    joint add :math:`k_r (z_a^2 + z_b^2 - 2 C z_a z_b)`: both sides of a smooth joint tilt alike, and at a kink each shell holds the director of the other one.

    Rigid arms of the lengths :math:`e` along the directors connect shells whose surfaces do not meet: the jump is then that of their ends, :math:`u + e\, (a_3 - A_3)` on each side, which is exact for
    rotations of any size.

    The penalty lets a joint open by about :math:`1/\alpha` of the strain times the size of an element. :meth:`joint_results` gives the opening and the forces.

    References
    ----------
    .. [1] A. J. Herrema, E. L. Johnson, D. Proserpio, M. C. H. Wu, J. Kiendl and M.-C. Hsu, "Penalty coupling of non-matching isogeometric Kirchhoff-Love shell
       patches with application to composite wind turbine blades", *Computer Methods in Applied Mechanics and Engineering* 346 (2019) 810-840.
       doi:10.1016/j.cma.2018.08.038

    Examples
    --------
    An angle section of two strips, clamped at one end:

    >>> import structiga as si
    >>> section = si.isotropic(E=70e9, nu=0.3, h=0.002, rho=2700)
    >>> flange = si.Shell(si.Patch([[(0, 0, 0), (0, 0.1, 0)], [(1, 0, 0), (1, 0.1, 0)]], degree=1).refine(3, (10, 2)), section)
    >>> web = si.Shell(si.Patch([[(0, 0, 0), (0, 0, 0.1)], [(1, 0, 0), (1, 0, 0.1)]], degree=1).refine(3, (7, 3)), section)      # another mesh
    >>> angle = si.Structure([flange, web])
    >>> angle.joints
    [Joint(patches (0, 1), 64 points)]
    >>> for s in angle.shells:
    ...     s.clamp("u0")
    >>> flange.add_edge_force("u1", (0, 0, 100.0))
    >>> d = angle.static().d
    >>> d.shape == (angle.n,)
    True
    """

    _factors = True                                             # penalties of joints by Nitsche's method that depend on the laminate, see joints._more

    def __repr__(self):
        return f"{type(self).__name__}({len(self.shells)} shells, {len(self.joints)} joints, {self.n} unknowns)"

    _FIXED = dict.fromkeys(("shells", "penalty", "tol", "coupling"), "Make a new Structure.")

    def __init__(self, shells, joints="auto", penalty=None, tol=None, coupling=None):
        shells = [shells] if isinstance(shells, Shell) else list(shells)
        if not shells or not all(isinstance(s, Shell) for s in shells):
            raise ValueError("a structure needs a list of Shell")
        if len({id(s) for s in shells}) < len(shells):
            raise ValueError("a shell is in the list twice")
        if joints not in ("auto", "none"):
            raise ValueError(f"joints {joints!r}: use 'auto' or 'none'")
        for i, s in enumerate(shells):                          # what a structure does not read from its shells must not be lost in silence
            if s._contacts or any(not isinstance(t, _Spread) for t in s._transfers):
                raise ValueError(f"shell {i} has a contact or a transferred load of its own, which a structure does not take over: add them to the structure, with add_contact({i}, ...) or add_transfer(..., shells={i})")
            if "_member" in s.__dict__ and "_whole" in s.__dict__:
                raise ValueError(f"shell {i} belongs to another structure, whose loads were held: make a new Shell")
            if s._masses or s._links:
                raise ValueError(f"shell {i} has a spring or a mass at a point of its own, which a structure does not take over: add them to the structure, with add_spring(..., shell={i}) or add_mass(..., shell={i})")
            s.__dict__["_member"] = i
        self._core, self._soft = _core.Model(), None          # kernel, and the state of the model for which its joints are up to date
        for i, s in enumerate(shells):
            s._into(self._core)
            s._fill(self._core, i)
        self._start(shells)
        self._start_outline()
        self.joints, self.penalty, self.tol = [], 1e3 if penalty is None else float(penalty), tol
        if coupling is None:                                    # whoever sets the factor wants joints that it governs
            coupling = "nitsche" if penalty is None else "penalty"
        if coupling not in ("penalty", "nitsche"):
            raise ValueError(f"coupling {coupling!r}: use 'penalty' or 'nitsche'")
        self._auto, self.coupling = joints, coupling
        if joints == "auto":
            with unrecorded():
                for j in find_joints([s.patch for s in shells], tol):
                    self.add_joint(j)
        self._fix()

    @property
    def _k(self):
        """Kernel. Which sides of the joints may give way along their normals depends on all that meets there, so it is found at the first use after a change."""
        if self._soft != self._state():
            soft = _soft(self)
            for j, (a, b) in enumerate(soft):
                self._core.soften(j, a, b)
            for j, f in enumerate(_flux(self)):
                self._force(j, f, soft[j])
            self._soft = self._state()
        return self._core

    def _force(self, j, f, soft):
        """Hands to the kernel how the forces of one side act on the opening of the joint j, see joints._flux."""
        l, no = self._links[j], np.zeros((0, 2), np.int32)
        if f is None:
            return self._core.joint_flux(j, -1, [], [], 0.0, 0.0, 0, [], no)
        side = f["side"]
        out, back = l["outer"][side], None if l["b"] is None else l["outer"][1 - side]
        self._core.joint_flux(j, side, out, np.ones(len(out)) if back is None else back, f["smooth"], 2 * self.penalty, f["other"], [] if f["per"] is None else f["per"].ravel(), no if f["ext"] is None else f["ext"])
        self._core.joint_more(j, _more(self, j, side) if self._factors else 1.0, 0.0 if soft[side] else _stiff(self, j, side))
        for k, p in enumerate((l["a"], l["b"])[:1 if l["b"] is None else 2]):
            s = self.shells[p]
            if s._varies and (k == side or f["other"]):
                laws = l.setdefault("beside", {})
                if k not in laws:
                    laws[k] = _Beside(s, l["uv"][k])
                self._core.joint_table(j, k, laws[k].table(s._temperature or (0.0, 0.0)))

    @classmethod
    @spelled(mesh_size="the largest side of the elements is size", h="the largest side of the elements is size", element_size="the largest side of the elements is size", n="it is elements, the number in every span", section="it is sections", p="it is degree")
    def from_shape(cls, shape, sections, elements=None, size=None, degree=3, theory="thin", penalty=None, hinges=(), coupling=None):
        """Make a structure of the faces of a structCAD shape, trimmed or not, joined at all common edges.

        Parameters
        ----------
        shape : structcad.Shape
            Sheets that share their edges, or the faces of a solid.
        sections : Section or dict or callable
            One section, or one per tag of the faces, or a function of the face.
        elements, size, degree, theory, penalty, hinges, coupling : optional
            See :class:`structiga.cad.CadStructure`.

        Returns
        -------
        structiga.cad.CadStructure
            Structure with supports and loads by tags of the shape, and with gradients for the parameters of its model.

        Raises
        ------
        TypeError
            If `shape` is not one shape, or a keyword does not exist.

        Examples
        --------
        A square plate with a hole, pulled at one side:

        >>> import structcad as sc, structiga as si
        >>> m = sc.Model(r=0.1)
        >>> plate = m.rect(1, 1) - m.disk(m["r"], (0.5, 0.5, 0))
        >>> s = si.Structure.from_shape(plate, si.isotropic(70e9, 0.3, 0.01), elements=8)
        >>> s.clamp(lambda e: e.midpoint[0] == 0)
        >>> s.add_edge_force(lambda e: e.midpoint[0] == 1, (1e5, 0, 0))
        >>> g = s.static().compliance_gradient()
        >>> bool(g.parameters["r"] > 0)                               # a larger hole makes the plate softer
        True
        """
        from .cad import CadStructure
        if not hasattr(shape, "faces"):
            raise TypeError(f"shape: one shape of structCAD is needed, not a {type(shape).__name__}; m.fragment([...]) makes one of several sheets and joins them")
        return CadStructure(shape, sections, elements, size, degree, theory, penalty, hinges, coupling)

    @property
    def _carried(self):
        r, old = list(self._transfers), self.__dict__.get("_seen") or {}
        new = {}
        for i, s in enumerate(self.shells):
            for t in s._all_of("_transfers"):
                new[id(t)] = old[id(t)] if id(t) in old and old[id(t)][0] is t else (t, t.source._bind(self, [i]))
        self.__dict__["_seen"] = new
        return r + [new[id(t)][1] for s in self.shells for t in s._transfers]

    def _nodal(self):
        f = np.array(super()._nodal())
        for i, s in enumerate(self.shells):
            f[self._places(i)] += s._vector
        return f

    @property
    def geometric_supports(self):
        """Supports whose coefficients depend on the geometry, so that gradients are refused.

        Returns
        -------
        list of str
            Names of the supports.
        """
        return [f"{n} of shell {i}" for i, s in enumerate(self.shells) for n in s._supports]

    # -- joints
    @recorded
    def join(self, a, *others, displacement="penalty", rotation=True, penalty=None, arms=(0.0, 0.0)):
        """Join shells along a curve.

        Parameters
        ----------
        a : tuple
            Curve ``(shell, where)``, where the shell is given by its number and `where` is the name of an edge or a parameter line
            ``("u", value)`` or ``("v", value)``.
        *others
            The other shells, each as a number, or as a curve if the shell meets the first curve several times.
        displacement : str, optional
            ``"penalty"``, the default. ``"shared"``: the control points of the two edges move together, exactly and without a penalty. This needs edges with
            the same knots, control points and weights. ``"none"``: only the rotation is coupled.
        rotation : bool, optional
            Keep the angle between the shells, True by default. False makes a hinge.
        penalty : float, optional
            Factor of this joint. By default that of the structure.
        arms : tuple of float, optional
            Lengths of rigid arms along the normals of the first shell and of the others, zero by default. A blade that ends at the face of a skin needs an arm of half the thickness of the skin.

        Raises
        ------
        ValueError
            If the curve does not lie on a shell, or an option does not fit.

        See Also
        --------
        structiga.joints.find_joint : Finds the points.
        """
        if not others:
            raise ValueError("a joint needs at least two shells")
        if displacement not in ("penalty", "shared", "none"):
            raise ValueError(f"displacement {displacement!r}: use 'penalty', 'shared' or 'none'")
        P = [s.patch for s in self.shells]
        if displacement == "shared" and np.any(arms):
            raise ValueError("displacement='shared' does not fit rigid arms")
        found = [find_joint(P, a, b, self.tol, arms) for b in others]
        if displacement == "shared":
            for b, j in zip(others, found):
                self._share(a, b, j)
        for j in found:
            n = len(self._links)
            self.add_joint(j, displacement == "penalty", rotation, penalty)
            for l in self._links[n:]:
                l["shared"] = displacement == "shared"          # forces pass here as well: _soft must know

    def _grow(self, patches, uv, d_uv):
        """Factors of the sizes of the elements at the points of a joint, (n, 2). At a pole the elements have no width, and the penalty, which goes with 1 / h^3, would have no limit. The factor stops the fall of h within the first row of
        elements. It depends on the parameters u, v only, so all derivatives stay exact; where the curve moves on the patch it is 1."""
        r = np.ones((len(uv[0]), 2))
        for k, (i, x) in enumerate(zip(patches, uv)):
            P = self.shells[i].patch
            X, B = P.P.reshape(-1, 3), P.boxes
            for e in EDGES if not np.any(d_uv) else ():
                if np.ptp(X[P.edge(e)], 0).max() < 1e-9 * np.ptp(X, 0).max():
                    c, far = "uv".index(e[0]), e[1] == "1"
                    end = B[:, c + 2 * far]
                    end = end.max() if far else end.min()
                    size = np.max((B[:, c + 2] - B[:, c])[B[:, c + 2 * far] == end])
                    r[:, k] *= (1 + (size / np.maximum(abs(x[:, c] - end), 1e-3 * size))**4)**.25
        return r

    @recorded
    def add_joint(self, joint, displacement=True, rotation=True, penalty=None):
        """Join shells at given points.

        Parameters
        ----------
        joint : structiga.joints.Joint
            Points on the patches of the shells, which have the numbers of the shells.
        displacement, rotation : bool, optional
            Couple the displacements, and keep the angle. True by default.
        penalty : float, optional
            Factor of this joint. By default that of the structure.

        Raises
        ------
        ValueError
            If the points do not coincide within the tolerance, or a shell does not exist.
        """
        if not isinstance(joint, Joint):
            raise ValueError("add_joint needs a structiga.joints.Joint; join() takes edges")
        f = self.penalty if penalty is None else float(penalty)
        if not f > 0:
            raise ValueError(f"penalty {f}: it must be positive")
        if min(joint.patches) < 0 or max(joint.patches) >= len(self.shells):
            raise ValueError(f"{joint!r}: the structure has {len(self.shells)} shells")
        X = [self._at(p, uv, e) for p, uv, e in zip(joint.patches, joint.uv, joint.arms)]
        tol = 1e-6 * _size([self.shells[p].patch for p in joint.patches]) if self.tol is None else self.tol
        gap = np.max([np.linalg.norm(x - X[0], axis=1).max() for x in X])
        if gap > tol:
            raise ValueError(f"{joint!r}: the points of the patches are {gap:.3g} apart, the tolerance is {tol:.3g}")
        ends = [_ending(self.shells[p], uv, r) for p, uv, r in zip(joint.patches, joint.uv, joint.tangents)]
        nitsche = self.coupling == "nitsche" and displacement and rotation and penalty is None
        if nitsche:                                             # beside a pole the elements have no width: no penalty makes up for the forces of such an element
            ends = [None if np.any(self._grow([p], [uv], d)[:, 0] > 1.1) else e for e, p, uv, d in zip(ends, joint.patches, joint.uv, joint.d_uv)]
        # with the forces of one side all shells are joined to one, the one that goes on or the first; every other one ends here and gives its own forces
        c = next((i for i, e in enumerate(ends) if e is None), 0)
        pairs = [(c, k) for k in range(len(ends)) if k != c] if nitsche and len(ends) > 2 else _tree([_normals(self.shells[p].patch, uv) for p, uv in zip(joint.patches, joint.uv)])
        for i, k in pairs:
            s = [i, k]
            el = [np.zeros((0, 2), np.int32)] * 2 if joint.elements is None else list(joint.elements[s])
            self._core.join(joint.patches[i], joint.patches[k], joint.uv[i], joint.uv[k], joint.tangents[i], joint.tangents[k], joint.weights, f * displacement, f * rotation, *el, joint.arms[s], [], False, False, [], False, self._grow([joint.patches[i], joint.patches[k]], [joint.uv[i], joint.uv[k]], joint.d_uv[s]))
            self._link(joint=len(self.joints), side=k, X=X[0], a=joint.patches[i], b=joint.patches[k], uv=joint.uv[s], tangents=joint.tangents[i], tangents_of=joint.tangents[s], weights=np.asarray(joint.weights), elements=None if joint.elements is None else joint.elements[s], Q=np.eye(3) * bool(displacement), rotation=bool(rotation), arms=joint.arms[s],
                       names=joint.names, D=joint._pair(i, k), value=np.zeros(3), single=False, outer=[ends[i], ends[k]] if nitsche else None)
        self.joints.append(joint)

    def nitsche_joints(self):
        """For every pair of shells that a joint couples, the shell whose forces act on the opening.

        Returns
        -------
        list of tuple
            (joint, shell a, shell b, shell of the forces), the last None where the penalty acts alone.
        """
        return [(l["joint"], l["a"], l["b"], None if s is None else (l["a"], l["b"])[s["side"]]) for l, s in zip(self._links, _flux(self)) if l["b"] is not None]

    def _stiffen(self, j):
        """Stiffnesses of the laminates that vary at the points of a joint or support, for its factors."""
        l, laws = self._links[j], []
        if l.get("spring"):                                      # the number of a spring does not depend on the section
            for side in (0, 1):
                self._core.joint_law(j, side, l["laws"][side]._means().ravel())
            return
        for side, p in enumerate((l["a"], l["a"] if l["b"] is None else l["b"])):
            s = self.shells[p]
            laws.append(s.section.at(s.patch, l["uv"][0 if l["b"] is None else side], s.theory == "shear") if s._varies else None)
            if laws[-1]:
                self._core.joint_law(j, side, laws[-1]._means().ravel())
        l["laws"] = laws
        l.pop("beside", None)

    def _at(self, p, uv, arm=0.0):
        """Points of a patch, at the ends of rigid arms along its normals."""
        P = self.shells[p].patch
        return P.evaluate(uv) + (arm * _normals(P, uv) if arm else 0.0)

    def _link(self, **link):
        self._links.append(link)
        self._stiffen(len(self._links) - 1)
        self._names = tuple(dict.fromkeys(self._names + link["names"]))

    @recorded
    def add_contact(self, a, b, sliding=False, friction=0.0, shear_limit=None, density="auto"):
        """Let shells touch a rigid body, other shells or themselves in the nonlinear analysis and in time.

        Parameters
        ----------
        a : int or list of int
            Numbers of the shells whose quadrature points are watched. In a structure of ``from_shape`` also tags or rules for the faces, as in ``shells_at``.
        b : structiga.contact.Plane, Sphere, Cylinder, int or list of int
            Rigid body, or the other shells, given as `a`. The shells `a` should be the smaller ones, or those with the finer mesh. A body may move, on a given way with ``body.moving(...)`` or freely with ``body.free(mass, ...)``.
        sliding : bool, optional
            True to find the closest points again in every state, with the forces of :mod:`structiga.sliding`. Then `a` and `b` may contain the same shells, for contact of a shell with itself. With False the opponent of every point is the closest
            point of the other shell before the load, and stays the same: the shells may move and turn as far as they like together, but slide little.
        friction : float or structiga.Value, optional
            Coefficient of friction. The shells then slide (`sliding` is not needed), and the analysis must follow the steps: ``quasistatic`` or ``transient``.
        shear_limit : float or structiga.Value, optional
            Largest traction by friction. No limit by default.
        density : str, int or tuple of int, optional
            Factor of the number of watched points along u and v. ``"auto"``, the default, starts with those of the stiffness, estimates the error in the analysis, and solves again with more points near the contact where it is above 2 % (5 % for the force in a time step), as at a small
            support where the contact is narrower than an element; the model then keeps the points. With numbers they stay as they are, and the analysis warns. See :mod:`structiga.resolution`.

        Raises
        ------
        ValueError
            If a shell does not exist, the faces overlap before any load, or without `sliding` no point of a shell has an opponent.

        See Also
        --------
        contact_results : Pressures and gaps.
        structiga.contact : How the pressure follows from the distance.
        """
        from .contact import Contact, _Body
        from .sliding import Sliding, groups
        a = self._numbers(a)
        if sliding or np.any(friction != 0.0) or shear_limit is not None or isinstance(b, _Body) and b.moves:
            if not isinstance(b, _Body) and not isinstance(b, (int, np.integer, str, list, tuple)) and not callable(b):
                raise ValueError(f"contact with {b!r}: a Plane, Sphere, Cylinder or other shells are needed")
            new = [Sliding(self, i, g, friction, shear_limit, density) for g in ([b] if isinstance(b, _Body) else groups(self, self._numbers(b))) for i in a]
        elif isinstance(b, _Body):
            new = [Contact(self, i, b, density) for i in a]
        else:
            b, new, why = self._numbers(b), [], None
            if set(a) & set(b):
                raise ValueError(f"the shells {sorted(set(a) & set(b))} are on both sides of the contact: use sliding=True")
            for i in a:
                found = 0
                for k in b:
                    try:
                        new.append(Contact(self, i, int(k), density))
                        found += 1
                    except ValueError as e:
                        if "lies opposite" not in str(e):
                            raise
                        why = e
                if not found:
                    raise why
        self._contacts += new
        self._names = tuple(dict.fromkeys(self._names + tuple(n for c in new if c.body is not None for n in c.body.rates) + tuple(n for c in new if c.body is not None and c.body.loose is not None for n in c.body.loose.names) + tuple(n for c in new if isinstance(c, Sliding) for r in c.rates.values() for n in r)))

    def _numbers(self, where):
        if isinstance(where, (int, np.integer)) or (isinstance(where, (list, tuple)) and all(isinstance(i, (int, np.integer)) for i in where)):
            r = [int(i) for i in np.atleast_1d(where)]
            if not r or min(r) < 0 or max(r) >= len(self.shells):
                raise ValueError(f"shells {where}: the structure has {len(self.shells)}")
            return r
        if not hasattr(self, "shells_at"):
            raise ValueError(f"shells {where!r}: numbers are needed")
        return self.shells_at(where)

    # -- supports and loads along curves
    @recorded
    def add_support(self, curve, directions="xyz", rotation=False, value=0.0, penalty=None):
        r"""Hold a shell along a curve or at single points, by a penalty.

        Parameters
        ----------
        curve : structiga.joints.Curve
            Points on the patch of a shell, inside it or on its edges.
        directions : str or array_like, optional
            Any of the letters x, y, z, all by default; or a vector: only the displacement along it is held. An empty string holds none.
        rotation : bool or str, optional
            Hold the rotation of the normal, with transverse shear of the director, about the curve as well. False by default. Not possible at single points. ``True`` suits a clamp, whose normal cannot turn about any axis.
            ``"plane"`` is the condition of a plane of symmetry through the curve and the normal: the normal must not leave the plane, but it may turn in it.
        value : float or array_like, optional
            Prescribed displacement at the load factor 1: a vector, or a number for all given directions. Zero by default.
        penalty : float, optional
            Factor :math:`\alpha`. By default that of the structure.

        Raises
        ------
        ValueError
            If an option or the shell does not fit.

        See Also
        --------
        Shell.fix : Holds control points, exactly. This suits whole edges of a patch.

        Notes
        -----
        The energy is that of a joint to a rigid copy of the shell at its place in the reference, see :class:`Structure`,

        .. math::

            \Pi = \frac12 \int \left\{ q^T K_d\, q + \frac{\alpha \bar D}{h} \left[ (c - 1)^2 + s^2 \right] \right\} dL, \qquad q = Q (u - \lambda u_0),

        with the projector :math:`Q` on the directions that are held. By default (`coupling` of the structure, no `penalty` given) the moment of the shell :math:`m_b` works on the rotation as well, :math:`-\int m_b\, s\, dL`,
        and the factor of the rotation is the smallest that keeps the energy positive: a clamp then has no error of the first order. In a plane of symmetry only :math:`s^2` is in the brackets: the first term would hold the turn of the normal in the plane as well, with an energy of the
        fourth order that linear analyses do not show. A single point has the stiffness :math:`\alpha \bar A`. The place of the curve on the patch may depend on the design.
        """
        if not isinstance(curve, Curve):
            raise ValueError("add_support needs a structiga.joints.Curve")
        if not 0 <= curve.patch < len(self.shells):
            raise ValueError(f"{curve!r}: the structure has {len(self.shells)} shells")
        Q, f = _projector(directions), self.penalty if penalty is None else float(penalty)
        if curve.single and rotation:
            raise ValueError("a single point has no direction about which a rotation could be held: use a curve")
        if not f > 0 or not (np.any(Q) or rotation):
            raise ValueError(f"a support with the penalty {f} that holds {directions!r}, rotation {rotation}: nothing is held")
        if rotation not in (True, False, "plane"):
            raise ValueError(f"rotation {rotation!r}: use True, False or 'plane'")
        _plain(value, "the prescribed displacement")
        v = np.full(3, float(value)) if np.ndim(value) == 0 else np.array(value, float).reshape(3)
        if np.ndim(directions) and np.ndim(value) == 0:
            v = float(value) * np.array(directions, float) / np.linalg.norm(directions)
        v = Q @ v
        el = np.zeros((0, 2), np.int32) if curve.elements is None else curve.elements
        self._core.join(curve.patch, curve.patch, curve.uv, curve.uv, curve.tangents, curve.tangents, curve.weights, f * bool(np.any(Q)), f * bool(rotation), el, el, [0.0, 0.0], Q.ravel(), True, curve.single, v, rotation == "plane", self._grow([curve.patch] * 2, [curve.uv] * 2, curve.d_uv))
        # the moment of the shell on its rotation takes the place of most of the penalty, as in a joint; not beside a pole
        outer = None
        if rotation and penalty is None and self.coupling == "nitsche" and not np.any(self._grow([curve.patch], [curve.uv], curve.d_uv)[:, 0] > 1.1):
            outer = [_ending(self.shells[curve.patch], curve.uv, curve.tangents)]
        self._link(joint=None, side=0, X=self._at(curve.patch, curve.uv), a=curve.patch, b=None, uv=curve.uv[None], tangents=curve.tangents, Q=Q, rotation=bool(rotation), arms=np.zeros(2), names=curve.names, D=curve._support(), value=v, single=curve.single, plane=rotation == "plane", outer=outer, tangents_of=curve.tangents[None], weights=curve.weights, elements=None if curve.elements is None else curve.elements[None])

    def _load_curve(self, curve, kind, par):
        if not isinstance(curve, Curve):
            raise ValueError("a structiga.joints.Curve is needed")
        if not 0 <= curve.patch < len(self.shells):
            raise ValueError(f"{curve!r}: the structure has {len(self.shells)} shells")
        if curve.single != (kind == "point"):
            raise ValueError(f"{curve!r}: a force per length and a moment need a curve, forces at points need single points")
        par = _filled(par)
        n = self._core.curve(curve.patch, curve.uv, curve.tangents, curve.weights, np.zeros((0, 2), np.int32) if curve.elements is None else curve.elements)
        self._curves.append((curve, n, kind, par))
        self._names = tuple(dict.fromkeys(self._names + curve.names))

    @recorded
    def add_curve_force(self, curve, force, follower=False, total=False):
        """Force along a curve, of constant direction or turning with the shell, or of constant direction at single points.

        Parameters
        ----------
        curve : structiga.joints.Curve
            Points on the patch of a shell.
        force : array_like
            Force per reference length, or at every single point the force, shape (3,). Along a curve each of the three may be a function of the place, see :meth:`structiga.Shell.add_edge_force`.
        follower : bool, optional
            If True, the force turns with the shell, see :meth:`structiga.Shell.add_edge_force`. False by default.
        total : bool, optional
            If True, `force` is the resultant, spread evenly over the length. False by default.

        Raises
        ------
        ValueError
            If the shell does not exist, or a force that turns is zero or acts at single points.
        """
        if isinstance(curve, Curve) and curve.single and not np.all(curve.weights == 1):
            raise ValueError("single points have the weight 1")
        f = _any_force(force)
        if isinstance(f, list) or total:
            self._spread([curve], f, follower, total)
        elif follower:
            self._load_curve(curve, "turned edge", _force(_vector(force, "force")))
        else:
            self._load_curve(curve, "point" if getattr(curve, "single", False) else "edge", _vector(force, "force"))

    def _spread(self, curves, f, follower, total):
        """A force along curves given by functions of the place or by its total."""
        for c in curves:
            if not isinstance(c, Curve) or not 0 <= c.patch < len(self.shells):
                raise ValueError(f"{c!r}: a structiga.joints.Curve on one of the {len(self.shells)} shells is needed")
        _steady(follower, total, f, any(c.single for c in curves))
        self._transfers.append(Spread(f if isinstance(f, list) else components(f), curves, total=total)._bind(self, [c.patch for c in curves]))
        self._names = tuple(dict.fromkeys(self._names + tuple(n for c in curves for n in c.names)))

    @recorded
    def add_curve_moment(self, curve, moment):
        """Moment about a curve that turns with the shell, see ``Shell.add_edge_moment``.

        Parameters
        ----------
        curve : structiga.joints.Curve
            Points on the patch of a shell.
        moment : float
            Moment per reference length, right-handed about the direction of the tangents.

        Raises
        ------
        ValueError
            If the shell does not exist.
        """
        self._load_curve(curve, "moment", _number(moment, "moment"))

    def _share(self, a, b, joint):
        """Constraints that make the control points of two equal edges move together."""
        A, i = self.shells[a[0]].patch, a[0]
        j = b if isinstance(b, (int, np.integer)) else b[0]
        B = self.shells[j].patch
        if a[1] not in EDGES:
            raise ValueError(f"displacement='shared' needs an edge, not {a[1]!r}")
        uv = joint.uv[1]
        f = [e for e in EDGES if np.all(np.abs(uv[:, "uv".index(e[0])] - _Line(B, e).value) < 1e-9)]
        if not f:
            raise ValueError(f"displacement='shared': the curve {a[1]!r} of shell {i} is not an edge of shell {j}")
        k, m = A.edge(a[1]), B.edge(f[0])
        same = False
        for m in (m, m[::-1]):
            if len(k) == len(m):
                x, y, v, w = A.P.reshape(-1, 3)[k], B.P.reshape(-1, 3)[m], A.w.ravel()[k], B.w.ravel()[m]
                same = np.abs(x - y).max() < 1e-9 * _size([A, B]) and np.ptp(v / w) < 1e-9 * (v / w).max()
            if same:
                break
        U, V = ((P.V if e[0] == "u" else P.U) for P, e in ((A, a[1]), (B, f[0])))
        U, V = (U - U[0]) / (U[-1] - U[0]), (V - V[0]) / (V[-1] - V[0])
        if not same or len(U) != len(V) or min(np.abs(U - V).max(), np.abs(U - 1 + V[::-1]).max()) > 1e-9:
            raise ValueError(f"displacement='shared': the edges {a[1]!r} of shell {i} and {f[0]!r} of shell {j} do not have the same knots, control points and weights; use 'penalty'")
        r = np.arange(3 * len(k))
        p, q = ((3 * (self._first[s] + e)[:, None] + np.arange(3)).ravel() for s, e in ((i, k), (j, m)))
        self.constrain(sp.csr_matrix((np.r_[np.ones(len(r)), -np.ones(len(r))], (np.r_[r, r], np.r_[p, q])), shape=(len(r), self.n)))

    def _joint_functions(self, l, P):
        """The functions of the two patches at the points of a joint, kept while the patches and the points stay as they are."""
        kept = _FUNCTIONS.setdefault(self, {})
        old, k = kept.get(id(l)), [p._kernel() for p in P]      # a patch that changes gets another kernel
        if old is None or old[0] is not l or any(a is not b for a, b in zip(k, old[1])) or not all(np.array_equal(a, b) for a, b in zip(l["uv"], old[2])):
            old = kept[id(l)] = l, k, [np.array(uv) for uv in l["uv"]], [p.functions(uv) for p, uv in zip(P, l["uv"])]
        return old[3]

    def _check_parameters(self, names=None):
        """Refuse design parameters that move the two sides of a joint apart: the points on the patches are held in the gradients."""
        fast = {}                                               # largest velocity of all control points: the measure for rounding
        for s in self.shells:
            for n, d in zip(s.patch.names, s.patch.dP):
                fast[n] = max(fast.get(n, 0.0), np.abs(d).max())
        for l in self._links:
            if l["b"] is None or np.any(l["arms"]) or not np.any(l["Q"]):
                continue
            P = [self.shells[p].patch for p in (l["a"], l["b"])]
            slide = l["D"][:, :4].reshape(len(l["X"]), 2, 2, len(l["names"]))
            use = sorted({n for p in P for n in p.names} | set(l["names"]))
            F = None
            for n in use:
                if names is not None and n not in names:
                    continue
                F = F or self._joint_functions(l, P)
                v = []
                for s, (p, R) in enumerate(zip(P, F)):
                    X, x = p.P.reshape(-1, 3), np.zeros((len(l["X"]), 3))
                    if n in p.names:
                        k = p.names.index(n)
                        r = p.dw[k].ravel() / p.w.ravel()
                        x = R[0] @ (p.dP[k].reshape(-1, 3) + r[:, None] * X) - (R[0] @ r)[:, None] * (R[0] @ X)
                    if n in l["names"]:
                        q = slide[:, s, :, l["names"].index(n)]
                        x = x + q[:, :1] * (R[1] @ X) + q[:, 1:] * (R[2] @ X)
                    v.append(x)
                off = np.linalg.norm(v[1] - v[0], axis=1).max()
                # modes open the joints as far as the penalty lets them, fields of a mesh by their kinks; the joint points of an imperfect model keep their (u, v), so the gradient is exact
                if off > (1e-2 if n in getattr(self, "_amplitudes", ()) else 1e-6) * max(np.linalg.norm(v[0], axis=1).max(), np.linalg.norm(v[1], axis=1).max(), 1e-6 * fast.get(n, 0.0), 1e-300):
                    raise ValueError(f"the parameter {n!r} moves the shells {l['a']} and {l['b']} apart at their joint ({off:.3g} per unit), and the joint does not say how its points slide on the patches. "
                                     "Divide the shell at the joint, let its control points move with it, or give the derivatives of the points")

    # -- results
    def split(self, d):
        """Displacements of the single shells.

        Parameters
        ----------
        d : array_like
            Solution, shape (n,).

        Returns
        -------
        list of numpy.ndarray
            One vector per shell, for the methods ``strains``, ``resultants`` and ``deformed`` of the shells.
        """
        x = _own(self, d)
        x = x.view(LinearState) if _linear(d) else x
        return [x[self._places(i)] for i in range(len(self.shells))]

    def displacement(self, d, uv, shell=None):
        """Displacements at points of one shell.

        Parameters
        ----------
        d : array_like
            Solution, shape (n,).
        uv : array_like
            Places: points (x, y, z) in space, shape (m, 3), on any shells; or parameters (u, v) of one shell, shape (m, 2).
        shell : int or str, optional
            Number of the shell, or in a structure from CAD the tag of its face. By default the first for parameters (u, v), and all for points in space.

        Returns
        -------
        numpy.ndarray
            Shape (m, 3).
        """
        a, d = _place(uv), self.split(d)
        if a.shape[1] == 2:
            a, i = self._spot(a, shell)
            return self.shells[i].displacement(d[i], a)
        n, at = self.locate(a, shell)
        self._connected(a, n, shell)
        r = np.zeros((len(a), 3))
        for i in np.unique(n):
            r[n == i] = self.shells[i].displacement(d[i], at[n == i])
        return r

    def _pieces(self, place, shell):
        """Points in space on several shells: the points, the numbers of their shells and (u, v); None if one shell has all."""
        a, use = _place(place), self._which(shell)
        if a.shape[1] == 2 or len(a) < 2 or len(use) < 2:
            return None
        n, uv = self.locate(a, shell)
        if np.ptp(n) == 0:
            return None
        for i, on in self._others(a, n, shell).items():
            if np.any(on):
                k = np.argmax(on)
                raise ValueError(f"the point {tuple(a[k].tolist())} lies where the shells {sorted((int(n[k]), i))} meet, whose values differ there: move it a little to one side, or ask for the points of each shell with shell=")
        return a, n, uv

    def _together(self, name, d, pieces, linear, *load):
        """Results at points of several shells in the order of the points. The axes of neighbours must agree, or the components of one row would not be those of the next."""
        a, n, uv = pieces
        parts, rows, axes, split = {}, {}, {}, self.split(d)
        for i in np.unique(n).tolist():
            rows[i] = np.flatnonzero(n == i)
            if name != "strains":
                read(self, d, i, uv[rows[i]], 5)
            r = getattr(self.shells[i], name)(split[i], uv[rows[i]], linear, *load)
            parts[i], axes[i] = r if isinstance(r, tuple) else (r,), self.shells[i].strains(np.zeros(self.shells[i].n), uv[rows[i]])[1]
        done, *rest = rows
        done = [done]
        while rest:                                             # from each shell to the nearest one that is left, at their nearest points
            gap, i, j, p, q = min((float(x.min()), i, j, *np.unravel_index(x.argmin(), x.shape)) for i in done for j in rest for x in (np.linalg.norm(a[rows[i]][:, None] - a[rows[j]], axis=2),))
            (a1, _, n1), (b1, _, n2) = axes[i][p], axes[j][q]
            cos, k = float(n1 @ n2), np.cross(n1, n2)
            a1 = cos * a1 + np.cross(k, a1) + k * (k @ a1) / max(1 + cos, 1e-9)          # carried along with the normal, as on a developable surface; on others it may turn by about the square of the bend
            if cos < 0.9 or a1 @ b1 < np.cos(0.03 + (1 - cos)):
                what = "normals" if cos < 0.9 else "material axes"
                raise ValueError(f"the points lie on the shells {sorted(rows)}, and the {what} of the shells {i} and {j} differ from {tuple(a[rows[i][p]].tolist())} to {tuple(a[rows[j][q]].tolist())}, so that their components cannot stand in one array: ask for the points of one shell at a time with shell=, "
                                 "or give the sections direction=(x, y, z) and the faces equal normals")
            rest.remove(j), done.append(j)
        first = parts[done[0]]
        if any(x.shape[1:] != y.shape[1:] for r in parts.values() for x, y in zip(r, first)):
            raise ValueError(f"the points lie on the shells {sorted(rows)}, whose sections have different numbers of plies or theories: ask for the points of one shell at a time with shell=")
        if name == "stresses":                                  # in the axes of the plies
            angles = {i: self.shells[i].section._base[1] for i in done if hasattr(self.shells[i].section, "_base")}
            for i, x in angles.items():
                turn = np.abs((x - angles[done[0]] + 90) % 180 - 90) if done[0] in angles else np.zeros(1)
                if turn.max() > 1:
                    raise ValueError(f"the points lie on the shells {sorted(rows)}, and the ply {int(turn.argmax())} has the angle {angles[done[0]][turn.argmax()]:.6g} in the shell {done[0]} and {x[turn.argmax()]:.6g} in the shell {i}, so that its stresses cannot stand in one array: ask for the points of one shell at a time with shell=")
        out = tuple(np.empty((len(a), *x.shape[1:])) for x in first)
        for i, r in parts.items():
            for x, y in zip(out, r):
                x[rows[i]] = y
        return out if name != "stresses" else out[0]

    def strains(self, d, uv, shell=None, linear=None):
        """Strains and axes of one shell, see ``Shell.strains``.

        Parameters
        ----------
        d : array_like
            Displacements of the structure, shape (n,).
        uv : array_like
            Places: points (x, y, z) in space, shape (m, 3), also on several shells that continue each other, as the parts of a skin; or parameters (u, v) of one shell, shape (m, 2); one place may be given alone.
        shell : int or str, optional
            Number of the shell, or in a structure from CAD the tag of its face. By default the first for parameters (u, v), and for points in space the one that is there. A point on a joint belongs to several shells and needs it.
        linear : bool, optional
            Leave out the terms of second order. By default as in the analysis that gave `d`, see ``Shell.strains``.

        Returns
        -------
        tuple or numpy.ndarray
            As from ``Shell.strains``.

        Raises
        ------
        ValueError
            If the shell does not exist, a point in space is not on the surface, or it is on a joint and `shell` is not given; if points lie on several shells whose axes, normals or numbers of plies differ, for stresses also the angles of the plies.
        """
        several = self._pieces(uv, shell)
        if several:
            return self._together('strains', d, several, linear)
        uv, shell = self._spot(uv, shell)
        return self.shells[shell].strains(self.split(d)[shell], uv, linear)

    def resultants(self, d, uv, shell=None, linear=None, load_factor=1.0):
        """Forces and moments per length of one shell, see ``Shell.resultants``.

        Parameters
        ----------
        d : array_like
            Displacements of the structure, shape (n,).
        uv : array_like
            Places: points (x, y, z) in space, shape (m, 3), also on several shells that continue each other, as the parts of a skin; or parameters (u, v) of one shell, shape (m, 2); one place may be given alone.
        shell : int or str, optional
            Number of the shell, or in a structure from CAD the tag of its face. By default the first for parameters (u, v), and for points in space the one that is there. A point on a joint belongs to several shells and needs it.
        linear : bool, optional
            Leave out the terms of second order. By default as in the analysis that gave `d`, see ``Shell.strains``.
        load_factor : float, optional
            Factor of the temperature that belongs to `d`, 1 by default.

        Returns
        -------
        tuple or numpy.ndarray
            As from ``Shell.resultants``.

        Raises
        ------
        ValueError
            If the shell does not exist, a point in space is not on the surface, or it is on a joint and `shell` is not given; if points lie on several shells whose axes, normals or numbers of plies differ, for stresses also the angles of the plies.
        """
        several = self._pieces(uv, shell)
        if several:
            return self._together('resultants', d, several, linear, load_factor)
        uv, shell = self._spot(uv, shell)
        read(self, d, shell, uv)
        return self.shells[shell].resultants(self.split(d)[shell], uv, linear, load_factor)

    def stresses(self, d, uv, shell=None, linear=None, load_factor=1.0):
        """Stresses in the plies of one shell, see ``Shell.stresses``.

        Parameters
        ----------
        d : array_like
            Displacements of the structure, shape (n,).
        uv : array_like
            Places: points (x, y, z) in space, shape (m, 3), also on several shells that continue each other, as the parts of a skin; or parameters (u, v) of one shell, shape (m, 2); one place may be given alone.
        shell : int or str, optional
            Number of the shell, or in a structure from CAD the tag of its face. By default the first for parameters (u, v), and for points in space the one that is there. A point on a joint belongs to several shells and needs it.
        linear : bool, optional
            Leave out the terms of second order. By default as in the analysis that gave `d`, see ``Shell.strains``.
        load_factor : float, optional
            Factor of the temperature that belongs to `d`, 1 by default.

        Returns
        -------
        tuple or numpy.ndarray
            As from ``Shell.stresses``.

        Raises
        ------
        ValueError
            If the shell does not exist, a point in space is not on the surface, or it is on a joint and `shell` is not given; if points lie on several shells whose axes, normals or numbers of plies differ, for stresses also the angles of the plies.
        """
        several = self._pieces(uv, shell)
        if several:
            return self._together('stresses', d, several, linear, load_factor)
        uv, shell = self._spot(uv, shell)
        read(self, d, shell, uv)
        return self.shells[shell].stresses(self.split(d)[shell], uv, linear, load_factor)

    def _link_state(self, i, d, warm, load):
        """Kernel's state of a link. For displacements of a linear analysis without the terms of second order: the state is computed for +-e times all, where those of even order cancel and the others vanish: e makes the largest displacement a small part, LINEAR, of the size of the shells, whatever the size of the load."""
        x, parts, e = _own(self, d), [], 1.0
        if _linear(d) and np.any(x):
            e = LINEAR * _size([s.patch for s in self.shells]) / np.abs(x[:3 * self._first[-1]]).max(initial=1e-300)
        for e in (e, -e) if _linear(d) else (1.0,):
            if warm is not None:
                self._k.warm = e * warm
            parts.append([np.asarray(y) for y in self._k.joint(i, e * x, e * load)])
        if warm is not None:
            self._k.warm = warm
        if len(parts) == 1:
            return parts[0]
        a, b = parts
        return [a[0], *((q - p) / (2 * e) for p, q in zip(a[1:5], b[1:5])), (a[5] + b[5]) / (2 * e**2), a[6]]      # e is the last, negative one

    def joint_results(self, d, joint=None, load_factor=1.0):
        r"""Opening of the joints, and the forces that they transmit.

        Parameters
        ----------
        d : array_like
            Solution, shape (n,).
        joint : int, optional
            Number of one joint. By default all.
        load_factor : float, optional
            Factor of the temperature, which belongs to the forces of a joint by Nitsche's method. 1 by default.

        Returns
        -------
        dict
            Arrays with one row per point of each pair of shells: ``joint`` and ``side`` (numbers of the joint and of its side b), ``x`` (reference
            position), ``jump`` (:math:`u_a - u_b`), ``angle`` (change of the angle between the shells, radians), ``force`` (on side b from side a, per length),
            ``moment`` (about the tangent, per length), ``energy`` (per length) and ``length`` (the length that belongs to the point).

        Raises
        ------
        ValueError
            If the joint does not exist.
        """
        if joint is not None and not 0 <= joint < len(self.joints):
            raise ValueError(f"joint {joint} does not exist: there are {len(self.joints)}")
        r = {k: [] for k in ("joint", "side", "x", "jump", "angle", "force", "moment", "energy", "length")}
        for i, l in enumerate(self._links):
            n, side = l["joint"], l["side"]
            if n is None or (joint is not None and n != joint):
                continue
            with self._warmed(load_factor) as warm:
                x, jump, angle, force, moment, energy, length = self._link_state(i, d, float(warm) * self._heated(), 0.0)        # the forces of a side are those with its temperature
            for k, v in zip(r, (np.full(len(length), n), np.full(len(length), side), x.reshape(-1, 3), jump.reshape(-1, 3), angle, force.reshape(-1, 3), moment, energy, length)):
                r[k].append(v)
        return {k: np.concatenate(v) if v else np.zeros(0) for k, v in r.items()}

    def support_results(self, d, load_factor=1.0):
        """Forces of the supports made by :meth:`add_support`, and of the springs among them.

        Parameters
        ----------
        d : array_like
            Solution, shape (n,).
        load_factor : float, optional
            Factor of the prescribed displacements, 1 by default.

        Returns
        -------
        list of dict
            For every support and every direction of a spring, in the order of the calls: ``x`` (reference position), ``slip`` (displacement less the prescribed one, in the directions that are held), ``angle``, ``force`` (on the shell, per length or at a point),
            ``moment``, ``energy`` (per length) and ``length``, one row per point.
        """
        return self._support_states(d, load_factor)

    def _support_states(self, d, load_factor, only=None):
        """As :meth:`support_results`. only: a rule for the supports that are wanted, None for the others."""
        r = []
        for i, l in enumerate(self._links):
            if l["b"] is None and only is not None and not only(l):
                r.append(None)
            elif l["b"] is None:
                x, jump, angle, force, moment, energy, length = self._link_state(i, d, None, float(load_factor))
                r.append(dict(x=x.reshape(-1, 3), slip=jump.reshape(-1, 3), angle=angle, force=-force.reshape(-1, 3), moment=-moment, energy=energy, length=length))
        return r

    def energy(self, d):
        """Strain energy of the shells and the energy of the joints, supports, springs, foundations and contacts.

        Parameters
        ----------
        d : array_like
            Solution, shape (n,).

        Returns
        -------
        float
            Energy. The share of the joints, ``sum(r["energy"] * r["length"])`` of :meth:`joint_results`, should be small. It is that of the exact strains, also for a linear state; half the work of the loads is ``static().compliance / 2`` or
            ``d @ (structure.calc_K0() @ d) / 2``, and a warning tells where the two differ.
        """
        _exact(self, d)
        d = np.asarray(_flat(d), float)                          # with all terms, also for a linear state
        r = [self.joint_results(d), *self.support_results(d)]
        r += [dict(energy=x["pressure"] * np.maximum(-x["gap"], 0) / 2, length=x["area"]) for x in self.contact_results(d)]
        return sum(s._strain_energy(e) for s, e in zip(self.shells, self.split(d))) + sum(float(np.sum(x["energy"] * x["length"])) for x in r) + sum(x["energy"] for x in self.foundation_results(d))
