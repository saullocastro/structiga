"""Shell on one patch, thin or with transverse shear: matrices, loads, supports, analyses and results at points."""
import functools
import warnings

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.interpolate import BSpline
from scipy.sparse.linalg import spsolve

from . import _core
from .model import Model, _exact, _flat, _force, _linear, recorded
from .checks import read
from .hierarchy import LocalPatch
from .joints import _normals
from .patch import EDGES, Patch, _filled, _number, _place, _plain, _vector
from .placed import Spread, _steady, components, force as _any_force, pressure as _any_pressure
from .section import Laminate, Section, Value, _rates
from .supports import WORDS, Along, Pole, Tilt, _together
from .varying import VaryingLaminate


def _edge(name):
    if name not in EDGES:
        raise ValueError(f"unknown edge {name!r}, use one of {EDGES}")
    return name


def _several(f):
    """Decorator: a list of names of edges calls the method for each of them."""
    @functools.wraps(f)
    def call(self, where, *args, **kwargs):
        if isinstance(where, (list, tuple)) and len(where) and all(isinstance(w, str) for w in where):
            for w in where:
                f(self, w, *args, **kwargs)
        else:
            if args and isinstance(args[0], str) and args[0] in EDGES:
                raise ValueError(f"{f.__name__}({where!r}, {args[0]!r}): several edges are given as one list, [{where!r}, {args[0]!r}]")
            f(self, where, *args, **kwargs)
    return call


def greville_rule(U, p):
    r"""Quadrature points at the Greville abscissae: about one per element.

    Parameters
    ----------
    U : array_like
        Clamped knots.
    p : int
        Degree.

    Returns
    -------
    tuple of numpy.ndarray
        Points and weights, one per function, that integrate all functions exactly.

    Raises
    ------
    ValueError
        If a weight is not positive, as can happen for very uneven knots.

    Notes
    -----
    Zou et al. [1]_ use such rules against the locking of thin isogeometric shells. The products of functions in the energy are not integrated exactly. The stiffness keeps its rank, but at free
    edges an error of 0.1 to 0.4 % remains that falls slowly with the mesh.

    References
    ----------
    .. [1] Z. Zou, T. J. R. Hughes, M. A. Scott, R. A. Sauer and E. J. Savitha, "Galerkin formulations of isogeometric shell analysis: Alleviating locking with Greville
       quadratures and higher-order elements", *Computer Methods in Applied Mechanics and Engineering* 380 (2021) 113757. doi:10.1016/j.cma.2021.113757
    """
    U = np.asarray(U, float)
    n = len(U) - p - 1
    x = np.array([U[i + 1:i + p + 1].mean() for i in range(n)])
    N = BSpline.design_matrix(np.clip(x, U[0], U[-1]), U, p)
    w = spsolve(sp.csc_matrix(N.T), (U[p + 1:] - U[:n]) / (p + 1))
    if not w.min() > 0:
        raise ValueError(f"the Greville rule of the knots {U} has the weight {w.min():.3g}: use Gauss points")
    return x, w


class Shell(Model):
    r"""Shell in total Lagrangian form on one patch: Kirchhoff-Love with three displacements per control point, or with transverse shear.

    Parameters
    ----------
    patch : Patch
        Mid-surface, of degree 2 or more and with continuous tangents in both directions.
    section : Section
        Stiffness, mass and material direction.
    quadrature : tuple or str, optional
        A pair of integers: Gauss points per element along u and v, by default the degrees plus one. ``"greville"``: one point per function in each direction,
        for the degrees 2 and 3 on coarse meshes of thin curved shells, which lock with full integration. A pair of arrays: any points (u, v), shape (m, 2), with weights in the (u, v) plane, shape (m,);
        elements without points are left out: this is how a trimmed patch is given.
    theory : str, optional
        ``"thin"``, the default: no transverse shear strains (Kirchhoff-Love). ``"shear"``: with transverse shear strains (Reissner-Mindlin) and two more unknowns per control point;
        the section needs its shear stiffness.
    outline : tuple, optional
        For a trimmed patch whose outline moves with the design parameters of the patch: points (u, v) on the outline, shape (k, 2), and the area in the (u, v) plane that the shell gains there per unit of every
        parameter, shape (k, n_params). The gradients need them.

    Raises
    ------
    ValueError
        If the degree or the continuity of the patch is too low, the surface has no normal at a point, the material direction is normal to the surface, the theory or the
        quadrature is unknown, or the section has no shear stiffness for ``theory="shear"``.

    See Also
    --------
    Patch.refine : Raises the degree and divides the elements.
    Structure : Several shells with joints.
    structiga.gradients : Derivatives with respect to the geometry.

    Notes
    -----
    The deformed surface is :math:`x = X + \sum_i R_i d_i`, with the base vectors :math:`a_\alpha = x_{,\alpha}` and the unit normal
    :math:`a_3`; capital letters stand for the reference. The membrane strains and the changes of curvature [1]_

    .. math::

        \varepsilon_{\alpha\beta} = \tfrac12 (a_\alpha \cdot a_\beta - A_\alpha \cdot A_\beta), \qquad
        \kappa_{\alpha\beta} = A_{\alpha,\beta} \cdot A_3 - a_{\alpha,\beta} \cdot a_3

    are exact for any displacement and zero for every rigid motion. Rotations are not unknowns: they are contained in the base vectors. The
    components are turned into a local orthonormal frame, where :math:`A, B, D` of the section act, and the energy

    .. math::

        W = \tfrac12 \int (\varepsilon^T A \varepsilon + 2 \varepsilon^T B \kappa + \kappa^T D \kappa)\, dA

    gives the internal force as its gradient and the tangent as its complete second derivative. Displacements are ordered ``3 * i + k`` for the control point ``i`` and the
    direction ``k``.

    With ``theory="shear"``, the covariant transverse shear strains :math:`\gamma_\alpha = \sum_i R_i \gamma_{\alpha i}` are unknowns themselves, added to the thin shell as a hierarchic
    term [2]_ [3]_. The unit director is the vector with :math:`a_\alpha \cdot t = \gamma_\alpha`, and it takes the place of the normal in the curvatures:

    .. math::

        t = \gamma_\alpha a^\alpha + \sqrt{1 - \gamma_\alpha \gamma_\beta\, a^\alpha \cdot a^\beta}\; a_3, \qquad
        \kappa_{\alpha\beta} = \tfrac12 (a_\alpha \cdot t_{,\beta} + a_\beta \cdot t_{,\alpha}) + A_{\alpha,\beta} \cdot A_3
        = A_{\alpha,\beta} \cdot A_3 - a_{\alpha,\beta} \cdot t + \tfrac12 (\gamma_{\alpha,\beta} + \gamma_{\beta,\alpha}), \qquad
        W_s = \tfrac12 \int \gamma^T H \gamma\, dA .

    This is exact for rotations of any size and shear angles below 90 degrees. The shear part in [3]_ is linear in the shear variables; here the director keeps its length, because
    in panels soft in shear the error of the linear form, of the order of the squared shear angle times the moment, loads the surface at a clamp and makes it unstable there. The components
    :math:`\gamma_\alpha` turn with the surface, so rigid motions leave them unchanged and no rotation has to be parametrised. In a thin shell they tend to zero without any condition on the
    displacements: there is no shear locking at any thickness and degree. The shear variables ``2 * i + alpha`` follow after all displacements in the vectors.

    References
    ----------
    .. [1] J. Kiendl, K.-U. Bletzinger, J. Linhard and R. Wuchner, "Isogeometric shell analysis with Kirchhoff-Love elements",
       *Computer Methods in Applied Mechanics and Engineering* 198 (2009) 3902-3914. doi:10.1016/j.cma.2009.08.013
    .. [2] R. Echter, B. Oesterle and M. Bischoff, "A hierarchic family of isogeometric shell finite elements", *Computer Methods in Applied Mechanics and
       Engineering* 254 (2013) 170-180. doi:10.1016/j.cma.2012.10.018
    .. [3] B. Oesterle, R. Sachse, E. Ramm and M. Bischoff, "Hierarchic isogeometric large rotation shell elements including linearized transverse shear parametrization",
       *Computer Methods in Applied Mechanics and Engineering* 321 (2017) 383-405. doi:10.1016/j.cma.2017.03.031

    Examples
    --------
    >>> import structiga as si
    >>> plate = si.Patch([[[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0]]], 1)
    >>> shell = si.Shell(plate.refine(degree=(3, 3), elements=(8, 8)), si.isotropic(E=70e9, nu=0.3, h=0.01))
    >>> for e in ("u0", "u1", "v0", "v1"):
    ...     shell.fix(e, "z")
    >>> shell.fix(0, "xyz"); shell.fix(shell.patch.edge("v0")[-1], "y")
    >>> shell.add_pressure(1000.0)
    >>> d = shell.static().d
    >>> D = 70e9 * 0.01**3 / 12 / (1 - 0.3**2)
    >>> print(round(float(shell.displacement(d, (0.5, 0.5))[0, 2] / (1000 / D)), 5))     # 0.00406, Timoshenko
    0.00406
    """

    _kinks = False                                              # parts of a CAD shape hold the angle at such knots by a joint

    def __repr__(self):
        kind = " trimmed," if self.trimmed else ""
        return f"Shell({self.theory},{kind} degrees {self.patch.p}, {self.patch.q}, {len(self.patch.boxes)} elements, {self.n} unknowns, {len(self._supports)} supports, {len(self._loads)} loads)"

    _FIXED = dict.fromkeys(("patch", "section", "theory", "quadrature", "outline"), "Make a new Shell.")

    def __init__(self, patch, section, quadrature=None, theory="thin", outline=None):
        if not isinstance(patch, Patch) or not isinstance(section, Section):
            raise TypeError(f"Shell(patch, section): a Patch and a Section, as from isotropic or Laminate, are needed, not {type(patch).__name__} and {type(section).__name__}")
        for n, p, U in (("u", patch.p, patch.U), ("v", patch.q, patch.V)):
            if p < 2:
                raise ValueError(f"degree {p} in {n}: the shell needs at least 2, use Patch.refine")
            x, m = np.unique(U[p + 1:-p - 1], return_counts=True)
            if len(m) and m.max() > p - 1 and not self._kinks:
                raise ValueError(f"the surface may have a kink at {n} = {x[m.argmax()]} (knot of multiplicity {m.max()} with degree {p}): split the patch there")
        if theory not in ("thin", "shear"):
            raise ValueError(f"theory {theory!r}: use 'thin' or 'shear'")
        if theory == "shear" and not isinstance(section, VaryingLaminate) and section.shear is None:
            raise ValueError("theory='shear' needs a section with its transverse shear stiffness: Section(..., shear=H), Laminate or isotropic")
        self.patch, self.section, self.theory = patch, section, theory
        self.quadrature = (patch.p + 1, patch.q + 1) if quadrature is None else quadrature
        self._rules = self._make_rules()
        self.trimmed = not self._whole_rule
        self.outline = None if outline is None else self._check_outline(*outline)
        self._k = _core.Model()
        self._into(self._k)
        m = section.direction
        if m is not None:
            g = patch.centers()
            R, P = patch.functions(g), patch.P.reshape(-1, 3)
            N = np.cross(R[1] @ P, R[2] @ P)
            s = np.linalg.norm(np.cross(N, m), axis=1) / np.linalg.norm(N, axis=1).clip(1e-300) / np.linalg.norm(m)
            if s.min() < 1e-3:
                raise ValueError(f"the material direction {tuple(np.asarray(m, float).tolist())} is normal to the surface at (u, v) = {tuple(g[s.argmin()].tolist())}, so it has no projection there: give this shell a section with another direction, or an isotropic one without direction=")
        self._loads, self._tilts, self._temperature, self._held, self._soft_edges = [], [], [0.0, 0.0], [], ()        # _held: edges that are fixed
        self._evaluate()
        self._fill(self._k, 0)
        self._start([self])
        self._start_outline()
        self._fix()

    def _make_rules(self):
        """Points and weights along u and along v, also used on the edges, and, if they are given, the arrays u, v, weight of the points of the surface."""
        P, q = self.patch, self.quadrature
        self._whole_rule = isinstance(q, str) or len(q) != 2 or np.ndim(q[0]) == 0
        local = isinstance(P, LocalPatch)                       # its elements are not those between the lines, so their points are a list
        if isinstance(q, str):
            if q != "greville":
                raise ValueError(f"quadrature {q!r}: use 'greville', two numbers of Gauss points, or points and weights")
            if local:
                raise ValueError("quadrature 'greville': a locally refined patch has no such rule, use numbers of Gauss points")
            return greville_rule(P.U, P.p), greville_rule(P.V, P.q), []
        if len(q) != 2:
            raise ValueError(f"quadrature with {len(q)} members: two numbers of Gauss points, or points and weights are needed")
        if np.ndim(q[0]) == 0:
            if min(q) < 2:
                raise ValueError(f"quadrature {q}: at least 2 points in each direction")
            return _core.gauss(P.U, P.p, int(q[0])), _core.gauss(P.V, P.q, int(q[1])), P._gauss(int(q[0]), int(q[1])) if local else []
        uv, w = np.array(q[0], float), np.array(q[1], float).ravel()
        if uv.shape != (len(w), 2) or not len(w) or not np.all(np.isfinite(uv)) or not np.all(np.isfinite(w)):
            raise ValueError(f"quadrature points of shape {uv.shape} with {len(w)} weights: finite arrays of the shapes (m, 2) and (m,) are needed")
        lo, hi = np.array([P.U[0], P.V[0]]), np.array([P.U[-1], P.V[-1]])
        bad = np.any((uv < lo) | (uv > hi), axis=1)
        if bad.any():
            raise ValueError(f"quadrature point (u, v) = {tuple(uv[bad.argmax()].tolist())} outside the patch, which goes from {tuple(np.asarray(lo).tolist())} to {tuple(np.asarray(hi).tolist())}")
        return _core.gauss(P.U, P.p, P.p + 1), _core.gauss(P.V, P.q, P.q + 1), [uv[:, 0], uv[:, 1], w]

    def _check_outline(self, uv, rates):
        P, uv, rates = self.patch, np.array(uv, float).reshape(-1, 2), np.array(rates, float)
        if not self.trimmed:
            raise ValueError("an outline belongs to a trimmed patch: give the points and weights as quadrature")
        if rates.shape != (len(uv), len(P.names)) or not np.all(np.isfinite(rates)):
            raise ValueError(f"outline with {len(uv)} points and rates of shape {rates.shape}: one finite rate per point and parameter of the patch ({len(P.names)}) is needed")
        lo, hi = np.array([P.U[0], P.V[0]]), np.array([P.U[-1], P.V[-1]])
        if np.any(uv < lo - 1e-9 * (hi - lo)) or np.any(uv > hi + 1e-9 * (hi - lo)):
            raise ValueError("points of the outline outside the patch")
        return np.clip(uv, lo, hi), rates

    @property
    def points(self):
        """Quadrature points of the surface.

        Returns
        -------
        tuple of numpy.ndarray
            Parameters (u, v), shape (m, 2), and weights in the plane of the parameters, shape (m,).
        """
        (x, a), (y, b), given = self._rules
        if given:
            return np.stack(given[:2], 1), given[2]
        return np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2), np.outer(a, b).ravel()

    def _divided(self, elements, patch=None):
        """The patch with some elements divided."""
        return (patch or self.patch).split(elements)

    def _into(self, kernel, outline=False):
        """Add the patch to a kernel, on request with the points of the outline in the place of those of the surface."""
        P, r = self.patch, self._rules
        if outline:
            uv = np.zeros((0, 2)) if self.outline is None else self.outline[0]
            r = (*r[:2], [uv[:, 0], uv[:, 1], np.ones(len(uv))])
        return P._into(kernel, *r)

    def _material(self):
        s, m = self.section, self.section.direction
        H = (s.turn_shear.T @ s.shear @ s.turn_shear).ravel() if self.theory == "shear" else []
        return (s.turn.T @ s.C @ s.turn).ravel(), H, [] if m is None else m / np.linalg.norm(m)

    @property
    def _varies(self):
        return isinstance(self.section, VaryingLaminate)

    def _evaluate(self):
        """A laminate that varies: its values at the quadrature points and at the points of the outline."""
        self._laws = None
        if self._varies:
            s, shear = self.section, self.theory == "shear"
            uv = np.zeros((0, 2)) if self.outline is None else self.outline[0]
            self._laws = s.at(self.patch, self.points[0], shear), s.at(self.patch, uv, shear)
            s._check_steering(self._laws[0].place)

    def _fill(self, kernel, i, outline=False):
        """Hand the section to a kernel, in which this shell has the number i."""
        if not self._varies:
            kernel.material(i, *self._material())
            return
        m = self.section.direction
        kernel.material(i, np.full(36, np.nan), np.full(4, np.nan) if self.theory == "shear" else [], [] if m is None else m / np.linalg.norm(m))      # nothing may use these
        kernel.table(i, self._laws[outline]._table(self._temperature).ravel())

    def section_at(self, uv):
        """The laminate at points of the shell, for sections that vary.

        Parameters
        ----------
        uv : array_like
            Places: parameters (u, v), shape (m, 2), or points (x, y, z) in space, shape (m, 3); one place may be given alone.

        Returns
        -------
        structiga.varying.Laminates
            Thicknesses, angles and stiffnesses at the points.

        Raises
        ------
        ValueError
            If the section is the same everywhere: then ``shell.section`` has the numbers.
        """
        if not self._varies:
            raise ValueError("the section does not vary over the shell: its numbers are the members of shell.section")
        return self.section.at(self.patch, self._spot(uv)[0])

    def fiber_curvature(self, ply=0, uv=None, kind="curvature"):
        """Curvature of the fibre paths of a ply in the surface.

        Parameters
        ----------
        ply : int, optional
            Number of the ply. 0 by default.
        uv : array_like, optional
            Points, shape (m, 2). By default all quadrature points.
        kind : str, optional
            ``"curvature"`` or ``"divergence"``, see :func:`structiga.measures.fiber_curvature`.

        Returns
        -------
        numpy.ndarray
            Signed values, one over a length, shape (m,). The radius of a path is one over the curvature.

        See Also
        --------
        fiber_curvature_gradient : Their smooth maximum with derivatives.
        """
        from .measures import fiber_curvature
        return fiber_curvature(ply, kind)._at(self, None, self.points[0] if uv is None else self._spot(uv)[0])[0][:, 0, 0]

    @property
    def _turn(self):
        """Strains in the axes of the kernel -> material axes, with the transverse shear strains if there are any."""
        return self.section.turn if self.theory == "thin" else la.block_diag(self.section.turn, self.section.turn_shear)

    @property
    def _stiffness(self):
        return self.section.C if self.theory == "thin" else la.block_diag(self.section.C, self.section.shear)

    # -- loads
    def _add(self, kind, where, par, uv=(0.0, 0.0)):
        self._loads.append((kind, where, _filled(par), float(uv[0]), float(uv[1])))

    @recorded
    def add_point_force(self, uv, force):
        """Force of constant direction at a point.

        Parameters
        ----------
        uv : tuple of float
            Parameters (u, v) of the point, or its position (x, y, z).
        force : array_like
            Force, shape (3,).

        Raises
        ------
        ValueError
            If the point is outside the patch.
        """
        place = uv
        uv = self._spot(uv)[0]
        if len(uv) != 1:
            raise ValueError(f"a force acts at one point, not at {len(uv)}: call this for each")
        names, D = self._drift(place, 0, uv[0])
        if np.any(D):
            moving = [n for n, v in zip(names, D.T) if np.any(v)]
            raise ValueError(f"the point {tuple(_place(place)[0].tolist())} moves over the shell when {moving} change, which the force of a single shell does not contain: give its parameters (u, v), then it goes with the surface, or add the force to the structure")
        self.patch.functions(uv)
        self._add("point", "point", _vector(force, "force"), uv[0])

    def _load_edge(self, edge):
        if self.trimmed and self.outline is not None:
            raise ValueError(f"the edge {_edge(edge)!r} of a trimmed patch: a load along the outline is given by a Curve, or by a tag in Structure.from_shape")
        return _edge(edge)

    @recorded
    def add_edge_force(self, edge, force, follower=False, total=False):
        r"""Force along an edge, of constant direction or turning with the shell.

        Parameters
        ----------
        edge : str or list of str
            ``"u0"``, ``"u1"``, ``"v0"`` or ``"v1"``, or several of them in a list.
        force : array_like
            Force per reference length, shape (3,). Each of the three may be a function of the place, which takes the positions, shape (m, 3), and returns m values, or a :class:`structiga.FunctionField`
            whose numbers are design parameters.
        follower : bool, optional
            If True, the force turns with the shell. False by default.
        total : bool, optional
            If True, `force` is the resultant (force), spread evenly over the length of all given edges together. Its derivatives contain the change of the length. False by default.

        Raises
        ------
        ValueError
            If a force that turns is zero, changes from place to place or is given by its total.

        Notes
        -----
        With the base vectors :math:`A_1, A_2` and the normal :math:`A_3` of the reference surface at the point, and :math:`a_1, a_2, a_3` of the deformed one, the force :math:`f = f^1 A_1 + f^2 A_2 + f^3 A_3` becomes

        .. math::

            f(d) = |f| \, \frac{f^1 a_1 + f^2 a_2 + f^3 a_3}{|f^1 a_1 + f^2 a_2 + f^3 a_3|} .

        It keeps its size, a force in the surface stays along the same material line, and one along the normal stays normal. Such a force has no potential in general: its load stiffness is not symmetric, and the shell can lose its stability by vibrations that grow, see
        :meth:`structiga.Shell.flutter`.

        Examples
        --------
        >>> import structiga as si
        >>> plate = si.Patch([[(0, 0, 0), (0, 2, 0)], [(1, 0, 0), (1, 2, 0)]], degree=1).refine(degree=3, elements=4)
        >>> shell = si.Shell(plate, si.isotropic(70e9, 0.3, 0.01))
        >>> shell.add_edge_force("u1", (0, 0, -1000), total=True)
        >>> shell.add_edge_force("u1", (0, 0, lambda x: 300 * x[:, 1]))
        >>> print(shell.calc_fext()[2::3].sum().round(6))
        -400.0
        """
        if isinstance(force, str):
            raise ValueError(f"add_edge_force({edge!r}, {force!r}): several edges are given as one list, [{edge!r}, {force!r}]")
        edges, f = [self._load_edge(e) for e in ([edge] if isinstance(edge, str) else edge)], _any_force(force)
        if isinstance(f, list) or total:
            _steady(follower, total, f)
            self._transfers.append(Spread(f if isinstance(f, list) else components(f), edges, total=total)._bind(self, [0] * len(edges)))
            return
        for e in edges:
            self._add("turned edge" if follower else "edge", e, _force(f) if follower else f)

    @recorded
    @_several
    def add_edge_moment(self, edge, moment):
        r"""Moment about an edge that turns with the shell.

        Parameters
        ----------
        edge : str or list of str
            ``"u0"``, ``"u1"``, ``"v0"`` or ``"v1"``, or several of them in a list.
        moment : float
            Moment per reference length, right-handed about the direction of the increasing parameter along the edge.

        Notes
        -----
        The virtual work per reference length is :math:`m\, \delta a_3 \cdot (t \times a_3)` with the unit tangent :math:`t` of the deformed edge. The force
        depends on the displacements and brings a load stiffness, which is not symmetric in general. With transverse shear the moment also works on the shear strain across the edge.
        """
        self._add("moment", self._load_edge(edge), _number(moment, "moment"))

    @recorded
    def add_surface_force(self, force, follower=False):
        """Force on the whole surface, of constant direction or turning with the shell.

        Parameters
        ----------
        force : array_like
            Force per reference area, shape (3,). Each of the three may be a function of the place, see :meth:`add_edge_force`.
        follower : bool, optional
            If True, the force turns with the shell, see :meth:`add_edge_force`. False by default.

        Raises
        ------
        ValueError
            If a force that turns is zero or changes from place to place.
        """
        f = _any_force(force)
        if isinstance(f, list):
            _steady(follower, False, f)
            self._transfers.append(Spread(f, [None])._bind(self, [0]))
            return
        self._add("turned" if follower else "surface", "surface", _force(f) if follower else f)

    @recorded
    def add_gravity(self, acceleration):
        """Weight.

        Parameters
        ----------
        acceleration : array_like
            Acceleration, shape (3,), multiplied by the mass per area of the section.

        Raises
        ------
        ValueError
            If the section has no mass.
        """
        if not self.section._heavy:
            raise ValueError("the section has no mass per area")
        self._add("gravity", "surface", _vector(acceleration, "acceleration"))

    @recorded
    def add_pressure(self, pressure, follower=False):
        r"""Pressure, positive along the normal :math:`X_{,u} \times X_{,v}`.

        Parameters
        ----------
        pressure : float, Value, Field or callable
            Pressure. A function of the place takes the positions on the undeformed surface, shape (m, 3), and returns m values.
        follower : bool, optional
            If True, the pressure acts on the deformed surface, along its normal. By default on the reference surface.

        See Also
        --------
        structiga.transfer.PressurePoints : A pressure given by its values at points.

        Examples
        --------
        A liquid of the density 1000 up to the height H, which is a design parameter:

        >>> import numpy as np, structiga as si
        >>> wall = si.Shell(si.Patch([[(0, 0, 0), (0, 0, 2)], [(1, 0, 0), (1, 0, 2)]], degree=1).refine(3, (2, 8)), si.isotropic(70e9, 0.3, 0.01))
        >>> wall.add_pressure(si.FunctionField(lambda x, H: 9810 * np.maximum(H - x[:, 2], 0), H=2.0))
        >>> print(-wall.calc_fext()[1::3].sum().round(6))                     # 9810 H^2 / 2
        19620.0
        """
        p = _any_pressure(pressure)
        if hasattr(p, "_at"):
            self._transfers.append(Spread([p], [None], bool(follower))._bind(self, [0]))
            return
        self._add("follower" if follower else "pressure", "surface", p)

    @recorded
    def add_foundation(self, normal, tangential=0.0):
        r"""Elastic foundation: springs spread over the shell, which answer to the displacement of each point.

        Parameters
        ----------
        normal : float, Value, Field or callable
            Stiffness along the normal of the undeformed surface: force per area and displacement. A function takes the positions on the undeformed surface, shape (m, 3), and returns m values.
        tangential : float, Value, Field or callable, optional
            Stiffness along the surface, the same in all its directions, 0 by default.

        Raises
        ------
        ValueError
            If a stiffness is negative or not finite, or both are zero everywhere.

        See Also
        --------
        structiga.Shell.foundation_results : Its pressures, resultant and energy.
        structiga.Shell.add_spring : A spring at a point.

        Notes
        -----
        The force per area on the shell is :math:`-k_n (u \cdot N) N - k_t (u - (u \cdot N) N)` with the normal :math:`N` and per area of the undeformed surface, for displacements of any size, see :mod:`structiga.foundation`. It is a part of the
        stiffness in all analyses and in their gradients. It has no mass and no damping: the factor b of the stiffness and the loss factor of the vibrations belong to the material of the shell.

        **It pulls as well as it pushes.** A foundation from which the shell can lift off is not offered here: contact of a shell is with rigid bodies or other shells, and has no stiffness per area that could be given. Where ``pressure`` of
        ``foundation_results`` is negative on the side of the ground, or the weight does not press the shell down, the results of a ground without tension are others. The foundation acts at the reference surface, not at the lower face.

        A bed is felt over the length :math:`(4 D / k)^{1/4}`, with the bending stiffness D: elements must be smaller than that where the displacements change. ``static`` compares with halved elements and warns, see :func:`structiga.checks.foundation_error`.

        Examples
        --------
        A strip pressed into its bed by a line load P per width in the middle of a long length: :math:`w = P \beta / (2 k)` with :math:`\beta^4 = k / (4 D)`.

        >>> import structiga as si
        >>> strip = si.Shell(si.Patch([[(0, 0, 0), (0, 0.1, 0)], [(1, 0, 0), (1, 0.1, 0)]], degree=1).refine(3, (20, 1)), si.isotropic(70e9, 0.0, 0.01))
        >>> strip.fix(["u0", "u1"], "xy")
        >>> strip.symmetry("u0")                                              # half of it
        >>> strip.add_foundation(1e8)
        >>> strip.add_edge_force("u0", (0, 0, -500))                          # P / 2
        >>> d, beta = strip.static().d, (1e8 / (4 * 70e9 * 0.01**3 / 12))**0.25
        >>> print((strip.displacement(d, (0, 0.5))[0, 2] / (-1000 * beta / (2 * 1e8))).round(3), strip.foundation_results(d)[0]["force"][2].round(4))
        1.0 50.0
        """
        from .foundation import Bed, stiffness
        self._beds.append(Bed(self, [stiffness(normal, "stiffness of the foundation along the normal"), stiffness(tangential, "stiffness of the foundation along the surface")]))
        self._red = self._ext = None

    @recorded
    def add_flow(self, direction, slope, damping=0.0, static=False):
        r"""Pressure of a supersonic flow along the shell by first-order piston theory: it depends on the slope and on the velocity of the surface.

        Parameters
        ----------
        direction : array_like
            Direction of the flow in space, shape (3,); its length does not matter.
        slope : float
            Pressure per slope :math:`\Lambda` (force per area), see :func:`structiga.flutter.piston_theory`.
        damping : float, optional
            Pressure per normal velocity :math:`g` (force times time per volume), 0 by default.
        static : bool, optional
            If True, the slope of the undeformed surface causes pressure as well. False by default: only the change of the slope counts, as if the pressure of the undeformed shell were balanced or given as another load.

        Raises
        ------
        ValueError
            If the direction is zero or a factor is negative.

        Notes
        -----
        A small volume of gas at the surface behaves like that in front of a piston that moves with the normal velocity of the surface against the flow [1]_. With the unit normal :math:`n` of the deformed surface, that of the reference
        :math:`N`, the direction :math:`s` and the velocity :math:`\dot x`, the pressure

        .. math::

            \Delta p = \Lambda\, (N - n) \cdot s + g\, \dot x \cdot n

        acts against :math:`n` on the deformed area. For a flat plate :math:`w(x, t)` with the flow along x this is the known :math:`\Lambda\, w_{,x} + g\, \dot w`. A change of the sign of :math:`n` changes nothing, so it does not matter
        on which side the gas is; if it is on both sides, the factors are those of both. The theory is local. It suits Mach numbers above about 1.6 and surfaces nearly along the flow, and it does not see edges, shocks or boundary layers.

        References
        ----------
        .. [1] H. Ashley and G. Zartarian, "Piston theory - a new aerodynamic tool for the aeroelastician", *Journal of the Aeronautical Sciences* 23 (1956) 1109-1118. doi:10.2514/8.3740
        """
        if getattr(slope, "d", None) or getattr(damping, "d", None):
            raise ValueError("a flow has no derivatives by its factors: the critical factor of panel_flutter is in proportion to them; give float(slope)")
        s, size = np.reshape(np.array(direction, float), 3), np.linalg.norm(np.array(direction, float))
        if not (size > 0 and np.isfinite(size)):
            raise ValueError(f"direction {direction} of the flow: a vector that is not zero is needed")
        if not (slope >= 0 and damping >= 0):
            raise ValueError(f"flow with the pressure {slope} per slope and {damping} per velocity: they must not be negative")
        self._add("piston", "surface", [slope, damping, *(s / size), float(bool(static))])

    @recorded
    def add_temperature(self, change, slope=0.0):
        r"""Change of the temperature of the whole shell, constant along the surface and linear over the thickness.

        Parameters
        ----------
        change : float or Value
            Change of the temperature at the reference surface (degrees) at the load factor 1.
        slope : float or Value, optional
            Its growth along the normal (degrees per length), 0 by default: the top of a plate of the thickness h is ``slope * h`` warmer than the bottom.

        Raises
        ------
        ValueError
            If the section does not know its thermal expansion.

        Notes
        -----
        The resultants are :math:`N = A \varepsilon + B \kappa - \lambda N_T`, :math:`M = B \varepsilon + D \kappa - \lambda M_T`, where the stresses :math:`Q \alpha\, T(z)` of a section with held strains give
        :math:`N_T, M_T`. Their work :math:`\int (N_T \cdot \varepsilon + M_T \cdot \kappa)\, dA` is that of a load, whose force :math:`\int \varepsilon'^T N_T + \kappa'^T M_T\, dA` depends on the
        displacements and has a symmetric load stiffness. So the load factor multiplies the temperature together with all other loads, and all analyses contain it, buckling with the stresses that are left in a held shell too.
        Stiffness and strength do not change with the temperature here.
        """
        if not self._varies and self.section.heat is None:
            raise ValueError("the section does not know its thermal expansion: use alpha of isotropic, alpha1 and alpha2 of Ply, or heat of Section")
        if not self._varies and not np.any(self.section.heat):
            warnings.warn("the thermal expansion of the section is zero, so a temperature does nothing: give alpha to isotropic, or alpha1 and alpha2 to Ply", stacklevel=4)
        change, slope = _number(change, "temperature"), _number(slope, "slope of the temperature")
        if not np.isfinite([change, slope]).all():
            raise ValueError(f"temperature {change} with the slope {slope} is not finite")
        add = lambda a, b: Value(a + b, {n: _rates(a).get(n, 0.0) + _rates(b).get(n, 0.0) for n in {**_rates(a), **_rates(b)}})
        self._temperature = [add(a, b) for a, b in zip(self._temperature, (change, slope))]

    def _stiffness_at(self, uv):
        """[A B; B D] in the axes of the material at one point."""
        return self.section.at(self.patch, np.reshape(uv, (1, 2)), False).C[0] if self._varies else self.section.C.reshape(6, 6)

    @property
    def _hot(self):
        return any(self._temperature)

    def _warmth(self):
        """Growing and constant temperature together, at the load factor 1."""
        return [a + b for a, b in zip(self._temperature, self._other.get("_temperature", (0.0, 0.0)))]

    def _heat(self):
        """Resultants of the temperature in the material axes, and their derivatives with respect to named parameters."""
        s, T = self.section, np.array(self._temperature, float)
        if s.heat is None:
            return np.zeros(6), {}
        r = {n: d @ T for n, d in zip(s.names, s.dheat)}
        for k, t in enumerate(self._temperature):
            for n, v in _rates(t).items():
                r[n] = r.get(n, 0.0) + v * s.heat[:, k]
        return s.heat @ T, r

    @recorded
    def add_load_vector(self, f):
        """Constant forces at the control points.

        Parameters
        ----------
        f : array_like
            Shape (n,).
        """
        self._vector = self._vector + np.reshape(np.asarray(f, float), self.n)

    @recorded
    def add_contact(self, body, sliding=False, friction=0.0, shear_limit=None, density="auto"):
        """Let the shell touch a rigid body or itself in the nonlinear analysis and in time.

        Parameters
        ----------
        body : structiga.contact.Plane, structiga.contact.Sphere, structiga.contact.Cylinder or str
            The body, over which the shell may slide as far as it likes, or ``"self"``. A body may move, on a given way with ``body.moving(...)`` or freely with ``body.free(mass, ...)``.
        sliding : bool, optional
            True for the forces of :mod:`structiga.sliding`, which are used with friction and for contact of the shell with itself. Without friction both forms agree in the limit of fine meshes.
        friction : float or structiga.Value, optional
            Coefficient of friction. The analysis must then follow the steps: ``quasistatic`` or ``transient``. 0 by default.
        shear_limit : float or structiga.Value, optional
            Largest traction by friction. No limit by default.
        density : str, int or tuple of int, optional
            Factor of the number of watched points along u and v. ``"auto"``, the default, starts with those of the stiffness, estimates the error in the analysis, and solves again with more points near the contact where it is above 2 % (5 % for the force in a time step), as at a small
            support where the contact is narrower than an element; the model then keeps the points. With numbers they stay as they are, and the analysis warns. See :mod:`structiga.resolution`.

        Raises
        ------
        ValueError
            If the shell overlaps the body before any load, or its section has no faces.

        See Also
        --------
        contact_results : Pressures and gaps.
        structiga.contact : How the pressure follows from the distance.
        """
        from .contact import Contact, _Body
        from .sliding import Sliding
        if sliding or np.any(friction != 0.0) or shear_limit is not None or isinstance(body, str) or isinstance(body, _Body) and body.moves:
            if isinstance(body, str) and body != "self" or not isinstance(body, (str, _Body)):
                raise ValueError(f"contact with {body!r}: a Plane, Sphere, Cylinder or another shell is needed, or 'self'")
            c = Sliding(self, 0, [0] if isinstance(body, str) else body, friction, shear_limit, density)
            self._names = tuple(dict.fromkeys(self._names + tuple(n for r in c.rates.values() for n in r) + (() if c.body is None or c.body.loose is None else c.body.loose.names)))
        else:
            c = Contact(self, 0, body, density)
        self._alone("add_contact({}, body)")
        self._contacts.append(c)

    # -- supports
    def _control_points(self, where):
        if isinstance(where, str):
            if where[:2] in EDGES[:2] and where[2:] in EDGES[2:]:
                if self.trimmed and self.outline is not None:
                    raise ValueError(f"the corner {where!r} of a trimmed patch: hold a vertex of a structure from a CAD shape, or single points by a Curve")
                return np.intersect1d(self.patch.edge(where[:2]), self.patch.edge(where[2:]))
            return self.patch.edge(where)
        pts = np.atleast_1d(where)
        if isinstance(where, tuple) or pts.dtype.kind not in "iu" or pts.ndim != 1:
            raise ValueError(f"{where!r}: the name of an edge ('u0'), of a corner ('u0v1'), or a list of numbers of control points is needed. Points inside are held by Structure.add_support with a Curve, or by their position (x, y, z) in a structure from CAD")
        return pts

    @recorded
    @_several
    def fix(self, where, directions="xyz", value=0.0, hard=None):
        """Fix or prescribe displacements of control points.

        Parameters
        ----------
        where : str, list of str, int or list of int
            Name of an edge; of a corner, as ``"u0v1"``; several names in a list; or numbers of control points.
        directions : str, optional
            Any of the letters x, y, z; all by default. Or a direction of the shell itself at every point of an edge: ``"normal"`` to the surface, ``"across"`` the edge in the surface, ``"along"`` the edge.
        value : float, optional
            Displacement, reached at the load factor 1. Zero by default. Along ``"normal"``, n, it is positive where a positive pressure pushes; along ``"along"``, t, with growing u or v; ``"across"`` is n x t, which
            points out of the surface at the edges u0 and v1 and into it at u1 and v0.
        hard : bool, optional
            For ``theory="shear"`` at an edge. True: the director does not turn along the edge, as in handbooks and in the thin theory (a *hard* support). False: it is free (a *soft* support), as for a plate that
            lies on a wall. By default the support is soft, and the linear analyses warn where that matters.

        Raises
        ------
        ValueError
            If a direction, an edge or a control point does not exist, or a thin shell is to have a soft support.

        Warns
        -----
        UserWarning
            In the linear analyses, once per model, if the soft support makes the shell more than 2 % softer than a hard one and `hard` is not given. The number in the message is an estimate.

        Notes
        -----
        A soft edge has no twisting moment. Beside it lies a layer of the width :math:`\\sqrt{D_{66} / H}` with the transverse shear stiffness H, a third of the thickness of a homogeneous plate but many times that of a sandwich. The estimate of the effect is
        :math:`\\int \\sqrt{D_{66} H}\\, \\gamma_t^2\\, dL` over the work of the loads, with the shear strain :math:`\\gamma_t` along the edge. :math:`\\sqrt{D_{66} H}` is the stiffness of the layer against this turn.

        Examples
        --------
        >>> import structiga as si
        >>> dome = si.Patch([[(1, 0, 0), (1, 0, 1)], [(1, 1, 0), (1, 1, 1)], [(0, 1, 0), (0, 1, 1)]], (2, 1), weights=[[1, 1], [.5**.5] * 2, [1, 1]]).refine(3, 4)
        >>> ring = si.Shell(dome, si.isotropic(70e9, 0.3, 0.01))
        >>> ring.fix(["v0", "v1"], "normal")                    # stays round, and may turn about its axis and move along it
        """
        _plain(value, "the prescribed displacement")
        if directions in WORDS:
            if not (isinstance(where, str) and where in EDGES):
                raise ValueError(f"fix({where!r}, {directions!r}): this direction belongs to an edge, one of {EDGES}")
            self._along(where, directions, value)
            self._harden(where, hard, directions == "normal")
            return
        pts = self._control_points(where)
        if set(directions) - set("xyz") or not directions:
            raise ValueError(f"directions {directions!r}: use the letters x, y, z, or for an edge one of {WORDS}")
        if pts.min() < 0 or pts.max() >= self.patch.n:
            raise ValueError(f"control points {pts.min()} to {pts.max()}: the patch has 0 to {self.patch.n - 1}")
        if isinstance(where, str) and where in EDGES:
            self._held.append(where)
            n = _normals(self.patch, self.patch._edge_points(where))
            self._harden(where, hard, np.mean(np.sum(n[:, ["xyz".index(c) for c in directions]]**2, 1)) > 0.5)
        elif hard is not None:
            raise ValueError(f"fix({where!r}, hard={hard}): a hard or soft support belongs to an edge, one of {EDGES}")
        dofs = (3 * pts[:, None] + ["xyz".index(c) for c in directions]).ravel()
        self.constrain(sp.csr_matrix((np.ones(len(dofs)), (np.arange(len(dofs)), dofs)), shape=(len(dofs), self.n)), np.full(len(dofs), float(value)))

    def _along(self, edge, word, value=0.0):
        t = Along(self, (edge, word))
        _plain(value, "the prescribed displacement")
        self._tilts.append((len(self._rows), t))
        self.constrain(t.matrix, np.full(t.matrix.shape[0], float(value)))
        self._supports.append(f"fix({edge!r}, {word!r})")
        if edge is not None:
            self._held.append(edge)

    def _harden(self, edge, hard, normal):
        """Note a soft support, or make it hard."""
        if self.theory != "shear":
            if hard is False:
                raise ValueError("hard=False: a thin shell has no transverse shear, so its supports are always hard; use theory='shear'")
        elif hard:
            self.fix_shear(edge, "along")
        elif hard is None and normal:
            self._soft_edges = (*(e for e in self._soft_edges if e != edge), edge)

    @recorded
    @_several
    def straight(self, edge, directions):
        """Give all points of an edge the same displacement along some directions: the edge stays straight there and parallel to itself, as at a stiff frame that moves with the plate.

        Parameters
        ----------
        edge : str or list of str
            ``"u0"``, ``"u1"``, ``"v0"`` or ``"v1"``, or several of them in a list, each of which moves on its own.
        directions : str
            Any of the letters x, y, z.

        Raises
        ------
        ValueError
            If a direction or an edge does not exist.

        Notes
        -----
        How far the edge moves follows from the equilibrium: forces along it act with their resultant only. This is exact, also for large displacements, and does not depend on the geometry.

        Examples
        --------
        >>> import structiga as si
        >>> plate = si.Shell(si.Patch([[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]], degree=1).refine(degree=3, elements=6), si.isotropic(70e9, 0.3, 0.01))
        >>> plate.fix(["u0", "u1", "v0", "v1"], "z")
        >>> plate.fix("u0", "x"), plate.fix("v0", "y")
        (None, None)
        >>> plate.straight("u1", "x"), plate.straight("v1", "y")
        (None, None)
        >>> plate.add_edge_force("u1", (-1000, 0, 0), total=True)
        """
        if not isinstance(directions, str) or not directions or set(directions) - set("xyz"):
            raise ValueError(f"directions {directions!r}: use the letters x, y, z")
        self.constrain(_together(self.patch.edge(_edge(edge)), directions, self.n))

    @recorded
    @_several
    def fix_shear(self, where, directions="uv"):
        r"""Hold transverse shear strains, for ``theory="shear"``.

        Parameters
        ----------
        where : str, list of str, int or list of int
            Name of an edge; of a corner, as ``"u0v1"``; several names in a list; or numbers of control points.
        directions : str, optional
            The letters u, v for the components :math:`\gamma_1, \gamma_2` along the parameter lines; both by default. ``"along"``: the one along an edge, for a hard support.

        Raises
        ------
        ValueError
            If the shell has no transverse shear, or a direction or control point does not exist.

        Notes
        -----
        On an edge that is supported in the direction of the normal, the component *along* the edge is the rotation of the director in the plane of the edge and the normal. Holding it
        makes the *hard* support of Navier's solutions and of the thin theory; without it the support is *soft*, and the twisting moment vanishes there.
        """
        if self.theory != "shear":
            raise ValueError("a thin shell has no transverse shear strains to hold")
        pts = self._control_points(where)
        if directions == "along" and isinstance(where, str) and where in EDGES:
            directions = "v" if where[0] == "u" else "u"
        if set(directions) - set("uv") or not directions:
            raise ValueError(f"directions {directions!r}: use the letters u, v" + (", or 'along' for an edge" if directions == "along" else ""))
        if pts.min() < 0 or pts.max() >= self.patch.n:
            raise ValueError(f"control points {pts.min()} to {pts.max()}: the patch has 0 to {self.patch.n - 1}")
        if isinstance(where, str) and ("v" if where[0] == "u" else "u") in directions:
            self._soft_edges = tuple(e for e in self._soft_edges if e != where)
        dofs = (3 * self.patch.n + 2 * pts[:, None] + ["uv".index(c) for c in directions]).ravel()
        self.constrain(sp.csr_matrix((np.ones(len(dofs)), (np.arange(len(dofs)), dofs)), shape=(len(dofs), self.n)))

    @recorded
    @_several
    def clamp(self, edge, method=None):
        r"""Fix an edge and its tangent plane.

        Parameters
        ----------
        edge : str or list of str
            ``"u0"``, ``"u1"``, ``"v0"`` or ``"v1"``, or several of them in a list.
        method : str, optional
            ``"exact"``, the default: fix the edge and only the motion of the next row of control points that turns the tangent plane or, with transverse shear, the director. ``"row"``, for thin shells
            only: fix the edge and the whole next row.

        Raises
        ------
        ValueError
            If `method` is unknown or does not suit the theory.

        Notes
        -----
        On a fixed edge, the derivative across the edge depends only on the second row of control points. Fixing that row also suppresses the strain
        across the edge on the edge itself, an error of the first order in the size of the elements: a strip pulled along its axis is 1.9 % too stiff with 8 cubic elements, a section with an offset of half its thickness
        6 % in bending. Only flat plates in bending with a section without coupling do not notice it. The exact condition is :math:`a_1 \cdot A_3 = 0` along
        the edge, with :math:`a_1` across the edge, imposed at the Greville points; it is linear also for large displacements of the rest.

        With transverse shear the director is held and not the normal: :math:`a_1 \cdot A_3 = \gamma_1` and :math:`\gamma_2 = 0`. The surface meets a clamp at the angle of the
        shear strain, as a beam of Timoshenko does. The coefficients of the exact conditions depend on the geometry, which all gradients contain.
        """
        shear = self.theory == "shear"
        method = method or "exact"
        if method not in ("row", "exact") or (shear and method == "row"):
            raise ValueError(f"method {method!r}: use " + ("'exact' with transverse shear, since fixing the row would hold the normal" if shear and method == "row" else "'row' or 'exact'"))
        self.fix(edge)
        if method == "row":
            self.fix(self.patch.edge(edge, 1))
            return
        if shear:
            self.fix_shear(edge, "along")
        t = Tilt(self, edge)
        self._tilts.append((len(self._rows), t))
        self.constrain(t.matrix)
        self._supports.append(f"clamp({edge!r}, 'exact')")

    @recorded
    @_several
    def symmetry(self, edge):
        r"""Make an edge lie on a plane of symmetry.

        Parameters
        ----------
        edge : str or list of str
            ``"u0"``, ``"u1"``, ``"v0"`` or ``"v1"``, or several of them in a list: a plane edge that the surface meets at a right angle.

        Raises
        ------
        ValueError
            If the control points near the edge do not suit a plane of symmetry.

        Notes
        -----
        The edge stays in its plane, and the second row of control points moves with the first one within the plane. Then the tangent across the
        edge stays normal to the plane for displacements of any size. This is exact if the second row lies across the plane from the first one and the weights
        of the two rows are proportional, as in arcs that start at the plane and in all patches refined from them. With local refinement the ratio less 1, times the slope of the functions of its level, is the same on all levels. With transverse shear the strain
        :math:`\gamma` across the edge is held as well, so that the director stays in the plane.
        """
        a, b = self.patch.edge(edge), self.patch.edge(edge, 1)
        X, w = self.patch.P.reshape(-1, 3), self.patch.w.ravel()
        t = X[b] - X[a]
        n = t.sum(0) / np.linalg.norm(t.sum(0))
        L = np.linalg.norm(t, axis=1).max()
        if np.linalg.norm(t - (t @ n)[:, None] * n, axis=1).max() > 1e-7 * L or np.ptp(X[a] @ n) > 1e-7 * np.ptp(X, 0).max() or np.ptp((w[b] / w[a] - 1) * self.patch._slopes(a)) > 1e-7:
            raise ValueError(f"the surface does not meet a plane of symmetry at a right angle at the edge {edge}, or the first two rows of weights are not proportional")
        i, m = np.arange(len(a)), len(a)
        C = [sp.csr_matrix((np.tile(n, m), (np.repeat(i, 3), (3 * a[:, None] + np.arange(3)).ravel())), shape=(m, self.n))]
        for s in np.linalg.svd(n[None])[2][1:]:
            C.append(sp.csr_matrix((np.r_[np.tile(s, m), np.tile(-s, m)], (np.tile(np.repeat(i, 3), 2), np.r_[(3 * a[:, None] + np.arange(3)).ravel(), (3 * b[:, None] + np.arange(3)).ravel()])), shape=(m, self.n)))
        C = sp.vstack(C).tocsr()
        C.data[np.abs(C.data) < 1e-12] = 0
        self.constrain(C)
        if self.theory == "shear":
            self.fix_shear(edge, edge[0])

    @recorded
    def pole(self, edge):
        r"""Close the shell at a side of the patch that is one point, as the apex of a dome.

        Parameters
        ----------
        edge : str or list of str
            ``"u0"``, ``"u1"``, ``"v0"`` or ``"v1"``, or several of them in a list.

        Raises
        ------
        ValueError
            If the side is not one point, or, with transverse shear, the surface has a tip there.

        See Also
        --------
        structiga.supports.Pole : The conditions of the transverse shear strains.

        Notes
        -----
        The control points of the side get one displacement. With transverse shear the director gets one direction. The stresses are not defined at the pole itself, where the parameters have no directions; take a point beside it.
        ``Structure.from_shape`` does this by itself.
        """
        k, X = self.patch.edge(edge), self.patch.P.reshape(-1, 3)
        size = np.linalg.norm(X[k] - X[k[0]], axis=1).max()
        if size > 1e-9 * np.ptp(X, 0).max():
            raise ValueError(f"the side {edge!r} is not a pole: its control points are up to {size:.3g} apart")
        m = 3 * (len(k) - 1)
        a, b = (3 * k[1:, None] + np.arange(3)).ravel(), np.tile(3 * k[0] + np.arange(3), len(k) - 1)
        self.constrain(sp.csr_matrix((np.r_[np.ones(m), -np.ones(m)], (np.tile(np.arange(m), 2), np.r_[a, b])), shape=(m, self.n)))
        if self.theory == "shear":
            t = Pole(self, edge)
            self._tilts.append((len(self._rows), t))
            self.constrain(t.matrix)
            self._supports.append(f"pole({edge!r})")

    # -- results
    def _net(self, d):
        """Displacements of the control points in a vector of the shell."""
        if hasattr(d, "d"):
            raise TypeError(f"displacements: give the attribute d of the result, not the {type(d).__name__} itself")
        d = np.asarray(d, float).ravel()
        if len(d) not in (self.n, 3 * self.patch.n):
            raise ValueError(f"a vector of {len(d)} values, the shell has {self.n} unknowns")
        return d[:3 * self.patch.n].reshape(self.patch.P.shape)

    def displacement(self, d, uv):
        """Displacements at points.

        Parameters
        ----------
        d : array_like
            Solution, shape (n,).
        uv : array_like
            Places: parameters (u, v), shape (m, 2), or points (x, y, z) in space, shape (m, 3); one place may be given alone.

        Returns
        -------
        numpy.ndarray
            Shape (m, 3).
        """
        return self.patch.evaluate(self._spot(uv)[0], self._net(d).reshape(-1, 3))

    def strains(self, d, uv, linear=None):
        """Membrane strains and changes of curvature in the material axes.

        Parameters
        ----------
        d : array_like
            Solution, shape (n,).
        uv : array_like
            Places: parameters (u, v), shape (m, 2), or points (x, y, z) in space, shape (m, 3); one place may be given alone.
        linear : bool, optional
            If True, only the part that is linear in `d`; if False, the strains of large displacements. By default as in the analysis that gave `d`: linear for ``static().d``, for modes and small vibrations,
            their parts, multiples and sums, complete for all other arrays, such as the states of a nonlinear path.

        Returns
        -------
        tuple of numpy.ndarray
            Strains (m, 6) in the order 11, 22, 12 for the membrane and then for the bending part, with engineering shear, and the axes (m, 3, 3): the material
            directions 1 and 2 and the normal of the reference surface. With ``theory="shear"`` the transverse shear strains 13, 23 follow, shape (m, 8).

        Raises
        ------
        ValueError
            If the shear angle reaches 90 degrees at a point, where the shell has no director.
        """
        uv = self.patch._places(self._spot(uv)[0])
        e, f = self._k.strains(0, uv, _flat(d), _linear(d, linear))
        if self.theory == "shear" and np.isnan(e).any() and np.isfinite(d).all():
            k = int(np.flatnonzero(np.isnan(e).any(axis=1))[0])
            raise ValueError(f"the shear strains {e[k, 6:].round(3)} at the point {uv[k]} turn the director into the surface: the model ends at a shear angle of 90 degrees")
        c, s = np.cos(np.radians(self.section.angle)), np.sin(np.radians(self.section.angle))
        return e @ self._turn.T, np.stack([c * f[:, 0] + s * f[:, 1], c * f[:, 1] - s * f[:, 0], f[:, 2]], 1)

    def resultants(self, d, uv, linear=None, load_factor=1.0):
        """Membrane forces and moments in the material axes.

        Parameters
        ----------
        d : array_like
            Solution, shape (n,).
        uv : array_like
            Places: parameters (u, v), shape (m, 2), or points (x, y, z) in space, shape (m, 3); one place may be given alone.
        linear : bool, optional
            As in :meth:`strains`.
        load_factor : float, optional
            Load factor of the state, which multiplies the temperature; 1 by default.

        Returns
        -------
        tuple of numpy.ndarray
            Forces per length N11, N22, N12, shape (m, 3), and moments per length M11, M22, M12, shape (m, 3).

        Notes
        -----
        They are second Piola-Kirchhoff resultants, referred to the reference surface. A positive moment stretches the side to which the normal points.
        """
        if hasattr(d, "_reactions"):
            read(self, d, 0, self._spot(uv)[0])
        return self._forces(d, uv, linear, load_factor)

    def _bending(self, d, uv):
        return self._forces(d, uv, None, 1.0)[1]

    def _forces(self, d, uv, linear, load_factor):
        e = self.strains(d, uv, linear)[0]
        if self._varies:
            c = self.section.at(self.patch, uv, False)
            with self._warmed(load_factor) as load:
                s = np.einsum("mij,mj->mi", c.C, e[:, :6]) - load * c.heat @ np.array(self._temperature, float)
        else:
            s = e @ self._stiffness
            with self._warmed(load_factor) as load:
                s[:, :6] -= load * self._heat()[0]
        return s[:, :3], s[:, 3:6]

    def shear_forces(self, d, uv, linear=None):
        """Transverse shear forces in the material axes, for ``theory="shear"``.

        Parameters
        ----------
        d : array_like
            Solution, shape (n,).
        uv : array_like
            Places: parameters (u, v), shape (m, 2), or points (x, y, z) in space, shape (m, 3); one place may be given alone.
        linear : bool, optional
            As in :meth:`strains`.

        Returns
        -------
        numpy.ndarray
            Forces per length Q13, Q23, shape (m, 2).

        Raises
        ------
        ValueError
            If the shell has no transverse shear.
        """
        if self.theory != "shear":
            raise ValueError("the shear forces of a thin shell are reactions without a strain: use theory='shear'")
        q = self.strains(d, uv, linear)[0][:, 6:]
        return np.einsum("mij,mj->mi", self.section_at(uv).shear, q) if self._varies else q @ self.section.shear

    def stresses(self, d, uv, linear=None, load_factor=1.0):
        """Stresses in the axes of the plies at the bottom, the middle and the top of every ply.

        Parameters
        ----------
        d : array_like
            Solution, shape (n,).
        uv : array_like
            Places: parameters (u, v), shape (m, 2), or points (x, y, z) in space, shape (m, 3); one place may be given alone.
        linear : bool, optional
            As in :meth:`strains`.
        load_factor : float, optional
            Load factor of the state, which multiplies the temperature; 1 by default.

        Returns
        -------
        numpy.ndarray
            Shape (m, number of plies, 3, 5), see ``Laminate.stresses``.

        Raises
        ------
        ValueError
            If the section is given by matrices only.
        """
        if not isinstance(self.section, Laminate):
            raise ValueError("stresses need the plies: use a Laminate or isotropic as the section")
        if hasattr(d, "_reactions"):
            read(self, d, 0, self._spot(uv)[0])
        section = self.section.at(self.patch, self._spot(uv)[0], self.theory == "shear") if self._varies else self.section
        with self._warmed(load_factor) as load:
            return section.stresses(self.strains(d, uv, linear)[0], load * np.array(self._temperature, float))

    def interlaminar(self, d, uv, linear=None):
        r"""Transverse shear stresses from the equilibrium of the plies with the computed change of the strains along the surface.

        Parameters
        ----------
        d : array_like
            Solution, shape (n,).
        uv : array_like
            Places: parameters (u, v), shape (m, 2), or points (x, y, z) in space, shape (m, 3); one place may be given alone.
        linear : bool, optional
            As in :meth:`strains`.

        Returns
        -------
        numpy.ndarray
            Stresses 13, 23 in the axes of the plies at the bottom, the middle and the top of every ply, shape (m, number of plies, 3, 2).

        Raises
        ------
        ValueError
            If the section is given by matrices only, the degree is below 3, or a point is a pole.

        See Also
        --------
        stresses : Shear stresses from the shear forces alone.
        structiga.measures.interlaminar, structiga.measures.delamination : These stresses with gradients.

        Notes
        -----
        :math:`\tau_{\alpha 3}(z) = -\int \sigma_{\alpha\beta|\beta}\, dz` from the bottom, with all in-plane derivatives and not only those of cylindrical bending. The strains are interpolated by the B-splines of
        the patch at the Greville points, and the interpolation is differentiated, together with the turn of the material axes on the surface. What is left at the top, an error of
        the mesh or a shear load on the faces, is taken off in proportion to the height. This also works for thin shells, which have no shear strains.

        If the laminate varies, the equilibrium contains the changes of angles, thicknesses and offset. The values are then the tractions on the surfaces between the plies, which can be inclined to the reference surface:
        :math:`T_\alpha = \tau_{\alpha 3} - \sigma_{\alpha\beta} z_{,\beta}` for a surface at the height z. This is what an interface must carry. It is zero at the faces, where :math:`\tau_{\alpha 3}` itself is not.
        """
        from .interlaminar import recover
        from .measures import _cold
        _cold(self)
        return recover(self, d, self._spot(uv)[0], _linear(d, linear)).value

    def energy(self, d):
        """Strain energy and the energy of the springs, foundations and contacts, without the work of a temperature.

        Parameters
        ----------
        d : array_like
            Solution, shape (n,).

        Returns
        -------
        float
            Energy of the exact strains, by the quadrature of the elements. Fails like :meth:`strains`. For a linear state half the work of the loads is meant as a rule, ``static().compliance / 2`` or
            ``d @ (shell.calc_K0() @ d) / 2``: a warning tells where the two differ.
        """
        _exact(self, d)
        d = np.asarray(_flat(d), float)
        links = [self._k.joint(i, _flat(d), 1.0) for i in range(len(self._links))]
        contacts = [np.sum(x["pressure"] * np.maximum(-x["gap"], 0) * x["area"]) / 2 for x in self.contact_results(d)]
        return self._strain_energy(d) + float(sum(np.sum(x[5] * x[6]) for x in links) + sum(contacts)) + sum(x["energy"] for x in self.foundation_results(d))

    def _strain_energy(self, d):
        uv, w = self.points
        R, P = self.patch.functions(uv), self.patch.P.reshape(-1, 3)
        e, J = self.strains(d, uv, False)[0], w * np.linalg.norm(np.cross(R[1] @ P, R[2] @ P), axis=1)
        if self._varies:
            c = self._laws[0]
            return float(0.5 * (np.einsum("i,ij,ijk,ik->", J, e[:, :6], c.C, e[:, :6]) + (np.einsum("i,ij,ijk,ik->", J, e[:, 6:], c.shear, e[:, 6:]) if e.shape[1] == 8 else 0.0)))
        return float(0.5 * np.sum(J * np.einsum("ij,jk,ik->i", e, self._stiffness, e)))

    def deformed(self, d, scale=1.0):
        """Deformed mid-surface as a new patch.

        Parameters
        ----------
        d : array_like
            Solution, shape (n,).
        scale : float, optional
            Factor of the displacements, 1 by default.

        Returns
        -------
        Patch
            Patch with the control points `P + scale d`, exact because displacements and geometry use the same functions.

        See Also
        --------
        Patch.to_structcad : Hand the surface to structCAD.
        """
        return self.patch.moved(self.patch.P + scale * self._net(d))
