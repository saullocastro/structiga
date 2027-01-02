r"""Exact derivatives of matrices, forces and results with respect to the geometry.

Two forms exist. The *adjoint* form gives the derivative of one number, such as :math:`a^T K b`, with respect to all control points,
weights and sections at once (:func:`d_fint`, :func:`d_KT`, :func:`d_KG`, :func:`d_M`, :func:`d_fext`, :func:`d_KL`, :func:`d_strains`, :func:`d_mass`). The *direct* form gives the derivative of a
whole matrix or vector for one design parameter (:func:`dK_dp`, :func:`dKG_dp`, :func:`dM_dp`, :func:`dfint_dp`, :func:`dfext_dp`).

Notes
-----
The derivatives are those of the discrete quantities, for fixed knots and fixed displacements of the control points. The energy of the element is a
function of the derivatives of the reference and deformed positions at the quadrature points. Its gradient is written by hand as a
template of the number type; evaluated with nested dual numbers along the directions of the vectors :math:`a` and :math:`b`, it gives the
derivative of :math:`a^T K b` with respect to all inputs in one evaluation. The weights enter through the rational functions,
:math:`\partial f / \partial w_i = R_i (f_i - f) / w_i` for every field :math:`f = \sum_i R_i f_i`.

Three more things move with a CAD parameter. The outline of a trimmed patch sweeps over the (u, v) plane; an integral of :math:`F` changes by :math:`\oint F (\dot u\, dv - \dot v\, du)` (transport theorem), and
the quadrature points inside stay where they are. The points of a joint, a support or a load slide over a patch; there the derivatives of the functions with respect to (u, v) enter, up to the second order. These
terms belong to parameters, not to control points: they are in ``parameters`` and in the member `moved`, not in `P`.
"""
import numpy as np

from .model import _flat
from .section import _rates

UPPER = np.triu_indices(6)                                      # the 21 stiffnesses of a laminate in the tables of the kernel

__all__ = ["ShapeGradient", "StructureGradient", "RepeatedEigenvalueError", "d_fint", "d_KT", "d_KT_along", "d_KG", "d_M", "d_fext", "d_KL", "d_strains", "d_mass", "dK_dp", "dKG_dp", "dM_dp", "dfint_dp", "dfext_dp"]


class RepeatedEigenvalueError(ValueError):
    """The derivative of a single eigenvalue was asked for, but the eigenvalue is repeated or nearly so."""


class _Parameters(dict):
    """Derivatives by name, with a word for names that are missing."""

    def __missing__(self, name):
        raise KeyError(f"no derivative with respect to {name!r}: the model has the parameters {list(self)}. A thickness needs a name (h_name=) or si.cad.value(model, ...), an angle angle_name=, a modulus or a load si.Value; a parameter of the CAD model must be used by the shape")


def _add(a, b):
    return {k: a.get(k, 0.0) + b.get(k, 0.0) for k in {**a, **b}}


def _settled(name, doc):
    """Attribute of a gradient that is complete only after `_settle`."""
    def get(self):
        self._settle()
        return getattr(self, name)

    def put(self, value):
        self._settle()
        setattr(self, name, value)
    return property(get, put, doc=doc)


def _add_late(late, more):
    """Pairs (laws, g) added to the dictionary `late` of those by the same laminates."""
    for laws, g in more:
        known = late.get(id(laws))
        late[id(laws)] = laws, g if known is None else known[1] + g
    return late


def _late(gradient, late):
    gradient._late = late
    return gradient


class ShapeGradient:
    r"""Derivatives of one number with respect to the control points, the weights and the section of a shell.

    Parameters
    ----------
    shell : Shell
        Shell with the patch and the section.
    value : float
        The number itself.
    P, w : numpy.ndarray
        Derivatives with respect to the control points, shape (nu, nv, 3), and the weights, shape (nu, nv).
    d : numpy.ndarray, optional
        Partial derivatives with respect to the displacements, shape (n,), where they apply.
    C, I, S : numpy.ndarray, optional
        Derivatives with respect to the stiffness of the section in the axes of the kernel, shape (6, 6), to the moments of its mass, shape (3,), and to the transverse shear stiffness in
        the axes of the kernel, shape (2, 2).
    own : dict, optional
        Derivatives with respect to parameters of the section that do not act through its matrices, as those of a stress at a height that moves with the thickness.
    moved : dict, optional
        Derivatives with respect to parameters by the motion of the outline over the patch.
    fields : dict, optional
        Derivatives with respect to the control values of the fields of a varying laminate.

    Attributes
    ----------
    fields : dict
        ``{name: array}`` with the derivatives with respect to the control values of every :class:`structiga.fields.SplineField`, in their shape.
    A, B, D : numpy.ndarray
        Derivatives with respect to the matrices of the section, shape (3, 3): a change gives ``sum(g.A * dA)`` over all nine entries.
    mass : numpy.ndarray
        Derivatives with respect to the mass per area and its first and second moments, shape (3,).
    shear : numpy.ndarray
        Derivatives with respect to the transverse shear stiffness, shape (2, 2). These five are None for a laminate that varies over the shell.

    See Also
    --------
    structiga.Patch.pull_back, structiga.Patch.chain
    StructureGradient : The same for several shells.

    Notes
    -----
    Gradients can be added and multiplied by numbers; the values follow. The energy is linear in the stiffness :math:`C`,
    :math:`W = \frac12 \int e^T C e\, dA`, so its derivative is :math:`\frac12 \int e e^T dA`, and those of the matrices follow by the same
    directional derivatives as for the geometry.
    """

    def __repr__(self):
        return f"ShapeGradient(value {self.value:.6g}, parameters {list(self.shell.patch.names)})"

    def __init__(self, shell, value, P, w, d=None, C=None, I=None, S=None, own=None, moved=None, fields=None):
        self._late = {}                                         # by the laminates (their id): (laws, g), derivatives by the numbers of a table that are not led back to the fields yet; sums are made before that, which is expensive. Each entry
        # keeps its laminates alive, so an id stands for one object. The way back is linear and depends on these laminates alone
        self.moved, self._fields = dict(moved or {}), dict(fields or {})
        self.shell, self.patch, self.value, self.d = shell, shell.patch, float(value), d
        self._P, self._w = np.reshape(P, self.patch.P.shape), np.reshape(w, self.patch.w.shape)
        self._C = np.zeros((6, 6)) if C is None else np.reshape(C, (6, 6))
        self.mass = np.zeros(3) if I is None else np.reshape(I, 3)
        self._S = np.zeros((2, 2)) if S is None else np.reshape(S, (2, 2))
        self._parameters = dict(own or {})
        if shell._varies:                                       # led back to the fields
            self.A = self.B = self.D = self.mass = self.shear = None
            return
        t = shell.section.turn_shear
        self.shear = t @ (self._S + self._S.T) @ t.T / 2
        t = shell.section.turn
        G = t @ self._C @ t.T
        G = (G + G.T) / 2
        self.A, self.B, self.D = G[:3, :3], G[:3, 3:] + G[3:, :3], G[3:, 3:]

    def _settle(self):
        late, self._late = self._late, {}
        for laws, g in late.values():
            sink = laws._pull(g)
            P, w = _by_place(laws, sink)
            if P is not None:
                self._P, self._w = self._P + P.reshape(self._P.shape), self._w + w.reshape(self._w.shape)
            self._parameters, self._fields = _add(self._parameters, sink.own), _add(self._fields, sink.fields)

    P = _settled("_P", """Derivatives with respect to the control points.

        Returns
        -------
        numpy.ndarray
            Shape (nu, nv, 3).
        """)
    w = _settled("_w", """Derivatives with respect to the weights.

        Returns
        -------
        numpy.ndarray
            Shape (nu, nv).
        """)
    fields = _settled("_fields", """Derivatives with respect to the control values of the fields of the laminates.

        Returns
        -------
        dict
            Arrays by the names of the fields.
        """)
    _own = _settled("_parameters", None)

    def __add__(self, o):
        late = _add_late(dict(self._late), o._late.values())
        return _late(ShapeGradient(self.shell, self.value + o.value, self._P + o._P, self._w + o._w, None if self.d is None or o.d is None else self.d + o.d, self._C + o._C, None if self.mass is None else self.mass + o.mass,
                             self._S + o._S, _add(self._parameters, o._parameters), _add(self.moved, o.moved), _add(self._fields, o._fields)), late)

    def __mul__(self, s):
        times = lambda x: {k: v * s for k, v in x.items()}
        return _late(ShapeGradient(self.shell, self.value * s, self._P * s, self._w * s, None if self.d is None else self.d * s, self._C * s, None if self.mass is None else self.mass * s, self._S * s, times(self._parameters),
                             times(self.moved), times(self._fields)), {k: (laws, g * s) for k, (laws, g) in self._late.items()})

    __rmul__ = __mul__

    def __sub__(self, o):
        return self + o * -1.0

    @property
    def parameters(self):
        """Derivatives with respect to the design parameters of the patch and of the section.

        Returns
        -------
        dict
            ``{name: derivative}``. A name that both have is one parameter, and its two parts are added.
        """
        r = _add(dict(zip(self.patch.names, self.patch.chain(self.P, self.w).tolist())), self.moved)
        s = self.shell.section
        for n, dC, dm, dH in () if self.shell._varies else zip(s.names, s.dC, s.dmass, s.dshear):
            r[n] = r.get(n, 0.0) + float(np.sum(self.A * dC[:3, :3]) + np.sum(self.B * dC[:3, 3:]) + np.sum(self.D * dC[3:, 3:]) + self.mass @ dm + np.sum(self.shear * dH)) + self._own.get(n, 0.0)
        for n, v in self._own.items():                          # parameters of the loads that no section has
            if n not in s.names:
                r[n] = r.get(n, 0.0) + v
        return _Parameters(r)

    @property
    def base(self):
        """Derivatives with respect to the control points and weights before the refinement.

        Returns
        -------
        tuple of numpy.ndarray
            Shapes of ``patch.base.P`` and ``patch.base.w``.
        """
        return self.patch.pull_back(self.P, self.w)


class StructureGradient:
    r"""Derivatives of one number with respect to all shells of a structure.

    Parameters
    ----------
    structure : Structure
        The structure.
    value : float
        The number itself.
    shells : list of ShapeGradient
        Derivatives with respect to the control points, weights and section of every shell, with the share of the joints.
    d : numpy.ndarray, optional
        Partial derivatives with respect to the displacements, shape (n,), where they apply.
    moved : dict, optional
        Derivatives with respect to parameters by the motion of outlines, joints, supports and loads over the patches.

    Notes
    -----
    The derivatives with respect to the control points hold for joints that keep their parameters (u, v) on every patch. This is the full derivative if the patches stay together
    at these points, for example if a skin is divided at the stiffener, or if its control points move with the stiffener. If the points slide, a joint needs their derivatives, as those made by
    ``Structure.from_shape`` have them. A design parameter that would tear a joint apart is refused by :attr:`parameters`.
    """

    def __repr__(self):
        return f"StructureGradient(value {self.value:.6g}, {len(self.shells)} shells)"

    def __init__(self, structure, value, shells, d=None, moved=None):
        self.structure, self._value, self.shells, self.d, self.moved = structure, float(value), shells, d, dict(moved or {})

    @property
    def value(self):
        """The number itself.

        Returns
        -------
        float
            Its value.
        """
        return self._value

    @value.setter
    def value(self, v):
        self._value = float(v)

    def __add__(self, o):
        return StructureGradient(self.structure, self.value + o.value, [a + b for a, b in zip(self.shells, o.shells)], None if self.d is None or o.d is None else self.d + o.d, _add(self.moved, o.moved))

    def __mul__(self, s):
        return StructureGradient(self.structure, self.value * s, [a * s for a in self.shells], None if self.d is None else self.d * s, {k: v * s for k, v in self.moved.items()})

    __rmul__ = __mul__

    def __sub__(self, o):
        return self + o * -1.0

    @property
    def P(self):
        """Derivatives with respect to all control points.

        Returns
        -------
        numpy.ndarray
            Shape (number of control points, 3), shell after shell.
        """
        return np.concatenate([g.P.reshape(-1, 3) for g in self.shells])

    @property
    def w(self):
        """Derivatives with respect to all weights.

        Returns
        -------
        numpy.ndarray
            Shape (number of control points,), shell after shell.
        """
        return np.concatenate([g.w.ravel() for g in self.shells])

    @property
    def fields(self):
        """Derivatives with respect to the control values of all fields.

        Returns
        -------
        dict
            ``{name: array}`` in the shapes of the control values. Equal names in several shells are one field.
        """
        r = {}
        for g in self.shells:
            r = _add(r, g.fields)
        return r

    @property
    def parameters(self):
        """Derivatives with respect to the design parameters of all patches and sections.

        Returns
        -------
        dict
            ``{name: derivative}``. Equal names in several shells are one parameter.

        Raises
        ------
        ValueError
            If a parameter moves the patches of a joint apart.
        """
        self.structure._check_parameters()
        r = dict(self.moved)
        for g in self.shells:
            for n, v in g.parameters.items():
                r[n] = r.get(n, 0.0) + v
        return _Parameters(r)


def _swept(model, density):
    """Derivatives by the motion of the outlines, from the integrand at their points."""
    r = {}
    for s, f in zip(model.shells, density):
        if s.outline is not None:
            r = _add(r, dict(zip(s.patch.names, (np.asarray(f) @ s.outline[1]).tolist())))
    return r


def _by_place(laws, sink):
    """What a sink holds for the positions of its points, as derivatives by the control points and weights, or None."""
    P = w = None
    for k in range(3):
        x = sink.X if k == 0 else sink.A[:, k - 1]
        if np.any(x):
            gP, gw = laws.place.to_net(x, k)
            P, w = (gP.ravel(), gw) if P is None else (P + gP.ravel(), w + gw)
    return P, w


def _varying(model, t, heat):
    """Shells whose laminates vary: the derivatives with respect to the sections at all points, led back to the fields. Those that act through the positions go into P and w of t. Returns the others for every such shell, and
    those of joints whose points slide over a patch to another laminate."""
    if not any(s._varies for s in model.shells) and not any(l.get("spring") for l in model._links) or len(t) < 11:
        return {}, {}, {}
    t[1], t[2] = np.array(t[1]), np.array(t[2])
    links, first, r, slid, late = np.asarray(t[10]).reshape(-1, 6), model._first, {}, {}, {}

    def collect(i, laws, sink):
        gP, gw = _by_place(laws, sink)
        if gP is not None:
            t[1][3 * first[i]:3 * first[i + 1]] += gP
            t[2][first[i]:first[i + 1]] += gw
        own, fields = r.get(i, ({}, {}))
        r[i] = _add(own, sink.own), _add(fields, sink.fields)

    def back(i, laws, g):
        if any(f._by_user for f in laws.section._parts):        # functions of the user are checked when they are differentiated: at once, not when the result is read
            collect(i, laws, laws._pull(g))
        else:
            _add_late(late.setdefault(i, {}), [(laws, g)])
    for i, s in enumerate(model.shells):
        if s._varies and len(t[9]) and len(t[9][i]):
            g = np.asarray(t[9][i]).reshape(-1, 27)
            T = s._temperature
            if heat:
                collect(i, s._laws[0], s._laws[0]._pull_heat(g[:, :6], [float(x) for x in T], [_rates(x) for x in T]))
            else:
                back(i, s._laws[0], g)
    k = 0
    for l in model._links if len(links) else ():
        m = len(l["X"])
        for side, laws in enumerate(l["laws"]):
            if laws:
                g = laws._from_means(links[k:k + m, [side, 2 + side, 4 + side]])
                if l.get("spring"):
                    collect(l["a"] if side == 0 or l["b"] is None else l["b"], laws, laws._pull(g))
                    continue
                back(l["a"] if side == 0 or l["b"] is None else l["b"], laws, g)
                if len(l["names"]) and np.any(l["D"][:, 2 * side:2 * side + 2]):
                    slid = _add(slid, _slid(laws, g, l["names"], l["D"][:, 2 * side:2 * side + 2]))
        k += m
    k = 0
    for l in model._links if len(t) > 11 and len(t[11]) else ():     # laminates beside the joints whose forces act on the opening
        m, G = len(l["X"]), np.asarray(t[11]).reshape(-1, 2, 3, 36)
        for side, laws in l.get("beside", {}).items():
            x = G[k:k + m, side]
            if not np.any(x):
                continue
            if heat:
                T = model.shells[l["b"] if side else l["a"]]._temperature
                pull = lambda c, sink=None: c._pull_heat(g, [float(x) for x in T], [_rates(x) for x in T], sink)
                g = laws.back(x[:, :, :6])
            else:
                x = x.reshape(m, 3, 6, 6)
                x = x + np.swapaxes(x, 2, 3)
                x[:, :, range(6), range(6)] /= 2
                g = np.zeros((9 * m, 27))
                g[:, :21] = laws.back(x[:, :, UPPER[0], UPPER[1]])
                pull = lambda c, sink=None: c._pull(g, sink)
            if heat:
                collect(l["b"] if side else l["a"], laws.laws, pull(laws.laws))
            else:
                back(l["b"] if side else l["a"], laws.laws, g)
            if len(l["names"]) and np.any(l["D"][:, 2 * side:2 * side + 2]):
                slid = _add(slid, dict(zip(l["names"], np.tensordot(_by_slopes(laws.laws, pull), np.tile(l["D"][:, 2 * side:2 * side + 2], (9, 1, 1)), 2).tolist())))
        k += m
    return r, slid, late


def _slid(laws, g, names, D):
    """Derivatives by points that slide over a patch with (u, v)' = D, shape (m, 2, names)."""
    return dict(zip(names, np.tensordot(_by_slopes(laws, lambda c: c._pull(g)), D, 2).tolist()))


def _by_slopes(laws, pull):
    """Derivatives along u, v of what `pull` leads back to the fields: the slopes of the thicknesses, angles and offset at the points times the derivatives with respect to them, shape (m, 2)."""
    v = {}

    class Slopes:                                               # takes the place of the fields
        def __init__(self, k):
            self.k = k

        def __call__(self, x, sink):
            v[self.k] = v.get(self.k, 0.0) + np.asarray(x)
    import copy
    c = copy.copy(laws)
    c._back = [Slopes(k) for k in range(len(laws._back))]
    pull(c)
    return sum(v[k][:, None] * f._slope(laws.place)[0] for k, f in enumerate(laws.section._parts))


def _get(model, t, outline=None, places=(), heat=False):
    """Gradient from the arrays of the kernel. outline: the same from the kernel of the outlines; places: (names, derivatives) of the points of the joints or curves, in the order of the kernel."""
    t = list(t)
    v, P, w, d, C, I, S, points = t[:8]
    more, slid, late = _varying(model, t, heat)
    moved, points = {} if outline is None else _swept(model, outline[8]), np.asarray(points)
    k = 0
    for names, D in places:
        m = D.shape[0] * D.shape[1]
        if len(names):
            moved = _add(moved, dict(zip(names, np.tensordot(points[k:k + m].reshape(D.shape[:2]), D, 2).tolist())))
        k += m
    P, w, moved = t[1], t[2], _add(moved, slid)
    if model.shells[0] is model:
        return _late(ShapeGradient(model, v, P, w, d, C, I, S, *more.get(0, ({}, {}))[:1], moved, more.get(0, ({}, {}))[1]), late.get(0, {}))
    a = model._first
    return StructureGradient(model, v, [_late(ShapeGradient(s, 0.0, P[3 * a[i]:3 * a[i + 1]], w[a[i]:a[i + 1]], None, C[36 * i:36 * i + 36], I[3 * i:3 * i + 3], S[4 * i:4 * i + 4], more.get(i, ({}, {}))[0], None, more.get(i, ({}, {}))[1]), late.get(i, {})) for i, s in enumerate(model.shells)], d, moved)


def _joints(model):
    return [(l["names"], l["D"]) for l in model._links]


def _energy(model, name, *args):
    return _get(model, getattr(model._k, name)(*args), getattr(model._ko, name)(*args) if model._ko else None, _joints(model))


def _temperature(model, kind, d, *vectors):
    """Derivative of the work of the temperature, kind as in the kernel. The place of the derivatives with respect to C has those to the six resultants."""
    d = np.zeros(model.n) if d is None else _flat(d)
    return _heat(model, *(None if k is None else list(k.adjoint(kind, d, *vectors, heat=True)) for k in (model._k, model._ko)))


def _heat(model, t, o):
    """Gradient from the arrays of the kernel for the forces of a temperature, and from those for the outlines."""
    n, t[4] = np.asarray(t[4]).reshape(-1, 36)[:, :6], np.zeros(36 * len(model.shells))
    places = _joints(model) if len(getattr(model, "_links", ())) and len(t[7]) else ()      # only joints on whose opening the forces of a side act have derivatives here
    t[7] = np.asarray(t[7]) if places else np.zeros(0)
    g = _get(model, t, o, places, heat=True)
    for i, s in enumerate(model.shells):
        if s._varies:
            continue
        own = {k: float(n[i] @ (s.section.turn.T @ v)) for k, v in s._heat()[1].items()}
        x = g if model.shells[0] is model else g.shells[i]
        x._own = _add(x._own, own)
    return g


def _loads(model, loads, *args):
    if model._ko and any(l[1].startswith("field") for l in loads):          # other values at the points of the outlines
        inner = [l for l in model._load_list(True) if l[2] == "surface"]
    else:
        inner = [l for l in loads if l[2] == "surface"]
    of = {k: c for c, k, *_ in model._curves}                  # the numbers of the kernel, which without_loads does not start again
    curves = [of[int(l[4])] for l in loads if l[2] == "curve"]
    return _get(model, model._k.load_adjoint(loads, *args), model._ko.load_adjoint(inner, *args) if model._ko and inner else None, [(c.names, c._load()) for c in curves])


def _embed(model, i, value, P, w, d=None, own=None, moved=None, fields=None):
    """Gradient of a model from the one of its shell i."""
    s = model.shells[i]
    if s is model:
        return ShapeGradient(s, value, P, w, d, own=own, moved=moved, fields=fields)
    e = None
    if d is not None:
        e = np.zeros(model.n)
        e[model._places(i)] = d
    zero = lambda x: ShapeGradient(x, 0.0, np.zeros_like(x.patch.P), np.zeros_like(x.patch.w))
    return StructureGradient(model, value, [ShapeGradient(s, 0.0, P, w, own=own, fields=fields) if k == i else zero(x) for k, x in enumerate(model.shells)], e, moved)


def _no_contact(model, what):
    if model._contacts:
        raise ValueError(f"{what}: contact is only possible in the nonlinear static analysis, in quasistatic() and in transient(), and in their gradients")


def d_fint(shell, d, a):
    """Derivative of the work ``a . fint(d)``.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    d, a : array_like
        Displacements and a fixed vector, shape (n,).

    Returns
    -------
    ShapeGradient or StructureGradient
        Its member `d` is ``KT(d) a``.
    """
    g = _energy(shell, "adjoint", 0, _flat(d), _flat(a), [])
    if shell._contacts:
        from .contact import d_contact
        g = g + d_contact(shell, _flat(d), _flat(a))
    return _soil(shell, g, _flat(d), _flat(a), True)


def _soil(model, g, a, b, inner=False):
    """Add the derivative of a . K b for the elastic foundations. inner: b multiplies a force at the displacements a, whose derivative with respect to them is K b."""
    if model._bedded:
        for i, bed in model._all_beds():
            x = bed.gradient(model, i, np.zeros(model.n) if len(a) == 0 else a, b)
            x.d = None if g.d is None else np.zeros(model.n)
            g = g + x
        if inner and g.d is not None:
            g.d = g.d + model._soil() @ b
    return g


def d_inner(shell, d, a):
    """Derivative of ``a . (fint(d) - constant loads)``: :func:`d_fint` less :func:`d_fext` of the loads that ``hold_loads`` keeps.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    d, a : array_like
        Displacements and a fixed vector, shape (n,).

    Returns
    -------
    ShapeGradient or StructureGradient
        Its member `d` is None with constant loads.
    """
    g = d_fint(shell, d, a)
    if shell._holds:
        with shell._constant():
            g = g - d_fext(shell, a, d)
    return g


def d_inner_tangent(shell, d, a, b):
    """Derivative of ``a' (KT(d) - KL(d)) b`` with the stiffness KL of the constant loads: :func:`d_KT` less :func:`d_KL` of the loads that ``hold_loads`` keeps.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    d : array_like or None
        Displacements; None for zero.
    a, b : array_like
        Fixed vectors, shape (n,).

    Returns
    -------
    ShapeGradient or StructureGradient
        Its member `d` is the derivative with respect to the displacements.
    """
    g = d_KT(shell, d, a, b)
    return g - d_KL_held(shell, d, a, b) if shell._holds and shell._dead_and_held()[1] else g


def d_KL_held(shell, d, a, b):
    """Derivative of ``a' KL(d) b`` for the constant loads alone.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    d : array_like or None
        Displacements; None for zero.
    a, b : array_like
        Fixed vectors, shape (n,).

    Returns
    -------
    ShapeGradient or StructureGradient
        As from :func:`d_KL`.
    """
    with shell._constant():
        return d_KL(shell, d, a, b)


def d_fext_held(shell, a, d=None):
    """Derivative of ``a . fext(d)`` for the constant loads alone.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    a : array_like
        Fixed vector, shape (n,).
    d : array_like, optional
        Displacements, for loads that follow the shell. Zero by default.

    Returns
    -------
    ShapeGradient or StructureGradient
        As from :func:`d_fext`.
    """
    with shell._constant():
        return d_fext(shell, a, d)


def d_KT(shell, d, a, b):
    """Derivative of ``a' KT(d) b``.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    d : array_like or None
        Displacements; None for the linear stiffness.
    a, b : array_like
        Fixed vectors, shape (n,).

    Returns
    -------
    ShapeGradient or StructureGradient
        Its member `d` is the derivative with respect to the displacements.
    """
    _no_contact(shell, "the second derivatives of the energy")
    return _soil(shell, _energy(shell, "adjoint", 1, np.zeros(shell.n) if d is None else _flat(d), _flat(a), _flat(b)), _flat(a), _flat(b))


def d_KT_along(shell, d, a, b, c):
    """Derivative of the third derivative of the energy, ``a' (d KT(d) / d c) b``, the change of the tangent stiffness along `c`.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    d : array_like or None
        Displacements; None for zero.
    a, b, c : array_like
        Fixed vectors, shape (n,).

    Returns
    -------
    ShapeGradient or StructureGradient
        Its member `d` is the derivative with respect to the displacements: the fourth derivative of the energy along `a`, `b` and `c`.
    """
    _no_contact(shell, "the third derivatives of the energy")
    return _energy(shell, "adjoint", 4, np.zeros(shell.n) if d is None else _flat(d), _flat(a), _flat(b), _flat(c))


def d_KG(shell, d, a, b, displacements=True):
    """Derivative of ``a' KG(d) b`` for fixed prebuckling displacements `d`.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    d : array_like
        Prebuckling displacements, shape (n,).
    a, b : array_like
        Fixed vectors, shape (n,).
    displacements : bool, optional
        As in ``Shell.calc_KG``.

    Returns
    -------
    ShapeGradient or StructureGradient
        Its member `d` is the derivative with respect to the prebuckling displacements, needed for the derivative of the prestress.
    """
    return _energy(shell, "adjoint", 2 if displacements else 3, _flat(d), _flat(a), _flat(b))


def _like(part, g, model):
    part.d = None if g.d is None else np.zeros(model.n)
    return part


def d_M(shell, a, b, rotary=None, d=None):
    """Derivative of ``a' M b``.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    a, b : array_like
        Fixed vectors, shape (n,).
    rotary : bool, optional
        As in ``Shell.calc_M``.
    d : array_like, optional
        As in ``Shell.calc_M``.

    Returns
    -------
    ShapeGradient or StructureGradient
        Derivatives with respect to control points and weights.
    """
    args = shell._inertia(rotary), _flat(d), _flat(a), _flat(b)
    t = list(shell._k.adjoint_mass(*args))
    t[5] = np.asarray(t[5]) * np.concatenate(shell._moments(rotary))          # moments that are left out of M have no effect
    g = _get(shell, t, shell._ko.adjoint_mass(*args) if shell._ko else None)
    for m in shell._masses:
        g = g + _like(m.d_matrix(shell, _flat(a), _flat(b)), g, shell)
    return g


def _numbers(model):
    """The loads whose numbers depend on design parameters: (shell, name, load of the kernel with the derivatives in the place of the numbers, the numbers)."""
    for i, s in enumerate(model.shells):
        for kind, where, par, u, v in s._loads:
            for n, r in par.rates.items():
                yield i, n, *(((i, "weight", where, r, u, v) if s._varies else (i, "surface", where, s.section.mass[0] * r, u, v)) if kind == "gravity" else (i, kind, where, r, u, v), par)
    for c, k, kind, par in model._curves:
        for n, r in par.rates.items():
            yield c.patch, n, (c.patch, kind, "curve", r, float(k), 0.0), par


def _by_numbers(model, g, *args):
    """Add the derivatives by the numbers of the loads, in which the loads are linear."""
    for i, n, l, par in _numbers(model):
        size = 1.0
        if l[1] in ("turned", "turned edge"):                   # these are in proportion to the size of the force, whose sign the kernel does not see in a rate
            size, l = float(l[3] @ par / (par @ par)), (*l[:3], np.asarray(par), *l[4:])
        x = g if model.shells[0] is model else g.shells[i]
        x._own = _add(x._own, {n: size * model._k.load_adjoint([l], *args)[0]})
    return g


def d_fext(shell, a, d=None, v=None):
    """Derivative of ``a . fext(d)`` for all loads of the model.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    a : array_like
        Fixed vector, shape (n,).
    d : array_like, optional
        Displacements, for loads that follow the shell. Zero by default.
    v : array_like, optional
        Velocities, for the pressure of a flow. Zero by default. The derivative with respect to them is ``shell.calc_CL(d) @ a``.

    Returns
    -------
    ShapeGradient or StructureGradient
        Loads per length, area and mass change with the size of the shell; forces at points move with the point. Loads given as a :class:`structiga.Value` have the derivatives with respect to its parameters.
    """
    g = _loads(shell, shell._load_list(), _flat(d), _flat(a), [], _flat(v))
    for t in shell._carried:
        g = t.gradient(shell, _flat(a), _flat(d), g)
    if not shell._swapped and any(np.any(l["value"]) for l in shell._links):
        g = g + _get(shell, shell._k.prescribed_adjoint(_flat(a)), None, _joints(shell))
    g = _by_numbers(shell, g, _flat(d), _flat(a), [], _flat(v))
    g.value += shell._nodal() @ _flat(a)
    for m in shell._masses:
        g = g + _like(m.d_force(shell, _flat(a)), g, shell)
    if shell._heated():
        g = g + _temperature(shell, 0, d, _flat(a), [])
    for i, s in enumerate(shell.shells):                        # a weight is proportional to the mass per area
        for kind, where, par, u, v in s._loads:
            if kind == "gravity" and not s._varies:
                (g if shell is s else g.shells[i]).mass[0] += shell._k.load_adjoint([(i, "surface", where, par, u, v)], [], _flat(a), [])[0]
    return g


def d_KL(shell, d, a, b, v=None):
    """Derivative of ``a' KL(d) b``, with the stiffness of the loads that follow the shell.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    d : array_like or None
        Displacements; None for zero.
    a, b : array_like
        Fixed vectors, shape (n,).
    v : array_like, optional
        Velocities, for the pressure of a flow. Zero by default.

    Returns
    -------
    ShapeGradient or StructureGradient
        Its member `d` is the derivative with respect to the displacements.
    """
    g = _loads(shell, shell._load_list(), _flat(d), _flat(a), _flat(b), _flat(v))
    for t in shell._carried:
        g = t.gradient(shell, _flat(a), _flat(d), g, _flat(b))
    g = _by_numbers(shell, g, _flat(d), _flat(a), _flat(b), _flat(v))
    return g + _temperature(shell, 1, d, _flat(a), _flat(b)) if shell._heated() else g


def d_strains(shell, d, uv, c, linear=False):
    """Derivative of a sum of strains at points, ``sum(c * shell.strains(d, uv, linear)[0])``.

    Parameters
    ----------
    shell : Shell
        One shell.
    d : array_like
        Solution, shape (n,).
    uv : array_like
        Parameters of the points, shape (m, 2).
    c : array_like
        Fixed factors of the strains in the material axes, shape (m, 6) or, with transverse shear, (m, 8).
    linear : bool, optional
        As in ``Shell.strains``.

    Returns
    -------
    ShapeGradient
        Its member `d` is the derivative with respect to the solution.
    """
    uv, c = np.atleast_2d(np.asarray(uv, float)), np.atleast_2d(np.asarray(c, float))
    e = shell.strains(d, uv, linear)[0]
    g = _get(shell, shell._k.strains_adjoint(0, uv, c @ shell._turn, _flat(d), linear))
    g.value = np.sum(c * e)
    return g


def d_mass(shell):
    """Derivative of the mass of the shell.

    Parameters
    ----------
    shell : Shell or Structure
        Model.

    Returns
    -------
    ShapeGradient or StructureGradient
        Its value is the mass.
    """
    unit = [(i, "surface", "surface", [1.0, 0.0, 0.0], 0.0, 0.0) for i in range(len(shell.shells))]
    g = _loads(shell, [(i, "weight", w, [1.0, 0.0, 0.0], u, v) if s._varies else (i, k, w, [s.section.mass[0], 0.0, 0.0], u, v) for s, (i, k, w, _, u, v) in zip(shell.shells, unit)], [], np.ones(shell.n), [])
    for i, l in enumerate(unit):
        if shell.shells[i]._varies:
            continue
        (g if shell.shells[i] is shell else g.shells[i]).mass[0] = np.sum(shell._k.load([l], []))
    for m in shell._masses:
        x = _embed(shell, m.curve.patch, float(m.m), np.zeros((shell.shells[m.curve.patch].patch.n, 3)), np.zeros(shell.shells[m.curve.patch].patch.n), own=dict(_rates(m.m)))
        g = g + _like(x, g, shell)
    return g


def _direction(model, p):
    if any(s.section.spatial for s in model.shells) and (isinstance(p, tuple) or any(p in s.patch.names for s in model.shells)):
        raise ValueError("the laminate has a field in space, which changes on a moving surface: the direct form does not contain this, use the adjoint form")
    if isinstance(p, tuple):
        return np.asarray(p[0], float).ravel(), np.zeros(sum(s.patch.n for s in model.shells)) if p[1] is None else np.asarray(p[1], float).ravel()
    for s in model.shells:
        if p in s.section.names or p in s.section.fields or (s._varies and p in s.section._numbers()):
            raise ValueError(f"{p!r} is a parameter of a section: the direct form is for the geometry only, use the adjoint form")
    if not any(p in s.patch.names for s in model.shells):
        raise ValueError(f"unknown parameter {p!r}, the patches have {sorted({k for s in model.shells for k in s.patch.names})}")
    moves = [f"the outline of shell {i}" for i, s in enumerate(model.shells) if s.outline is not None and p in s.patch.names and np.any(s.outline[1][:, s.patch.names.index(p)])]
    moves += ["the points of a joint, a support or a load" for names, D in _joints(model) + [(c[0].names, c[0]._load()) for c in model._curves] if p in names and np.any(D[..., names.index(p)])]
    if moves:
        raise ValueError(f"the parameter {p!r} moves {moves[0]} over the patch: the direct form does not contain this, use the adjoint form")
    if model.shells[0] is not model:
        model._check_parameters([p])
    pick = lambda s, D, k: D[s.patch.names.index(p)].ravel() if p in s.patch.names else np.zeros(k * s.patch.n)
    return np.concatenate([pick(s, s.patch.dP, 3) for s in model.shells]), np.concatenate([pick(s, s.patch.dw, 1) for s in model.shells])


def dK_dp(shell, p, d=None, dd=None):
    """Derivative of the stiffness matrix for one parameter.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    p : str or tuple
        Name of a parameter of the geometry, or a direction ``(dP, dw)`` of all control points and weights, where dw may be None.
    d : array_like, optional
        Displacements of the tangent stiffness. By default zero: the linear stiffness.
    dd : array_like, optional
        Derivative of the displacements with respect to the parameter, zero by default.

    Returns
    -------
    scipy.sparse.csr_matrix
        Symmetric matrix, shape (n, n).

    Raises
    ------
    ValueError
        If the parameter is unknown, or the model has an elastic foundation, which the direct form does not contain.
    """
    _no_contact(shell, "the direct form of the derivatives")
    if shell._bedded:
        raise ValueError("the model has an elastic foundation: the direct form does not contain it, use the adjoint form")
    d = np.zeros(shell.n) if d is None and dd is not None else d
    return shell._csr(shell._k.dmatrix(0, _flat(d), *_direction(shell, p), _flat(dd)))


def dKG_dp(shell, p, d, dd=None, displacements=True):
    """Derivative of the geometric stiffness for one parameter.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    p : str or tuple
        As in :func:`dK_dp`.
    d : array_like
        Prebuckling displacements, shape (n,).
    dd : array_like, optional
        Their derivative with respect to the parameter, zero by default.
    displacements : bool, optional
        As in ``Shell.calc_KG``.

    Returns
    -------
    scipy.sparse.csr_matrix
        Symmetric matrix, shape (n, n).
    """
    return shell._csr(shell._k.dmatrix(1 if displacements else 2, _flat(d), *_direction(shell, p), _flat(dd)))


def dM_dp(shell, p, rotary=None, d=None, dd=None):
    """Derivative of the mass matrix for one parameter.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    p : str or tuple
        As in :func:`dK_dp`.
    rotary : bool, optional
        As in ``Shell.calc_M``.
    d, dd : array_like, optional
        Displacements as in ``Shell.calc_M``, and their derivative with respect to the parameter.

    Returns
    -------
    scipy.sparse.csr_matrix
        Symmetric matrix, shape (n, n).

    Raises
    ------
    ValueError
        If the model has masses at points, which the direct form does not contain.
    """
    if shell._masses:
        raise ValueError("the model has masses at points: the direct form does not contain them, use d_M")
    return shell._csr(shell._k.dmass(shell._inertia(rotary), _flat(d), *_direction(shell, p), _flat(dd)))


def dfint_dp(shell, p, d):
    """Derivative of the internal force for one parameter, at fixed displacements.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    p : str or tuple
        As in :func:`dK_dp`.
    d : array_like
        Displacements, shape (n,).

    Returns
    -------
    numpy.ndarray
        Shape (n,).

    Raises
    ------
    ValueError
        If the model has an elastic foundation, which the direct form does not contain.
    """
    _no_contact(shell, "the direct form of the derivatives")
    if shell._bedded:
        raise ValueError("the model has an elastic foundation: the direct form does not contain it, use the adjoint form")
    return shell._k.dfint(_flat(d), *_direction(shell, p))


def dfext_dp(shell, p, d=None):
    """Derivative of the external force for one parameter, at fixed displacements.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    p : str or tuple
        As in :func:`dK_dp`.
    d : array_like, optional
        Displacements, for loads that follow the shell. Zero by default.

    Returns
    -------
    numpy.ndarray
        Shape (n,).

    Raises
    ------
    ValueError
        If the numbers of a load depend on the parameter, see :class:`structiga.Value`, or a load is given by a function of the place or by its total.
    """
    if any(type(t).__name__ == "_Spread" for t in shell._carried):
        raise ValueError("a load is given by a function of the place or by its total: the direct form does not contain this, use d_fext")
    f = np.array(shell._k.dload(shell._load_list(), _flat(d), *_direction(shell, p)))
    if any(n == p for _, n, *_ in _numbers(shell)):
        raise ValueError(f"the numbers of a load depend on {p!r}: the direct form does not contain this, use d_fext")
    return f + shell._k.dfint(np.zeros(shell.n) if d is None else _flat(d), *_direction(shell, p), True) if shell._heated() else f
