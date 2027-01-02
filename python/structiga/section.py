"""Cross sections of shells: stiffness A, B, D and that of transverse shear, mass, the material direction, and laminates with their stresses."""
import copy

import numpy as np

from ._fixed import Fixed, spelled


def _few(x):
    """The first numbers of a list, for a text of one line."""
    x = list(x)
    return "[" + ", ".join(v if isinstance(v, str) else f"{v:.6g}" if isinstance(v, (float, int, np.number)) else repr(v) for v in x[:6]) + (f", .. {len(x)} in all]" if len(x) > 6 else "]")


_WORDS = dict.fromkeys(("t", "thickness", "th"), "the thickness is h") | dict(density="it is rho", t_name="it is h_name", v="it is nu", poisson="it is nu", theta="it is angle, in degrees", nu="it is nu12", yield_stress="it is limit", strength="it is limit")


class Value(float):
    """Number with its derivatives with respect to named design parameters, for thicknesses, angles, offsets and the constants of materials.

    Parameters
    ----------
    value : float
        The number.
    d : dict, optional
        ``{name: derivative}``, empty by default.

    See Also
    --------
    structiga.cad.value : Makes one from an expression of structCAD.

    Notes
    -----
    Sums, products, quotients and powers of values, with each other and with numbers, have their derivatives. Functions such as ``math.sqrt`` and products with arrays give plain numbers: write ``x**0.5``, and multiply the components one by one.

    Examples
    --------
    >>> import structiga as si
    >>> h = si.Value(0.003, {"skin": 1.0, "foot": 1.0})           # the sum of two thicknesses
    >>> si.isotropic(70e9, 0.3, h).names
    ('skin', 'foot')
    >>> F, b = si.Value(1000.0, {"F": 1}), si.Value(0.5, {"b": 1})
    >>> (F / b).d                                                 # a force per length
    {'F': 2.0, 'b': -4000.0}
    """

    __array_priority__ = -1.0                                   # above the scalars of NumPy, which would drop the derivatives, and below its arrays

    def __new__(cls, value, d=None):
        r = super().__new__(cls, value)
        r.d = {k: float(v) for k, v in (d or {}).items()}
        r._design = {}                                               # values of the parameters of a CAD model for which the number was taken, from cad.value
        return r

    def _with(self, value, a, other=None, b=0.0):
        """The number `value` with the derivatives a self' + b other'."""
        o = getattr(other, "d", {})
        return _taken(Value(value, {n: a * self.d.get(n, 0.0) + b * o.get(n, 0.0) for n in {**self.d, **o}}), self, other)

    def __reduce__(self):
        return Value, (float(self), self.d), {"d": self.d, "_design": self._design}

    def __neg__(self):
        return self._with(-float(self), -1.0)

    def __pos__(self):
        return self

    def __abs__(self):
        return -self if self < 0 else self

    def __add__(self, o):
        return self._with(float(self) + float(o), 1.0, o, 1.0) if isinstance(o, _REAL) else NotImplemented

    def __sub__(self, o):
        return self._with(float(self) - float(o), 1.0, o, -1.0) if isinstance(o, _REAL) else NotImplemented

    def __rsub__(self, o):
        return self._with(float(o) - float(self), -1.0, o, 1.0) if isinstance(o, _REAL) else NotImplemented

    def __mul__(self, o):
        return self._with(float(self) * float(o), float(o), o, float(self)) if isinstance(o, _REAL) else NotImplemented

    def __truediv__(self, o):
        return self._with(float(self) / float(o), 1 / float(o), o, -float(self) / float(o)**2) if isinstance(o, _REAL) else NotImplemented

    def __rtruediv__(self, o):
        return self._with(float(o) / float(self), -float(o) / float(self)**2, o, 1 / float(self)) if isinstance(o, _REAL) else NotImplemented

    def __pow__(self, o, mod=None):
        return _power(self, o) if isinstance(o, _REAL) else NotImplemented

    def __rpow__(self, o, mod=None):
        return _power(o, self) if isinstance(o, _REAL) else NotImplemented

    __radd__, __rmul__ = __add__, __mul__


_REAL = (int, float, np.integer, np.floating)


def _taken(r, *parts):
    """Give the number `r` the parameters for which its parts were taken."""
    for x in parts:
        r._design.update(getattr(x, "_design", {}))
    return r


def _power(x, y):
    """x**y for values and numbers."""
    parts = x, y
    a, b, x, y = _rates(x), _rates(y), float(x), float(y)
    v = x**y
    u, w = y * x**(y - 1) if a and y else 0.0, v * np.log(x) if b and x > 0 else 0.0
    if b and x < 0:
        raise ValueError(f"{x}**{y}: the derivative with respect to the exponent does not exist for a negative number")
    return _taken(Value(v, {n: u * a.get(n, 0.0) + w * b.get(n, 0.0) for n in {**a, **b}}), *parts)


def _varies(x):
    return hasattr(x, "_slope")                                 # a Field


def _rates(x, name=None):
    r = dict(getattr(x, "d", {}))
    if name:
        r[name] = r.get(name, 0.0) + 1.0
    return r


class Section(Fixed):
    r"""Stiffness and mass of a shell per unit of area.

    Parameters
    ----------
    A, B, D : array_like
        Membrane, coupling and bending stiffness, shape (3, 3) (force per length, force, force times length), in the order
        11, 22, 12 with the engineering shear strain. `B` may be None for zero.
    mass : float or tuple of float, optional
        Mass per area, or the three moments of the density over the thickness :math:`I_0, I_1, I_2` (mass per area, per length and mass).
        Zero by default.
    direction : array_like, optional
        Vector whose projection on the surface is the material direction 1. By default the direction of increasing u.
    angle : float, optional
        Further turn of the material direction about the normal (degrees), 0 by default.
    shear : array_like, optional
        Transverse shear stiffness, shape (2, 2) (force per length), in the order 13, 23, with the shear correction. Needed for ``theory="shear"`` only.
    heat : array_like, optional
        Resultants :math:`N_T, M_T` of the section with all strains held, for a uniform change of the temperature by one degree (first column) and for a temperature that grows by one
        degree per unit of length along the normal (second column), shape (6, 2). Needed for ``Shell.add_temperature`` only.

    Raises
    ------
    ValueError
        If a matrix is not symmetric, the stiffness is not positive definite, or a mass is negative.

    See Also
    --------
    isotropic : Plates and shells of one isotropic material.
    Laminate : Sections of several plies, with transverse shear stiffness and stresses.
    Shell : Model that uses the section.

    Notes
    -----
    The resultants follow from the strains of the mid-surface and the curvatures,

    .. math::

        \begin{Bmatrix} N \\ M \end{Bmatrix} = \begin{bmatrix} A & B \\ B & D \end{bmatrix} \begin{Bmatrix} \varepsilon \\ \kappa \end{Bmatrix},
        \qquad Q = H \gamma, \qquad \varepsilon(z) = \varepsilon + z \kappa,

    with :math:`z` along the normal :math:`X_{,u} \times X_{,v}`. Constant :math:`A, B, D` between the Green strains and the second Piola-Kirchhoff
    resultants (St. Venant-Kirchhoff) hold for small strains with rotations of any size. Matrices of classical laminate theory can be used as they are, if
    the plies are counted along the same normal.
    """

    def __repr__(self):
        return f"Section(A11 = {self.A[0, 0]:.6g}, D11 = {self.D[0, 0]:.6g}, mass {np.ravel(self.mass)[0]:.6g})"

    _FIXED = dict.fromkeys(("C", "mass", "shear", "heat", "direction", "angle"), "Make a new section, and the shell with it.")

    def __init__(self, A, B, D, mass=0.0, direction=None, angle=0.0, shear=None, heat=None):
        A, D = np.array(A, float), np.array(D, float)
        B = np.zeros((3, 3)) if B is None else np.array(B, float)
        for n, M in zip("ABD", (A, B, D)):
            if M.shape != (3, 3) or not np.all(np.isfinite(M)):
                raise ValueError(f"{n} must be a finite 3 x 3 matrix, got the shape {M.shape}")
            if np.abs(M - M.T).max() > 1e-9 * max(np.abs(M).max(), 1e-300):
                raise ValueError(f"{n} is not symmetric:\n{M}")
        self.C = np.block([[A, B], [B, D]])
        s = 1 / np.sqrt(np.abs(np.diag(self.C)) + 1e-300)
        e = np.linalg.eigvalsh(self.C * s[:, None] * s)[0]
        if not e > 1e-12:
            raise ValueError(f"[A B; B D] is not positive definite (smallest scaled eigenvalue {e:.3g})")
        self.shear = None if shear is None else np.array(shear, float)
        if shear is not None:
            H = self.shear
            if H.shape != (2, 2) or not np.all(np.isfinite(H)) or abs(H[0, 1] - H[1, 0]) > 1e-9 * np.abs(H).max() or not np.linalg.eigvalsh(H)[0] > 0:
                raise ValueError(f"the transverse shear stiffness must be a symmetric positive definite 2 x 2 matrix, got {self.shear.tolist()}")
        self.heat = None if heat is None else np.array(heat, float)
        if heat is not None and (self.heat.shape != (6, 2) or not np.all(np.isfinite(self.heat))):
            raise ValueError(f"the resultants of the temperature must be a finite 6 x 2 matrix, got the shape {self.heat.shape}")
        self.mass = np.array([mass, 0.0, 0.0] if np.ndim(mass) == 0 else mass, float)
        if self.mass.shape != (3,) or self.mass[0] < 0 or self.mass[2] < 0:
            raise ValueError(f"mass {mass}: a value or (I0, I1, I2) with I0, I2 >= 0 is needed")
        self.direction = None if direction is None else np.array(direction, float).reshape(3)
        if self.direction is not None and not np.linalg.norm(self.direction) > 0:
            raise ValueError("the material direction is zero")
        self.angle = float(angle)
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        t = np.array([[c * c, s * s, c * s], [s * s, c * c, -c * s], [-2 * c * s, 2 * c * s, c * c - s * s]])
        self.turn = np.block([[t, np.zeros((3, 3))], [np.zeros((3, 3)), t]])    # strains in the axes of the kernel -> material axes
        self.turn_shear = np.array([[c, s], [-s, c]])
        self.names, self.dC, self.dmass, self.dshear = (), np.zeros((0, 6, 6)), np.zeros((0, 3)), np.zeros((0, 2, 2))
        self.dheat = np.zeros((0, 6, 2))
        self._fix()

    @property
    def A(self):
        """Membrane stiffness.

        Returns
        -------
        numpy.ndarray
            Shape (3, 3) (force per length), in the material axes of the section.
        """
        return self.C[:3, :3]

    @property
    def B(self):
        """Coupling of membrane forces and curvatures.

        Returns
        -------
        numpy.ndarray
            Shape (3, 3) (force), in the material axes of the section.
        """
        return self.C[:3, 3:]

    @property
    def D(self):
        """Bending stiffness.

        Returns
        -------
        numpy.ndarray
            Shape (3, 3) (force times length), in the material axes of the section.
        """
        return self.C[3:, 3:]

    @property
    def _heavy(self):
        return self.mass[0] > 0

    fields, spatial = {}, False                                 # only a VaryingLaminate has fields

    def vary(self, name, dA=None, dB=None, dD=None, dmass=0.0, dshear=None, dheat=None):
        """Declare a design parameter of the section, such as a thickness or a ply angle.

        Parameters
        ----------
        name : str
            Name of the parameter. Parameters of patches and of other sections with the same name count as the same parameter.
        dA, dB, dD : array_like, optional
            Derivatives of the stiffness matrices with respect to it, shape (3, 3). Zero by default.
        dmass : float or tuple of float, optional
            Derivative of the mass per area, or of the three moments. Zero by default.
        dshear : array_like, optional
            Derivative of the transverse shear stiffness, shape (2, 2). Zero by default.
        dheat : array_like, optional
            Derivative of the resultants of the temperature, shape (6, 2). Zero by default.

        Returns
        -------
        Section
            The section itself.

        Raises
        ------
        ValueError
            If the name is taken or a matrix is not symmetric.
        """
        A, B, D = (np.zeros((3, 3)) if M is None else np.array(M, float).reshape(3, 3) for M in (dA, dB, dD))
        if name in self.names:
            raise ValueError(f"the section has a parameter {name!r} already")
        for n, M in zip(("dA", "dB", "dD"), (A, B, D)):
            if np.abs(M - M.T).max() > 1e-9 * max(np.abs(M).max(), 1e-300):
                raise ValueError(f"{n} is not symmetric:\n{M}")
        self.names += (name,)
        self.dC = np.concatenate([self.dC, np.block([[A, B], [B, D]])[None]])
        self.dmass = np.concatenate([self.dmass, np.array([dmass, 0.0, 0.0] if np.ndim(dmass) == 0 else dmass, float).reshape(1, 3)])
        self.dshear = np.concatenate([self.dshear, np.zeros((1, 2, 2)) if dshear is None else np.array(dshear, float).reshape(1, 2, 2)])
        self.dheat = np.concatenate([self.dheat, np.zeros((1, 6, 2)) if dheat is None else np.array(dheat, float).reshape(1, 6, 2)])
        return self


class Ply(Fixed):
    """Layer of a laminate: an orthotropic material with a thickness and a direction.

    Parameters
    ----------
    h : float, Value or Field
        Thickness (length). A :class:`structiga.fields.Field` changes over the shell.
    E1, E2 : float or Value
        Young's moduli along and across the fibres (force per area). These and the other constants of the material can be a :class:`Value`: gradients then contain the derivatives with respect to its parameters.
    nu12 : float or Value
        Poisson's ratio, the contraction along 2 for a stress along 1.
    G12, G13, G23 : float or Value
        Shear moduli in the plane and across the thickness.
    angle : float, Value or Field, optional
        Angle from the material direction of the section to the fibres (degrees), counterclockwise about the normal. 0 by default.
    rho : float or Value, optional
        Density (mass per volume), 0 by default.
    h_name, angle_name : str, optional
        Names of the thickness and of the angle as design parameters. Plies with the same name change together. Derivatives with respect to angles are per degree.
    alpha1, alpha2 : float or Value, optional
        Thermal expansion along and across the fibres (per degree), 0 by default.
    strengths : dict, optional
        Strengths of the material, which the criteria of :mod:`structiga.strength` use if they are not given others: ``Xt, Xc, Yt, Yc, S12, S13, S23``; or ``limit`` for the allowed equivalent stress of an isotropic material.

    Raises
    ------
    ValueError
        If the thickness or a modulus is not positive, or the material is not stable.

    See Also
    --------
    Laminate
    """

    def __repr__(self):
        return f"Ply(h = {self.h}, angle = {self.angle}, E1 = {self.E1:.6g}, E2 = {self.E2:.6g})"

    _FIXED = dict.fromkeys(("h", "angle", "E1", "E2", "nu12", "G12", "G13", "G23", "rho", "alpha1", "alpha2"), "Make a new Ply, and the laminate with it.")

    @spelled(**_WORDS)
    def __init__(self, h, E1, E2, nu12, G12, G13, G23, angle=0.0, rho=0.0, h_name=None, angle_name=None, alpha1=0.0, alpha2=0.0, strengths=None):
        self.strengths = None if strengths is None else dict(strengths)
        self._made = {n: v for x in (h, E1, E2, nu12, G12, G13, G23, angle, rho, alpha1, alpha2) for n, v in getattr(x, "_design", {}).items()}     # design for which the numbers were taken
        self.alpha1, self.alpha2 = float(alpha1), float(alpha2)
        self.E1, self.E2, self.nu12, self.G12, self.G13, self.G23 = (float(x) for x in (E1, E2, nu12, G12, G13, G23))
        self.h, self.angle = (x if _varies(x) else float(x) for x in (h, angle))
        self._material = {n: x.d for n, x in dict(E1=E1, E2=E2, nu12=nu12, G12=G12, G13=G13, G23=G23, rho=rho, alpha1=alpha1, alpha2=alpha2).items() if getattr(x, "d", None)}
        self.rho, self.h_name, self.angle_name = float(rho), h_name, angle_name
        for what, x, name in ("thickness", h, h_name), ("angle", angle, angle_name):
            if _varies(x) and name:
                raise ValueError(f"the {what} of the ply is a field, which has its own name: {name!r} has no meaning")
        self._dh, self._dangle = _rates(h, h_name), _rates(angle, angle_name)
        if not min(1.0 if _varies(h) else self.h, self.E1, self.E2, self.G12, self.G13, self.G23) > 0 or self.rho < 0:
            raise ValueError(f"ply with h = {h}, E1 = {E1}, E2 = {E2}, G12 = {G12}, G13 = {G13}, G23 = {G23}, rho = {rho}: the thickness and the moduli must be positive")
        if not self.nu12**2 < self.E1 / self.E2:
            raise ValueError(f"ply with nu12 = {nu12}, E1 = {E1}, E2 = {E2}: nu12^2 must be below E1 / E2")
        self._fix()

    def _toward(self, name, step):
        """The ply with the constants of its material moved by a complex step of the parameter `name`; itself if they do not depend on it."""
        if not any(name in d for d in self._material.values()):
            return self
        p = self._loose()
        for n, d in self._material.items():
            setattr(p, n, getattr(self, n) + step * d.get(name, 0.0))
        return p

    def _Q(self):
        m = 1 - self.nu12**2 * self.E2 / self.E1
        return np.array([[self.E1, self.nu12 * self.E2, 0], [self.nu12 * self.E2, self.E2, 0], [0, 0, self.G12 * m]]) / m


class Laminate(Section):
    r"""Section of perfectly bonded plies, with transverse shear stiffness from the equilibrium of the plies and recovery of all stresses.

    Parameters
    ----------
    plies : sequence of Ply
        The plies from the bottom to the top, that is along the normal :math:`X_{,u} \times X_{,v}`. A sandwich has a thick soft ply as its core. The reference
        surface lies in the middle of the total thickness, unless there is an offset.
    direction, angle : optional
        Material direction 1 of the section, as in :class:`Section`. 0 by default.
    offset : float, Value or Field, optional
        Distance from the reference surface to the middle of the total thickness, along the normal; 0 by default. With half the thickness, the plies lie on the surface.

    Attributes
    ----------
    plies : list of Ply
        The plies.
    z : numpy.ndarray
        Heights of the interfaces, from the bottom to the top.

    Raises
    ------
    ValueError
        If there is no ply.

    See Also
    --------
    Section : Sections given by their matrices.
    structiga.measures : Stresses and failure indices with gradients.
    structiga.varying.VaryingLaminate : What this becomes if the angle or thickness of a ply, or the offset, is a field.

    Notes
    -----
    :math:`A, B, D` are those of classical laminate theory. The transverse shear stresses follow from the equilibrium of the plies,
    :math:`\tau_{\alpha 3} = -\int \sigma_{\alpha\beta,\beta}\, dz`, where two states of cylindrical bending with :math:`M_{11,1} = Q_{13}` and :math:`M_{22,2} = Q_{23}`
    and constant membrane forces are taken [1]_. This gives :math:`\tau(z) = f(z)\, Q`, a continuous function that is zero on both faces and quadratic in each
    ply. The stiffness makes the shear energies equal,

    .. math::

        H^{-1} = \int f^T G^{-1} f\, dz .

    For one homogeneous ply this is :math:`\frac56 G h`. For a sandwich it is close to the core alone, where a factor of 5/6 for all plies would be wrong by orders
    of magnitude. Derivatives with respect to thicknesses and angles are found by complex steps through the same formulas and are exact to rounding.

    The recovered stresses are those of these two states: under loads that bend the plate in both directions the smaller of the two shear stresses can be off by a quarter, also in thin plates.
    ``Shell.interlaminar`` integrates the equilibrium with the computed strains instead.

    An offset e acts as a rigid arm between the surface and the laminate: the strain at the distance z from the surface is :math:`\varepsilon + z \kappa` for any rotation, so
    :math:`B = B_0 + e A` and :math:`D = D_0 + 2 e B_0 + e^2 A`.

    The strain is linear over the thickness of all plies together. If the core is very soft and the faces are thick (thickness ratio of the panel below 10), each layer bends on its
    own, and in-plane stresses at the inner interfaces are not captured. The normal stress :math:`\sigma_{33}` is not computed.

    References
    ----------
    .. [1] R. Rolfes and K. Rohwer, "Improved transverse shear stresses in composite finite elements based on first order shear deformation theory",
       *International Journal for Numerical Methods in Engineering* 40 (1997) 51-60. doi:10.1002/(SICI)1097-0207(19970115)40:1<51::AID-NME49>3.0.CO;2-3

    Examples
    --------
    >>> import structiga as si
    >>> face = dict(E1=70e9, E2=70e9, nu12=0.3, G12=27e9, G13=27e9, G23=27e9)
    >>> core = dict(E1=1e6, E2=1e6, nu12=0.3, G12=20e6, G13=20e6, G23=20e6)
    >>> s = si.Laminate([si.Ply(0.001, **face), si.Ply(0.02, **core), si.Ply(0.001, **face)])
    >>> print(round(s.shear[0, 0] / (20e6 * 0.02), 2))       # (h_core + h_face)^2 / h_core^2
    1.1
    """

    def __repr__(self):
        return f"{type(self).__name__}({len(self.plies)} {'ply' if len(self.plies) == 1 else 'plies'}, thicknesses {_few(p.h for p in self.plies)}, angles {_few(p.angle for p in self.plies)})"

    def __new__(cls, plies=(), direction=None, angle=0.0, offset=0.0):
        plies = list(plies) if isinstance(plies, (list, tuple)) else []
        if cls is Laminate and any(_varies(x) for p in plies if isinstance(p, Ply) for x in (p.h, p.angle)) or _varies(offset):
            from .varying import VaryingLaminate
            cls = VaryingLaminate
        return super().__new__(cls)

    def __init__(self, plies, direction=None, angle=0.0, offset=0.0):
        self.plies = list(plies)
        if not self.plies or not all(isinstance(p, Ply) for p in self.plies):
            raise ValueError("a laminate needs a list of Ply")
        if any(_varies(x) for p in self.plies for x in (p.h, p.angle)):
            raise ValueError("plies with fields: give the plies as a list")
        self._made = {n: v for x in (*(p._made for p in self.plies), getattr(offset, "_design", {})) for n, v in x.items()}
        self._base = np.array([p.h for p in self.plies]), np.array([p.angle for p in self.plies])
        self.offset = float(offset)
        r = self._r = self._compute(*self._base, self.offset)
        super().__init__(r["C"][:3, :3], r["C"][:3, 3:], r["C"][3:, 3:], r["I"], direction, angle, r["H"], r["E"])
        self.z, self._d = r["z"], []
        for n in dict.fromkeys(n for p in self.plies + [None] for x in ((p._dh, p._dangle, *p._material.values()) if p else (_rates(offset),)) for n in x):
            step = [np.array([1e-30j * x.get(n, 0.0) for x in y]) for y in ([p._dh for p in self.plies], [p._dangle for p in self.plies])]
            d = self._compute(self._base[0] + step[0], self._base[1] + step[1], self.offset + 1e-30j * _rates(offset).get(n, 0.0), [p._toward(n, 1e-30j) for p in self.plies])
            d = {k: np.imag(v) / 1e-30 for k, v in d.items()}
            self._d.append(d)
            self.vary(n, d["C"][:3, :3], d["C"][:3, 3:], d["C"][3:, 3:], d["I"], d["H"], d["E"])

    def _compute(self, h, angle, offset, plies=None):
        """Everything that depends on thicknesses, angles and the material, in arrays that may be complex."""
        return {k: v[0] for k, v in _laminate(plies or self.plies, h[None], angle[None], np.array([offset])).items()}

    def stresses(self, strains, temperature=(0.0, 0.0)):
        """Stresses in the axes of the plies.

        Parameters
        ----------
        strains : array_like
            Strains and curvatures in the material axes of the section, shape (m, 6), or with the transverse shear strains (m, 8), as from ``Shell.strains``.
        temperature : tuple of float, optional
            Change of the temperature at the reference surface, and its slope along the normal. Zero by default.

        Returns
        -------
        numpy.ndarray
            Shape (m, number of plies, 3, 5): at the bottom, the middle and the top of every ply the stresses 11, 22, 12, 13, 23. Without transverse shear strains the last two are
            not a number.
        """
        e = np.atleast_2d(np.asarray(strains, float))
        r = np.einsum("ktij,mj->mkti", self._r["X"][..., :e.shape[1]], e)
        r[..., :3] -= self._r["Y"] @ np.asarray(temperature, float)
        if e.shape[1] == 6:
            r[..., 3:] = np.nan
        return r


def _turned(a, d=False):
    """Matrices that turn strains from the axes of the section to those of a ply, for angles in degrees of any shape, or their derivatives."""
    a = a * (np.pi / 180)
    c, s = np.cos(a), np.sin(a)
    if d:
        k = np.pi / 180
        cc, ss, cs = -2 * c * s * k, 2 * c * s * k, (c * c - s * s) * k
        T = np.array([[cc, ss, cs], [ss, cc, -cs], [-2 * cs, 2 * cs, cc - ss]])
    else:
        T = np.array([[c * c, s * s, c * s], [s * s, c * c, -c * s], [-2 * c * s, 2 * c * s, c * c - s * s]])
    return np.moveaxis(T, (0, 1), (-2, -1))


def _laminate(plies, h, angle, offset, shear=True, stresses=True):
    """Laminates at m points, everything that depends on thicknesses h and angles, shape (m, n), and offsets, shape (m,), in arrays that may be complex. shear: with the transverse shear, stresses: and with the stresses
    of unit strains."""
    m, n = h.shape
    z = np.concatenate([np.zeros((m, 1)), np.cumsum(h, 1)], 1) - np.sum(h, 1)[:, None] / 2 + offset[:, None]
    T = _turned(angle)                                          # strains: axes of the section -> ply
    S = np.array([p._Q() for p in plies]) @ T                   # stresses in the ply axes
    Q = np.swapaxes(T, -1, -2) @ S
    powers = [(z[:, 1:]**k - z[:, :-1]**k) / k for k in (1, 2, 3)]
    t = [np.einsum("mk,mkij->mij", p, Q) for p in powers]
    C = np.concatenate([np.concatenate([t[0], t[1]], 2), np.concatenate([t[1], t[2]], 2)], 1)
    free = np.array([p._Q() @ (p.alpha1, p.alpha2, 0) for p in plies])      # stresses in the ply axes per degree with the strains held
    t = np.einsum("mkji,kj->mki", T, free)
    t = [np.einsum("mk,mki->mi", p, t) for p in powers]
    E = np.stack([np.concatenate([t[0], t[1]], 1), np.concatenate([t[1], t[2]], 1)], 2)
    rho = np.array([p.rho for p in plies])
    I = np.stack([p @ rho for p in powers], 1)
    r = dict(z=z, C=(C + np.swapaxes(C, 1, 2)) / 2, I=I, Q=Q, E=E)
    if not shear:
        return r
    a = angle * (np.pi / 180)
    c, s = np.cos(a), np.sin(a)
    R = np.moveaxis(np.array([[c, s], [-s, c]]), (0, 1), (-2, -1))
    Gi = np.swapaxes(R, -1, -2) @ (np.array([[1 / p.G13, 1 / p.G23] for p in plies])[:, :, None] * R)
    # tau(z) = f0 + f1 (z - z_k) + f2 (z^2 - z_k^2) / 2 per unit of Q in the ply k
    Ci = np.linalg.inv(C)
    e = Ci[:, None, :, 3:5]                                     # derivatives of the strains along 1 for M11,1 = 1 and along 2 for M22,2 = 1
    f1, f2 = (-np.stack([(Q[:, :, [0, 2]] @ e[:, :, k:k + 3, :1])[..., 0], (Q[:, :, [2, 1]] @ e[:, :, k:k + 3, 1:])[..., 0]], 3) for k in (0, 3))
    lo, hi = z[:, :-1], z[:, 1:]
    step = f1 * (hi - lo)[..., None, None] + f2 * (hi**2 - lo**2)[..., None, None] / 2
    f0 = np.concatenate([np.zeros((m, 1, 2, 2)), np.cumsum(step, 1)[:, :-1]], 1)
    at = lambda y: f0 + f1 * (y - lo)[..., None, None] + f2 * (y**2 - lo**2)[..., None, None] / 2
    Hi = np.zeros((m, 2, 2), z.dtype)
    for x, w in zip(*np.polynomial.legendre.leggauss(3)):       # exact for the fourth degree
        f = at(lo + (hi - lo) * (1 + x) / 2)
        Hi = Hi + np.sum((w / 2 * (hi - lo))[..., None, None] * (np.swapaxes(f, -1, -2) @ Gi @ f), 1)
    H = np.linalg.inv(Hi)
    r.update(H=(H + np.swapaxes(H, 1, 2)) / 2, R=R, Gi=Gi, Ci=Ci, f0=f0, f1=f1, f2=f2)
    if not stresses:
        return r
    # stresses in the ply axes at the bottom, the middle and the top of every ply, for the strains (6) and the transverse shear strains (2)
    X, Y = [], []
    for t in (0.0, 0.5, 1.0):
        y = lo + (hi - lo) * t
        x = np.zeros((m, n, 5, 8), z.dtype)
        x[..., :3, :3], x[..., :3, 3:6], x[..., 3:, 6:] = S, S * y[..., None, None], R @ at(y) @ H[:, None]
        X.append(x)
        Y.append(np.stack([np.broadcast_to(free, (m, n, 3)), free * y[..., None]], -1))
    r.update(X=np.stack(X, 2), Y=np.stack(Y, 2))
    return r


@spelled(**_WORDS)
def isotropic(E, nu, h, rho=0.0, h_name=None, offset=0.0, alpha=0.0, limit=None, direction=None):
    r"""Section of one isotropic material in plane stress.

    Parameters
    ----------
    E : float or Value
        Young's modulus (force per area). It, `nu`, `rho` and `alpha` can be a :class:`Value`: gradients then contain the derivatives with respect to its parameters.
    nu : float or Value
        Poisson's ratio.
    h : float, Value or Field
        Thickness (length).
    rho : float or Value, optional
        Density (mass per volume), 0 by default.
    h_name : str, optional
        Name of the thickness as a design parameter: gradients then contain the derivative with respect to it.
    offset : float or Value, optional
        Distance from the reference surface to the middle of the thickness, as in :class:`Laminate`; 0 by default.
    alpha : float or Value, optional
        Thermal expansion (per degree), 0 by default.
    limit : float, optional
        Allowed equivalent stress of von Mises, for the criteria of :mod:`structiga.strength`.
    direction : array_like, optional
        Direction 1 of the strains, resultants and stresses, as in :class:`Section`. By default that of increasing u, which in shapes from CAD can be any.

    Returns
    -------
    Laminate
        Laminate of one ply with :math:`A = h\,Q`, :math:`B = 0`, :math:`D = h^3 Q / 12`, the transverse shear stiffness :math:`\frac56 G h` and the mass
        :math:`(\rho h, 0, \rho h^3 / 12)`.

    Raises
    ------
    ValueError
        If `E` or `h` is not positive, `nu` is outside (-1, 0.5], or the limit is not positive.
    """
    if limit is not None and not limit > 0:
        raise ValueError(f"limit {limit} of the equivalent stress: it must be positive")
    if not (E > 0 and (_varies(h) or h > 0) and -1 < nu <= 0.5):
        raise ValueError(f"E = {E}, nu = {nu}, h = {h}: E and h must be positive and nu in (-1, 0.5]")
    dE, dnu = _rates(E), _rates(nu)
    G = Value(E / 2 / (1 + nu), {n: dE.get(n, 0.0) / 2 / (1 + nu) - dnu.get(n, 0.0) * E / 2 / (1 + nu)**2 for n in {**dE, **dnu}})
    return Laminate([Ply(h, E, E, nu, G, G, G, rho=rho, h_name=h_name, alpha1=alpha, alpha2=alpha, strengths=None if limit is None else dict(limit=limit))], direction, offset=offset)
