"""Kirchhoff-Love shell on one patch: matrices, loads, supports, analyses and results at points."""
import numpy as np
import scipy.sparse as sp

from . import _core
from .model import Model, _flat
from .patch import EDGES


def _edge(name):
    if name not in EDGES:
        raise ValueError(f"unknown edge {name!r}, use one of {EDGES}")
    return name


class Shell(Model):
    r"""Kirchhoff-Love shell in total Lagrangian form on one patch, with three displacements per control point.

    Parameters
    ----------
    patch : Patch
        Mid-surface, of degree 2 or more and with continuous tangents in both directions.
    section : Section
        Stiffness, mass and material direction.
    quadrature : tuple of int, optional
        Gauss points per element along u and v. By default the degrees plus one.

    Raises
    ------
    ValueError
        If the degree or the continuity of the patch is too low, the surface has no normal at a point, or the material direction is normal to the surface.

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

    gives the internal force as its gradient and the tangent as its complete second derivative. Transverse shear strains are neglected: the
    shell must be thin. Displacements are ordered ``3 * i + k`` for the control point ``i`` and the direction ``k``.

    References
    ----------
    .. [1] J. Kiendl, K.-U. Bletzinger, J. Linhard and R. Wuchner, "Isogeometric shell analysis with Kirchhoff-Love elements",
       *Computer Methods in Applied Mechanics and Engineering* 198 (2009) 3902-3914. doi:10.1016/j.cma.2009.08.013

    Examples
    --------
    >>> import structiga as si
    >>> plate = si.Patch(1, 1, [0, 0, 1, 1], [0, 0, 1, 1], [[[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0]]])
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

    def __init__(self, patch, section, quadrature=None):
        for n, p, U in (("u", patch.p, patch.U), ("v", patch.q, patch.V)):
            if p < 2:
                raise ValueError(f"degree {p} in {n}: the shell needs at least 2, use Patch.refine")
            x, m = np.unique(U[p + 1:-p - 1], return_counts=True)
            if len(m) and m.max() > p - 1:
                raise ValueError(f"the surface may have a kink at {n} = {x[m.argmax()]} (knot of multiplicity {m.max()} with degree {p}): split the patch there")
        self.patch, self.section, self.quadrature = patch, section, quadrature or (patch.p + 1, patch.q + 1)
        if min(self.quadrature) < 2:
            raise ValueError(f"quadrature {self.quadrature}: at least 2 points in each direction")
        self._k = _core.Model()
        self._into(self._k)
        m = section.direction
        if m is not None:
            g = np.stack(np.meshgrid(*patch.greville(), indexing="ij"), -1).reshape(-1, 2)
            R, P = patch.functions(g), patch.P.reshape(-1, 3)
            N = np.cross(R[1] @ P, R[2] @ P)
            s = np.linalg.norm(np.cross(N, m), axis=1) / np.linalg.norm(N, axis=1).clip(1e-300) / np.linalg.norm(m)
            if s.min() < 1e-3:
                raise ValueError(f"the material direction {m} is normal to the surface at (u, v) = {tuple(g[s.argmin()])}")
        self._k.material(0, *self._material())
        self._start([self])
        self._loads = []

    def _into(self, kernel):
        """Add the patch to a kernel."""
        P = self.patch
        return kernel.add(P.p, P.q, P.U, P.V, P.w.ravel(), P.P.ravel(), *self.quadrature)

    def _material(self):
        s, m = self.section, self.section.direction
        return (s.turn.T @ s.C @ s.turn).ravel(), [] if m is None else m / np.linalg.norm(m)

    # -- loads
    def _add(self, kind, where, par, uv=(0.0, 0.0)):
        par = np.asarray(par, float).ravel()
        if not np.all(np.isfinite(par)):
            raise ValueError(f"load {par} is not finite")
        self._loads.append((kind, where, np.r_[par, 0, 0][:3], float(uv[0]), float(uv[1])))

    def add_point_force(self, uv, F):
        """Force of constant direction at a point.

        Parameters
        ----------
        uv : tuple of float
            Parameters of the point.
        F : array_like
            Force, shape (3,).

        Raises
        ------
        ValueError
            If the point is outside the patch.
        """
        self.patch.functions(uv)
        self._add("point", "point", np.reshape(F, 3), uv)

    def add_edge_force(self, edge, f):
        """Force of constant direction along an edge.

        Parameters
        ----------
        edge : str
            ``"u0"``, ``"u1"``, ``"v0"`` or ``"v1"``.
        f : array_like
            Force per reference length, shape (3,).
        """
        self._add("edge", _edge(edge), np.reshape(f, 3))

    def add_edge_moment(self, edge, m):
        r"""Moment about an edge that turns with the shell.

        Parameters
        ----------
        edge : str
            ``"u0"``, ``"u1"``, ``"v0"`` or ``"v1"``.
        m : float
            Moment per reference length, right-handed about the direction of the increasing parameter along the edge.

        Notes
        -----
        The virtual work per reference length is :math:`m\, \delta a_3 \cdot (t \times a_3)` with the unit tangent :math:`t` of the deformed edge. The force
        depends on the displacements and brings a load stiffness, which is not symmetric in general.
        """
        self._add("moment", _edge(edge), m)

    def add_surface_force(self, f):
        """Force of constant direction on the whole surface.

        Parameters
        ----------
        f : array_like
            Force per reference area, shape (3,).
        """
        self._add("surface", "surface", np.reshape(f, 3))

    def add_gravity(self, g):
        """Weight.

        Parameters
        ----------
        g : array_like
            Acceleration, shape (3,), multiplied by the mass per area of the section.

        Raises
        ------
        ValueError
            If the section has no mass.
        """
        if not self.section.mass[0] > 0:
            raise ValueError("the section has no mass per area")
        self._add("gravity", "surface", np.reshape(np.asarray(g, float), 3))

    def add_pressure(self, p, follower=False):
        r"""Pressure, positive along the normal :math:`X_{,u} \times X_{,v}`.

        Parameters
        ----------
        p : float
            Pressure.
        follower : bool, optional
            If True, the pressure acts on the deformed surface, along its normal. By default on the reference surface.
        """
        self._add("follower" if follower else "pressure", "surface", p)

    def add_load_vector(self, f):
        """Constant forces at the control points.

        Parameters
        ----------
        f : array_like
            Shape (n,).
        """
        self._vector = self._vector + np.reshape(np.asarray(f, float), self.n)

    # -- supports
    def fix(self, where, directions="xyz", value=0.0):
        """Fix or prescribe displacements of control points.

        Parameters
        ----------
        where : str, int or array_like
            Name of an edge, or numbers of control points.
        directions : str, optional
            Any of the letters x, y, z; all by default.
        value : float, optional
            Displacement, reached at the load factor 1. Zero by default.

        Raises
        ------
        ValueError
            If a direction, an edge or a control point does not exist.
        """
        pts = self.patch.edge(where) if isinstance(where, str) else np.atleast_1d(where)
        if set(directions) - set("xyz") or not directions:
            raise ValueError(f"directions {directions!r}: use the letters x, y, z")
        if pts.min() < 0 or pts.max() >= self.patch.n:
            raise ValueError(f"control points {pts.min()} to {pts.max()}: the patch has 0 to {self.patch.n - 1}")
        dofs = (3 * pts[:, None] + ["xyz".index(c) for c in directions]).ravel()
        self.constrain(sp.csr_matrix((np.ones(len(dofs)), (np.arange(len(dofs)), dofs)), shape=(len(dofs), self.n)), np.full(len(dofs), float(value)))

    def clamp(self, edge, method="row"):
        r"""Fix an edge and its tangent plane.

        Parameters
        ----------
        edge : str
            ``"u0"``, ``"u1"``, ``"v0"`` or ``"v1"``.
        method : str, optional
            ``"row"``, the default: fix the edge and the next row of control points. ``"exact"``: fix the edge and only the motion of the
            next row that turns the tangent plane.

        Raises
        ------
        ValueError
            If `method` is unknown.

        Notes
        -----
        On a fixed edge, the derivative across the edge depends only on the second row of control points. Fixing that row also suppresses the strain
        across the edge on the edge itself, an error that vanishes with the size of the elements. The exact condition is :math:`a_1 \cdot A_3 = 0` along
        the edge, with :math:`a_1` across the edge, imposed at the Greville points; it is linear also for large displacements of the rest. Its
        coefficients depend on the geometry, so gradients are refused with it.
        """
        self.fix(edge)
        row = self.patch.edge(edge, 1)
        if method == "row":
            self.fix(row)
        elif method == "exact":
            P = self.patch
            g = P.greville()
            uv = np.array([(P.U[0 if edge == "u0" else -1], v) for v in g[1]] if edge[0] == "u" else [(u, P.V[0 if edge == "v0" else -1]) for u in g[0]])
            R, X = P.functions(uv), P.P.reshape(-1, 3)
            N = np.cross(R[1] @ X, R[2] @ X)
            N /= np.linalg.norm(N, axis=1)[:, None]
            c = R[1 if edge[0] == "u" else 2][:, row]
            C = sp.lil_matrix((len(uv), self.n))
            for k in range(3):
                C[:, 3 * row + k] = sp.diags(N[:, k]) @ c
            C = sp.csr_matrix(C)
            self.constrain(sp.diags(1 / np.abs(C).max(axis=1).toarray().ravel()) @ C)
            self._supports.append(f"clamp({edge!r}, 'exact')")
        else:
            raise ValueError(f"method {method!r}: use 'row' or 'exact'")

    def symmetry(self, edge):
        """Make an edge lie on a plane of symmetry.

        Parameters
        ----------
        edge : str
            ``"u0"``, ``"u1"``, ``"v0"`` or ``"v1"``: a plane edge that the surface meets at a right angle.

        Raises
        ------
        ValueError
            If the control points near the edge do not suit a plane of symmetry.

        Notes
        -----
        The edge stays in its plane, and the second row of control points moves with the first one within the plane. Then the tangent across the
        edge stays normal to the plane for displacements of any size. This is exact if the second row lies across the plane from the first one and the weights
        of the two rows are proportional, as in arcs that start at the plane and in all patches refined from them.
        """
        a, b = self.patch.edge(edge), self.patch.edge(edge, 1)
        X, w = self.patch.P.reshape(-1, 3), self.patch.w.ravel()
        t = X[b] - X[a]
        n = t.sum(0) / np.linalg.norm(t.sum(0))
        L = np.linalg.norm(t, axis=1).max()
        if np.linalg.norm(t - (t @ n)[:, None] * n, axis=1).max() > 1e-7 * L or np.ptp(X[a] @ n) > 1e-7 * np.ptp(X, 0).max() or np.ptp(w[b] / w[a]) > 1e-7:
            raise ValueError(f"the surface does not meet a plane of symmetry at a right angle at the edge {edge}, or the first two rows of weights are not proportional")
        i, m = np.arange(len(a)), len(a)
        C = [sp.csr_matrix((np.tile(n, m), (np.repeat(i, 3), (3 * a[:, None] + np.arange(3)).ravel())), shape=(m, self.n))]
        for s in np.linalg.svd(n[None])[2][1:]:
            C.append(sp.csr_matrix((np.r_[np.tile(s, m), np.tile(-s, m)], (np.tile(np.repeat(i, 3), 2), np.r_[(3 * a[:, None] + np.arange(3)).ravel(), (3 * b[:, None] + np.arange(3)).ravel()])), shape=(m, self.n)))
        C = sp.vstack(C).tocsr()
        C.data[np.abs(C.data) < 1e-12] = 0
        self.constrain(C)

    # -- results
    def displacement(self, d, uv):
        """Displacements at points.

        Parameters
        ----------
        d : array_like
            Displacements of the control points, shape (n,) or (n / 3, 3).
        uv : array_like
            Parameters of the points, shape (m, 2).

        Returns
        -------
        numpy.ndarray
            Shape (m, 3).
        """
        return self.patch.evaluate(uv, np.reshape(d, (-1, 3)))

    def strains(self, d, uv, linear=False):
        """Membrane strains and changes of curvature in the material axes.

        Parameters
        ----------
        d : array_like
            Displacements of the control points, shape (n,) or (n / 3, 3).
        uv : array_like
            Parameters of the points, shape (m, 2).
        linear : bool, optional
            If True, only the part that is linear in `d`, for results of linear analyses. False by default.

        Returns
        -------
        tuple of numpy.ndarray
            Strains (m, 6) in the order 11, 22, 12 for the membrane and then for the bending part, with engineering shear, and the axes (m, 3, 3): the material
            directions 1 and 2 and the normal of the reference surface.
        """
        uv = np.atleast_2d(np.asarray(uv, float))
        self.patch.functions(uv)
        e, f = self._k.strains(0, uv, _flat(d), linear)
        c, s = np.cos(np.radians(self.section.angle)), np.sin(np.radians(self.section.angle))
        return e @ self.section.turn.T, np.stack([c * f[:, 0] + s * f[:, 1], c * f[:, 1] - s * f[:, 0], f[:, 2]], 1)

    def resultants(self, d, uv, linear=False):
        """Membrane forces and moments in the material axes.

        Parameters
        ----------
        d : array_like
            Displacements of the control points, shape (n,) or (n / 3, 3).
        uv : array_like
            Parameters of the points, shape (m, 2).
        linear : bool, optional
            As in :meth:`strains`.

        Returns
        -------
        tuple of numpy.ndarray
            Forces per length N11, N22, N12, shape (m, 3), and moments per length M11, M22, M12, shape (m, 3).

        Notes
        -----
        They are second Piola-Kirchhoff resultants, referred to the reference surface. A positive moment stretches the side to which the normal points.
        """
        s = self.strains(d, uv, linear)[0] @ self.section.C
        return s[:, :3], s[:, 3:]

    def energy(self, d):
        """Strain energy.

        Parameters
        ----------
        d : array_like
            Displacements of the control points, shape (n,) or (n / 3, 3).

        Returns
        -------
        float
            Energy of the exact strains, by the quadrature of the elements.
        """
        g = []
        x = np.polynomial.legendre.leggauss
        for U, m in ((self.patch.U, self.quadrature[0]), (self.patch.V, self.quadrature[1])):
            k = np.unique(U)
            z, w = x(m)
            g.append(((k[:-1, None] + np.diff(k)[:, None] * (z + 1) / 2).ravel(), (np.diff(k)[:, None] * w / 2).ravel()))
        uv = np.stack(np.meshgrid(g[0][0], g[1][0], indexing="ij"), -1).reshape(-1, 2)
        R, P = self.patch.functions(uv), self.patch.P.reshape(-1, 3)
        e = self.strains(d, uv)[0]
        return float(0.5 * np.sum(np.outer(g[0][1], g[1][1]).ravel() * np.linalg.norm(np.cross(R[1] @ P, R[2] @ P), axis=1) * np.einsum("ij,jk,ik->i", e, self.section.C, e)))

    def deformed(self, d, scale=1.0):
        """Deformed mid-surface as a new patch.

        Parameters
        ----------
        d : array_like
            Displacements of the control points, shape (n,) or (n / 3, 3).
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
        return self.patch.moved(self.patch.P + scale * np.reshape(d, self.patch.P.shape))
