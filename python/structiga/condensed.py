r"""Newton's method for models in contact on large meshes: the steps are found with the contact in full and the shell linear.

Notes
-----
In the common form of Newton's method every iteration factorises the tangent of the shell with the springs of the points that touch. A zone that is too wide loses about one row of points in each of them, because the shell pulls only at its border, so the
number of factorisations grows with the mesh. But the shell hardly changes meanwhile. Here its tangent K, without the contact, is factorised once, and the change x of the free displacements solves

.. math::

    K x + Z^T f_c(d + Z x) = r

with the true forces :math:`f_c` of the contact. The unknowns that the contact does not reach are eliminated exactly: with the columns E of the unknowns in the zone and :math:`W = E^T K^{-1} E`, every iteration of this inner problem needs only the dense matrix
:math:`1 + C W`, where C is the stiffness of the contact, and one solution with the kept factors. `W` comes from the factors at less than their own cost (:meth:`structiga.sparse.Factor.flexibility`).

The inner problem is the minimum of a convex energy when K is positive definite and nothing rubs. Its gradient has kinks where points open and close. Newton's method with a line search along the energy finds it, and near the minimum the line search leaves the steps whole [1]_. A step that would press the shell into the body ends where the
first points carry, and the zone grows from there. The outer iterations see the bending and stretching of the shell alone and converge as without a contact. The residual is that of the whole model, so the results are those of the common form.

References
----------
.. [1] F. Facchinei, "Minimization of SC1 functions and the Maratos effect", *Operations Research Letters* 17 (1995) 131-137. doi:10.1016/0167-6377(94)00059-F
"""
import numpy as np
import scipy.sparse as sp

from .sparse import Factor

__all__ = []

MANY = 5000                                                     # free unknowns from which it is used: below, a factorisation costs no more than an inner iteration
MOST, WIDEST = 150, 6000                                        # inner iterations; unknowns of a zone


class Lost(Exception):
    """The step was not found this way."""


class Condensed:
    """One tangent of a shell with its factors, and the steps in contact that belong to it.

    Parameters
    ----------
    K : sparse matrix, shape (m, m)
        Tangent of the free unknowns without the contact.
    Z : sparse matrix, shape (n, m)
        Displacements by the free unknowns.
    contacts : list
        Contacts of the model.

    Raises
    ------
    Lost
        If the matrix is not symmetric and positive definite: the contact alone holds the shell, or it buckles.
    """

    def __init__(self, K, Z, contacts):
        try:
            self.lu = Factor(K, pivoting=False)
        except RuntimeError as e:
            raise Lost(str(e)) from None
        if self.lu.fallback or not self.lu.symmetric or self.lu.negative or not self.lu.smallest > 1e-11:
            raise Lost("the shell without the contact is not stable")
        self.K, self.Z, self.T, self.contacts = K, Z, Z.T.tocsr(), contacts
        self.at, self.W, self.inner = np.zeros(0, int), None, 0

    def _force(self, d):
        f = np.zeros(len(d))
        for c in self.contacts:
            c.points.add_force(d, f)
        return self.T @ f

    def _stiffness(self, d):
        n = len(d)
        C = sum((c.points.stiffness(d, n) for c in self.contacts), sp.csr_matrix((n, n)))
        C = sp.csr_matrix(self.T @ C @ self.Z)
        C.eliminate_zeros()
        return C

    def _reach(self, at):
        """W for the unknowns `at`, and where they are in it. It is made for the neighbours too, which often are the next to touch."""
        if not np.all(np.isin(at, self.at)):
            near = np.zeros(self.K.shape[0], bool)
            near[at] = near[self.at] = True
            wide = near.copy()
            wide[self.K[np.flatnonzero(near)].indices] = True
            self.at = np.flatnonzero(wide if wide.sum() <= max(2 * near.sum(), 1200) else near)
            if len(self.at) > WIDEST:
                raise Lost("the zone is too wide")
            self.W = self.lu.flexibility(self.at)
        return np.searchsorted(self.at, at)

    def step(self, d, r, small=0.0):
        """The change x of the free unknowns.

        Parameters
        ----------
        d : numpy.ndarray
            Displacements, shape (n,).
        r : numpy.ndarray
            Free forces out of balance at d, loads minus those of the shell and of the contact, shape (m,).
        small : float
            Norm of the forces that may be left, besides rounding.

        Returns
        -------
        numpy.ndarray
            Shape (m,).
        """
        g = self._force(d)
        a = r + g                                               # what the linear shell and the forces of the contact at the end of the step balance
        x, y, b = np.zeros(len(r)), np.zeros(len(r)), None      # y = K x
        scale, last = np.linalg.norm(a) + np.linalg.norm(g), np.inf
        R = a - y - g
        for k in range(MOST):
            e = np.linalg.norm(R)
            if e <= max(small, 1e-13 * scale) or (k and e <= 1e-9 * scale and e > 0.3 * last):
                return x
            last = e
            C = self._stiffness(d + self.Z @ x)
            rows, cols = np.flatnonzero(np.diff(C.indptr)), np.flatnonzero(np.bincount(C.indices, minlength=C.shape[1]))
            p, v = self.lu.once(R), np.zeros(len(R))
            if len(rows):                                       # K p + C p = R:  p = inv(K) (R - v), v = C p
                on = np.union1d(rows, cols)
                at, S = self._reach(on), C[on][:, on]
                q = np.linalg.solve(np.identity(len(on)) + S @ self.W[np.ix_(at, at)], S @ p[on])
                v[on] = q
                p = p - self.lu.once(v)
            self.inner += 1
            Kp = R - v
            slope = p @ R
            if not np.isfinite(slope) or slope <= 0:
                raise Lost("the inner iteration does not descend")
            x, y, g, R = self._search(d, x, p, y, Kp, a, slope)
        if np.linalg.norm(R) <= 1e-6 * scale:
            return x
        raise Lost("the zone was not found")

    def _search(self, d, x, p, y, Kp, a, slope):
        """The step along p at which the energy no longer falls, by its slope; the whole step if the slope is less than half as large there."""
        lo, hi, s0, s1, s, bend = 0.0, None, slope, 0.0, 1.0, p @ Kp
        for _ in range(25):
            g = self._force(d + self.Z @ (x + s * p))
            R = a - (y + s * Kp) - g
            now = p @ R
            if not np.isfinite(now):
                raise Lost("the forces are not finite")
            if abs(now) <= 0.5 * slope or (hi is not None and hi - lo < 1e-10 * hi) or (s == 1.0 and now > 0):
                break
            if now > 0:
                lo, s0 = s, now
            else:
                hi, s1 = s, now
            t = lo + (hi - lo) * s0 / (s0 - s1)                 # the slope falls slowly before the contact and steeply in it: the chord first, then halves
            s = 0.5 * (lo + hi) if _ % 2 else min(max(t, lo + 0.02 * (hi - lo)), hi - 0.02 * (hi - lo))
        return x + s * p, y + s * Kp, g, R


def balance(model, Z, d, out, tangent, ahead=None, keep=None, most=30):
    """Displacements in balance next to d, by outer iterations with :class:`Condensed`.

    Parameters
    ----------
    model : Shell or Structure
        Model with contacts.
    Z : sparse matrix, shape (n, m)
        Displacements by the free unknowns.
    d : numpy.ndarray
        Start, shape (n,).
    out : callable
        Function of the displacements that gives the free forces out of balance, loads minus the others, and their size relative to the one that is allowed.
    tangent : callable
        Function of the displacements and those of the iteration before, or None, that gives the tangent without the contact, shape (n, n).
    ahead : numpy.ndarray, optional
        Change of the prescribed displacements from d to the state that is looked for.
    keep : dict, optional
        Keeps the last factors from one call to the next of the same analysis: the first iteration can start with them, since the state from which a step starts is the last one. The points of the contacts may change between the calls.

    Returns
    -------
    tuple
        The displacements, the change of the free unknowns, and the number of tangents.

    Raises
    ------
    Lost
        If it does not converge.
    """
    keep = {} if keep is None else keep
    total, tangents, kept, last, before, slow = np.zeros(Z.shape[1]), 0, keep.pop("zone", None), np.inf, None, 0
    if ahead is not None and np.any(ahead):                     # the change of the supports belongs to the first step, or it would stretch the elements next to them alone
        K = tangent(d, None)
        zone = Condensed(sp.csr_matrix(Z.T @ K @ Z), Z, model._contacts)
        g = zone._force(d)
        r = out(d)[0] + g - Z.T @ (K @ ahead)
        before, d, tangents = d, d + ahead, 1
        x = zone.step(d, r - zone._force(d))
        d, total = d + Z @ x, total + x
        kept = None
    if kept is not None:
        kept.contacts = model._contacts
    r, e = out(d)
    end = 0

    def finish(d, total):
        keep["zone"] = kept
        return d, total, tangents
    for _ in range(most):
        if not np.all(np.isfinite(r)):
            raise Lost("the forces are not finite")
        if e <= 1:                                              # good enough; what the kept factors still give costs little
            if e <= 1e-3 or kept is None or end == 3:
                return finish(d, total)
            end += 1
        if kept is None or (e > 0.2 * last and not end):
            K = tangent(d, before)
            kept = None                                         # two factorisations at a time need the memory twice
            kept = Condensed(sp.csr_matrix(Z.T @ K @ Z), Z, model._contacts)
            tangents += 1
        try:
            x = kept.step(d, r, 1e-6 * np.linalg.norm(r) / max(e, 1.0))
        except Lost:
            if end:
                return finish(d, total)
            raise
        new = d + Z @ x
        r_new, e_new = out(new)
        if end and not e_new < 0.5 * e:
            return finish(new, total + x) if e_new < e else finish(d, total)
        slow += e_new > 0.5 * e
        if slow > 10:
            break
        before, d, r, last, e, total = d, new, r_new, e, e_new, total + x
    raise Lost("no balance was found")
