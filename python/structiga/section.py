"""Cross sections of shells: stiffness A, B, D, mass, and the material direction."""
import numpy as np


class Section:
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

    Raises
    ------
    ValueError
        If a matrix is not symmetric, the stiffness is not positive definite, or a mass is negative.

    See Also
    --------
    isotropic : Plates and shells of one isotropic material.
    Shell : Model that uses the section.

    Notes
    -----
    The resultants follow from the strains of the mid-surface and the curvatures,

    .. math::

        \begin{Bmatrix} N \\ M \end{Bmatrix} = \begin{bmatrix} A & B \\ B & D \end{bmatrix} \begin{Bmatrix} \varepsilon \\ \kappa \end{Bmatrix},
        \qquad \varepsilon(z) = \varepsilon + z \kappa,

    with :math:`z` along the normal :math:`X_{,u} \times X_{,v}`. Constant :math:`A, B, D` between the Green strains and the second Piola-Kirchhoff
    resultants (St. Venant-Kirchhoff) hold for small strains with rotations of any size. Matrices of classical laminate theory can be used as they are, if
    the plies are counted along the same normal.
    """

    def __init__(self, A, B, D, mass=0.0, direction=None, angle=0.0):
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
        self.names, self.dC, self.dmass = (), np.zeros((0, 6, 6)), np.zeros((0, 3))

    def vary(self, name, dA=None, dB=None, dD=None, dmass=0.0):
        """Declare a design parameter of the section, such as a thickness or a ply angle.

        Parameters
        ----------
        name : str
            Name of the parameter. Parameters of patches and of other sections with the same name count as the same parameter.
        dA, dB, dD : array_like, optional
            Derivatives of the stiffness matrices with respect to it, shape (3, 3). Zero by default.
        dmass : float or tuple of float, optional
            Derivative of the mass per area, or of the three moments. Zero by default.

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
        return self


def isotropic(E, nu, h, rho=0.0, name=None):
    r"""Section of one isotropic material in plane stress.

    Parameters
    ----------
    E : float
        Young's modulus (force per area).
    nu : float
        Poisson's ratio.
    h : float
        Thickness (length).
    rho : float, optional
        Density (mass per volume), 0 by default.
    name : str, optional
        Name of the thickness as a design parameter: gradients then contain the derivative with respect to it.

    Returns
    -------
    Section
        Section with :math:`A = h\,Q`, :math:`B = 0`, :math:`D = h^3 Q / 12` and the mass :math:`(\rho h, 0, \rho h^3 / 12)`.

    Raises
    ------
    ValueError
        If `E` or `h` is not positive or `nu` is outside (-1, 0.5].
    """
    if not (E > 0 and h > 0 and -1 < nu <= 0.5):
        raise ValueError(f"E = {E}, nu = {nu}, h = {h}: E and h must be positive and nu in (-1, 0.5]")
    Q = E / (1 - nu * nu) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    s = Section(h * Q, None, h**3 / 12 * Q, (rho * h, 0.0, rho * h**3 / 12))
    return s if name is None else s.vary(name, Q, None, h**2 / 4 * Q, (rho, 0.0, rho * h**2 / 4))
