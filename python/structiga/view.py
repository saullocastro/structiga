r"""Results as files for ParaView and as pictures.

Three methods of the results of :meth:`structiga.Shell.static`, ``buckling``, ``frequencies``, ``nonlinear``, ``transient`` and ``quasistatic``: ``save("name.vtu")`` writes a file of VTK, ``scene(field)`` makes a picture with ``structcad.render.Scene``, and ``show(field)`` an
interactive view with ``structcad.view``. The last two, and files of shells with cutouts, need structCAD, which such shells come from anyway.

Notes
-----
The surface is drawn with flat quadrilaterals and triangles, on which displacements and stresses are exact at the corners. Every shell has its own points, so that stresses may jump at joints. A shell of a CAD shape takes the mesh of its face from structCAD, others a grid with some points in every element.

The file is an *unstructured grid* in XML [1]_ with these arrays at the points: ``displacement``; ``N`` and ``M`` with the components 11, 22, 12 of :meth:`structiga.Shell.resultants`; ``stress_bottom`` and ``stress_top`` with 11, 22, 12 in the axes of the lowest and the highest ply, and ``von_mises_bottom``,
``von_mises_top``; ``normal``; at the cells ``shell``, the number. The points include the edges of the shells, so the largest value can be above that of ``strength``, which looks inside the elements: see :meth:`structiga.strength.Strength.at_edges`. Modes are ``mode_1``, ``mode_2``, ... and their values are in the names of the field data ``values``. A path or a response in time becomes one file per step and a ``.pvd`` file with the load factors or times: open that one. In ParaView, *Warp By Vector* shows the
deformed shape.

References
----------
.. [1] W. Schroeder, K. Martin and B. Lorensen, *The Visualization Toolkit*, 4th edition, Kitware (2006), chapter 12.
"""
import base64
import os
from importlib.util import find_spec

import numpy as np

from .model import _own

COMPONENTS = {"N": ("N11", "N22", "N12"), "M": ("M11", "M22", "M12"), "stress_bottom": ("s11_bottom", "s22_bottom", "s12_bottom"), "stress_top": ("s11_top", "s22_top", "s12_top"), "displacement": ("x", "y", "z")}


class Grid:
    """Points and flat elements on the shells of a model.

    Parameters
    ----------
    model : Shell or Structure
        The model.
    size : float, optional
        Side of the flat elements. By default a third of the largest side of the elements of each shell.

    Attributes
    ----------
    X : numpy.ndarray
        Points, shape (m, 3).
    uv : list of numpy.ndarray
        Parameters of the points of each shell.
    cells : list of numpy.ndarray
        Quadrilaterals, shape (k, 4), and triangles, shape (k, 3), of each shell, as numbers of points in X.
    rims : list of numpy.ndarray
        Lines along the outline of each shell, as chains of points.
    mesh : structcad.mesh.FEMesh or None
        The mesh of the CAD shape.

    Raises
    ------
    ValueError
        If the size is not positive, or a trimmed shell has no CAD face.
    """

    def __init__(self, model, size=None):
        if size is not None and not size > 0:
            raise ValueError(f"size {size} of the flat elements: it must be positive")
        self.model, self.mesh, self.uv, self.cells, self.rims, self.first, self.nodes = model, None, [], [], [], [0], []
        sides = [_side(s.patch) for s in model.shells]
        cad = hasattr(model, "faces")
        if cad:
            self.mesh = model.shape.mesh(float(size or np.median(sides) / 3))
            for i, (f, s) in enumerate(zip(model.faces, model.shells)):
                c = [np.asarray(a) for a in self.mesh.cells_of(f).values()]
                v, back = np.unique(np.concatenate([a.ravel() for a in c]), return_inverse=True)
                chains, k = [], 0
                for a in c:
                    chains.append(back[k:k + a.size].reshape(a.shape) + self.first[-1])
                    k += a.size
                P = s.patch
                Q = P._with(P.P - np.broadcast_to(P._shift, (P.n, 3)).reshape(P.P.shape), P.w, P.dP, P.dw, P.names)      # the mesh lies on the perfect surface
                self._take(Q._closest(self.mesh.nodes[v])[0], chains, [np.searchsorted(v, a) + self.first[-1] for e in f.edges for a in (self.mesh._e[e.index],)])
                self.nodes.append(v)
        else:
            for s, h in zip(model.shells, sides):
                if s.trimmed:
                    raise ValueError("a trimmed shell that is given by its quadrature points has no outline to draw: make it with Structure.from_shape")
                n = max(int(np.ceil(h / size - 1e-9)), 1) if size else 3
                u, v = (np.unique(np.concatenate([np.linspace(a, b, n + 1) for a, b in zip(K[:-1], K[1:])])) for K in (np.unique(s.patch.U), np.unique(s.patch.V)))
                k = np.arange(len(u) * len(v)).reshape(len(u), len(v)) + self.first[-1]
                q = np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 4)
                self._take(np.stack(np.meshgrid(u, v, indexing="ij"), -1).reshape(-1, 2), [q], [np.stack([a[:-1], a[1:]], 1) for a in (k[0], k[-1], k[:, 0], k[:, -1])])
        self.X = np.concatenate([s.patch.evaluate(uv) for s, uv in zip(model.shells, self.uv)])

    def _take(self, uv, cells, rims):
        self.uv.append(uv), self.cells.append(cells), self.rims.append(rims)
        self.first.append(self.first[-1] + len(uv))

    def displacement(self, d):
        """Displacements of the points.

        Parameters
        ----------
        d : array_like
            Unknowns of the model, shape (n,).

        Returns
        -------
        numpy.ndarray
            Shape (m, 3).
        """
        d = _own(self.model, d)
        return np.concatenate([s.displacement(d[self.model._places(i)], uv) for i, (s, uv) in enumerate(zip(self.model.shells, self.uv))])

    def fields(self, d, linear=True, load_factor=1.0, model=None):
        """Resultants and stresses at the points.

        Parameters
        ----------
        d : array_like
            Unknowns of the model, shape (n,).
        linear : bool, optional
            Take the linear strains, True by default.
        load_factor : float, optional
            Load factor of the state, which multiplies the temperature. 1 by default.
        model : Shell or Structure, optional
            A load case of the model with the temperature that acts. By default the model itself.

        Returns
        -------
        dict
            Arrays by the names in :mod:`structiga.view`. Stresses only where all sections know their plies; not finite at a pole.
        """
        from .section import Laminate
        r, d, model = {}, np.asarray(d, float), self.model if model is None else model
        plies = all(isinstance(s.section, Laminate) for s in model.shells)
        for i, (s, uv) in enumerate(zip(model.shells, self.uv)):
            lo, hi = np.array([s.patch.U[0], s.patch.V[0]]), np.array([s.patch.U[-1], s.patch.V[-1]])
            at, x = np.clip(uv, lo + 1e-7 * (hi - lo), hi - 1e-7 * (hi - lo)), d[self.model._places(i)]          # beside a pole, where the strains exist
            N, M = s.resultants(x, at, linear, load_factor)[:2]
            v = {"N": N, "M": M}
            if plies:
                S = s.stresses(x, at, linear, load_factor)
                for name, t in (("bottom", S[:, 0, 0, :3]), ("top", S[:, -1, 2, :3])):
                    v["stress_" + name], v["von_mises_" + name] = t, np.sqrt(t[:, 0]**2 - t[:, 0] * t[:, 1] + t[:, 1]**2 + 3 * t[:, 2]**2)
            for k, a in v.items():
                r.setdefault(k, []).append(a)
        return {k: np.concatenate(a) for k, a in r.items()}

    def normals(self):
        """Unit normals at the points.

        Returns
        -------
        numpy.ndarray
            Shape (m, 3), zero at a pole.
        """
        r = []
        for s, uv in zip(self.model.shells, self.uv):
            R, P = s.patch.functions(uv), s.patch.P.reshape(-1, 3)
            n = np.cross(R[1] @ P, R[2] @ P)
            r.append(n / np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None])
        return np.concatenate(r)

    def write(self, path, points, values=None):
        """Write a file of VTK with the ending ``.vtu``.

        Parameters
        ----------
        path : str
            Name of the file.
        points : dict
            Arrays at the points, ``{name: array}``, shape (m,) or (m, c).
        values : array_like, optional
            Numbers that belong to the whole, the field data ``values``.
        """
        cells = [(c, i) for i, cs in enumerate(self.cells) for c in cs if len(c)]
        ends = np.cumsum(np.concatenate([np.full(len(c), c.shape[1]) for c, _ in cells]))
        one = lambda name, a, extra="": _array(name, a, extra)
        text = ['<?xml version="1.0"?>', '<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">', "<UnstructuredGrid>"]
        if values is not None:
            v = np.asarray(values, float).ravel()
            text += ["<FieldData>", one("values", v, f' NumberOfTuples="{len(v)}"'), "</FieldData>"]
        text += [f'<Piece NumberOfPoints="{len(self.X)}" NumberOfCells="{len(ends)}">', "<PointData>", *(one(n, a) for n, a in points.items()), "</PointData>",
                 "<CellData>", one("shell", np.concatenate([np.full(len(c), i) for c, i in cells])), "</CellData>", "<Points>", one("Points", self.X), "</Points>",
                 "<Cells>", one("connectivity", np.concatenate([c.ravel() for c, _ in cells])), one("offsets", ends), one("types", np.concatenate([np.full(len(c), {3: 5, 4: 9}[c.shape[1]]) for c, _ in cells]).astype(np.uint8)), "</Cells>",
                 "</Piece>", "</UnstructuredGrid>", "</VTKFile>"]
        with open(path, "w", encoding="ascii") as f:
            f.write("\n".join(text))


def _side(P):
    """Length of the largest side of an element of a patch, measured along its middle."""
    B = P.boxes
    m = (B[:, :2] + B[:, 2:]) / 2
    R, X = P.functions(m), P.P.reshape(-1, 3)
    return float(max(np.max(np.linalg.norm(R[1 + k] @ X, axis=1) * (B[:, 2 + k] - B[:, k])) for k in (0, 1)))


def _array(name, a, extra=""):
    a = np.asarray(a)
    kind = {"f": ("Float64", "<f8"), "i": ("Int64", "<i8"), "u": ("UInt8", "u1")}[a.dtype.kind]
    raw = a.astype(kind[1]).tobytes()
    data = base64.b64encode(np.uint64(len(raw)).astype("<u8").tobytes() + raw).decode()
    return f'<DataArray type="{kind[0]}" Name="{name}" NumberOfComponents="{1 if a.ndim == 1 else a.shape[1]}"{extra} format="binary">{data}</DataArray>'


class _Face:
    """What a picture asks of a face."""
    tags, type = frozenset(), "bspline"

    def __init__(self, i, edges):
        self.index, self.edges = i, edges


class _Edge:
    def __init__(self, i):
        self.index = i


def _drawn(grid):
    """The grid in the form of a mesh of structCAD, with the points of every shell apart."""
    from structcad.mesh import FEMesh

    class Drawn(FEMesh):
        def __init__(self):
            self.nodes, self._e, faces, edges = grid.X, {}, [], []
            for i, chains in enumerate(grid.rims):
                own = []
                for c in chains:
                    own.append(_Edge(len(edges)))
                    self._e[len(edges)] = c
                    edges.append(own[-1])
                faces.append(_Face(i, own))
            self.shape = type("Drawing", (), {"faces": faces, "edges": edges})()

        def cells_of(self, face):
            return {c.shape[1]: c for c in grid.cells[face.index] if len(c)}
    return Drawn()


class Shown:
    """Results that can be saved and drawn: the methods ``save``, ``scene`` and ``show`` of the results of the analyses."""

    def _all_states(self):
        """(displacements, one row per state; names; numbers of the states; whether they are modes; whether the strains are linear)."""
        d = np.asarray(self.d, float)
        if d.ndim == 1:
            return d[None], None, False, True
        return d, np.asarray(self.load_factors if hasattr(self, "load_factors") else self.times, float), False, bool(getattr(self, "linear", False))

    def _stressed(self, i):
        """What the stresses of the state i depend on, for :meth:`Grid.fields`: (displacements, whether the strains are linear, factor of the temperature, model with the temperature)."""
        d, _, _, linear = self._all_states()
        return d[i], linear, float(self.load_factors[i]) if hasattr(self, "load_factors") else 1.0, None

    def _one_state(self, i):
        d, _, modes, _ = self._all_states()
        i = (0 if modes else -1) if i is None else int(i)
        if not -len(d) <= i < len(d):
            raise ValueError(f"state {i}: the result has {len(d)}, from 0 to {len(d) - 1}")
        return i, d[i], modes

    def save(self, path, size=None, stresses=True):
        """Write the result as a file for ParaView, see :mod:`structiga.view`.

        Parameters
        ----------
        path : str
            Name of the file, with the ending ``.vtu``. For a path or a response in time the ending is ``.pvd``; the files of the steps have its name and a number.
        size : float, optional
            Side of the flat elements that show the surface. By default a third of the elements.
        stresses : bool, optional
            Write resultants and stresses as well, True by default. Modes have none. In a small vibration about a loaded state they contain that state, as all stresses of results in time; the displacements are those of the member ``d``.

        Returns
        -------
        str
            The name of the file to open.

        Raises
        ------
        ValueError
            If the ending does not fit the result.

        Examples
        --------
        >>> import os, tempfile, structiga as si
        >>> plate = si.Shell(si.Patch([[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]], degree=1).refine(degree=3, elements=4), si.isotropic(70e9, 0.3, 0.01, 2700))
        >>> plate.clamp("u0")
        >>> plate.add_pressure(1e3)
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     name = plate.static().save(os.path.join(folder, "plate.vtu"))
        ...     name = plate.frequencies(3).save(os.path.join(folder, "modes.vtu"))
        ...     sorted(os.listdir(folder))
        ['modes.vtu', 'plate.vtu']
        """
        model = getattr(self, "shell", None) or self.model
        d, numbers, modes, _ = self._all_states()
        name, end = os.path.splitext(os.fspath(path))
        steps = numbers is not None and not modes
        if end.lower() != (".pvd" if steps else ".vtu"):
            raise ValueError(f"save({os.fspath(path)!r}): the ending is .pvd for a path or a response in time, which has {len(d)} states, and .vtu for others; here it is {'.pvd' if steps else '.vtu'}")
        grid = Grid(model, size)
        base = {"normal": grid.normals()}
        if modes:
            grid.write(path, {**{f"mode_{k + 1}": grid.displacement(x) for k, x in enumerate(d)}, **base}, numbers)
            return path
        files = []
        for k, x in enumerate(d):
            files.append(f"{name}_{k:04d}.vtu" if steps else path)
            grid.write(files[-1], {"displacement": grid.displacement(x), **(grid.fields(*self._stressed(k)) if stresses else {}), **base}, None if numbers is None else [numbers[k]])
        if steps:
            with open(path, "w", encoding="utf-8") as f:
                f.write('<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n<Collection>\n')
                f.writelines(f'<DataSet timestep="{t:.17g}" part="0" file="{os.path.basename(n)}"/>\n' for t, n in zip(numbers, files))
                f.write("</Collection>\n</VTKFile>\n")
        return path

    def _field(self, grid, field, state):
        """Values of a field at the points of a grid, its title, and the displacements."""
        i, d, modes = self._one_state(state)
        u = grid.displacement(d)
        if modes:
            u = u / max(np.linalg.norm(u, axis=1).max(), 1e-300)
        if field is None or isinstance(field, str) and field == "displacement":
            return np.linalg.norm(u, axis=1), "displacement", u
        if isinstance(field, str) and field in COMPONENTS["displacement"]:
            return u[:, "xyz".index(field)], f"displacement\nalong {field}", u
        if not isinstance(field, str):
            v = np.asarray(field, float)
            if v.shape != (len(grid.X),):
                raise ValueError(f"a field of the shape {v.shape}: one number for each of the {len(grid.X)} points of structiga.view.Grid(model, size) is needed, or a name")
            return v, "", u
        if modes:
            raise ValueError(f"field {field!r}: a mode has no size, so only its displacements are drawn: 'displacement', 'x', 'y', 'z'")
        f = grid.fields(*self._stressed(i))
        for k, names in COMPONENTS.items():
            if field in names and k in f:
                return f[k][:, names.index(field)], field, u
        if field in f and f[field].ndim == 1:
            return f[field], field.replace("_", " ").replace("mises ", "mises\n"), u
        have = [n for k, names in COMPONENTS.items() if k in f or k == "displacement" for n in names] + [k for k in f if f[k].ndim == 1]
        raise ValueError(f"no field {field!r}: use one of {['displacement', *have]}")

    @staticmethod
    def _enlarged(grid, u, scale, modes):
        """Factor of the displacements in a picture: by default the largest is a tenth of the model, but large displacements are drawn as they are."""
        if scale is not None:
            return float(scale)
        size, most = float(np.linalg.norm(np.ptp(grid.X, 0))), float(np.linalg.norm(u, axis=1).max())
        return 1.0 if most == 0 or (not modes and most > size / 20) else size / 10 / most

    def scene(self, field=None, state=None, scale=None, size=None, legend=None, view=(25, -55), **options):
        """Picture of the deformed shape with a field as colours, made with structCAD.

        Parameters
        ----------
        field : str or array_like, optional
            ``"displacement"``, its length, by default; ``"x"``, ``"y"``, ``"z"``; ``"von_mises_top"``, ``"von_mises_bottom"``; ``"s11_top"`` and others with 22, 12, ``bottom``; ``"N11"``, ``"M11"``, ... Or values at the points of a :class:`Grid`. Modes have their displacements only.
        state : int, optional
            Number of the mode, by default 0, or of the step, by default the last.
        scale : float, optional
            Factor of the displacements. By default the largest is a tenth of the size of the model, or 1 where they are larger than a twentieth.
        size : float, optional
            Side of the flat elements that show the surface.
        legend : str, optional
            Title of the legend, with the unit; ``""`` for none. By default the name of the field, or no legend where matplotlib is missing, with which structCAD writes texts.
        view : tuple of float, optional
            Elevation and azimuth of the eye in degrees. (25, -55) by default.
        **options
            Of ``structcad.render.Scene.add``, for example `limits`, `cmap`, `levels`.

        Returns
        -------
        structcad.render.Scene
            Its ``render()`` makes the picture, which notebooks show and ``export("name.png")`` writes. More can be added to it before.

        Raises
        ------
        ImportError
            Without structCAD.
        ValueError
            If the field or the state does not exist.

        Examples
        --------
        >>> import structiga as si
        >>> plate = si.Shell(si.Patch([[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]], degree=1).refine(degree=3, elements=4), si.isotropic(70e9, 0.3, 0.01, 2700))
        >>> plate.clamp("u0")
        >>> plate.add_pressure(1e3)
        >>> picture = plate.static().scene("von_mises_top").render(width=300)
        """
        try:
            from structcad.render import Scene
        except ImportError as e:
            raise ImportError("pictures need structCAD: pip install structcad. Without it, save('name.vtu') writes a file for ParaView") from e
        grid = Grid(getattr(self, "shell", None) or self.model, size)
        v, title, u = self._field(grid, field, state)
        bad = ~np.isfinite(v)
        if bad.any():
            v = np.where(bad, np.nanmean(v), v)
        return Scene(view=view).add(_drawn(grid), field=v, displacements=self._enlarged(grid, u, scale, self._all_states()[2]) * u, legend=(title if find_spec("matplotlib") else None) if legend is None else legend or None, **options)

    def show(self, field=None, state=None, scale=None, size=None, **options):
        """Interactive view of the deformed shape in a notebook or a web page, made with structCAD, with a slider for the displacements.

        Parameters
        ----------
        field, state, scale, size : optional
            As in :meth:`scene`. At a joint of several faces the view has one point, and the values are the mean of those of the shells.
        **options
            Of ``structcad.view.show_mesh``, for example `title`, `height`.

        Returns
        -------
        structcad.view.View
            Page; notebooks show it by themselves, ``export("name.html")`` writes it to a file.

        Raises
        ------
        ImportError
            Without structCAD.
        ValueError
            If the model is a structure that was not made from a CAD shape, or the field or the state does not exist.
        """
        try:
            import structcad as sc
            from structcad.view import show_mesh
        except ImportError as e:
            raise ImportError("the view needs structCAD: pip install structcad. Without it, save('name.vtu') writes a file for ParaView") from e
        model = getattr(self, "shell", None) or self.model
        if not hasattr(model, "faces") and len(model.shells) > 1:
            raise ValueError("show() needs one shell or a structure from a CAD shape: take scene() for a picture, or save() for ParaView")
        grid = Grid(model, size)
        if grid.mesh is None:
            shape = model.patch.to_structcad(sc.Model())
            grid.mesh = shape.mesh(float(size or _side(model.patch) / 3))
            grid.uv = [model.patch._closest(grid.mesh.nodes)[0]]
            grid.X, grid.nodes = model.patch.evaluate(grid.uv[0]), [np.arange(len(grid.mesh.nodes))]
        v, title, u = self._field(grid, field, state)
        k, m = np.concatenate(grid.nodes), len(grid.mesh.nodes)
        mean = lambda a: np.stack([np.bincount(k, np.nan_to_num(c), m) for c in np.reshape(a, (len(k), -1)).T], 1) / np.maximum(np.bincount(k, minlength=m), 1)[:, None]
        return show_mesh(grid.mesh, field=mean(v)[:, 0], displacements=mean(u), factor=self._enlarged(grid, u, scale, self._all_states()[2]), X=mean(grid.X), **{"name": title.replace("\n", " ") or "field", **options})
