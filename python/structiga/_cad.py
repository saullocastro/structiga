"""Reading faces of structCAD as rational patches (see Patch.from_face)."""
import numpy as np

STEP = 1e-40                                                    # complex step: no cancellation, so it can be this small


def _dot(a, b):                                                 # without conjugation: analytic
    return np.sum(a * b, axis=-1)


def _arc(A, M, B):
    """Homogeneous control points of the arc A, M, B; a line if M is None."""
    one = np.ones(1)
    if M is None:
        return np.array([np.r_[A, one], np.r_[B, one]])
    C = (A + B) / 2
    h, s = _dot(B - A, B - A) / 4, _dot(M - C, M - C)
    c = (h - s) / (h + s)
    return np.array([np.r_[A, one], np.r_[(1 + c) * M - C, c], np.r_[B, one]])


def _circle(A, M, B):
    """Centre and axis (right-handed from A over M to B)."""
    C = (A + B) / 2
    s2 = _dot(M - C, M - C)
    n = np.cross(M - A, B - M)
    return M - (M - C) * (_dot(B - A, B - A) / 4 + s2) / (2 * s2), n / np.sqrt(_dot(n, n))


def _raise(H, axis):
    """Quadratic arcs of more than 120 degrees as cubic ones."""
    H = np.moveaxis(H, axis, 0)
    if len(H) == 3 and np.real(H[1, 0, 3] / H[0, 0, 3]) < 0.5 - 1e-9:
        H = np.array([H[0], (H[0] + 2 * H[1]) / 3, (2 * H[1] + H[2]) / 3, H[2]])
    return np.moveaxis(H, 0, axis)


def _net(c, m, turn):
    """Homogeneous net from the corners c[i][j] and the middles m of the edges v0, v1, u0, u1 (None for lines).

    turn: None for a ruled surface, else 0 or 1: the direction of the arcs around the axis."""
    v0, v1, u0, u1 = m
    if turn is None:
        if u0 is None:
            H = np.stack([_arc(c[0], v0, c[2]), _arc(c[1], v1, c[3])], 1)
        else:
            H = np.stack([_arc(c[0], u0, c[1]), _arc(c[2], u1, c[3])], 0)
    else:
        lat, mer = ((c[0], v0, c[2]), _arc(c[0], u0, c[1])) if turn == 0 else ((c[0], u0, c[1]), _arc(c[0], v0, c[2]))
        O, z = _circle(*lat)
        cs = _arc(*lat)[1, 3]
        X, w = mer[:, :3] - mer[:, 3:] * O, mer[:, 3:]          # w (x - O): the turn about the axis acts linearly on it
        a = _dot(X, z)[:, None] * z
        r = X - a
        t = np.cross(np.broadcast_to(z, r.shape), r)
        sn = np.sqrt(1 - cs * cs)
        mid, end = cs * r + sn * t, (2 * cs * cs - 1) * r + 2 * sn * cs * t
        H = np.stack([mer, np.concatenate([cs * (a + w * O) + mid, cs * w], 1), np.concatenate([a + w * O + end, w], 1)], 0)
        H = H if turn == 0 else H.transpose(1, 0, 2)
    return _raise(_raise(H, 0), 1)


def _derivatives(model, exprs):
    """Derivatives of triples of expressions with respect to all parameters: (n_params, m, 3). structCAD gives the velocity of a vertex."""
    m, r = model._m, []
    for e in exprs:
        r.append(m.velocities(m.point(e), 0, [tuple(float(x) for x in e)], [])[1][0])
    return np.array(r).reshape(len(exprs), -1, 3).transpose(1, 0, 2)


def _nurbs(face, shape, d):
    model = face.model
    P, w = np.array(d["cp"]).reshape(d["nu"], d["nv"], 3), np.array(d["w"] or np.ones(d["nu"] * d["nv"])).reshape(d["nu"], d["nv"])
    n = len(model.names)
    if n == 0:
        return d["pu"], d["pv"], d["ku"], d["kv"], P, w, None, None, ()
    r = getattr(shape, "_recipe", None)
    if r is None or r[0] != "_nurbs" or shape.faces[0] != face:
        raise ValueError("structCAD does not give the derivatives of the control points of a spline face with respect to its parameters; they are known "
                         "only for a shape made by Model.nurbs_face, to be given as `shape`")
    cp, we = r[1][6], r[1][7] if len(r[1]) > 7 else []
    dP = _derivatives(model, [tuple(x) for x in cp])
    dw = _derivatives(model, [(x, 0.0, 0.0) for x in we])[..., 0] if len(we) else np.zeros((n, P.shape[0] * P.shape[1]))
    if not np.allclose([[float(x) for x in c] for c in cp], P.reshape(-1, 3), rtol=0, atol=1e-9 * (np.ptp(P) + 1e-300)):
        raise ValueError("the control points of the face are not those given to Model.nurbs_face")
    return d["pu"], d["pv"], d["ku"], d["kv"], P, w, dP, dw, model.names


def read_face(face, shape=None):
    from structcad import _core as sc
    from .patch import Patch
    model, info = face.model, face._i
    loops, kind, d = info["loops"], face.type, sc.surface_data(face.model._m, face.index)
    if len(loops) != 1:
        raise ValueError(f"the {kind} face has {len(loops) - 1} holes: only untrimmed faces can be read")
    if len(loops[0]) != 4:
        raise ValueError(f"the {kind} face has {len(loops[0])} edges: a patch needs four. Split the face, and keep poles out of it")
    if kind == "nurbs":
        r = _nurbs(face, shape, d)
    else:
        m, E = model._m, loops[0]
        types = [m.edge_info(e)["type"] for e, _ in E]
        if set(types) - {"line", "circle"}:
            raise ValueError(f"the {kind} face has edges of the types {types}: only lines and circular arcs can be read")
        arcs = [t == "circle" for t in types]
        at = lambda k, f: m.eexpr(E[k][0], 1 - f if E[k][1] else f)
        # outline: v0 forwards, u1 forwards, v1 backwards, u0 backwards
        ex = [at(0, 0.0), at(3, 0.0), at(1, 0.0), at(2, 0.0)] + [at(k, 0.5) for k in range(4) if arcs[k]]
        X = np.array([[float(x) for x in e] for e in ex])
        dX = _derivatives(model, ex) if model.names else np.zeros((0,) + X.shape)

        def parts(X):
            it = iter(X[4:])
            mid = [next(it) if a else None for a in arcs]
            return X[:4], [mid[0], mid[2], mid[3], mid[1]]
        c, mid = parts(X)
        ends = [(c[0], c[2]), (c[1], c[3]), (c[0], c[1]), (c[2], c[3])]
        for (a, b), k in zip(ends, mid):
            if k is not None and abs(np.linalg.norm(k - a) - np.linalg.norm(k - b)) > 1e-9 * np.linalg.norm(k - a):
                raise ValueError(f"the middle of the arc from {a} to {b} is not known")
        turn = None
        if arcs[0] == arcs[2] and arcs[1] == arcs[3] and not (arcs[0] and arcs[1]):
            pass
        elif all(arcs):
            for t, (i, j) in enumerate(((0, 1), (2, 3))):       # the pair of arcs with a common axis
                (O, z), (Q, y) = (_circle(ends[k][0], mid[k], ends[k][1]) for k in (i, j))
                if z @ y > 1 - 1e-12 and np.linalg.norm(np.cross(Q - O, z)) < 1e-9 * np.ptp(X, 0).max():
                    turn = t
                    break
            else:
                raise ValueError(f"the {kind} face is not bounded by circles of latitude and meridians")
        else:
            raise ValueError(f"the {kind} face has edges {types}: opposite edges must be of the same type")
        H = _net(c, mid, turn)
        dH = np.array([np.imag(_net(*parts(X + 1j * STEP * v), turn)) / STEP for v in dX]).reshape((len(dX),) + H.shape)
        w = H[..., 3]
        if w.min() <= 0:
            raise ValueError("an arc of the face is longer than 240 degrees: split it")
        P = H[..., :3] / w[..., None]
        dw = dH[..., 3]
        dP = (dH[..., :3] - dw[..., None] * P) / w[..., None]
        p, q = H.shape[0] - 1, H.shape[1] - 1
        kn = lambda n: [0.0] * (n + 1) + [1.0] * (n + 1)
        s = Patch(p, q, kn(p), kn(q), P, w)
        g = np.linspace(0, 1, 7)
        g = np.array([(a, b) for a in g for b in g])
        R = s.functions(g)
        Y, n = s.evaluate(g), np.cross(R[1] @ P.reshape(-1, 3), R[2] @ P.reshape(-1, 3))
        k = np.argmin(np.linalg.norm(Y - np.array(info["point"]), axis=1))
        if kind == "plane":
            off = np.abs((Y - c[0]) @ np.array(info["normal"]))
        else:
            off = np.linalg.norm(np.array(sc.surface_points(m, face.index, Y)[1]) - Y, axis=1)
        if off.max() > 1e-8 * np.ptp(X, 0).max():
            raise ValueError(f"the {kind} face between these edges is not the rational patch of its corners and arcs (distance {off.max():.3g})")
        r = (p, q, kn(p), kn(q), P, w, dP, dw, model.names)
        if n[k] @ np.array(info["normal"]) < 0:                 # keep the normal of the face
            r = (q, p, kn(q), kn(p), P.transpose(1, 0, 2), w.T, dP.transpose(0, 2, 1, 3), dw.transpose(0, 2, 1), model.names)
    s = Patch(*r[:6])
    fine = s.refine(degree=(max(s.p, 5), max(s.q, 5)), elements=(4, 4))
    if abs(fine.area() - face.area) > 1e-6 * face.area:
        raise ValueError(f"the {kind} face is trimmed: its area is {face.area:.9g}, that of the whole patch {fine.area():.9g}")
    return r
