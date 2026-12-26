// Penalty coupling of two patches a and b at one point of a common curve.
//
// Inputs: the base vectors of the reference, G = (A1, A2 of a, A1, A2 of b), and of the deformed surfaces, g, and the jump of the displacements
// j = u_a - u_b. The curve has the tangent T = r[0] a1 + r[1] a2 in the chart of each side, r = d(u, v)/dt. With the unit tangent t of side a and the unit
// directors n_a, n_b, the angle between the patches is given by its cosine and sine, c = n_a . n_b and s = t . (n_a x n_b). The energy per dt is
//     e = L [ j . K j + kr ((c - C)^2 + (s - S)^2 + z_a^2 + z_b^2 - 2 C z_a z_b) ] / 2,     L = |T_a|,
// where capitals are the reference. For a change delta of the angle the second bracket is 4 sin^2(delta / 2): zero only if the angle is kept, for rotations of any size.
//     K^-1 = sum_s [ ct_s I + x_s n_s n_s' ],  ct = h / (2 ad A),  x = (h^3 / (f D) + h / H) / (2 ad),   kr = 2 ar / (h_a / D_a + h_b / D_b):
// springs in series, so that the softer or coarser side decides, without a switch that would have no derivative. A shell is far softer along its normal (D / h^3) than in its surface (A / h). With A / h for
// all directions the functions had to vanish along an oblique line, which quadratic ones can only by vanishing nearly everywhere: locking. f depends on the degree, H is the transverse shear stiffness, whose term
// exists in shells with transverse shear only. n are the normals of the deformed sides, so that the energy does not change in a rigid motion; at a support both are those of the shell. Supports with a
// prescribed displacement take the normals of the reference: their forces must be linear in it.
// h is the width of the element across the curve:
// an element of the size (hu, hv) in the chart has h = J ((r1 hu)^2 + (r0 hv)^2)^(1/2) / |T|: smooth when the curve turns against the parameter lines.
//
// Rigid arms of the lengths e_a, e_b along the directors join curves that do not coincide: j = u_a + e_a (n_a - N_a) - u_b - e_b (n_b - N_b), exact for rotations of any size.
// Only the directions kept by the projector Q are coupled: K is the inverse of Q K^-1 Q on them. A support is a joint to a side b that is the reference surface of side a itself and does not move; a support
// at a single point has the stiffness kd L = ad A.
//
// The directors are the normals of thin shells, and t with the transverse shear strains y (shell.hpp): normals may form a kink where the
// shear strains jump, the directors may not. z = y_al r^al / L is the tilt of a director along the curve. In a smooth joint (C = 1) both sides tilt alike. At a kink
// both forms with z vanish only for z = 0: there one shell holds the director of the other one by its stiffness in its own plane.
//
// Support in a plane of symmetry (plane): the curve and the director stay in the plane, but both may turn there, as they do where a buckle crosses it. c - C and z punish that turn, of the fourth and of
// the second order; only s remains, which is the sine of the angle by which the director leaves the plane.
#pragma once
#include "shell.hpp"

namespace iga {

template <class N> struct JointPtOf { N r[2][2], s[2][2], q[2]; }; using JointPt = JointPtOf<double>;                      // chart tangents, sizes (hu, hv) of the elements and ((r1 hu)^2 + (r0 hv)^2)^(1/2) of the two sides
// factors (ad, ar); of the two sides: membrane stiffness A, bending stiffness D, inverse of the shear stiffness (0 in thin shells) and the factor f of the degree. fixed: normals of the reference
// own: for the side whose forces act on the opening, is = -own / A. With own = 1 the stiffness along the normal is 2 ad f D / h^3 alone, also where that is more than that of the surface, 2 ad A / h, as in elements that are not wide against the thickness:
// in series with it the penalty would be too small for the shear force
template <class N> struct JointKOf { N a[2], ad[2], dd[2], is[2], f[2], arm[2], Q[3][3], own[2] = {0.0, 0.0}; bool single, ground, fixed, plane; bool arms() const { return arm[0] != 0 || arm[1] != 0; } }; using JointK = JointKOf<double>;      // N: symbols in the programs of flux.cpp

template <class T> struct Angle { V<T> t, n[2], m[2], v[2]; T it, i[2], c, s; };   // n: normals, m: directors
template <class T, class N> inline Angle<T> angle(const V<T> *g, const T (*y)[2], const JointPtOf<N> &p) {
  Angle<T> F; F.t = g[0] * p.r[0][0] + g[1] * p.r[0][1]; F.it = inv(sqrt(dot(F.t, F.t))); F.t = F.t * F.it;
  for (int k = 0; k < 2; k++) { const V<T> n = cross(g[2 * k], g[2 * k + 1]); F.i[k] = inv(sqrt(dot(n, n))); F.m[k] = F.n[k] = n * F.i[k];
    if (y) { F.v[k] = raise(g + 2 * k, F.n[k], F.i[k], y[k]); F.m[k] = F.n[k] + F.v[k]; } }
  F.c = dot(F.m[0], F.m[1]); F.s = dot(F.t, cross(F.m[0], F.m[1])); return F; }
// out, yb, rb += cb dc + sb ds + sum_k (mx[k] . dm[k] + nx[k] . dn[k]); rb belongs to the chart tangent of side a
template <class T, class N> inline void angle_t(const V<T> *g, const T (*y)[2], const JointPtOf<N> &p, const Angle<T> &F, const T &cb, const T &sb, V<T> *out, T (*yb)[2], const V<T> *mx = nullptr, T *rb = nullptr, const V<T> *nx = nullptr) {
  V<T> mb[2] = {F.m[1] * cb + cross(F.m[1], F.t) * sb, F.m[0] * cb + cross(F.t, F.m[0]) * sb}; V<T> tb = cross(F.m[0], F.m[1]) * sb;
  if (mx) for (int k = 0; k < 2; k++) mb[k] += mx[k];
  for (int k = 0; k < 2; k++) { V<T> nb = mb[k];
    if (y) { raise_y(g + 2 * k, F.n[k], F.i[k], F.v[k], nb, yb[k]); raise_g(g + 2 * k, F.n[k], F.i[k], y[k], F.v[k], nb, out + 2 * k); }
    if (nx) nb += nx[k];
    const V<T> w = (nb - F.n[k] * dot(F.n[k], nb)) * F.i[k]; out[2 * k] += cross(g[2 * k + 1], w); out[2 * k + 1] += cross(w, g[2 * k]); }
  tb = (tb - F.t * dot(F.t, tb)) * F.it; out[0] += tb * p.r[0][0]; out[1] += tb * p.r[0][1]; if (rb) for (int a = 0; a < 2; a++) rb[a] += dot(tb, g[a]); }

template <class T> struct Metric { T L, l[2], J[2], h[2], xr; V<T> t[2], n[2]; };   // l: lengths of the tangents; xr: the sum h / D
template <class T, class N> inline Metric<T> metric(const V<T> *G, const JointPtOf<N> &p, const JointKOf<N> &k) {
  Metric<T> M; for (int s = 0; s < 2; s++) { M.t[s] = G[2 * s] * p.r[s][0] + G[2 * s + 1] * p.r[s][1]; M.l[s] = sqrt(dot(M.t[s], M.t[s])); M.n[s] = cross(G[2 * s], G[2 * s + 1]); M.J[s] = sqrt(dot(M.n[s], M.n[s]));
    M.h[s] = M.J[s] * inv(M.l[s]) * p.q[s]; }
  M.L = M.l[0]; M.xr = M.h[0] * (1 / k.dd[0]) + M.h[1] * (1 / k.dd[1]); return M; }

template <class T, class N> inline V<T> project(const JointKOf<N> &k, const V<T> &j) { V<T> r; for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) if (k.Q[a][b] != 0) r[a] += j[b] * k.Q[a][b]; return r; }
// Force l for the jump q, both in the range of Q, with the unit normals n: (c I + sum_s x_s m_s m_s') l = q, m = Q n. Written without differences of large numbers, as x / c is up to 1e6. p = n . l
template <class T> struct Bond { T c, x[2], p[2]; V<T> l; };
template <class T, class N> inline Bond<T> bond(const Metric<T> &M, const JointKOf<N> &k, const V<T> *n, const V<T> &q) {
  Bond<T> B; const N i = 0.5 / k.a[0]; B.c = M.h[0] * (i / k.ad[0]) + M.h[1] * (i / k.ad[1]); const T ic = inv(B.c); T r[2]; V<T> m[2];
  for (int s = 0; s < 2; s++) { B.x[s] = M.h[s] * (M.h[s] * M.h[s] * (i / (k.f[s] * k.dd[s])) + T(i * k.is[s])); r[s] = B.x[s] * ic; m[s] = project(k, n[s]); }
  const V<T> w = cross(m[0], m[1]); const T rr = r[0] * r[1], id = inv(r[0] * dot(m[0], m[0]) + r[1] * dot(m[1], m[1]) + rr * dot(w, w) + T(1.0));
  const T z0 = (r[0] * dot(m[0], q) + rr * dot(cross(q, m[1]), w)) * id, z1 = (r[1] * dot(m[1], q) + rr * dot(cross(m[0], q), w)) * id;
  B.l = (q - m[0] * z0 - m[1] * z1) * ic; for (int s = 0; s < 2; s++) B.p[s] = dot(m[s], B.l); return B; }
template <class T, class U> inline void put(T &a, const U &v) { a = T(v); }
template <class T, class U> inline void put(D<T> &a, const U &v) { a.v = T(v); }
// first derivatives of e with respect to G (may be null), g, j and y (null for two thin shells), and with G also those to A_a, A_b, D_a, D_b, H_a, H_b (SK), the chart tangents (Sr) and the arms (Se).
// mix: cosine, sine and jump, less the reference, that take the place of those of g, while their derivatives stay (see joint_hessian).
// more: the same numbers, added to those of g, and Sm: the derivatives with respect to them
template <class T, class U = double, class N = double> inline void joint_gradient(const V<T> *G, const V<T> *g, const V<T> &j, const T (*y)[2], const JointPtOf<N> &p, const JointKOf<N> &k, V<T> *SG, V<T> *Sg, V<T> &Sj, T (*Sy)[2], T *SK, T (*Sr)[2] = nullptr, T *Se = nullptr, const U *mix = nullptr, const T *more = nullptr, T *Sm = nullptr) {
  if (k.single) { const N kd = 2 * k.a[0] / (1 / k.ad[0] + 1 / k.ad[1]); V<T> q = j; if (more) for (int a = 0; a < 3; a++) q[a] += more[2 + a]; q = project(k, q); Sj = q * kd; if (Sm) for (int a = 0; a < 5; a++) Sm[a] = a > 1 ? Sj[a - 2] : T(0.0); if (SG) for (int s = 0; s < 2; s++) { SK[s] = dot(q, q) * (kd * kd / (4 * k.a[0] * k.ad[s] * k.ad[s])); SK[2 + s] = SK[4 + s] = T(0.0); } return; }
  const Metric<T> M = metric(G, p, k); const T yr = inv(M.xr); const Angle<T> F = angle<T>(G, nullptr, p), f = angle(g, y, p); V<T> q = j, mx[2], Mx[2], nx[2]; const bool arms = k.arms(), on = k.a[0] != 0;
  if (arms) q += (f.m[0] - F.m[0]) * k.arm[0] - (f.m[1] - F.m[1]) * k.arm[1];
  if (mix) for (int a = 0; a < 3; a++) put(q[a], mix[2 + a]);
  if (more) for (int a = 0; a < 3; a++) q[a] += more[2 + a];
  Bond<T> B; Sj = V<T>(); q = project(k, q);
  if (on) { const V<T> n[2] = {(k.fixed ? F : f).n[0], (k.fixed ? F : f).n[k.ground ? 0 : 1]}; B = bond(M, k, n, q); Sj = B.l * M.L; for (int s = 0; s < 2; s++) nx[k.ground ? 0 : s] += Sj * (B.x[s] * B.p[s] * -1.0); }
  if (arms) for (int s = 0; s < 2; s++) { mx[s] = Sj * (s ? -k.arm[1] : k.arm[0]); Mx[s] = mx[s] * -1.0; }
  T dc = f.c - F.c, ds = f.s - F.s; if (mix) { put(dc, mix[0]); put(ds, mix[1]); }
  if (more) { dc += more[0]; ds += more[1]; }
  if (k.plane) dc = T(0.0);
  const T m = M.L * yr * (2 * k.a[1]), cb = dc * m, sb = ds * m; if (Sm) { Sm[0] = cb; Sm[1] = sb; for (int a = 0; a < 3; a++) Sm[2 + a] = Sj[a]; } angle_t(g, y, p, f, cb, sb, Sg, Sy, arms ? mx : nullptr, Sr ? Sr[0] : nullptr, on && !k.fixed ? nx : nullptr);
  T z[2], zz(0.0), Cb(-cb);
  if (y && !k.plane) { const T il = inv(M.L); for (int s = 0; s < 2; s++) z[s] = (y[s][0] * p.r[s][0] + y[s][1] * p.r[s][1]) * il;
    zz = z[0] * z[0] + z[1] * z[1] - z[0] * z[1] * F.c * 2.0; Cb = Cb - z[0] * z[1] * m;
    for (int s = 0; s < 2; s++) { const T q = (z[s] - F.c * z[1 - s]) * il * m; for (int a = 0; a < 2; a++) { Sy[s][a] += q * p.r[s][a]; if (Sr) Sr[s][a] += q * y[s][a]; } } }
  if (!SG) return;
  angle_t<T>(G, nullptr, p, F, Cb, -sb, SG, nullptr, arms ? Mx : nullptr, Sr ? Sr[0] : nullptr, on && k.fixed ? nx : nullptr); if (Se) for (int s = 0; s < 2; s++) Se[s] = dot(Sj, f.m[s] - F.m[s]) * (s ? -1.0 : 1.0);
  const T ed = on ? dot(q, B.l) * 0.5 : T(0.0), er = (dc * dc + ds * ds) * yr * k.a[1], ez = zz * yr * k.a[1], fr = M.L * (er + ez) * yr;    // e = L (ed + er + ez), ez ~ 1 / L^2;  fr = -de/dxr
  for (int s = 0; s < 2; s++) {
    T fc(0.0), fx(0.0); if (on) { const N i = 0.25 / k.a[0]; fc = M.L * dot(B.l, B.l) * i; fx = M.L * B.p[s] * B.p[s] * i; }       // -de/dct, -de/dx, times 1 / (2 ad)
    const T h2 = M.h[s] * M.h[s] * (1 / (k.f[s] * k.dd[s])), hb = -(fc * (1 / k.ad[s]) + fx * (h2 * 3.0 + T(k.is[s])) + fr * (1 / k.dd[s])), il = inv(M.l[s]), ij = inv(M.J[s]); T lb = -(M.h[s] * il * hb); if (s == 0) lb += ed + er - ez; const T Jb = il * hb * p.q[s];
    const V<T> t = M.t[s] * (il * lb), n = M.n[s] * (ij * Jb); SG[2 * s] += t * p.r[s][0] + cross(G[2 * s + 1], n); SG[2 * s + 1] += t * p.r[s][1] + cross(n, G[2 * s]);
    if (Sr) { const T c = M.J[s] * il * hb * (1 / p.q[s]); for (int a = 0; a < 2; a++) Sr[s][a] += dot(t, G[2 * s + a]) + c * (p.r[s][a] * p.s[s][1 - a] * p.s[s][1 - a]); }
    SK[s] = fc * M.h[s] * (1 / k.ad[s] / k.ad[s]); SK[2 + s] = (fr * (1 / k.dd[s]) + fx * h2) * M.h[s] * (1 / k.dd[s]); SK[4 + s] = fx * M.h[s] * (k.own[s] != 0 ? N(0.0) : k.is[s] * k.is[s]); if (k.own[s] != 0) SK[s] = SK[s] - fx * M.h[s] * (k.own[s] / k.ad[s] / k.ad[s]); } }

// second derivatives with respect to (u, _1, _2) of side a and of side b, and to y of both sides (18 to 21): forward differentiation of the gradient, exact.
// mix: cosine, sine and jump from which the moment and the force of the joint are taken instead of those of g (see hessian in shell.hpp)
template <class T, class N> inline void joint_hessian(const V<T> *G, const V<T> *g, const V<T> &j, const T (*y)[2], const JointPtOf<N> &p, const JointKOf<N> &k, T H[22][22], const T *mix = nullptr) {
  using E = D<T>; for (int i = 0; i < 22; i++) for (int l = 0; l < 22; l++) H[i][l] = T(0.0);
  if (k.single) { const N kd = 2 * k.a[0] / (1 / k.ad[0] + 1 / k.ad[1]); for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) { H[a][b] = H[9 + a][9 + b] = T(kd * k.Q[a][b]); H[a][9 + b] = H[9 + a][b] = T(-kd * k.Q[a][b]); } return; }
  // variables: j (0-2, values of side a less those of side b), base vectors (3-14), shear strains (15-18)
  V<E> R[4]; for (int l = 0; l < 12; l++) R[l / 3][l % 3] = E(G[l / 3][l % 3], T(0.0)); const int n = y ? 19 : 15; auto at = [](int i) { return i < 3 ? i : i < 15 ? (i - 3) / 6 * 9 + 3 + (i - 3) % 6 : 3 + i; };
  for (int i = 0; i < n; i++) { V<E> x[4], S[4], q, Sj; E w[2][2], Sw[2][2] = {}; for (int l = 0; l < 12; l++) x[l / 3][l % 3] = E(g[l / 3][l % 3], T(3 + l == i ? 1.0 : 0.0)); for (int a = 0; a < 3; a++) q[a] = E(j[a], T(a == i ? 1.0 : 0.0));
    if (y) for (int l = 0; l < 4; l++) w[l / 2][l % 2] = E(y[l / 2][l % 2], T(15 + l == i ? 1.0 : 0.0));
    const E(*wy)[2] = y ? w : nullptr; joint_gradient<E, T>(R, x, q, wy, p, k, nullptr, S, Sj, Sw, nullptr, nullptr, nullptr, mix);
    for (int l = 0; l < n; l++) { const T h = l < 3 ? Sj[l].e : l < 15 ? S[(l - 3) / 3][(l - 3) % 3].e : Sw[(l - 15) / 2][(l - 15) % 2].e; const int r = at(l), c = at(i); H[r][c] = h; if (l < 3) H[9 + r][c] = -h; if (i < 3) H[r][9 + c] = -h; if (l < 3 && i < 3) H[9 + r][9 + c] = h; } } }
// The part of the stresses keeps the stiffness of a joint: with normals that turn, the opening before the buckling would couple displacements along and across the shell without the quadratic term that belongs to it
template <class N> inline JointKOf<N> held(JointKOf<N> k, bool stress) { k.fixed = k.fixed || stress; return k; }
// cosine, sine and jump less the reference, for numbers that carry derivatives
template <class T, class N> inline void residual(const V<T> *G, const V<T> *g, const V<T> &j, const T (*y)[2], const JointPtOf<N> &p, const JointKOf<N> &k, T *r) {
  const auto F = angle<T>(G, nullptr, p), f = angle<T>(g, y, p); r[0] = f.c - F.c; r[1] = f.s - F.s; for (int a = 0; a < 3; a++) r[2 + a] = j[a] + (f.m[0][a] - F.m[0][a]) * k.arm[0] - (f.m[1][a] - F.m[1][a]) * k.arm[1]; }
}  // namespace iga
