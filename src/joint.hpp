// Penalty coupling of two patches a and b at one point of a common curve.
//
// Inputs: the base vectors of the reference, G = (A1, A2 of a, A1, A2 of b), and of the deformed surfaces, g, and the jump of the displacements
// j = u_a - u_b. The curve has the tangent T = r[0] a1 + r[1] a2 in the chart of each side, r = d(u, v)/dt. With the unit tangent t of side a and the unit
// directors n_a, n_b, the angle between the patches is given by its cosine and sine, c = n_a . n_b and s = t . (n_a x n_b). The energy per dt is
//     e = L [ kd |j|^2 + kr ((c - C)^2 + (s - S)^2 + z_a^2 + z_b^2 - 2 C z_a z_b) ] / 2,     L = |T_a|,
// where capitals are the reference. For a change delta of the angle the second bracket is 4 sin^2(delta / 2): zero only if the angle is kept, for rotations of any size.
//     kd = 2 ad / (h_a / A_a + h_b / A_b),  kr = 2 ar / (h_a / D_a + h_b / D_b):
// two springs in series, so that the softer or coarser side decides, without a switch that would have no derivative. h is the width of the element across the curve:
// an element of the size (hu, hv) in the chart has h = J (|r1| hu + |r0| hv) / |T|.
//
// The directors are the normals of thin shells, and (a3 + y_al a^al) / |...| with the transverse shear strains y (shell.hpp): normals may form a kink where the
// shear strains jump, the directors may not. z = y_al r^al / L is the tilt of a director along the curve. In a smooth joint (C = 1) both sides tilt alike. At a kink
// both forms with z vanish only for z = 0: there one shell holds the director of the other one by its stiffness in its own plane.
#pragma once
#include "shell.hpp"

namespace iga {

struct JointPt { double r[2][2], q[2]; };                               // chart tangents and |r1| hu + |r0| hv of the two sides
struct JointK { double a[2], ad[2], dd[2]; };                           // factors (ad, ar), membrane stiffness A and bending stiffness D of the two sides

template <class T> struct Angle { V<T> t, n[2], m[2], v[2]; T it, i[2], im[2], c, s; };   // n: normals, m: directors
template <class T> inline Angle<T> angle(const V<T> *g, const T (*y)[2], const JointPt &p) {
  Angle<T> F; F.t = g[0] * p.r[0][0] + g[1] * p.r[0][1]; F.it = inv(sqrt(dot(F.t, F.t))); F.t = F.t * F.it;
  for (int k = 0; k < 2; k++) { const V<T> n = cross(g[2 * k], g[2 * k + 1]); F.i[k] = inv(sqrt(dot(n, n))); F.m[k] = F.n[k] = n * F.i[k];
    if (y) { F.v[k] = raise(g + 2 * k, F.n[k], F.i[k], y[k]); const V<T> m = F.n[k] + F.v[k]; F.im[k] = inv(sqrt(dot(m, m))); F.m[k] = m * F.im[k]; } }
  F.c = dot(F.m[0], F.m[1]); F.s = dot(F.t, cross(F.m[0], F.m[1])); return F; }
// out, yb += cb dc + sb ds
template <class T> inline void angle_t(const V<T> *g, const T (*y)[2], const JointPt &p, const Angle<T> &F, const T &cb, const T &sb, V<T> *out, T (*yb)[2]) {
  const V<T> mb[2] = {F.m[1] * cb + cross(F.m[1], F.t) * sb, F.m[0] * cb + cross(F.t, F.m[0]) * sb}; V<T> tb = cross(F.m[0], F.m[1]) * sb;
  for (int k = 0; k < 2; k++) { V<T> nb = mb[k];
    if (y) { nb = (nb - F.m[k] * dot(F.m[k], nb)) * F.im[k]; raise_y(g + 2 * k, F.n[k], F.i[k], nb, yb[k]); raise_g(g + 2 * k, F.n[k], F.i[k], y[k], F.v[k], nb, out + 2 * k); }
    const V<T> w = (nb - F.n[k] * dot(F.n[k], nb)) * F.i[k]; out[2 * k] += cross(g[2 * k + 1], w); out[2 * k + 1] += cross(w, g[2 * k]); }
  tb = (tb - F.t * dot(F.t, tb)) * F.it; out[0] += tb * p.r[0][0]; out[1] += tb * p.r[0][1]; }

template <class T> struct Metric { T L, l[2], J[2], h[2], xd, xr; V<T> t[2], n[2]; };   // l: lengths of the tangents; xd, xr: the sums h / A, h / D
template <class T> inline Metric<T> metric(const V<T> *G, const JointPt &p, const JointK &k) {
  Metric<T> M; for (int s = 0; s < 2; s++) { M.t[s] = G[2 * s] * p.r[s][0] + G[2 * s + 1] * p.r[s][1]; M.l[s] = sqrt(dot(M.t[s], M.t[s])); M.n[s] = cross(G[2 * s], G[2 * s + 1]); M.J[s] = sqrt(dot(M.n[s], M.n[s]));
    M.h[s] = M.J[s] * inv(M.l[s]) * p.q[s]; }
  M.L = M.l[0]; M.xd = M.h[0] * (1 / k.ad[0]) + M.h[1] * (1 / k.ad[1]); M.xr = M.h[0] * (1 / k.dd[0]) + M.h[1] * (1 / k.dd[1]); return M; }

// first derivatives of e with respect to G (may be null), g, j and y (null for two thin shells), and with G also those to A_a, A_b, D_a, D_b
template <class T> inline void joint_gradient(const V<T> *G, const V<T> *g, const V<T> &j, const T (*y)[2], const JointPt &p, const JointK &k, V<T> *SG, V<T> *Sg, V<T> &Sj, T (*Sy)[2], T *SK) {
  const Metric<T> M = metric(G, p, k); const T yd = inv(M.xd), yr = inv(M.xr); Sj = j * (M.L * yd * (2 * k.a[0])); const Angle<T> F = angle<T>(G, nullptr, p), f = angle(g, y, p);
  const T dc = f.c - F.c, ds = f.s - F.s, m = M.L * yr * (2 * k.a[1]), cb = dc * m, sb = ds * m; angle_t(g, y, p, f, cb, sb, Sg, Sy);
  T z[2], zz(0.0), Cb(-cb);
  if (y) { const T il = inv(M.L); for (int s = 0; s < 2; s++) z[s] = (y[s][0] * p.r[s][0] + y[s][1] * p.r[s][1]) * il;
    zz = z[0] * z[0] + z[1] * z[1] - z[0] * z[1] * F.c * 2.0; Cb = Cb - z[0] * z[1] * m;
    for (int s = 0; s < 2; s++) { const T q = (z[s] - F.c * z[1 - s]) * il * m; for (int a = 0; a < 2; a++) Sy[s][a] += q * p.r[s][a]; } }
  if (!SG) return;
  angle_t<T>(G, nullptr, p, F, Cb, -sb, SG, nullptr);
  const T ed = dot(j, j) * yd * k.a[0], er = (dc * dc + ds * ds) * yr * k.a[1], ez = zz * yr * k.a[1], fd = M.L * ed * yd, fr = M.L * (er + ez) * yr;    // e = L (ed + er + ez), ez ~ 1 / L^2;  fd, fr = -de/dxd, -de/dxr
  for (int s = 0; s < 2; s++) {
    const T hb = -(fd * (1 / k.ad[s]) + fr * (1 / k.dd[s])), il = inv(M.l[s]), ij = inv(M.J[s]); T lb = -(M.h[s] * il * hb); if (s == 0) lb += ed + er - ez; const T Jb = il * hb * p.q[s];
    const V<T> t = M.t[s] * (il * lb), n = M.n[s] * (ij * Jb); SG[2 * s] += t * p.r[s][0] + cross(G[2 * s + 1], n); SG[2 * s + 1] += t * p.r[s][1] + cross(n, G[2 * s]);
    SK[s] = fd * M.h[s] * (1 / k.ad[s] / k.ad[s]); SK[2 + s] = fr * M.h[s] * (1 / k.dd[s] / k.dd[s]); } }

// second derivatives with respect to (u, _1, _2) of side a and of side b, and to y of both sides (18 to 21): forward differentiation of the gradient, exact.
// mix: cosine and sine from which the moment of the joint is taken instead of those of g (see hessian in shell.hpp)
template <class T> inline void joint_hessian(const V<T> *G, const V<T> *g, const T (*y)[2], const JointPt &p, const JointK &k, T H[22][22], const double *mix = nullptr) {
  using E = D<T>; const Metric<T> M = metric(G, p, k); const T kd = M.L * inv(M.xd) * (2 * k.a[0]);
  for (int i = 0; i < 22; i++) for (int l = 0; l < 22; l++) H[i][l] = T(0.0);
  for (int a = 0; a < 3; a++) { H[a][a] = H[9 + a][9 + a] = kd; H[a][9 + a] = H[9 + a][a] = -kd; }
  if (k.a[1] == 0) return;
  const Angle<T> F = angle<T>(G, nullptr, p); const T m = M.L * inv(M.xr) * (2 * k.a[1]); auto at = [](int i) { return i < 12 ? i / 6 * 9 + 3 + i % 6 : 6 + i; }; const int n = y ? 16 : 12;
  for (int i = 0; i < n; i++) { V<E> x[4], S[4]; E w[2][2], Sw[2][2]; for (int l = 0; l < 12; l++) x[l / 3][l % 3] = E(g[l / 3][l % 3], T(l == i ? 1.0 : 0.0));
    if (y) for (int l = 0; l < 4; l++) w[l / 2][l % 2] = E(y[l / 2][l % 2], T(12 + l == i ? 1.0 : 0.0));
    const E(*q)[2] = y ? w : nullptr; const Angle<E> f = angle(x, q, p); const E cb((mix ? T(mix[0]) : f.c.v - F.c) * m, f.c.e * m), sb((mix ? T(mix[1]) : f.s.v - F.s) * m, f.s.e * m); angle_t(x, q, p, f, cb, sb, S, Sw);
    for (int l = i; l < n; l++) H[at(i)][at(l)] = H[at(l)][at(i)] = l < 12 ? S[l / 3][l % 3].e : Sw[(l - 12) / 2][l % 2].e; }
  if (y) { const T q = m * inv(M.L * M.L); for (int s = 0; s < 2; s++) for (int r = 0; r < 2; r++) for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) H[18 + 2 * s + a][18 + 2 * r + b] += (s == r ? q : -(q * F.c)) * (p.r[s][a] * p.r[r][b]); } }
}  // namespace iga
