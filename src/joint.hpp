// Penalty coupling of two patches a and b at one point of a common curve.
//
// Inputs: the base vectors of the reference, G = (A1, A2 of a, A1, A2 of b), and of the deformed surfaces, g, and the jump of the displacements
// j = u_a - u_b. The curve has the tangent T = r[0] a1 + r[1] a2 in the chart of each side, r = d(u, v)/dt. With the unit tangent t of side a and the unit
// normals n_a, n_b, the angle between the patches is given by its cosine and sine, c = n_a . n_b and s = t . (n_a x n_b). The energy per dt is
//     e = L [ kd |j|^2 + kr ((c - C)^2 + (s - S)^2) ] / 2,     L = |T_a|,
// where capitals are the reference. For a change delta of the angle the second bracket is 4 sin^2(delta / 2): zero only if the angle is kept, for rotations of any size.
//     kd = 2 ad / (h_a / A_a + h_b / A_b),  kr = 2 ar / (h_a / D_a + h_b / D_b):
// two springs in series, so that the softer or coarser side decides, without a switch that would have no derivative. h is the width of the element across the curve:
// an element of the size (hu, hv) in the chart has h = J (|r1| hu + |r0| hv) / |T|.
#pragma once
#include "num.hpp"

namespace iga {

struct JointPt { double r[2][2], q[2]; };                               // chart tangents and |r1| hu + |r0| hv of the two sides
struct JointK { double a[2], ad[2], dd[2]; };                           // factors (ad, ar), membrane stiffness A and bending stiffness D of the two sides

template <class T> struct Angle { V<T> t, n[2]; T it, i[2], c, s; };
template <class T> inline Angle<T> angle(const V<T> *g, const JointPt &p) {
  Angle<T> F; F.t = g[0] * p.r[0][0] + g[1] * p.r[0][1]; F.it = inv(sqrt(dot(F.t, F.t))); F.t = F.t * F.it;
  for (int k = 0; k < 2; k++) { const V<T> n = cross(g[2 * k], g[2 * k + 1]); F.i[k] = inv(sqrt(dot(n, n))); F.n[k] = n * F.i[k]; }
  F.c = dot(F.n[0], F.n[1]); F.s = dot(F.t, cross(F.n[0], F.n[1])); return F; }
// out += cb dc/dg + sb ds/dg
template <class T> inline void angle_t(const V<T> *g, const JointPt &p, const Angle<T> &F, const T &cb, const T &sb, V<T> *out) {
  const V<T> nb[2] = {F.n[1] * cb + cross(F.n[1], F.t) * sb, F.n[0] * cb + cross(F.t, F.n[0]) * sb}; V<T> tb = cross(F.n[0], F.n[1]) * sb;
  for (int k = 0; k < 2; k++) { const V<T> w = (nb[k] - F.n[k] * dot(F.n[k], nb[k])) * F.i[k]; out[2 * k] += cross(g[2 * k + 1], w); out[2 * k + 1] += cross(w, g[2 * k]); }
  tb = (tb - F.t * dot(F.t, tb)) * F.it; out[0] += tb * p.r[0][0]; out[1] += tb * p.r[0][1]; }

template <class T> struct Metric { T L, l[2], J[2], h[2], xd, xr; V<T> t[2], n[2]; };   // l: lengths of the tangents; xd, xr: the sums h / A, h / D
template <class T> inline Metric<T> metric(const V<T> *G, const JointPt &p, const JointK &k) {
  Metric<T> M; for (int s = 0; s < 2; s++) { M.t[s] = G[2 * s] * p.r[s][0] + G[2 * s + 1] * p.r[s][1]; M.l[s] = sqrt(dot(M.t[s], M.t[s])); M.n[s] = cross(G[2 * s], G[2 * s + 1]); M.J[s] = sqrt(dot(M.n[s], M.n[s]));
    M.h[s] = M.J[s] * inv(M.l[s]) * p.q[s]; }
  M.L = M.l[0]; M.xd = M.h[0] * (1 / k.ad[0]) + M.h[1] * (1 / k.ad[1]); M.xr = M.h[0] * (1 / k.dd[0]) + M.h[1] * (1 / k.dd[1]); return M; }

// first derivatives of e with respect to G (may be null), g and j, and with G also those to A_a, A_b, D_a, D_b
template <class T> inline void joint_gradient(const V<T> *G, const V<T> *g, const V<T> &j, const JointPt &p, const JointK &k, V<T> *SG, V<T> *Sg, V<T> &Sj, T *SK) {
  const Metric<T> M = metric(G, p, k); const T yd = inv(M.xd), yr = inv(M.xr); Sj = j * (M.L * yd * (2 * k.a[0])); const Angle<T> F = angle(G, p), f = angle(g, p);
  const T dc = f.c - F.c, ds = f.s - F.s, m = M.L * yr * (2 * k.a[1]), cb = dc * m, sb = ds * m; angle_t(g, p, f, cb, sb, Sg); if (!SG) return;
  angle_t(G, p, F, -cb, -sb, SG);
  const T ed = dot(j, j) * yd * k.a[0], er = (dc * dc + ds * ds) * yr * k.a[1], fd = M.L * ed * yd, fr = M.L * er * yr;    // e = L (ed + er);  fd, fr = -de/dxd, -de/dxr
  for (int s = 0; s < 2; s++) {
    const T hb = -(fd * (1 / k.ad[s]) + fr * (1 / k.dd[s])), il = inv(M.l[s]), ij = inv(M.J[s]); T lb = -(M.h[s] * il * hb); if (s == 0) lb += ed + er; const T Jb = il * hb * p.q[s];
    const V<T> t = M.t[s] * (il * lb), n = M.n[s] * (ij * Jb); SG[2 * s] += t * p.r[s][0] + cross(G[2 * s + 1], n); SG[2 * s + 1] += t * p.r[s][1] + cross(n, G[2 * s]);
    SK[s] = fd * M.h[s] * (1 / k.ad[s] / k.ad[s]); SK[2 + s] = fr * M.h[s] * (1 / k.dd[s] / k.dd[s]); } }

// second derivatives with respect to (u, _1, _2) of side a and of side b: forward differentiation of the gradient, exact.
// mix: cosine and sine from which the moment of the joint is taken instead of those of g (see hessian in shell.hpp)
template <class T> inline void joint_hessian(const V<T> *G, const V<T> *g, const JointPt &p, const JointK &k, T H[18][18], const double *mix = nullptr) {
  using E = D<T>; const Metric<T> M = metric(G, p, k); const T kd = M.L * inv(M.xd) * (2 * k.a[0]);
  for (int i = 0; i < 18; i++) for (int l = 0; l < 18; l++) H[i][l] = T(0.0);
  for (int a = 0; a < 3; a++) { H[a][a] = H[9 + a][9 + a] = kd; H[a][9 + a] = H[9 + a][a] = -kd; }
  if (k.a[1] == 0) return;
  const Angle<T> F = angle(G, p); const T m = M.L * inv(M.xr) * (2 * k.a[1]); auto at = [](int i) { return i / 6 * 9 + 3 + i % 6; };
  for (int i = 0; i < 12; i++) { V<E> x[4], S[4]; for (int l = 0; l < 12; l++) x[l / 3][l % 3] = E(g[l / 3][l % 3], T(l == i ? 1.0 : 0.0));
    const Angle<E> f = angle(x, p); const E cb((mix ? T(mix[0]) : f.c.v - F.c) * m, f.c.e * m), sb((mix ? T(mix[1]) : f.s.v - F.s) * m, f.s.e * m); angle_t(x, p, f, cb, sb, S);
    for (int l = i; l < 12; l++) H[at(i)][at(l)] = H[at(l)][at(i)] = S[l / 3][l % 3].e; } }
}  // namespace iga
