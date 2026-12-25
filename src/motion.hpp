// Forces between two states of a motion, for a time step that keeps the energy and the momentum.
//
// Wanted is a force f(g0, g1) with  f . (g1 - g0) = W(g1) - W(g0)  and no resultant moment on the mean state (g0 + g1) / 2. All strains are made of products: a_al . a_be, a_ab . t, and for the director t
//     t . a_al = y_al,   t . t = 1 .
// For a product the change is exactly that of its linearisation at the means, D(p . q) = p~ . Dq + q~ . Dp with ~ for means. So the linear map
//     dt . a_al~ = dy_al - t~ . da_al,   dt . t~ = 0
// gives the exact change of the director for the exact change of the surface, and with it the strains follow without error: e1 - e0 = B~ (g1 - g0). It turns with the mean state like a derivative does,
// so B~ vanishes for an infinitesimal rotation of the mean state, whatever its lengths are. The force B~' C (e0 + e1) / 2 then has both properties, with no iteration, no quotient of small numbers and no
// condition on the size of the step but that the mean of the two directors does not vanish. For g0 = g1 it is the internal force.
#pragma once
#include "joint.hpp"

namespace iga {

// a surface with the director at a state
template <class T> struct Surface { Forms<T> f; V<T> v, t; };           // v = t - a3
template <class T> inline Surface<T> surface(const V<T> *g, const T *y) { Surface<T> S; S.f = forms(g); if (y) S.v = raise(g, S.f.a3, S.f.i, y); S.t = S.f.a3 + S.v; return S; }
// reverse of the director: out, yb += d(tb . t)
template <class T> inline void director_t(const V<T> *g, const T *y, const Surface<T> &S, const V<T> &tb, V<T> *out, T *yb) {
  if (y) { raise_y(g, S.f.a3, S.f.i, S.v, tb, yb); raise_g(g, S.f.a3, S.f.i, y, S.v, tb, out); }
  const V<T> w = (tb - S.f.a3 * dot(S.f.a3, tb)) * S.f.i; out[0] += cross(g[1], w); out[1] += cross(w, g[0]); }

// the mean state: base vectors, director and the reciprocal vectors r of (a1, a2, t)
template <class T> struct Mean { V<T> g[5], t, r[3];
  void frame() { const V<T> n = cross(g[1], t); const T i = inv(dot(g[0], n)); r[0] = n * i; r[1] = cross(t, g[0]) * i; r[2] = cross(g[0], g[1]) * i; }
  V<T> turn(const T &c1, const T &c2) const { return r[0] * c1 + r[1] * c2; } };      // dt for dt . a_al = c_al

struct Strains { double e[6]; V3 dt; };                                  // B~ applied to a field, and the change of the director
inline Strains strains_of(const Mean<double> &M, const V3 *a, const double (*y)[2]) {
  Strains S; S.dt = M.turn((y ? y[0][0] : 0.0) - dot(M.t, a[0]), (y ? y[0][1] : 0.0) - dot(M.t, a[1]));
  S.e[0] = dot(M.g[0], a[0]); S.e[1] = dot(M.g[1], a[1]); S.e[2] = dot(M.g[0], a[1]) + dot(M.g[1], a[0]);
  for (int k = 0; k < 3; k++) S.e[3 + k] = (dot(a[2 + k], M.t) + dot(M.g[2 + k], S.dt)) * (k < 2 ? -1.0 : -2.0);
  if (y) { S.e[3] += y[1][0]; S.e[4] += y[2][1]; S.e[5] += y[2][0] + y[1][1]; }
  return S; }
// B~' N, the force that belongs to the fields a and y
inline V3 weighted(const V3 *b, const double *N) { return (b[2] * N[3] + b[3] * N[4] + b[4] * (N[5] * 2.0)) * -1.0; }
inline void force_of(const Mean<double> &M, const double *N, V3 *S, double (*Sy)[2]) {
  const V3 R = weighted(M.g, N); const double z[2] = {dot(R, M.r[0]), dot(R, M.r[1])};
  S[0] += M.g[0] * N[0] + M.g[1] * N[2] - M.t * z[0]; S[1] += M.g[1] * N[1] + M.g[0] * N[2] - M.t * z[1];
  for (int k = 0; k < 3; k++) S[2 + k] += M.t * (N[3 + k] * (k < 2 ? -1.0 : -2.0));
  if (Sy) { Sy[0][0] += z[0]; Sy[0][1] += z[1]; Sy[1][0] += N[3]; Sy[2][1] += N[4]; Sy[2][0] += N[5]; Sy[1][1] += N[5]; } }
// derivative of N . B~ a with respect to the mean base vectors (out) and the mean director (returned), at fixed N and a
inline V3 back(const Mean<double> &M, const V3 *a, const Strains &S, const double *N, V3 *out) {
  const V3 R = weighted(M.g, N); const double z[3] = {dot(R, M.r[0]), dot(R, M.r[1]), dot(R, M.r[2])};
  out[0] += a[0] * N[0] + a[1] * N[2] - S.dt * z[0]; out[1] += a[1] * N[1] + a[0] * N[2] - S.dt * z[1];
  for (int k = 0; k < 3; k++) out[2 + k] += S.dt * (N[3 + k] * (k < 2 ? -1.0 : -2.0));
  return weighted(a, N) - a[0] * z[0] - a[1] * z[1] - S.dt * z[2]; }

// ---- joints ---- the same for the energy of joint.hpp. The products are those of the directors m, of the unit vector nu = t x m_a, and of the jump q with the normals: the energy of the opening
//     q . K q = (q.q - b' (c X^-1 + G)^-1 b) / c,   b_s = q . n_s,   G_st = n_s . n_t
// is a function of six products; its mean gradient along the straight line between the two sets of products is integrated by Gauss points, to rounding, as the products hardly change.
template <class T> struct JointIn { V<T> G[4], g[2][4], j[2]; T y[2][2][2], r[2][2], K[6], arm[2]; };       // g, j, y of both states; K: A_a, A_b, D_a, D_b, 1/H_a, 1/H_b
template <class T> struct Frame3 { V<T> r[3]; Frame3(const V<T> &a, const V<T> &b, const V<T> &c) { const V<T> n = cross(b, c); const T i = inv(dot(a, n)); r[0] = n * i; r[1] = cross(c, a) * i; r[2] = cross(a, b) * i; } };
template <class T> inline V<T> mid(const V<T> &a, const V<T> &b) { return (a + b) * 0.5; }

// derivatives of the energy of the opening, without L, with respect to the products (q.q, q.a, q.b, a.a, b.b, a.b)
template <class T> inline void opening(const T *I, const T &c, const T *x, T *l) {
  const T ic = inv(c), A = c + x[0] * I[3], B = x[0] * I[5], C = x[1] * I[5], E = c + x[1] * I[4], id = inv(A * E - B * C), u = x[0] * I[1], v = x[1] * I[2];
  const T w0 = (E * u - B * v) * id, w1 = (A * v - C * u) * id; l[0] = ic * 0.5; l[1] = -(w0 * ic); l[2] = -(w1 * ic); l[3] = w0 * w0 * ic * 0.5; l[4] = w1 * w1 * ic * 0.5; l[5] = w0 * w1 * ic; }

// force that belongs to the base vectors S, the jump Sj and the shear strains Sy
template <class T> inline void joint_mean(const JointIn<T> &I, const JointPt &p, const JointK &k, bool thick, V<T> *S, V<T> &Sj, T (*Sy)[2]) {
  if (k.single) { Sj = project(k, mid(I.j[0], I.j[1])) * (inv(inv(I.K[0]) + inv(I.K[1])) * (2 * k.a[0])); return; }
  T h[2], L, C, Sn; V<T> N[2], ta;                                  // the reference: h, normals
  for (int s = 0; s < 2; s++) { const V<T> t = I.G[2 * s] * I.r[s][0] + I.G[2 * s + 1] * I.r[s][1], n = cross(I.G[2 * s], I.G[2 * s + 1]); const T l = sqrt(dot(t, t)), J = sqrt(dot(n, n)), a = I.r[s][1] * p.s[s][0], b = I.r[s][0] * p.s[s][1];
    h[s] = J * inv(l) * sqrt(a * a + b * b); N[s] = n * inv(J); if (!s) { L = l; ta = t * inv(l); } }
  C = dot(N[0], N[1]); Sn = dot(ta, cross(N[0], N[1]));
  Mean<T> A[2], B[2]; V<T> n[2][2], m[2][2], t[2], nu[2]; T yr[2], e[2], c[2], sn[2];      // frames of the directors and of the normals; the two states
  for (int i = 0; i < 2; i++) { for (int s = 0; s < 2; s++) { const Surface<T> F = surface(I.g[i] + 2 * s, thick ? I.y[i][s] : static_cast<const T *>(nullptr)); n[i][s] = F.f.a3; m[i][s] = F.t; }
    t[i] = I.g[i][0] * I.r[0][0] + I.g[i][1] * I.r[0][1]; e[i] = inv(dot(t[i], t[i])); nu[i] = cross(t[i], m[i][0]) * sqrt(e[i]); yr[i] = I.y[i][0][0] * I.r[0][0] + I.y[i][0][1] * I.r[0][1]; c[i] = dot(m[i][0], m[i][1]); sn[i] = dot(nu[i], m[i][1]); }
  for (int s = 0; s < 2; s++) { for (int a = 0; a < 2; a++) A[s].g[a] = B[s].g[a] = mid(I.g[0][2 * s + a], I.g[1][2 * s + a]); A[s].t = mid(m[0][s], m[1][s]); B[s].t = mid(n[0][s], n[1][s]); A[s].frame(); if (thick) B[s].frame(); else B[s] = A[s]; }
  V<T> mb[2], nb[2], tb; const T kr = inv(h[0] * inv(I.K[2]) + h[1] * inv(I.K[3])) * L * (2 * k.a[1]); T yrb(0.0);
  const T cb = k.plane ? T(0.0) : ((c[0] + c[1]) * 0.5 - C) * kr, sb = ((sn[0] + sn[1]) * 0.5 - Sn) * kr;
  if (k.a[1] != 0) { const V<T> v = mid(nu[0], nu[1]), tm = mid(t[0], t[1]); const Frame3<T> F(v, A[0].t, tm); const V<T> q = A[1].t * sb; const T h1 = dot(q, F.r[0]), h2 = dot(q, F.r[1]), h3 = dot(q, F.r[2]);
    mb[0] += A[1].t * cb - v * h2; mb[1] += A[0].t * cb + v * sb; tb += v * (h3 * -1.0);
    if (thick) { yrb = -(h1 * (yr[0] + yr[1]) * (e[0] + e[1]) * 0.25); tb += tm * (h1 * (yr[0] * yr[0] + yr[1] * yr[1]) * e[0] * e[1] * 0.5); } }
  Sj = V<T>();
  if (k.a[0] != 0) { const double i2 = 0.5 / k.a[0]; const bool arms = k.arms(); T x[2], P[2][6], l[6]; V<T> q[2], w[2][2]; const T cc = (h[0] * inv(I.K[0]) + h[1] * inv(I.K[1])) * i2;
    for (int s = 0; s < 2; s++) x[s] = (h[s] * h[s] * h[s] * inv(I.K[2 + s]) * (1 / k.f[s]) + h[s] * I.K[4 + s]) * i2;
    for (int i = 0; i < 2; i++) { q[i] = I.j[i]; if (arms) q[i] += (m[i][0] - N[0]) * I.arm[0] - (m[i][1] - N[1]) * I.arm[1]; q[i] = project(k, q[i]); for (int s = 0; s < 2; s++) w[i][s] = project(k, k.fixed ? N[k.ground ? 0 : s] : n[i][k.ground ? 0 : s]);
      P[i][0] = dot(q[i], q[i]); P[i][1] = dot(q[i], w[i][0]); P[i][2] = dot(q[i], w[i][1]); P[i][3] = dot(w[i][0], w[i][0]); P[i][4] = dot(w[i][1], w[i][1]); P[i][5] = dot(w[i][0], w[i][1]); }
    static const double at[2] = {0.069431844202973712, 0.33000947820757187}, by[2] = {0.17392742256872693, 0.32607257743127307}; for (T &a : l) a = T(0.0);
    for (int a = 0; a < 4; a++) { const double z = a < 2 ? at[a] : 1 - at[a - 2]; T J[6], d[6]; for (int b = 0; b < 6; b++) J[b] = P[0][b] * (1 - z) + P[1][b] * z; opening(J, cc, x, d); for (int b = 0; b < 6; b++) l[b] += d[b] * by[a % 2]; }
    const V<T> qm = mid(q[0], q[1]), w0 = mid(w[0][0], w[1][0]), w1 = mid(w[0][1], w[1][1]); Sj = project(k, qm * (l[0] * 2.0) + w0 * l[1] + w1 * l[2]) * L;
    if (!k.fixed) { nb[0] += project(k, qm * l[1] + w0 * (l[3] * 2.0) + w1 * l[5]) * L; nb[k.ground ? 0 : 1] += project(k, qm * l[2] + w1 * (l[4] * 2.0) + w0 * l[5]) * L; }
    if (arms) { mb[0] += Sj * I.arm[0]; mb[1] += Sj * (I.arm[1] * -1.0); } }
  for (int s = 0; s < 2; s++) for (int a = 0; a < 2; a++) { const T u = dot(mb[s], A[s].r[a]), v = dot(nb[s], B[s].r[a]); S[2 * s + a] += A[s].t * (u * -1.0) + B[s].t * (v * -1.0); if (thick) Sy[s][a] += u; }
  for (int a = 0; a < 2; a++) { S[a] += tb * I.r[0][a]; if (thick) Sy[0][a] += yrb * I.r[0][a]; }
  if (thick && !k.plane) { const T il = inv(L); T z[2]; for (int s = 0; s < 2; s++) z[s] = ((I.y[0][s][0] + I.y[1][s][0]) * I.r[s][0] + (I.y[0][s][1] + I.y[1][s][1]) * I.r[s][1]) * il * 0.5;
    for (int s = 0; s < 2; s++) for (int a = 0; a < 2; a++) Sy[s][a] += (z[s] - C * z[1 - s]) * il * kr * I.r[s][a]; } }
}  // namespace iga
