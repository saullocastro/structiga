// Kirchhoff-Love shell at one point of the surface.
//
// Everything is a function of the derivatives of the reference position X and of the deformed position x with respect to
// the parameters, in the order  _1, _2, _11, _22, _12  (15 numbers each, G and g). The strains in the coordinates of the
// surface are s = q(g) - q(G),  q = (a1.a1/2, a2.a2/2, a1.a2, -a11.a3, -a22.a3, -2 a12.a3), so that a fibre at the distance z
// along the normal has the strain membrane + z bending. The energy per du dv is W(G, g) = s' Ch(G) s / 2, where Ch contains the
// area ratio J and the rotation from the local orthonormal frame, in which A, B, D are given.
//
// The functions are templates of the number type: with dual numbers they give the derivatives of the matrices.
#pragma once
#include "num.hpp"

namespace iga {

struct Material {
  double C[6][6];                // [A B; B D] in the frame f1, f2 (the rotation by a constant angle is done before)
  bool vec = false;              // f1: projection of m on the surface, or along A1
  V3 m;
};

template <class T> struct Forms { T q[6]; V<T> a3; T j, i; };
template <class T> inline Forms<T> forms(const V<T> *g) {
  Forms<T> F; const V<T> n = cross(g[0], g[1]); F.j = sqrt(dot(n, n)); F.i = inv(F.j); F.a3 = n * F.i;
  F.q[0] = dot(g[0], g[0]) * 0.5; F.q[1] = dot(g[1], g[1]) * 0.5; F.q[2] = dot(g[0], g[1]);
  F.q[3] = -dot(g[2], F.a3); F.q[4] = -dot(g[3], F.a3); F.q[5] = dot(g[4], F.a3) * -2.0; return F; }

// out += sum_I n_I dq_I/dg
template <class T> inline void forms_t(const V<T> *g, const Forms<T> &F, const T *n, V<T> *out) {
  out[0] += g[0] * n[0] + g[1] * n[2]; out[1] += g[1] * n[1] + g[0] * n[2];
  const V<T> r = (g[2] * n[3] + g[3] * n[4] + g[4] * (n[5] * 2.0)) * -1.0;
  out[2] += F.a3 * (-n[3]); out[3] += F.a3 * (-n[4]); out[4] += F.a3 * (n[5] * -2.0);
  const V<T> w = (r - F.a3 * dot(F.a3, r)) * F.i; out[0] += cross(g[1], w); out[1] += cross(w, g[0]); }

// local frame f1, f2, a3 and the components c[i][al] = f_i . A^al
template <class T> struct Frame { V<T> f1, f2, h; T hi, c[2][2]; };
template <class T> inline Frame<T> frame(const V<T> *G, const Forms<T> &F, const Material &M) {
  Frame<T> R; const V<T> m(M.m); R.h = M.vec ? m - F.a3 * dot(m, F.a3) : G[0]; R.hi = inv(sqrt(dot(R.h, R.h))); R.f1 = R.h * R.hi; R.f2 = cross(F.a3, R.f1);
  const T a = dot(G[0], R.f1), b = dot(G[0], R.f2), c = dot(G[1], R.f1), d = dot(G[1], R.f2);      // the determinant is J
  R.c[0][0] = d * F.i; R.c[0][1] = -(b * F.i); R.c[1][0] = -(c * F.i); R.c[1][1] = a * F.i; return R; }
template <class T> inline void turn(const T c[2][2], T t[3][3]) {
  for (int i = 0; i < 2; i++) { t[i][0] = c[i][0] * c[i][0]; t[i][1] = c[i][1] * c[i][1]; t[i][2] = c[i][0] * c[i][1]; }
  t[2][0] = c[0][0] * c[1][0] * 2.0; t[2][1] = c[0][1] * c[1][1] * 2.0; t[2][2] = c[0][0] * c[1][1] + c[0][1] * c[1][0]; }

template <class T> inline void stiffness(const T t[3][3], const T &J, const Material &M, T Ch[6][6]) {
  for (int a = 0; a < 2; a++) for (int b = a; b < 2; b++) { T H[3][3];
    for (int i = 0; i < 3; i++) for (int l = 0; l < 3; l++) { H[i][l] = T(0.0); for (int k = 0; k < 3; k++) H[i][l] += t[k][l] * M.C[3 * a + i][3 * b + k]; H[i][l] = H[i][l] * J; }
    for (int i = 0; i < 3; i++) for (int l = 0; l < 3; l++) { T s(0.0); for (int k = 0; k < 3; k++) s += t[k][i] * H[k][l]; Ch[3 * a + i][3 * b + l] = s; if (a != b) Ch[3 * b + l][3 * a + i] = s; } } }

// first derivatives of the energy with respect to G and g, and to C (6 x 6, symmetric); SG and SC may be null
template <class T> inline void gradient(const V<T> *G, const V<T> *g, const Material &M, V<T> *SG, V<T> *Sg, T *SC = nullptr) {
  const Forms<T> F = forms(G), f = forms(g); const Frame<T> R = frame(G, F, M); T t[3][3], s[6], l[6], n[6], N[6]; turn(R.c, t);
  for (int i = 0; i < 6; i++) s[i] = f.q[i] - F.q[i];
  for (int a = 0; a < 2; a++) for (int i = 0; i < 3; i++) l[3 * a + i] = t[i][0] * s[3 * a] + t[i][1] * s[3 * a + 1] + t[i][2] * s[3 * a + 2];
  for (int i = 0; i < 6; i++) { n[i] = T(0.0); for (int k = 0; k < 6; k++) n[i] += l[k] * M.C[i][k]; }          // forces and moments in the frame
  for (int a = 0; a < 2; a++) for (int i = 0; i < 3; i++) N[3 * a + i] = (t[0][i] * n[3 * a] + t[1][i] * n[3 * a + 1] + t[2][i] * n[3 * a + 2]) * F.j;
  if (SC) for (int i = 0; i < 6; i++) for (int k = 0; k < 6; k++) SC[6 * i + k] = l[i] * l[k] * F.j * 0.5;
  forms_t(g, f, N, Sg); if (!SG) return;
  T Jb(0.0); for (int i = 0; i < 6; i++) { N[i] = -N[i]; Jb += l[i] * n[i]; } forms_t(G, F, N, SG); Jb = Jb * 0.5;
  // reverse sweep through c, the frame and J:  cb = dW/dc = 2 J (N c E + M c K),  L = c^-1,  Lb = -c' cb c'
  T cb[2][2], Lb[2][2];
  for (int i = 0; i < 2; i++) for (int k = 0; k < 2; k++) { cb[i][k] = T(0.0);
    for (int a = 0; a < 2; a++) { const T *e = s + 3 * a, *r = n + 3 * a;
      for (int j = 0; j < 2; j++) { const T u = (k == 0 ? R.c[j][0] * e[0] + R.c[j][1] * e[2] * 0.5 : R.c[j][0] * e[2] * 0.5 + R.c[j][1] * e[1]); cb[i][k] += (i == j ? r[i] : r[2]) * u; } }
    cb[i][k] = cb[i][k] * F.j * 2.0; }
  for (int a = 0; a < 2; a++) for (int i = 0; i < 2; i++) { Lb[a][i] = T(0.0); for (int k = 0; k < 2; k++) for (int b = 0; b < 2; b++) Lb[a][i] += R.c[k][a] * cb[k][b] * R.c[i][b]; Lb[a][i] = -Lb[a][i]; }
  for (int a = 0; a < 2; a++) SG[a] += R.f1 * Lb[a][0] + R.f2 * Lb[a][1];
  V<T> f1b = G[0] * Lb[0][0] + G[1] * Lb[1][0]; const V<T> f2b = G[0] * Lb[0][1] + G[1] * Lb[1][1];
  V<T> a3b = cross(R.f1, f2b); f1b += cross(f2b, F.a3); const V<T> hb = (f1b - R.f1 * dot(R.f1, f1b)) * R.hi;
  if (M.vec) { const V<T> m(M.m); a3b = a3b - m * dot(F.a3, hb) - hb * dot(m, F.a3); } else SG[0] += hb;
  const V<T> nb = (a3b - F.a3 * dot(F.a3, a3b)) * F.i + F.a3 * Jb; SG[0] += cross(G[1], nb); SG[1] += cross(nb, G[0]); }

// second derivatives of the energy with respect to g, symmetric: material part E' Ch E, and forces times second derivatives of q.
// The forces belong to the strains f(g) - f(G), or to the strains sm if they are given (Newton with mixed integration points, see energy.cpp)
template <class T> inline void hessian(const V<T> *G, const V<T> *g, const Material &M, T H[15][15], const T *sm = nullptr) {
  const Forms<T> F = forms(G), f = forms(g); const Frame<T> R = frame(G, F, M); T t[3][3], Ch[6][6], n[6], E[6][15], CE[6][15]; turn(R.c, t); stiffness(t, F.j, M, Ch);
  for (int i = 0; i < 6; i++) { n[i] = T(0.0); for (int k = 0; k < 6; k++) n[i] += Ch[i][k] * (sm ? sm[k] : f.q[k] - F.q[k]); }
  // rows of E; only the entries that are not zero: membrane 0-5, bending 0-5 and the block of its own second derivative
  for (int I = 0; I < 6; I++) { T u[6]; for (int k = 0; k < 6; k++) u[k] = T(k == I ? 1.0 : 0.0); V<T> r[5]; forms_t(g, f, u, r); for (int k = 0; k < 15; k++) E[I][k] = r[k / 3][k % 3]; }
  for (int i = 0; i < 6; i++) for (int k = 0; k < 15; k++) { T s(0.0);
    if (k < 6) for (int l = 0; l < 6; l++) s += Ch[i][l] * E[l][k]; else { const int l = k / 3 + 1; s = Ch[i][l] * E[l][k]; }
    CE[i][k] = s; }
  for (int k = 0; k < 15; k++) for (int l = k; l < 15; l++) { T s(0.0);
    if (k < 6) for (int i = 0; i < 6; i++) s += E[i][k] * CE[i][l]; else { const int i = k / 3 + 1; s = E[i][k] * CE[i][l]; }
    H[k][l] = s; }
  for (int k = 0; k < 3; k++) { H[k][k] += n[0]; H[3 + k][3 + k] += n[1]; H[k][3 + k] += n[2]; }
  // d a3 = P dn / j,  dn = da1 x a2 + a1 x da2;  Nm[al][r][k] = d n_r / d a_al,k
  T Nm[2][3][3]; const V<T> &a1 = g[0], &a2 = g[1], &a3 = f.a3; const T z(0.0);
  const T A[2][3][3] = {{{z, a2[2], -a2[1]}, {-a2[2], z, a2[0]}, {a2[1], -a2[0], z}}, {{z, -a1[2], a1[1]}, {a1[2], z, -a1[0]}, {-a1[1], a1[0], z}}};
  for (int al = 0; al < 2; al++) for (int k = 0; k < 3; k++) { V<T> c(A[al][0][k], A[al][1][k], A[al][2][k]); c = (c - a3 * dot(a3, c)) * f.i; for (int r = 0; r < 3; r++) Nm[al][r][k] = c[r]; }
  const T mm[3] = {n[3], n[4], n[5] * 2.0};
  for (int al = 0; al < 2; al++) for (int k = 0; k < 3; k++) for (int b = 0; b < 3; b++) for (int r = 0; r < 3; r++) H[3 * al + k][6 + 3 * b + r] += -(mm[b] * Nm[al][r][k]);
  // v . d2 a3 with v = -m_ab a_ab:  Hessian of v.n/|n| contracted twice with dn, and its gradient w contracted with d2 n
  const V<T> v = (g[2] * mm[0] + g[3] * mm[1] + g[4] * mm[2]) * -1.0; const T va = dot(v, a3); const V<T> w = (v - a3 * va) * f.i;
  T Q[2][3][3];                  // Hessian times dn/da, built from P dn / j (Nm) and a3 . dn / j
  for (int al = 0; al < 2; al++) for (int k = 0; k < 3; k++) { const V<T> c(Nm[al][0][k], Nm[al][1][k], Nm[al][2][k]), o(A[al][0][k], A[al][1][k], A[al][2][k]);
    const T vc = dot(v, c), h = dot(a3, o) * f.i;       // full: -(v a3' + a3 v' + va I - 3 va a3 a3') dn / j^2, split into dn = j c + (a3.dn) a3
    const V<T> q = ((v - a3 * va) * h + a3 * vc + c * va) * (-f.i); for (int r = 0; r < 3; r++) Q[al][r][k] = q[r]; }
  for (int al = 0; al < 2; al++) for (int be = al; be < 2; be++) for (int k = 0; k < 3; k++) for (int l = (al == be ? k : 0); l < 3; l++) { T s(0.0); for (int r = 0; r < 3; r++) s += A[al][r][k] * Q[be][r][l]; H[3 * al + k][3 * be + l] += s; }
  H[0][4] += w[2]; H[0][5] += -w[1]; H[1][3] += -w[2]; H[1][5] += w[0]; H[2][3] += w[1]; H[2][4] += -w[0];
  for (int k = 0; k < 15; k++) for (int l = 0; l < k; l++) H[k][l] = H[l][k]; }

// Kinetic energy per du dv as a bilinear form of (v, v_1, v_2): I0 mass per area, I1 first and I2 second moment of the density
template <class T> inline void mass(const V<T> &A1, const V<T> &A2, const double *I, T M[9][9]) {
  const V<T> n = cross(A1, A2); const T J = sqrt(dot(n, n)), i = inv(J); const V<T> a3 = n * i; T L[3][6];
  for (int k = 0; k < 6; k++) { V<T> e; e[k % 3] = T(1.0); V<T> c = k < 3 ? cross(e, A2) : cross(A1, e); c = (c - a3 * dot(a3, c)) * i; for (int r = 0; r < 3; r++) L[r][k] = c[r]; }
  for (int k = 0; k < 9; k++) for (int l = 0; l < 9; l++) M[k][l] = T(0.0);
  for (int k = 0; k < 3; k++) { M[k][k] = J * I[0]; for (int l = 0; l < 6; l++) M[k][3 + l] = M[3 + l][k] = J * L[k][l] * I[1]; }
  for (int k = 0; k < 6; k++) for (int l = 0; l < 6; l++) { T s(0.0); for (int r = 0; r < 3; r++) s += L[r][k] * L[r][l]; M[3 + k][3 + l] = s * J * I[2]; } }

// Loads: virtual work per du dv (surface), per dt along an edge, or at a point:  c[0].dx + c[1].dx_1 + c[2].dx_2.
enum class Load { Surface, Follower, Pressure, Edge, Moment, Point };
template <class T> inline void load(Load k, const double *p, int along, const V<T> &A1, const V<T> &A2, const V<T> &a1, const V<T> &a2, V<T> c[3]) {
  const V<T> F(V3(p[0], p[1], p[2])); c[0] = c[1] = c[2] = V<T>(); const V<T> &At = along ? A2 : A1;
  switch (k) {
    case Load::Surface: { const V<T> n = cross(A1, A2); c[0] = F * sqrt(dot(n, n)); break; }               // force per reference area
    case Load::Follower: c[0] = cross(a1, a2) * p[0]; break;                                                 // pressure on the deformed area, along a3
    case Load::Pressure: c[0] = cross(A1, A2) * p[0]; break;                                                 // the same with the normal and area of the reference
    case Load::Edge: c[0] = F * sqrt(dot(At, At)); break;                                                    // force per reference length
    case Load::Moment: {                                                                                     // m per reference length about the tangent t: m da3 . (t x a3)
      const V<T> &at = along ? a2 : a1, n = cross(a1, a2); const T i = inv(sqrt(dot(n, n))); const V<T> a3 = n * i, nu = cross(at, a3) * inv(sqrt(dot(at, at)));
      const V<T> w = nu * (i * sqrt(dot(At, At)) * p[0]); c[1] = cross(a2, w); c[2] = cross(w, a1); break; }
    case Load::Point: c[0] = F; } }
}  // namespace iga
