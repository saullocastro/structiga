// Shell at one point of the surface: Kirchhoff-Love, and with two more fields the Reissner-Mindlin shell.
//
// Everything is a function of the derivatives of the reference position X and of the deformed position x with respect to
// the parameters, in the order  _1, _2, _11, _22, _12  (15 numbers each, G and g). The strains in the coordinates of the
// surface are s = q(g) - q(G),  q = (a1.a1/2, a2.a2/2, a1.a2, -a11.a3, -a22.a3, -2 a12.a3), so that a fibre at the distance z
// along the normal has the strain membrane + z bending. The energy per du dv is W(G, g) = s' Ch(G) s / 2, where Ch contains the
// area ratio J and the rotation from the local orthonormal frame, in which A, B, D are given.
//
// With transverse shear, the unknowns y_al are the covariant components of the transverse shear strain, y_al = a_al . t, of the unit director
//     t = y_al a^al + (1 - y_al y_be a^al.a^be)^(1/2) a3.
// The curvatures are those of the director, a_al . t_be = (y_al)_be - a_al,be . t: t takes the place of a3 in q, and the derivatives of y are added.
// This is exact for rotations and shear angles of any size below a right angle. It must be: the slope of the surface against the director is held by the
// shear stiffness alone, so a small error in the angle that works on the moment, as that of a director linear in y, acts there as a load, and
// deforms a panel soft in shear in a zone as thin as the mesh allows. A given director T is y_al = a_al . T, linear in the displacements.
// The components y do not change in a rigid motion. The energy gains J y' c' S c y / 2.
//
// The functions are templates of the number type: with dual numbers they give the derivatives of the matrices.
#pragma once
#include "num.hpp"

namespace iga {

template <class N> struct MaterialOf {      // N: symbols in the programs of energy.cpp
  N C[6][6];                     // [A B; B D] in the frame f1, f2 (the rotation by a constant angle is done before)
  N S[2][2];                     // transverse shear stiffness in the same frame
  N heat[6] = {};                // forces and moments of the temperature, in the same frame: N = C e - heat
  bool vec = false;              // f1: projection of m on the surface, or along A1
  V<N> m;
};
using Material = MaterialOf<double>;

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
template <class T, class W> inline Frame<T> frame(const V<T> *G, const Forms<T> &F, const MaterialOf<W> &M) {
  Frame<T> R; const V<T> m(M.m); R.h = M.vec ? m - F.a3 * dot(m, F.a3) : G[0]; R.hi = inv(sqrt(dot(R.h, R.h))); R.f1 = R.h * R.hi; R.f2 = cross(F.a3, R.f1);
  const T a = dot(G[0], R.f1), b = dot(G[0], R.f2), c = dot(G[1], R.f1), d = dot(G[1], R.f2);      // the determinant is J
  R.c[0][0] = d * F.i; R.c[0][1] = -(b * F.i); R.c[1][0] = -(c * F.i); R.c[1][1] = a * F.i; return R; }
template <class T> inline void turn(const T c[2][2], T t[3][3]) {
  for (int i = 0; i < 2; i++) { t[i][0] = c[i][0] * c[i][0]; t[i][1] = c[i][1] * c[i][1]; t[i][2] = c[i][0] * c[i][1]; }
  t[2][0] = c[0][0] * c[1][0] * 2.0; t[2][1] = c[0][1] * c[1][1] * 2.0; t[2][2] = c[0][0] * c[1][1] + c[0][1] * c[1][0]; }

template <class T, class W> inline void stiffness(const T t[3][3], const T &J, const MaterialOf<W> &M, T Ch[6][6]) {
  for (int a = 0; a < 2; a++) for (int b = a; b < 2; b++) { T H[3][3];
    for (int i = 0; i < 3; i++) for (int l = 0; l < 3; l++) { H[i][l] = T(0.0); for (int k = 0; k < 3; k++) H[i][l] += t[k][l] * M.C[3 * a + i][3 * b + k]; H[i][l] = H[i][l] * J; }
    for (int i = 0; i < 3; i++) for (int l = 0; l < 3; l++) { T s(0.0); for (int k = 0; k < 3; k++) s += t[k][i] * H[k][l]; Ch[3 * a + i][3 * b + l] = s; if (a != b) Ch[3 * b + l][3 * a + i] = s; } } }

// Shear fields at a point: y[0] = (y_1, y_2), y[1] and y[2] their derivatives _1 and _2.
// raise: v = t - a3, for the unit normal a3 and i = 1 / |a1 x a2|; its reverse in two parts, out, yb += d(vb . v)
template <class T> inline V<T> raise(const V<T> *g, const V<T> &a3, const T &i, const T *y) { const V<T> s = cross(g[1] * y[0] - g[0] * y[1], a3) * i; const T q = dot(s, s); return s - a3 * (q * inv(sqrt(T(1.0) - q) + T(1.0))); }
template <class T> struct Tilted { T e; V<T> p, b; };                    // t . a3 - 1, a3 x b / |a1 x a2|, and b: vb with the part of the root that acts along the surface
template <class T> inline Tilted<T> tilted(const V<T> &a3, const T &i, const V<T> &v, const V<T> &vb) { Tilted<T> r; r.e = dot(v, a3); r.b = vb - (v - a3 * r.e) * (dot(vb, a3) * inv(r.e + T(1.0))); r.p = cross(a3, r.b) * i; return r; }
template <class T> inline void raise_y(const V<T> *g, const V<T> &a3, const T &i, const V<T> &v, const V<T> &vb, T *yb) { const V<T> p = tilted(a3, i, v, vb).p; yb[0] += dot(p, g[1]); yb[1] += dot(p, g[0]) * -1.0; }
template <class T> inline void raise_g(const V<T> *g, const V<T> &a3, const T &i, const T *y, const V<T> &v, const V<T> &vb, V<T> *out) {
  const Tilted<T> r = tilted(a3, i, v, vb); const V<T> x = cross(r.b, g[1] * y[0] - g[0] * y[1]) * i + vb * r.e, w = ((x - a3 * dot(a3, x)) - a3 * (dot(r.b, v) - dot(r.b, a3) * r.e)) * i;
  out[1] += r.p * y[0] + cross(w, g[0]); out[0] += r.p * -y[1] + cross(g[1], w); }

// strains in the coordinates of the surface; v belongs to y
template <class T> inline void strain(const Forms<T> &F, const V<T> *g, const Forms<T> &f, const T (*y)[2], T *s, V<T> &v) {
  for (int i = 0; i < 6; i++) s[i] = f.q[i] - F.q[i];
  if (!y) return;
  v = raise(g, f.a3, f.i, y[0]); s[3] += y[1][0] - dot(g[2], v); s[4] += y[2][1] - dot(g[3], v); s[5] += y[2][0] + y[1][1] - dot(g[4], v) * 2.0; }

// out, Sy += sum_I N_I ds_I/d(g, y) for the strains s of strain() with y
template <class T> inline void strain_t(const V<T> *g, const Forms<T> &f, const T (*y)[2], const V<T> &v, const T *N, V<T> *Sg, T (*Sy)[2]) {
  if (y) { const V<T> r = (g[2] * N[3] + g[3] * N[4] + g[4] * (N[5] * 2.0)) * -1.0; raise_y(g, f.a3, f.i, v, r, Sy[0]); raise_g(g, f.a3, f.i, y[0], v, r, Sg);
    Sg[2] += v * -N[3]; Sg[3] += v * -N[4]; Sg[4] += v * (N[5] * -2.0); Sy[1][0] += N[3]; Sy[2][1] += N[4]; Sy[2][0] += N[5]; Sy[1][1] += N[5]; }
  forms_t(g, f, N, Sg); }

// first derivatives of the energy with respect to G, g, y, and to C (6 x 6, symmetric) and S (2 x 2); y, SG and SC may be null.
// `more`: strains that are added to those of g, and Sm: the derivatives with respect to them. With `given` the function is not the energy but given . (strains in the frame f1, f2: 6, then the 2 of the shear).
// With `heat` it is the density heat . strains, linear in the strains: the work of the temperature. SC then has the derivatives with respect to the six numbers
template <class T, class W> inline void gradient(const V<T> *G, const V<T> *g, const T (*y)[2], const MaterialOf<W> &M, V<T> *SG, V<T> *Sg, T (*Sy)[2], T *SC = nullptr, T *SS = nullptr, const double *given = nullptr, const T *more = nullptr, T *Sm = nullptr, const W *heat = nullptr) {
  const Forms<T> F = forms(G), f = forms(g); const Frame<T> R = frame(G, F, M); T t[3][3], s[6], l[6], n[6], N[6], ls[2], ns[2]; V<T> v; turn(R.c, t); strain(F, g, f, y, s, v); if (more) for (int i = 0; i < 6; i++) s[i] += more[i];
  const T area = given ? T(1.0) : F.j;
  if (given) for (int i = 0; i < 6; i++) n[i] = T(given[i]);
  else { for (int a = 0; a < 2; a++) for (int i = 0; i < 3; i++) l[3 * a + i] = t[i][0] * s[3 * a] + t[i][1] * s[3 * a + 1] + t[i][2] * s[3 * a + 2];
    for (int i = 0; i < 6; i++) { n[i] = T(heat ? heat[i] : 0.0); if (!heat) for (int k = 0; k < 6; k++) n[i] += l[k] * M.C[i][k]; } }          // forces and moments in the frame
  for (int a = 0; a < 2; a++) for (int i = 0; i < 3; i++) N[3 * a + i] = (t[0][i] * n[3 * a] + t[1][i] * n[3 * a + 1] + t[2][i] * n[3 * a + 2]) * area;
  if (Sm) for (int i = 0; i < 6; i++) Sm[i] = N[i];
  if (SC) for (int i = 0; i < 6; i++) for (int k = 0; k < 6; k++) SC[6 * i + k] = heat ? (i ? T(0.0) : l[k] * F.j) : l[i] * l[k] * F.j * 0.5;
  if (y) {
    for (int i = 0; i < 2; i++) ls[i] = R.c[i][0] * y[0][0] + R.c[i][1] * y[0][1];
    for (int i = 0; i < 2; i++) ns[i] = given ? T(given[6 + i]) : heat ? T(0.0) : ls[0] * M.S[i][0] + ls[1] * M.S[i][1];
    if (SS) for (int i = 0; i < 2; i++) for (int k = 0; k < 2; k++) SS[2 * i + k] = heat ? T(0.0) : ls[i] * ls[k] * F.j * 0.5;
    for (int a = 0; a < 2; a++) Sy[0][a] += (R.c[0][a] * ns[0] + R.c[1][a] * ns[1]) * area; }
  strain_t(g, f, y, v, N, Sg, Sy); if (!SG) return;
  T Jb(0.0); for (int i = 0; i < 6; i++) { N[i] = -N[i]; if (!given) Jb += l[i] * n[i]; } forms_t(G, F, N, SG); if (y && !given) Jb += ls[0] * ns[0] + ls[1] * ns[1]; if (!heat) Jb = Jb * 0.5;
  // reverse sweep through c, the frame and J:  cb = dW/dc = 2 J (N c E + M c K) + J q y',  L = c^-1,  Lb = -c' cb c'
  T cb[2][2], Lb[2][2];
  for (int i = 0; i < 2; i++) for (int k = 0; k < 2; k++) { cb[i][k] = T(0.0);
    for (int a = 0; a < 2; a++) { const T *e = s + 3 * a, *r = n + 3 * a;
      for (int j = 0; j < 2; j++) { const T u = (k == 0 ? R.c[j][0] * e[0] + R.c[j][1] * e[2] * 0.5 : R.c[j][0] * e[2] * 0.5 + R.c[j][1] * e[1]); cb[i][k] += (i == j ? r[i] : r[2]) * u; } }
    cb[i][k] = cb[i][k] * area * 2.0; if (y) cb[i][k] += ns[i] * y[0][k] * area; }
  for (int a = 0; a < 2; a++) for (int i = 0; i < 2; i++) { Lb[a][i] = T(0.0); for (int k = 0; k < 2; k++) for (int b = 0; b < 2; b++) Lb[a][i] += R.c[k][a] * cb[k][b] * R.c[i][b]; Lb[a][i] = -Lb[a][i]; }
  for (int a = 0; a < 2; a++) SG[a] += R.f1 * Lb[a][0] + R.f2 * Lb[a][1];
  V<T> f1b = G[0] * Lb[0][0] + G[1] * Lb[1][0]; const V<T> f2b = G[0] * Lb[0][1] + G[1] * Lb[1][1];
  V<T> a3b = cross(R.f1, f2b); f1b += cross(f2b, F.a3); const V<T> hb = (f1b - R.f1 * dot(R.f1, f1b)) * R.hi;
  if (M.vec) { const V<T> m(M.m); a3b = a3b - m * dot(F.a3, hb) - hb * dot(m, F.a3); } else SG[0] += hb;
  const V<T> nb = (a3b - F.a3 * dot(F.a3, a3b)) * F.i + F.a3 * Jb; SG[0] += cross(G[1], nb); SG[1] += cross(nb, G[0]); }

template <class T> inline V<T> v0(const V<T> *g, const T *mm) { return (g[2] * mm[0] + g[3] * mm[1] + g[4] * mm[2]) * -1.0; }
// second derivatives of the energy with respect to g (N = 15) and y (N = 21, the last six in the order y, y_1, y_2), symmetric: material part E' Ch E,
// and forces times second derivatives of q. The forces belong to the strains of g and y, or to the strains sm if they are given (Newton with mixed
// integration points, see energy.cpp). With `heat` the forces are these, there is no stiffness C, and only the second part is left
template <int N, class T, class W> inline void hessian(const V<T> *G, const V<T> *g, const T (*y)[2], const MaterialOf<W> &M, T H[N][N], const T *sm = nullptr, const W *heat = nullptr) {
  const Forms<T> F = forms(G), f = forms(g); const Frame<T> R = frame(G, F, M); T t[3][3], Ch[6][6], n[6], s[6], E[6][15], CE[6][15]; turn(R.c, t); if (heat) for (auto &r : Ch) for (T &c : r) c = T(0.0); else stiffness(t, F.j, M, Ch);
  V<T> v; if (N <= 15) y = nullptr; strain(F, g, f, y, s, v);
  for (int i = 0; i < 6; i++) { n[i] = T(0.0); for (int k = 0; k < 6; k++) n[i] += Ch[i][k] * (sm ? sm[k] : s[k]); if (heat) for (int k = 0; k < 3; k++) n[i] += t[k][i % 3] * (heat[i / 3 * 3 + k]) * F.j; }
  // rows of E; only the entries that are not zero: membrane 0-5, bending 0-5 and the block of its own second derivative
  for (int I = 0; I < 6; I++) { T u[6]; for (int k = 0; k < 6; k++) u[k] = T(k == I ? 1.0 : 0.0); V<T> r[5]; forms_t(g, f, u, r); if (y && I > 2) { const T c(I < 5 ? -1.0 : -2.0); r[I - 1] += v * c; raise_g(g, f.a3, f.i, y[0], v, g[I - 1] * c, r); }
    for (int k = 0; k < 15; k++) E[I][k] = r[k / 3][k % 3]; }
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
  // mv . d2 a3 with mv = -m_ab a_ab:  Hessian of v.n/|n| contracted twice with dn, and its gradient w contracted with d2 n
  const V<T> mv = v0(g, mm); const T va = dot(mv, a3); const V<T> w = (mv - a3 * va) * f.i;
  T Q[2][3][3];                  // Hessian times dn/da, built from P dn / j (Nm) and a3 . dn / j
  for (int al = 0; al < 2; al++) for (int k = 0; k < 3; k++) { const V<T> c(Nm[al][0][k], Nm[al][1][k], Nm[al][2][k]), o(A[al][0][k], A[al][1][k], A[al][2][k]);
    const T vc = dot(mv, c), h = dot(a3, o) * f.i;       // full: -(mv a3' + a3 mv' + va I - 3 va a3 a3') dn / j^2, split into dn = j c + (a3.dn) a3
    const V<T> q = ((mv - a3 * va) * h + a3 * vc + c * va) * (-f.i); for (int r = 0; r < 3; r++) Q[al][r][k] = q[r]; }
  for (int al = 0; al < 2; al++) for (int be = al; be < 2; be++) for (int k = 0; k < 3; k++) for (int l = (al == be ? k : 0); l < 3; l++) { T s(0.0); for (int r = 0; r < 3; r++) s += A[al][r][k] * Q[be][r][l]; H[3 * al + k][3 * be + l] += s; }
  H[0][4] += w[2]; H[0][5] += -w[1]; H[1][3] += -w[2]; H[1][5] += w[0]; H[2][3] += w[1]; H[2][4] += -w[0];
  if constexpr (N > 15) { T Y[3][6], CY[6][6];                          // rows of the curvatures for y, y_1, y_2
    for (int a = 0; a < 3; a++) { for (int m = 0; m < 6; m++) Y[a][m] = T((a == 0 && m == 2) || (a == 1 && m == 5) || (a == 2 && (m == 3 || m == 4)) ? 1.0 : 0.0); raise_y(g, f.a3, f.i, v, g[2 + a] * (a < 2 ? -1.0 : -2.0), Y[a]); }
    for (int i = 0; i < 6; i++) for (int m = 0; m < 6; m++) { T q(0.0); for (int l = 0; l < 3; l++) q += Ch[i][3 + l] * Y[l][m]; CY[i][m] = q; }
    for (int k = 0; k < 15; k++) for (int m = 0; m < 6; m++) { T q(0.0); if (k < 6) for (int i = 0; i < 6; i++) q += E[i][k] * CY[i][m]; else { const int i = k / 3 + 1; q = E[i][k] * CY[i][m]; } H[k][15 + m] = q; }
    for (int m = 0; m < 6; m++) for (int k = m; k < 6; k++) { T q(0.0); for (int l = 0; l < 3; l++) q += Y[l][m] * CY[3 + l][k]; if (k < 2 && !heat) for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) q += R.c[i][m] * R.c[j][k] * F.j * M.S[i][j]; H[15 + m][15 + k] = q; }
    // moments times the second derivatives of -a_ab . v(a1, a2, y), with v0 = -m_ab a_ab: forward differentiation of the reverse sweep
    using Q = D<T>; V<Q> x[2]; Q z[2]; const V<Q> w0(v0(g, mm)); for (int l = 0; l < 6; l++) x[l / 3][l % 3] = Q(g[l / 3][l % 3], T(0.0)); for (int l = 0; l < 2; l++) z[l] = Q(y[0][l], T(0.0));
    for (int k = 0; k < 8; k++) { Q &seed = k < 6 ? x[k / 3][k % 3] : z[k - 6]; seed.e = T(1.0); const V<Q> c = cross(x[0], x[1]); const Q i = inv(sqrt(dot(c, c))); const V<Q> a = c * i, u = raise(x, a, i, z); V<Q> o[2]; Q oy[2]; raise_g(x, a, i, z, u, w0, o); raise_y(x, a, i, u, w0, oy); seed.e = T(0.0);
      const int K = k < 6 ? k : 9 + k; for (int l = 0; l < (k < 6 ? k + 1 : 6); l++) H[l][K] += o[l / 3][l % 3].e;                    // a_al with a_be and with y
      if (k > 5) for (int l = 0; l < k - 5; l++) H[15 + l][K] += oy[l].e;
      for (int b = 0; b < 3; b++) for (int r = 0; r < 3; r++) { const T q = mm[b] * u[r].e; if (k < 6) H[k][6 + 3 * b + r] += -q; else H[6 + 3 * b + r][K] += -q; } } }
  for (int k = 0; k < N; k++) for (int l = 0; l < k; l++) H[k][l] = H[l][k]; }

// Kinetic energy per du dv as a bilinear form of (v, v_1, v_2) and, for N = 11, of the rates of y: I0 mass per area, I1 first and I2 second moment of the
// density. The director turns as at y = 0 in the surface with the base vectors a1, a2,
// which leaves an error of the order y in the rotary inertia alone; the area is that of the reference
template <int N, class T> inline void mass(const V<T> &A1, const V<T> &A2, const V<T> &a1, const V<T> &a2, const double *I, T M[N][N]) {
  const V<T> m = cross(A1, A2), a[2] = {a1, a2}, n = cross(a1, a2); const T J = sqrt(dot(m, m)), i = inv(sqrt(dot(n, n))); const V<T> a3 = n * i; T L[3][N - 3];
  for (int k = 0; k < N - 3; k++) { V<T> c; if (k < 6) { V<T> e; e[k % 3] = T(1.0); c = k < 3 ? cross(e, a2) : cross(a1, e); c = (c - a3 * dot(a3, c)) * i; } else { const T e[2] = {T(k == 6 ? 1.0 : 0.0), T(k == 7 ? 1.0 : 0.0)}; c = cross(a[1] * e[0] - a[0] * e[1], a3) * i; }
    for (int r = 0; r < 3; r++) L[r][k] = c[r]; }
  for (int k = 0; k < N; k++) for (int l = 0; l < N; l++) M[k][l] = T(0.0);
  for (int k = 0; k < 3; k++) { M[k][k] = J * I[0]; for (int l = 0; l < N - 3; l++) M[k][3 + l] = M[3 + l][k] = J * L[k][l] * I[1]; }
  for (int k = 0; k < N - 3; k++) for (int l = 0; l < N - 3; l++) { T s(0.0); for (int r = 0; r < 3; r++) s += L[r][k] * L[r][l]; M[3 + k][3 + l] = s * J * I[2]; } }

// Loads: virtual work per du dv (surface), per dt along an edge, or at a point:  c[0].dx + c[1].dx_1 + c[2].dx_2 + cy . dy.
enum class Load { Surface, Follower, Pressure, Edge, Moment, Point, Turned, TurnedEdge, Piston };
// vel: velocity of the point, for the pressure of a flow. r: derivatives of (u, v) with respect to t along the curve on which the load acts
template <class T> inline void load(Load k, const double *p, const T *r, const V<T> &A1, const V<T> &A2, const V<T> &a1, const V<T> &a2, const V<T> &vel, V<T> c[3], T cy[2]) {
  const V<T> F(V3(p[0], p[1], p[2])); c[0] = c[1] = c[2] = V<T>(); cy[0] = cy[1] = T(0.0); const V<T> At = A1 * r[0] + A2 * r[1];
  switch (k) {
    case Load::Surface: { const V<T> n = cross(A1, A2); c[0] = F * sqrt(dot(n, n)); break; }               // force per reference area
    case Load::Follower: c[0] = cross(a1, a2) * p[0]; break;                                                 // pressure on the deformed area, along a3
    case Load::Pressure: c[0] = cross(A1, A2) * p[0]; break;                                                 // the same with the normal and area of the reference
    case Load::Edge: c[0] = F * sqrt(dot(At, At)); break;                                                    // force per reference length
    case Load::Moment: {                                                                                     // m per reference length about the tangent t: m da3 . (t x a3)
      const V<T> at = a1 * r[0] + a2 * r[1], n = cross(a1, a2); const T i = inv(sqrt(dot(n, n))); const V<T> a3 = n * i, nu = cross(at, a3) * inv(sqrt(dot(at, at)));
      const V<T> w = nu * (i * sqrt(dot(At, At)) * p[0]); c[1] = cross(a2, w); c[2] = cross(w, a1);
      const V<T> A[2] = {A1, A2}, N = cross(A1, A2); const T I = inv(sqrt(dot(N, N))); raise_y(A, N * I, I, V<T>(), cross(At, N * I) * p[0], cy); break; }      // and the turn of the director against the surface, of the first order in y
    case Load::Turned: case Load::TurnedEdge: {                                                              // the force keeps its size and its components along the material lines and the normal
      const V<T> N = cross(A1, A2), n = cross(a1, a2); const T I = inv(dot(N, N)), J = sqrt(dot(N, N));
      const V<T> f = a1 * (dot(F, cross(A2, N)) * I) + a2 * (dot(F, cross(N, A1)) * I) + n * (dot(F, N) * inv(J * sqrt(dot(n, n))));
      c[0] = f * (sqrt(dot(F, F)) * inv(sqrt(dot(f, f))) * (k == Load::Turned ? J : sqrt(dot(At, At)))); break; }
    case Load::Piston: {                                                                                     // p: pressure per slope, pressure per normal velocity, direction of the flow (3), and 1 if the slope of the reference counts too
      const V<T> n = cross(a1, a2), D(V3(p[2], p[3], p[4])); const T i = inv(sqrt(dot(n, n))); T q = (dot(vel, n) * p[1] - dot(D, n) * p[0]) * i;      // p rises where the surface moves or leans against the flow, on whichever side that is
      if (p[5] == 0) { const V<T> N = cross(A1, A2); q += dot(D, N) * inv(sqrt(dot(N, N))) * p[0]; } c[0] = n * (q * -1.0); break; }
    case Load::Point: c[0] = F; } }
}  // namespace iga
