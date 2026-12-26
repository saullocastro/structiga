// Nitsche's term of a joint: the work of the forces and moments that one side, s, exerts on its edge against the opening of the joint, for thin shells.
//
// The energy of a shell per du dv has the derivatives P^a with respect to the base vectors x_a and R^ab with respect to the second derivatives x_ab. By parts, the boundary work of the shell is exactly
//     int [ (P^a - R^ab_b) nu_a . dx + R^ab nu_a . dx_b ] dt,      nu = +-(r1, -r0) the outer normal in the chart, r = d(u, v)/dt,
// for displacements of any size, with the effective shear force inside. With M^b = -a3 . R^ab nu_a the second part is the work of the moment vector m = M^b x_b on the change of the normal: its part along
// b = t x a3 turns the shell about the curve, its part along the tangent works on -a3 . dx_t. Force and moment of the side multiply the opening of the joint, so that the exact solution satisfies the equations of the
// joint without an error of the penalty; the penalty that is left (joint.hpp) need only be as large as makes the sum positive:
//     w = -[ q . j + (mb - e q . b) sin(theta) + (mt - e q . t) z ],
// q: force, j: jump with the rigid arms, theta: opening of the angle, z: tilt of the normal of side s against the curve of the other side at the end of its arm, per length of the tangent; e: arm of side s.
// One side only: with several shells on one line the forces of any two are not equal, but each shell that ends there gives its own force to the one that all others are joined to.
//
// The stresses of the buckling (stress): see held().
//
// The derivatives come from a tape: the function is written once, for numbers that note their operations.
#pragma once
#include <algorithm>
#include <memory>
#include "joint.hpp"

namespace iga {

template <class T> inline void more(T &r, const T &a, const T &b) { r += a * b; }
// The operations of a point: a node holds the numbers of its operands and the first derivatives; for the second ones, b = -1 is a linear function of a, BOTH = 1 a product, and one of a alone (b = -2) has its second derivative in db.
// Every number knows its record: finding that of the thread at each operation took three quarters of the time
template <class T> struct Tape { struct Node { int a, b, both; T da, db; }; Node *at = nullptr; int n = 0, room = 0; std::unique_ptr<Node[]> own; std::vector<T> bar, t, s;
  static Tape &get() { static thread_local Tape t; return t; }
  void clear() { n = 0; if (!room) more_room(); }
  void more_room() { std::unique_ptr<Node[]> q(new Node[room ? 2 * room : 8192]); std::copy(at, at + n, q.get()); own.swap(q); at = own.get(); room = room ? 2 * room : 8192; }
  int put(int a, const T &da, int b, const T &db, int both) { if (a < 0) { if (b < 0) return -1; Node &x = next(); x.a = b; x.b = -1; x.both = 0; x.da = db; return n++; } Node &x = next(); x.a = a; x.b = b < 0 ? -1 : b; x.both = b < 0 ? 0 : both; x.da = da; if (b >= 0) x.db = db; return n++; }
  int line(int a, const T &da) { if (a < 0) return -1; Node &x = next(); x.a = a; x.b = -1; x.both = 0; x.da = da; return n++; }
  int bend(int a, const T &da, const T &dd) { if (a < 0) return -1; Node &x = next(); x.a = a; x.b = -2; x.both = 0; x.da = da; x.db = dd; return n++; }
  int input() { Node &x = next(); x.a = x.b = -1; x.both = 0; return n++; }
  Node &next() { if (n == room) more_room(); return at[n]; }
  // derivatives of the number i with respect to all numbers before it
  const std::vector<T> &back(int i) { bar.assign(n, T(0.0)); if (i < 0) return bar; bar[i] = T(1.0); for (; i >= 0; i--) { const Node &x = at[i]; if (x.a >= 0) more(bar[x.a], bar[i], x.da); if (x.b >= 0) more(bar[x.b], bar[i], x.db); } return bar; }
  // Second derivatives of the number i with respect to the first `rows` inputs and N of them, col: G[k][l]; after back(i) and use(i, rows), which leaves out the half of the record on which the number does not depend
  // Which operations these are is the same for most points of a joint, so it is found again only when the record has changed (its branches cannot be predicted and cost more than the numbers)
  struct Op { int a, b, both; }; std::vector<Op> known; std::vector<int> list, place; std::vector<Node> live; std::vector<T> weight; std::vector<char> on; int top = -1, kept = 0;
  void use(int i, int rows) { bool same = i == top && rows == kept && (int)known.size() == i + 1; if (same) { int d = 0; for (int k = 0; k <= i; k++) d |= (known[k].a ^ at[k].a) | (known[k].b ^ at[k].b) | (known[k].both ^ at[k].both); same = d == 0; }
    if (!same) { top = i; kept = rows; known.resize(i + 1); for (int k = 0; k <= i; k++) known[k] = {at[k].a, at[k].b, at[k].both}; place.assign(i + 1, -1); list.clear(); on.assign(i + 1, 0); on[i] = 1; for (int k = i; k >= 0; k--) if (on[k]) { if (at[k].a >= 0) on[at[k].a] = 1; if (at[k].b >= 0) on[at[k].b] = 1; }
      for (int k = 0; k <= i; k++) if (on[k] || k < rows) { place[k] = (int)list.size(); list.push_back(k); }
      const size_t m = list.size(); live.resize(m); weight.resize(m); t.resize(m * 16); s.resize(m * 16); for (size_t k = 0; k < m; k++) { const Op &x = known[list[k]]; live[k].a = x.a >= 0 ? place[x.a] : -1; live[k].b = x.b >= 0 ? place[x.b] : x.b; live[k].both = x.both; } }
    for (size_t k = 0; k < list.size(); k++) { const Node &x = at[list[k]]; live[k].da = x.da; live[k].db = x.db; weight[k] = bar[list[k]]; } }
  template <int N> INLINE void second(const int *col, int nc, int rows, T *G) { static_assert(N <= 16, "room"); const int m = (int)live.size(); std::fill(s.begin(), s.begin() + size_t(m) * N, T(0.0)); T *t = this->t.data(), *s = this->s.data(); std::fill(t, t + size_t(rows) * N, T(0.0)); for (int l = 0; l < nc; l++) t[size_t(col[l]) * N + l] = T(1.0);
    for (int k = 0; k < m; k++) { const Node &x = live[k]; T *o = t + size_t(k) * N; if (x.a < 0) { if (k >= rows) std::fill(o, o + N, T(0.0)); continue; } const T *a = t + size_t(x.a) * N; if (x.b < 0) for (int l = 0; l < N; l++) o[l] = a[l] * x.da; else { const T *b = t + size_t(x.b) * N; for (int l = 0; l < N; l++) o[l] = a[l] * x.da + b[l] * x.db; } }
    for (int k = m - 1; k >= 0; k--) { const Node &x = live[k]; if (x.a < 0) continue; const T *o = s + size_t(k) * N, *ta = t + size_t(x.a) * N; T *a = s + size_t(x.a) * N; const T &w = weight[k];
      if (x.b == -1) for (int l = 0; l < N; l++) a[l] += o[l] * x.da; else if (x.b == -2) { const T c = w * x.db; for (int l = 0; l < N; l++) a[l] += o[l] * x.da + ta[l] * c; }
      else { T *b = s + size_t(x.b) * N; const T *tb = t + size_t(x.b) * N; if (x.both) for (int l = 0; l < N; l++) { const T u = o[l], y = ta[l]; a[l] += u * x.da + tb[l] * w; b[l] += u * x.db + y * w; } else for (int l = 0; l < N; l++) { const T u = o[l]; a[l] += u * x.da; b[l] += u * x.db; } } }
    std::copy(s, s + size_t(rows) * N, G); } };
template <class T> struct Rev { T v; int i; Tape<T> *rec; Rev() : v(0.0), i(-1), rec(nullptr) {} Rev(double a) : v(a), i(-1), rec(nullptr) {} Rev(const T &a, int i, Tape<T> *rec = nullptr) : v(a), i(i), rec(rec) {}
  static Rev input(const T &a) { auto &t = Tape<T>::get(); return {a, t.input(), &t}; }
  Rev &operator+=(const Rev &b) { return *this = *this + b; } Rev &operator-=(const Rev &b) { return *this = *this - b; } };
template <class T> inline Rev<T> noted(const T &v, const Rev<T> &a, const T &da, const Rev<T> &b, const T &db, int both) { Tape<T> *r = a.rec ? a.rec : b.rec; return r ? Rev<T>(v, r->put(a.i, da, b.i, db, both), r) : Rev<T>(v, -1); }
template <class T> inline Rev<T> operator+(const Rev<T> &a, const Rev<T> &b) { return noted(a.v + b.v, a, T(1.0), b, T(1.0), 0); }
template <class T> inline Rev<T> operator-(const Rev<T> &a, const Rev<T> &b) { return noted(a.v - b.v, a, T(1.0), b, T(-1.0), 0); }
template <class T> inline Rev<T> operator*(const Rev<T> &a, const Rev<T> &b) { return noted(a.v * b.v, a, b.v, b, a.v, 1); }
template <class T> inline Rev<T> operator-(const Rev<T> &a) { return {a.v * -1.0, a.rec ? a.rec->line(a.i, T(-1.0)) : -1, a.rec}; }
template <class T> inline Rev<T> operator*(const Rev<T> &a, double b) { return {a.v * b, a.rec ? a.rec->line(a.i, T(b)) : -1, a.rec}; }
template <class T> inline Rev<T> inv(const Rev<T> &a) { const T i = inv(a.v); return {i, a.rec ? a.rec->bend(a.i, i * i * -1.0, i * i * i * 2.0) : -1, a.rec}; }
template <class T> inline Rev<T> sqrt(const Rev<T> &a) { const T r = sqrt(a.v); if (!a.rec) return {r, -1}; const T h = inv(r) * 0.5; return {r, a.rec->bend(a.i, h, h * h * h * -2.0), a.rec}; }

// derivatives of a field up to the order 4: 1, _1, _2, _11, _22, _12, _111, _222, _112, _122, then _1111, _2222, _1112, _1222, _1122; the energy needs the first ten, the motion of a point the rest
constexpr int KU[15] = {0, 1, 0, 2, 0, 1, 3, 0, 2, 1, 4, 0, 3, 1, 2}, KV[15] = {0, 0, 1, 0, 2, 1, 0, 3, 1, 2, 0, 4, 1, 3, 2};
constexpr int UP[2][10] = {{1, 3, 5, 6, 9, 8, 10, 13, 12, 14}, {2, 5, 4, 8, 7, 9, 12, 11, 14, 13}};      // place of the derivative along u and along v

// Inputs at a point: reference X and displacement of both sides (values to third derivatives; the values of X are not used), chart tangents r, arms e, material of side s, side of the outer normal
template <class S> struct FluxIn { V<S> X[2][10], x[2][10], u[2][10]; S r[2][2], e[2], C[6][6]; bool stress = false, arms = false; };
template <class S> struct FluxOut { S f[5], o[5]; };                    // forces and openings that belong together

template <class S> struct Bent { S s[6]; V<S> P[2], R[3], a3; };         // strains; derivatives of the energy with respect to x_1, x_2 and x_11, x_22, x_12
template <class S> inline void bent(const V<S> *G, const V<S> *g, const S C[6][6], const Material &M, const S *given, const V<S> *h, Bent<S> &B) {      // strains of g, or those given; forces on the base vectors h
  const Forms<S> F = forms(G), f = forms(h); const Frame<S> A = frame(G, F, M); S t[3][3], l[6], n[6], N[6]; turn(A.c, t); { const Forms<S> x = forms(g); for (int i = 0; i < 6; i++) B.s[i] = given ? given[i] : x.q[i] - F.q[i]; }
  for (int a = 0; a < 2; a++) for (int i = 0; i < 3; i++) l[3 * a + i] = t[i][0] * B.s[3 * a] + t[i][1] * B.s[3 * a + 1] + t[i][2] * B.s[3 * a + 2];
  for (int i = 0; i < 6; i++) for (int k = 0; k < 6; k++) n[i] += l[k] * C[i][k];
  for (int a = 0; a < 2; a++) for (int i = 0; i < 3; i++) N[3 * a + i] = (t[0][i] * n[3 * a] + t[1][i] * n[3 * a + 1] + t[2][i] * n[3 * a + 2]) * F.j;
  V<S> out[5]; forms_t(h, f, N, out); B.P[0] = out[0]; B.P[1] = out[1]; for (int i = 0; i < 3; i++) B.R[i] = out[2 + i]; B.a3 = f.a3; }

template <class S> inline V<S> unit(const V<S> &a) { return a * inv(sqrt(dot(a, a))); }
// jump, sine of the opening and tilt between the reference and the motion x
template <class S> inline void openings(const FluxIn<S> &I, const V<S> (*x)[10], int s, S *o) {
  const int w = 1 - s; const bool arms = I.arms; V<S> N[2], n[2], t, T; V<S> j = x[s][0] - x[w][0]; S c[2], q[2]; V<S> g[2][5];
  for (int k = 0; k < 2; k++) { for (int i = 0; i < 5; i++) g[k][i] = I.X[k][1 + i] + x[k][1 + i]; N[k] = unit(cross(I.X[k][1], I.X[k][2])); n[k] = unit(cross(g[k][0], g[k][1])); }
  if (arms) j += (n[s] - N[s]) * I.e[s] - (n[w] - N[w]) * I.e[w];
  for (int k = 0; k < 3; k++) o[k] = j[k];
  T = unit(I.X[s][1] * I.r[s][0] + I.X[s][2] * I.r[s][1]); t = unit(g[s][0] * I.r[s][0] + g[s][1] * I.r[s][1]);
  c[0] = dot(N[w], N[s]); q[0] = dot(T, cross(N[w], N[s])); c[1] = dot(n[w], n[s]); q[1] = dot(t, cross(n[w], n[s])); o[3] = q[1] * c[0] - c[1] * q[0];
  // tilt, less that of the reference, which is zero but for rounding and the tolerance of the points
  auto tilt = [&](const V<S> *g, const V<S> &nw, const V<S> &ns) { V<S> y = g[0] * I.r[w][0] + g[1] * I.r[w][1];
    if (arms) { const V<S> m = cross(g[0], g[1]), xt[2] = {g[2] * I.r[w][0] + g[4] * I.r[w][1], g[4] * I.r[w][0] + g[3] * I.r[w][1]}, d = (cross(xt[0], g[1]) + cross(g[0], xt[1])) * inv(sqrt(dot(m, m))); y += (d - nw * dot(nw, d)) * I.e[w]; }
    return dot(ns, y) * inv(sqrt(dot(y, y))); };
  o[4] = tilt(g[w], n[w], n[s]) - tilt(I.X[w] + 1, N[w], N[s]); }

constexpr int NEAR[3][5] = {{1, 2, 3, 4, 5}, {3, 5, 6, 9, 8}, {5, 4, 8, 7, 9}};      // derivatives _1 .. _12 of the field, and their derivatives along u and v
// force and moment of side s; given: strains and their derivatives that take the place of those of x; still: forces on the base vectors of the reference
template <class S> inline void own(const FluxIn<S> &I, const Material &M, int s, double side, const S (*given)[6], bool still, S *f) {
  using Q = D<S>; const auto &at = NEAR; const S o0(0.0);
  Bent<Q> B[2]; Q C[6][6]; for (int i = 0; i < 36; i++) C[i / 6][i % 6] = Q(I.C[i / 6][i % 6], o0);
  for (int b = 0; b < 2; b++) { V<Q> G[5], g[5]; Q m[6]; for (int i = 0; i < 5; i++) for (int a = 0; a < 3; a++) { const S X = I.X[s][at[0][i]][a], Y = I.X[s][at[1 + b][i]][a]; G[i][a] = Q(X, Y); g[i][a] = Q(X + I.x[s][at[0][i]][a], Y + I.x[s][at[1 + b][i]][a]); }
    if (given) for (int i = 0; i < 6; i++) m[i] = Q(given[0][i], given[1 + b][i]);
    bent(G, g, C, M, given ? m : nullptr, still ? G : g, B[b]); }
  const S nu[2] = {I.r[s][1] * side, I.r[s][0] * -side}; V<S> q, m, g[2]; S mb[2];
  auto v = [](const V<Q> &a) { return V<S>(a[0].v, a[1].v, a[2].v); }; auto e = [](const V<Q> &a) { return V<S>(a[0].e, a[1].e, a[2].e); };
  q = (v(B[0].P[0]) - e(B[0].R[0]) - e(B[1].R[2]) * 0.5) * nu[0] + (v(B[0].P[1]) - e(B[0].R[2]) * 0.5 - e(B[1].R[1])) * nu[1];
  const V<S> a3 = v(B[0].a3); mb[0] = -(dot(a3, v(B[0].R[0])) * nu[0] + dot(a3, v(B[0].R[2])) * 0.5 * nu[1]); mb[1] = -(dot(a3, v(B[0].R[2])) * 0.5 * nu[0] + dot(a3, v(B[0].R[1])) * nu[1]);
  for (int a = 0; a < 2; a++) { g[a] = I.X[s][1 + a]; if (!still) g[a] += I.x[s][1 + a]; }
  const V<S> t = unit(g[0] * I.r[s][0] + g[1] * I.r[s][1]), b = cross(t, a3); m = g[0] * mb[0] + g[1] * mb[1];
  if (I.arms) m = m - q * I.e[s];
  for (int i = 0; i < 3; i++) f[i] = q[i]; f[3] = dot(m, b); f[4] = dot(m, t); }

template <class S> inline FluxOut<S> flux(const FluxIn<S> &I, const Material &M, int s, double side) {
  FluxOut<S> O; own<S>(I, M, s, side, nullptr, false, O.f); openings(I, I.x, s, O.o); return O; }

template <class S> inline S work(const S *f, const S *o) { S w = f[0] * o[0]; for (int i = 1; i < 5; i++) w += f[i] * o[i]; return -w; }
// The part of the energy linear in u from which the stiffness of the stresses comes: forces of u on the openings of x, and the opening of u with the forces of x on the base vectors of the reference. With the turned ones the
// product of strain, turn and opening would count twice in the third derivatives of the energy
template <class S> inline S held(const FluxIn<S> &I, const Material &M, int s, double side) {
  using Q = D<S>; S more[3][6], oo[5], o[5], f[5]; const S o0(0.0); const auto &at = NEAR;
  {                                                      // parts of the strains, their derivatives and the openings that are linear in u
    using W = D<Q>; for (int b = 0; b < 2; b++) { V<W> G[5], g[5]; for (int i = 0; i < 5; i++) for (int a = 0; a < 3; a++) { const Q X(I.X[s][at[0][i]][a], I.X[s][at[1 + b][i]][a]); G[i][a] = W(X, Q(0.0)); g[i][a] = W(X, Q(I.u[s][at[0][i]][a], I.u[s][at[1 + b][i]][a])); }
      const Forms<W> f = forms(g); for (int i = 0; i < 6; i++) { more[0][i] = f.q[i].e.v; more[1 + b][i] = f.q[i].e.e; } }
    FluxIn<Q> J; J.arms = I.arms; for (int k = 0; k < 2; k++) { J.r[k][0] = Q(I.r[k][0], o0); J.r[k][1] = Q(I.r[k][1], o0); J.e[k] = Q(I.e[k], o0); for (int i = 0; i < 10; i++) for (int a = 0; a < 3; a++) { J.X[k][i][a] = Q(I.X[k][i][a], o0); J.x[k][i][a] = Q(o0, I.u[k][i][a]); } }
    Q q[5]; openings(J, J.x, s, q); for (int i = 0; i < 5; i++) oo[i] = q[i].e; }
  own<S>(I, M, s, side, more, false, f); openings(I, I.x, s, o); S w = work(f, o); own<S>(I, M, s, side, nullptr, true, f); w += work(f, oo); return w; }
template <class S> inline S energy(const FluxIn<S> &I, const Material &M, int s, double side) { if (I.stress) return held(I, M, s, side); const FluxOut<S> O = flux(I, M, s, side); return work(O.f, O.o); }
}  // namespace iga
