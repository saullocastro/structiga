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
template <class T> struct Tape { struct Node { int a, b, both; T da, db; }; Node *at = nullptr; int n = 0, room = 0; std::unique_ptr<Node[]> own; std::vector<T> bar;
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
  // Second derivatives of the number i with respect to some inputs, N columns at a time. The forward sweep, the terms of second order and the backward sweep are one list of sums, value = sum of coefficient times earlier value, which plan() makes
  // from the record: numbers that are a multiple of another one or are used once in a sum are left out, as is all that no wanted row needs. The operations are the same for most points of a joint, so the list is made again only
  // when the record has changed, and the coefficients alone follow from the numbers: first those of the record (take), then their products and sums (make). Coefficients that happen to be zero stay: the list, and with it the rounding,
  // must not depend on the points that a thread has seen before
  static constexpr int N = 4; struct Op { int a, b, both; }; struct Take { int k, what; }; struct Make { int a, b; bool sum; }; struct Sum { int to, from, end; }; struct Edge { int at, c; }; struct Pass { std::vector<Sum> sum; std::vector<Edge> edge; std::vector<int> rows; };
  std::vector<Op> known; std::vector<Take> take; std::vector<Make> make; std::vector<int> want; std::vector<Pass> pass; std::vector<T> c, value; int top = -1;
  T given(const Take &q) const { const Node &x = at[q.k]; return q.what == 0 ? x.da : q.what == 1 ? x.db : q.what == 2 ? bar[q.k] : bar[q.k] * x.db; }
  void plan(int i, const std::vector<int> &cols, const std::vector<int> &rows) {      // rows: place of each wanted row, and in `first` below the first pass that needs it: those of columns done before follow from the symmetry
    top = i; const int n = i + 1; known.resize(n); for (int k = 0; k < n; k++) known[k] = {at[k].a, at[k].b, at[k].both}; take.clear(); make.clear(); int count = 0; std::vector<char> on(n, 0); on[i] = 1;
    std::vector<int> id; auto base = [&](int k, int what) { take.push_back({k, what}); return -(int)take.size(); };      // coefficients of the record have negative numbers until their count is known
    auto times = [&](int a, int b) { if (a == 0) return b; if (b == 0) return a; make.push_back({a, b, false}); return ++count; }; auto plus = [&](int a, int b) { make.push_back({a, b, true}); return ++count; };      // 0: one
    using List = std::vector<Edge>; std::vector<List> in(n), out(n), term(n); std::vector<Edge> root(n); std::vector<int> uses(n, 0); std::vector<char> bent(n, 0), kind(n, 0);      // kind 1: a multiple of root, 2: put into the sum that uses it
    for (int k = i; k >= 0; k--) if (on[k]) { if (at[k].a >= 0) on[at[k].a] = 1; if (at[k].b >= 0) on[at[k].b] = 1; }
    auto add = [&](List &l, int at, int c) { for (Edge &e : l) if (e.at == at) { e.c = plus(e.c, c); return; } l.push_back({at, c}); };
    std::vector<List> raw(n);
    for (int k = 0; k < n; k++) { root[k] = {k, 0}; if (!on[k]) continue; const Node &x = at[k]; auto edge = [&](int a, int what) { if (a < 0) return; const Edge r = root[a]; add(raw[k], r.at, times(base(k, what), r.c)); };
      if (x.a >= 0) { edge(x.a, 0); if (x.b >= 0) edge(x.b, 1); if (raw[k].size() == 1) { root[k] = raw[k][0]; kind[k] = 1; } } }
    for (int k = 0; k < n; k++) if (on[k] && at[k].a >= 0) { const Node &x = at[k]; if (x.b == -2) { const Edge r = root[x.a]; add(term[r.at], r.at, times(times(base(k, 3), r.c), r.c)); bent[r.at] = 1; }
      if (x.b >= 0 && x.both) { const Edge r = root[x.a], q = root[x.b]; const int w = times(times(base(k, 2), r.c), q.c); bent[r.at] = bent[q.at] = 1; add(term[r.at], q.at, w); if (r.at == q.at) add(term[r.at], q.at, w); else add(term[q.at], r.at, w); } }
    std::vector<char> need = bent; for (int k = i; k >= 0; k--) if (need[k]) for (const Edge &e : raw[k]) { need[e.at] = 1; uses[e.at]++; }      // what leads to a term of second order; the rest of the record is linear
    for (int k = 0; k < n; k++) if (need[k]) { for (const Edge &e : raw[k]) if (kind[e.at] == 2) for (const Edge &f : in[e.at]) add(in[k], f.at, times(e.c, f.c)); else add(in[k], e.at, e.c); if (!bent[k] && uses[k] == 1 && at[k].a >= 0) kind[k] = 2; }
    for (int k = 0; k < n; k++) if (need[k] && kind[k] != 2) for (const Edge &e : in[k]) out[e.at].push_back({k, e.c});
    // the passes: value k is the derivative of number k, n + k that of the gradient by it
    const int np = ((int)cols.size() + N - 1) / N; pass.assign(np, Pass()); want = rows; std::vector<int> compact(2 * n, -1); int room = 1; std::vector<int> done(n, np); for (size_t l = 0; l < cols.size(); l++) done[cols[l]] = (int)l / N;
    for (int q = 0; q < np; q++) { Pass &P = pass[q]; std::vector<char> live(2 * n, 0), used(2 * n, 0); std::fill(compact.begin(), compact.end(), -1); int m = 1; std::vector<std::pair<int, List>> todo;
      for (int l = q * N; l < std::min((q + 1) * N, (int)cols.size()); l++) live[cols[l]] = 1;
      for (int k = 0; k < n; k++) if (need[k] && kind[k] != 2 && !live[k]) { List l; for (const Edge &e : in[k]) if (live[e.at]) l.push_back(e); if (l.size()) { live[k] = 1; todo.push_back({k, l}); } }
      for (int k = n - 1; k >= 0; k--) if (need[k] && kind[k] != 2) { List l; for (const Edge &e : out[k]) if (live[n + e.at]) l.push_back({n + e.at, e.c}); for (const Edge &e : term[k]) if (live[e.at]) l.push_back(e); if (l.size()) { live[n + k] = 1; todo.push_back({n + k, l}); } }
      for (int r : rows) if (done[r] >= q) used[n + r] = 1; for (size_t k = todo.size(); k-- > 0;) if (used[todo[k].first]) for (const Edge &e : todo[k].second) used[e.at] = 1;
      for (int l = q * N; l < std::min((q + 1) * N, (int)cols.size()); l++) compact[cols[l]] = m++;
      for (auto &t : todo) if (used[t.first]) { const int from = (int)P.edge.size(); for (const Edge &e : t.second) P.edge.push_back({compact[e.at], e.c}); compact[t.first] = m; P.sum.push_back({m++, from, (int)P.edge.size()}); }
      P.rows.clear(); for (int r : rows) P.rows.push_back(done[r] < q ? -1 : live[n + r] ? compact[n + r] : 0); room = std::max(room, m); }
    const int nt = (int)take.size(); auto fix = [&](int c) { return c < 0 ? -c : c ? nt + c : 0; }; for (Make &m : make) { m.a = fix(m.a); m.b = fix(m.b); } for (Pass &P : pass) for (Edge &e : P.edge) e.c = fix(e.c);
    c.resize(1 + nt + make.size()); value.assign(size_t(room) * N, T(0.0)); c[0] = T(1.0); }
  // after back(i)
  void use(int i, const std::vector<int> &cols, const std::vector<int> &rows) { bool same = i == top && rows == want; if (same) { int d = 0; for (int k = 0; k <= i; k++) d |= (known[k].a ^ at[k].a) | (known[k].b ^ at[k].b) | (known[k].both ^ at[k].both); same = d == 0; }
    if (!same) plan(i, cols, rows); size_t k = 1; for (const Take &q : take) c[k++] = given(q); for (const Make &m : make) { c[k] = m.sum ? c[m.a] + c[m.b] : c[m.a] * c[m.b]; k++; } }
  INLINE void second(int q, int nc) { T *v = value.data(); const T *w = c.data(); const Pass &P = pass[q]; const Edge *E = P.edge.data(); for (int l = 0; l < nc; l++) for (int k = 0; k < N; k++) v[N * (1 + l) + k] = T(k == l ? 1.0 : 0.0);
    for (const Sum &s : P.sum) sum(v, w, E + s.from, E + s.end, v + size_t(s.to) * N); }
  template <class E> static INLINE void sum(const T *v, const T *w, const E *e, const E *end, T *o) { T r[N]; for (int l = 0; l < N; l++) r[l] = v[size_t(e->at) * N + l] * w[e->c]; for (e++; e < end; e++) for (int l = 0; l < N; l++) more(r[l], v[size_t(e->at) * N + l], w[e->c]); for (int l = 0; l < N; l++) o[l] = r[l]; } };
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

// Four numbers side by side: the points of a joint are recorded and differentiated four at a time
struct Pack { static constexpr int W = 4; double v[W]; Pack(double a = 0) { for (double &x : v) x = a; } double &operator[](int i) { return v[i]; } double operator[](int i) const { return v[i]; }
  INLINE Pack &operator+=(const Pack &b) { for (int i = 0; i < W; i++) v[i] += b.v[i]; return *this; } INLINE Pack &operator-=(const Pack &b) { for (int i = 0; i < W; i++) v[i] -= b.v[i]; return *this; } };
INLINE Pack operator+(Pack a, const Pack &b) { return a += b; }
INLINE Pack operator-(Pack a, const Pack &b) { return a -= b; }
INLINE Pack operator-(Pack a) { for (double &x : a.v) x = -x; return a; }
INLINE Pack operator*(Pack a, const Pack &b) { for (int i = 0; i < Pack::W; i++) a.v[i] *= b.v[i]; return a; }
INLINE Pack operator*(Pack a, double b) { for (double &x : a.v) x *= b; return a; }
INLINE Pack inv(Pack a) { for (double &x : a.v) x = 1 / x; return a; }
INLINE Pack sqrt(Pack a) { for (double &x : a.v) x = std::sqrt(x); return a; }

// Inputs at a point, for three sets of functions: the two sides, and set 2, which gives the forces of side s where its element is cut too small (then ext): the functions of a neighbour, continued as polynomials to the point.
// X: reference, x: displacement (derivatives to the third; the values of X are not used), y: shear strains (value, _1, _2, _11, _22, _12). xu, yu: the state of the stresses. C: material of both sides and its derivatives _1, _2.
// With heat the forces are those of a temperature, C[.][.][0] its six resultants. r: chart tangents, e: arms, side, back: +-1, the outer normals of side s and of the other; h: size of the element of side 1 - s in the chart
constexpr int NX = 90, NY = 36, NIN = NX + NY;                          // places of the inputs x (30 for each set) and y (12)
template <class S> struct FluxIn { V<S> X[3][10], x[3][10], u[3][10]; S y[3][6][2], yu[3][6][2], r[2][2], e[2], C[2][3][6][6]; S side, back, h[2], kz; bool stress = false, arms = false, heat = false; const S *mix = nullptr; };
// mix: six forces and six openings that take the place of those of x, while their derivatives stay: Newton's method with these as unknowns of their own (see joint_hessian)
// What does not change with the numbers. smooth: +-1 if the normals of the sides are equal or opposite, 0 if any shells on the line meet at an angle: then each director is held along the curve (z = 0) by itself.
// other: side 1 - s has a director of its own that must be held in this way: 1 if the shell goes on over the line (by a penalty alone), 2 if it ends there (its moment acts too); kz (FluxIn): factor of its penalty
// ground: side 1 - s is the shell at rest, a support, and the moment about the line acts alone
struct FluxLaw { const Material *M[2]; int s, from; bool thick[2], varies[2]; double smooth; int other; bool ground; };      
template <class S> struct FluxOut { S f[6], o[6], k; };                 // forces and openings that belong together, the sixth for the director of the other side; k: its penalty

// forces N on the strains (times the area), and the derivatives of the energy with respect to x_1, x_2 and x_11, x_22, x_12
template <class S> struct Bent { S N[6]; V<S> P[2], R[3], a3, m; };      // m: director
template <class S> INLINE void strains(const V<S> *G, const V<S> *g, const S (*y)[2], S *s) { V<S> v; strain(forms(G), g, forms(g), y, s, v); }
template <class S> INLINE void bent(const V<S> *G, const S C[6][6], const Material &M, bool heat, const S *s, const V<S> *h, const S (*y)[2], Bent<S> &B, bool all) {      // forces of the strains s, acting on the base vectors h
  const Forms<S> F = forms(G), f = forms(h); const Frame<S> A = frame(G, F, M); S t[3][3], l[6], n[6]; turn(A.c, t);
  for (int a = 0; a < 2; a++) for (int i = 0; i < 3; i++) l[3 * a + i] = t[i][0] * s[3 * a] + t[i][1] * s[3 * a + 1] + t[i][2] * s[3 * a + 2];
  for (int i = 0; i < 6; i++) if (heat) n[i] = C[0][i]; else for (int k = 0; k < 6; k++) n[i] += l[k] * C[i][k];
  for (int a = 0; a < 2; a++) for (int i = 0; i < 3; i++) B.N[3 * a + i] = (t[0][i] * n[3 * a] + t[1][i] * n[3 * a + 1] + t[2][i] * n[3 * a + 2]) * F.j;
  V<S> v, out[5]; S oy[3][2]; if (y) v = raise(h, f.a3, f.i, y[0]); B.a3 = f.a3; B.m = f.a3; if (y) B.m += v; if (!all) return;
  strain_t(h, f, y, v, B.N, out, oy); B.P[0] = out[0]; B.P[1] = out[1]; for (int i = 0; i < 3; i++) B.R[i] = out[2 + i]; }

template <class S> inline V<S> unit(const V<S> &a) { return a * inv(sqrt(dot(a, a))); }
template <class S> inline V<S> director(const V<S> *g, const S (*y)[2]) { const V<S> n = cross(g[0], g[1]); const S i = inv(sqrt(dot(n, n))); const V<S> a = n * i; return y ? a + raise(g, a, i, y[0]) : a; }
// jump, sine of the opening and tilts between the reference and the motion x, y
template <class S> inline void openings(const FluxIn<S> &I, const FluxLaw &L, const V<S> (*x)[10], const S (*y)[6][2], S *o) {
  const int s = L.s, w = 1 - s; const bool arms = I.arms; V<S> N[2], n[2], t, T; V<S> j = x[s][0] - x[w][0]; S c[2], q[2]; V<S> g[2][5];
  for (int k = 0; k < 2; k++) { for (int i = 0; i < (arms ? 5 : 2); i++) g[k][i] = I.X[k][1 + i] + x[k][1 + i]; N[k] = unit(cross(I.X[k][1], I.X[k][2])); n[k] = director<S>(g[k], L.thick[k] ? y[k] : nullptr); }
  if (arms) j += (n[s] - N[s]) * I.e[s] - (n[w] - N[w]) * I.e[w];
  for (int k = 0; k < 3; k++) o[k] = j[k];
  T = unit(I.X[s][1] * I.r[s][0] + I.X[s][2] * I.r[s][1]); t = unit(g[s][0] * I.r[s][0] + g[s][1] * I.r[s][1]);
  c[0] = dot(N[w], N[s]); q[0] = dot(T, cross(N[w], N[s])); c[1] = dot(n[w], n[s]); q[1] = dot(t, cross(n[w], n[s])); o[3] = q[1] * c[0] - c[1] * q[0];
  // tangent of the other side at the end of its arm
  auto line = [&](const V<S> *g, const S (*y)[2]) { V<S> v = g[0] * I.r[w][0] + g[1] * I.r[w][1];
    if (arms) { using Q = D<S>; const S &a = I.r[w][0], &b = I.r[w][1]; const V<S> e[2] = {g[2] * a + g[4] * b, g[4] * a + g[3] * b}; V<Q> h[2]; Q z[1][2]; for (int i = 0; i < 2; i++) { for (int k = 0; k < 3; k++) h[i][k] = Q(g[i][k], e[i][k]); if (y) z[0][i] = Q(y[0][i], y[1][i] * a + y[2][i] * b); }
      const V<Q> m = director<Q>(h, y ? z : nullptr); v += V<S>(m[0].e, m[1].e, m[2].e) * I.e[w]; }
    return unit(v); };
  // tilts, less those of the reference, which are zero but for rounding and the tolerance of the points
  const V<S> l = line(g[w], L.thick[w] ? y[w] : nullptr), l0 = line(I.X[w] + 1, nullptr); const bool both = L.smooth != 0 && (L.thick[0] || L.thick[1]); o[4] = dot(both ? n[s] - n[w] * L.smooth : n[s], l) - dot(both ? N[s] - N[w] * L.smooth : N[s], l0);
  o[5] = L.other ? dot(n[w], l) - dot(N[w], l0) : S(0.0); }

constexpr int NEAR[3][5] = {{1, 2, 3, 4, 5}, {3, 5, 6, 9, 8}, {5, 4, 8, 7, 9}};      // derivatives _1 .. _12 of the field, and their derivatives along u and v
constexpr int NEARY[3][3] = {{0, 1, 2}, {1, 3, 5}, {2, 5, 4}};
// force and moment of side s; given: strains and their derivatives that take the place of those of x; still: forces on the base vectors of the reference
template <class S> inline void own(const FluxIn<S> &I, const FluxLaw &L, const S (*given)[6], bool still, S *f) {
  using Q = D<S>; const int s = L.s, z = L.from; const Material &M = *L.M[s]; const bool thick = L.thick[s]; Bent<Q> B[2]; const auto &C = I.C[s];
  for (int b = 0; b < 2; b++) { V<Q> G[5], g[5]; Q m[6], y[3][2], c[6][6]; for (int i = 0; i < (I.heat ? 6 : 36); i++) c[i / 6][i % 6] = L.varies[s] ? Q(C[0][i / 6][i % 6], C[1 + b][i / 6][i % 6]) : Q(C[0][i / 6][i % 6], S(0.0));
    for (int i = 0; i < 5; i++) for (int a = 0; a < 3; a++) { const S X = I.X[z][NEAR[0][i]][a], Y = I.X[z][NEAR[1 + b][i]][a]; G[i][a] = Q(X, Y); g[i][a] = Q(X + I.x[z][NEAR[0][i]][a], Y + I.x[z][NEAR[1 + b][i]][a]); }
    if (thick) for (int i = 0; i < 3; i++) for (int a = 0; a < 2; a++) y[i][a] = Q(I.y[z][NEARY[0][i]][a], I.y[z][NEARY[1 + b][i]][a]);
    const Q(*py)[2] = thick ? y : nullptr; if (given) for (int i = 0; i < 6; i++) m[i] = Q(given[0][i], given[1 + b][i]); else if (!I.heat) strains<Q>(G, g, py, m);
    bent<Q>(G, c, M, I.heat, m, still ? G : g, still ? nullptr : py, B[b], true); }
  const S nu[2] = {I.r[s][1] * I.side, I.r[s][0] * I.side * -1.0}; V<S> q, m, g[2]; S mb[2];
  auto v = [](const V<Q> &a) { return V<S>(a[0].v, a[1].v, a[2].v); }; auto e = [](const V<Q> &a) { return V<S>(a[0].e, a[1].e, a[2].e); };
  q = (v(B[0].P[0]) - e(B[0].R[0]) - e(B[1].R[2]) * 0.5) * nu[0] + (v(B[0].P[1]) - e(B[0].R[2]) * 0.5 - e(B[1].R[1])) * nu[1];
  const Q *N = B[0].N; mb[0] = N[3].v * nu[0] + N[5].v * nu[1]; mb[1] = N[5].v * nu[0] + N[4].v * nu[1];
  for (int a = 0; a < 2; a++) { g[a] = I.X[z][1 + a]; if (!still) g[a] += I.x[z][1 + a]; }
  const V<S> d = v(B[0].m), t = unit(g[0] * I.r[s][0] + g[1] * I.r[s][1]), b = cross(t, d); m = g[0] * mb[0] + g[1] * mb[1];
  if (I.arms) m = m - q * I.e[s];
  for (int i = 0; i < 3; i++) f[i] = q[i]; f[3] = dot(m, b); f[4] = dot(m, t);
  if (thick && !still) { const S c = dot(t, d), i = inv(S(1.0) - c * c); f[3] = f[3] * i; f[4] = (f[4] - c * dot(m, d)) * i; }
  if (L.ground) f[0] = f[1] = f[2] = f[4] = S(0.0); }      // m . dt with t = the director, which may lean along the curve
// moment along the curve on the director of the other side, which ends at the line too
template <class S> inline S far(const FluxIn<S> &I, const FluxLaw &L, const S *given, bool still) {
  const int w = 1 - L.s; V<S> g[5]; S m[6]; const V<S> *G = I.X[w] + 1; Bent<S> B; for (int i = 0; i < 5; i++) g[i] = G[i] + I.x[w][1 + i]; if (given) std::copy(given, given + 6, m); else if (!I.heat) strains<S>(G, g, I.y[w], m);
  bent<S>(G, I.C[w][0], *L.M[w], I.heat, m, still ? G : g, still ? nullptr : I.y[w], B, false); const S nu[2] = {I.r[w][1] * I.back, I.r[w][0] * I.back * -1.0}; const V<S> *h = still ? G : g;
  return dot(h[0] * (B.N[3] * nu[0] + B.N[5] * nu[1]) + h[1] * (B.N[5] * nu[0] + B.N[4] * nu[1]), unit(h[0] * I.r[w][0] + h[1] * I.r[w][1])); }

template <class S> inline FluxOut<S> flux(const FluxIn<S> &I, const FluxLaw &L) {
  FluxOut<S> O; own<S>(I, L, nullptr, false, O.f); openings(I, L, I.x, I.y, O.o); O.f[5] = L.other > 1 ? far<S>(I, L, nullptr, false) : S(0.0); O.k = S(0.0);
  if (L.other && !I.heat) { const int w = 1 - L.s; const V<S> n = cross(I.X[w][1], I.X[w][2]), t = I.X[w][1] * I.r[w][0] + I.X[w][2] * I.r[w][1]; const S a = I.r[w][1] * I.h[0], b = I.r[w][0] * I.h[1];      // L kz D / h, h = J / L (..)^(1/2)
    O.k = dot(t, t) * inv(sqrt(dot(n, n) * (a * a + b * b))) * (I.C[w][0][3][3] + I.C[w][0][4][4]) * (I.kz * 0.5); }
  return O; }

template <class S> inline S work(const S *f, const S *o, bool other) { S w = f[0] * o[0]; for (int i = 1; i < (other ? 6 : 5); i++) w += f[i] * o[i]; return -w; }
// The part of the energy linear in u from which the stiffness of the stresses comes: forces of u on the openings of x, and the opening of u with the forces of x on the base vectors of the reference. With the turned ones the
// product of strain, turn and opening would count twice in the third derivatives of the energy
template <class S> inline S held(const FluxIn<S> &I, const FluxLaw &L) {
  using Q = D<S>; S more[3][6], third[6], oo[6], o[6], f[6]; const S o0(0.0); const int w = 1 - L.s; const bool other = L.other > 1;
  {                                                      // parts of the strains, their derivatives and the openings that are linear in u
    using W = D<Q>; auto lin = [&](int set, int b, bool thick, S *v, S *e) { V<W> G[5], g[5]; W y[3][2], q[6]; for (int i = 0; i < 5; i++) for (int a = 0; a < 3; a++) { const Q X(I.X[set][NEAR[0][i]][a], I.X[set][NEAR[1 + b][i]][a]); G[i][a] = W(X, Q(0.0)); g[i][a] = W(X, Q(I.u[set][NEAR[0][i]][a], I.u[set][NEAR[1 + b][i]][a])); }
      if (thick) for (int i = 0; i < 3; i++) for (int a = 0; a < 2; a++) y[i][a] = W(Q(0.0), Q(I.yu[set][NEARY[0][i]][a], I.yu[set][NEARY[1 + b][i]][a]));
      strains<W>(G, g, thick ? y : nullptr, q); for (int i = 0; i < 6; i++) { v[i] = q[i].e.v; if (e) e[i] = q[i].e.e; } };
    for (int b = 0; b < 2; b++) lin(L.from, b, L.thick[L.s], more[0], more[1 + b]); if (other) lin(w, 0, true, third, nullptr);
    FluxIn<Q> J; J.arms = I.arms; for (int k = 0; k < 2; k++) { J.r[k][0] = Q(I.r[k][0], o0); J.r[k][1] = Q(I.r[k][1], o0); J.e[k] = Q(I.e[k], o0); for (int i = 0; i < 6; i++) { for (int a = 0; a < 3; a++) { J.X[k][i][a] = Q(I.X[k][i][a], o0); J.x[k][i][a] = Q(o0, I.u[k][i][a]); } for (int a = 0; a < 2; a++) J.y[k][i][a] = Q(o0, I.yu[k][i][a]); } }
    Q q[6]; openings(J, L, J.x, J.y, q); for (int i = 0; i < 6; i++) oo[i] = q[i].e; }
  own<S>(I, L, more, false, f); if (other) f[5] = far<S>(I, L, third, false); openings(I, L, I.x, I.y, o); S r = work(f, o, other); own<S>(I, L, nullptr, true, f); if (other) f[5] = far<S>(I, L, nullptr, true); return r + work(f, oo, other); }
template <class S> inline S energy(const FluxIn<S> &I, const FluxLaw &L) { if (I.stress) return held(I, L); FluxOut<S> O = flux(I, L); if (I.mix) for (int i = 0; i < 6; i++) { O.f[i].v = I.mix[i].v; O.o[i].v = I.mix[6 + i].v; } S w = work(O.f, O.o, L.other > 1); if (L.other && !I.heat) w += O.k * O.o[5] * O.o[5] * 0.5; return w; }
}  // namespace iga
