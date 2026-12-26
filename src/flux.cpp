// Nitsche's term of the joints (flux.hpp): forces, matrices and derivatives. All come from one function of the inputs at a point and its tape.
#include "assemble.hpp"
#include "flux.hpp"

// functions of a side at a point with their derivatives up to the order 3 (n = 10) or 4 (n = 15)
struct Wide { int nen; const int *id; double R[15][MAXN]; const Shell *S; const double *E;
  static double binom(int n, int k) { static const double b[5][5] = {{1}, {1, 1}, {1, 2, 1}, {1, 3, 3, 1}, {1, 4, 6, 4, 1}}; return b[n][k]; }
  static int at(int a, int b) { static const int t[5][5] = {{0, 2, 4, 7, 11}, {1, 5, 9, 13, -1}, {3, 8, 14, -1, -1}, {6, 12, -1, -1, -1}, {10, -1, -1, -1, -1}}; return t[a][b]; }
  // derivative k of a product less the part a_k b_0
  template <class A, class B> static double rest(int k, A a, B b) { double s = 0; const int m = KU[k], n = KV[k]; for (int i = 0; i <= m; i++) for (int j = 0; j <= n; j++) if (i + j < m + n) s += binom(m, i) * binom(n, j) * a(at(i, j)) * b(at(m - i, n - j)); return s; }
  // derivatives of the functions of the span s by those of lower degree
  static void line(const Knots &U, int p, int s, double u, double N[5][16]) {
    double T[16][16]; T[0][0] = 1; auto up = [&](int d, const double *a, double *b, bool der) { for (int r = 0; r <= d; r++) { const int i = s - d + r; b[r] = 0; if (r > 0) { const double h = U[i + d] - U[i]; if (h > 0) b[r] += a[r - 1] * (der ? d : u - U[i]) / h; }
      if (r < d) { const double h = U[i + d + 1] - U[i + 1]; if (h > 0) b[r] += a[r] * (der ? -d : U[i + d + 1] - u) / h; } } };
    for (int d = 1; d <= p; d++) up(d, T[d - 1], T[d], false);
    for (int k = 0; k < 5; k++) { std::fill(N[k], N[k] + 16, 0.0); if (k > p) continue; double a[16], b[16]; std::copy(T[p - k], T[p - k] + p - k + 1, a); for (int d = p - k + 1; d <= p; d++) { up(d, a, b, true); std::copy(b, b + d + 1, a); } std::copy(a, a + p + 1, N[k]); } }
  void set(const Shell &s, const Joint::Group &g, int side, const Joint::Pt &p, int n) { S = &s; id = g.id[side].data(); nen = (int)g.id[side].size(); E = s.extraction(g.leaf[side]); double A[5][16], B[5][16];
    const int l = s.local ? s.local->leaf[g.leaf[side]].level : 0; line(s.local ? s.local->U[l] : s.U, s.p, p.a[side] + s.p, p.u[side].u, A); line(s.local ? s.local->W[l] : s.W, s.q, p.b[side] + s.q, p.v[side].u, B); const int m = (s.p + 1) * (s.q + 1); double W[15] = {};
    for (int k = 0; k < n; k++) { double t[MAXN]; for (int i = 0, c = 0; i <= s.p; i++) for (int j = 0; j <= s.q; j++, c++) t[c] = A[KU[k]][i] * B[KV[k]][j];
      for (int f = 0; f < nen; f++) { double r = 0; if (E) for (int c = 0; c < m; c++) r += E[m * f + c] * t[c]; else r = t[f]; W[k] += R[k][f] = r * s.w[id[f]]; } }
    const double i = 1 / W[0]; for (int f = 0; f < nen; f++) for (int k = 0; k < n; k++) R[k][f] = (R[k][f] - rest(k, [&](int a) { return R[a][f]; }, [&](int b) { return W[b]; })) * i; }
  void field(const double *f, V3 *v, int n) const { for (int k = 0; k < n; k++) { V3 s; if (f) for (int i = 0; i < nen; i++) { const double *q = f + 3 * id[i]; s += V3(q[0], q[1], q[2]) * R[k][i]; } v[k] = s; } }
  void add(const V3 *c, double w, double *f) const { for (int k = 0; k < 10; k++) for (int i = 0; i < nen; i++) for (int a = 0; a < 3; a++) f[3 * id[i] + a] += w * R[k][i] * c[k][a]; }
  // change of the functions with their weights: R_i (r_i - r), r_i = w'_i / w_i, r = sum R_i r_i
  void turn(const double *dw, double (*dR)[MAXN]) const { double r[10]; for (int k = 0; k < 10; k++) { r[k] = 0; for (int i = 0; i < nen; i++) r[k] += R[k][i] * dw[id[i]] / S->w[id[i]]; }
    for (int i = 0; i < nen; i++) for (int k = 0; k < 10; k++) dR[k][i] = R[k][i] * (dw[id[i]] / S->w[id[i]] - r[0]) - rest(k, [&](int a) { return R[a][i]; }, [&](int b) { return r[b]; }); }
  void change(const double *f, const double *df, const double (*dR)[MAXN], V3 *v) const { for (int k = 0; k < 10; k++) { V3 s; for (int i = 0; i < nen; i++) for (int a = 0; a < 3; a++) s[a] += (df ? R[k][i] * df[3 * id[i] + a] : 0.0) + (f ? dR[k][i] * f[3 * id[i] + a] : 0.0); v[k] = s; } }
  // gradient with respect to the weights of sum_k c[k] . f_k
  void weights(const V3 *c, const double *f, const V3 *v, double w, double *gw) const { if (!f) return; for (int i = 0; i < nen; i++) { double s = 0; for (int k = 0; k < 10; k++) for (int a = 0; a < 3; a++) s += c[k][a] * (R[k][i] * (f[3 * id[i] + a] - v[0][a]) - rest(k, [&](int b) { return R[b][i]; }, [&](int b) { return v[b][a]; })); gw[id[i]] += w * s / S->w[id[i]]; } }
};
template <class F> static void visit(const Model &m, F point) { size_t n = 0; for (auto &j : m.joint) for (auto &g : j.group) for (auto &p : g.pt) { if (j.flux >= 0) point(j, g, p, n); n++; } }

// Inputs as numbers S made by of(value); X(side, k, a), x(side, k, a) and u(side, k, a) give the fields
template <class S, class T, class FX, class Fx, class Fu> static void inputs(const Model &m, const Joint &j, const Joint::Pt &p, bool stress, bool all, FX X, Fx x, Fu u, FluxIn<S> &I) {
  auto in = [](bool on, const T &a) { return on ? S::input(a) : S(a, -1); }; I.stress = stress; I.arms = j.arm[0] != 0 || j.arm[1] != 0 || all; const auto &C = m.sh[j.patch[j.flux]].mat.C;
  for (int s = 0; s < 2; s++) for (int k = 0; k < 10; k++) for (int a = 0; a < 3; a++) I.x[s][k][a] = in(true, x(s, k, a));      // first, so their places are known
  for (int s = 0; s < 2; s++) { for (int k = 0; k < 10; k++) for (int a = 0; a < 3; a++) { I.X[s][k][a] = in(all, X(s, k, a)); if (stress) I.u[s][k][a] = in(all, u(s, k, a)); } for (int a = 0; a < 2; a++) I.r[s][a] = in(all, T(p.g.r[s][a])); I.e[s] = in(all, T(j.arm[s])); }
  for (int i = 0; i < 36; i++) I.C[i / 6][i % 6] = in(all, T(C[i / 6][i % 6])); }

FAST static void second(const int *col, int nc, double *G) { Tape<double>::get().second<12>(col, nc, 60, G); }
template <class T> static void second(const int *col, int nc, T *G) { Tape<T>::get().template second<12>(col, nc, 60, G); }
// second derivatives with respect to x. At rest forces and openings are zero, and products of their gradients are enough
template <class T, class FX, class Fx, class Fu> static void curvature(const Model &m, const Joint &j, const Joint::Pt &p, int at, bool stress, bool rest, FX X, Fx x, Fu u, T *H) {
  const Material &M = m.sh[j.patch[j.flux]].mat; const double side = j.side[at];
  if (rest) { using S = Rev<T>; auto &tape = Tape<T>::get(); tape.clear(); FluxIn<S> I; inputs<S, T>(m, j, p, false, false, X, x, u, I); const FluxOut<S> O = flux(I, M, j.flux, side); std::fill(H, H + 3600, T(0.0));
    for (int i = 0; i < 5; i++) { T a[60], b[60]; const auto &f = tape.back(O.f[i].i); std::copy(f.begin(), f.begin() + 60, a); const auto &o = tape.back(O.o[i].i); std::copy(o.begin(), o.begin() + 60, b);
      for (int k = 0; k < 60; k++) for (int l = 0; l < 60; l++) H[60 * k + l] += (a[k] * b[l] + b[k] * a[l]) * -1.0; }
    return; }
  // the energy is linear in the third derivatives of side s, side 1 - s has only what the openings use, and its displacement acts as that of side s with the other sign: those columns follow from the symmetry
  // The operations are recorded once, with plain numbers; the second derivatives follow from N columns at a time along the record
  constexpr int N = 12; using S = Rev<T>; auto &tape = Tape<T>::get(); const int o = j.flux, n = j.arm[0] != 0 || j.arm[1] != 0 ? 33 : 24; int col[33], place[60]; std::fill(place, place + 60, -1);
  for (int i = 0; i < n; i++) { col[i] = i < 18 ? 30 * o + i : 30 * (1 - o) + 3 + i - 18; place[col[i]] = i; }
  std::fill(H, H + 3600, T(0.0)); tape.clear(); FluxIn<S> I; inputs<S, T>(m, j, p, stress, false, X, x, u, I); const S w = energy(I, M, j.flux, side); if (w.i < 0) return; tape.back(w.i); tape.use(w.i, 60); T g[60 * N];
  for (int c = 0; c < n; c += N) { const int nc = std::min(N, n - c); second(col + c, nc, g);
    for (int l = 0; l < nc; l++) { const int q = col[c + l]; for (int k = 0; k < 60; k++) { H[60 * k + q] = g[N * k + l]; if (place[k] < 0) H[60 * q + k] = g[N * k + l]; } } }
  for (int k = 18; k < 30; k++) for (int a = 0; a < 3; a++) { const int r = 30 * o + k, c = 30 * (1 - o) + a; H[60 * r + c] = H[60 * c + r] = H[60 * r + 30 * o + a] * -1.0; } }

// Ke[j][3 a + b][i] += w A' H B, rows of the functions of both sides
static void product(const Wide *W, const double *H, const double (*const A[2])[MAXN], const double (*const B[2])[MAXN], double w, double *Ke) {
  const int n[2] = {W[0].nen, W[1].nen}, N = n[0] + n[1];
  for (int s = 0, col = 0; s < 2; s++) for (int j = 0; j < n[s]; j++, col++) { double h[60][3] = {}; for (int r = 0; r < 60; r++) for (int l = 0; l < 10; l++) { const double b = w * B[s][l][j]; for (int c = 0; c < 3; c++) h[r][c] += H[60 * r + 30 * s + 3 * l + c] * b; }
    double *K = Ke + 9 * N * col; for (int t = 0, at = 0; t < 2; at += n[t++]) for (int k = 0; k < 10; k++) { const double *R = A[t][k]; for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) { const double g = h[30 * t + 3 * k + a][b]; double *q = K + (3 * a + b) * N + at; for (int i = 0; i < n[t]; i++) q[i] += R[i] * g; } } } }

void flux_matrix(const Model &m, const FluxTask &t, const Joint &j, const Joint::Group &g, double *Ke) {
  Wide W[2]; static thread_local double dR[2][10][MAXN]; V3 X[2][10], d[2][10], X1[2][10], d1[2][10]; const Shell *S[2] = {&m.sh[j.patch[0]], &m.sh[j.patch[1]]}; const bool change = t.kind & 1;
  for (auto &p : g.pt) { for (int s = 0; s < 2; s++) { W[s].set(*S[s], g, s, p, 10); W[s].field(S[s]->P.data(), X[s], 10); W[s].field(S[s]->loc(t.d), d[s], 10); if (change) { W[s].turn(S[s]->loc(t.dw, 1), dR[s]); W[s].change(S[s]->P.data(), S[s]->loc(t.dP), dR[s], X1[s]); W[s].change(S[s]->loc(t.d), S[s]->loc(t.dd), dR[s], d1[s]); } }
    double H[3600], H1[3600]; const double (*const R[2])[MAXN] = {W[0].R, W[1].R}; const double (*const Q[2])[MAXN] = {dR[0], dR[1]};
    auto run = [&](auto zero, auto X, auto x, auto u, bool rest) { using T = decltype(zero); std::vector<T> h(3600); curvature<T>(m, j, p, p.k, t.stress, rest, X, x, u, h.data()); return h; };
    if (t.kind == 0) { bool rest = true; for (int s = 0; s < 2; s++) for (auto &v : d[s]) rest = rest && dot(v, v) == 0; auto h = run(0.0, [&](int s, int k, int a) { return X[s][k][a]; }, [&](int s, int k, int a) { return d[s][k][a]; }, [](int, int, int) { return 0.0; }, rest); std::copy(h.begin(), h.end(), H); }
    else if (t.kind == 1) { bool rest = true; for (int s = 0; s < 2; s++) for (int k = 0; k < 10; k++) rest = rest && dot(d[s][k], d[s][k]) == 0 && dot(d1[s][k], d1[s][k]) == 0;
      auto h = run(D1(), [&](int s, int k, int a) { return D1(X[s][k][a], X1[s][k][a]); }, [&](int s, int k, int a) { return D1(d[s][k][a], d1[s][k][a]); }, [](int, int, int) { return D1(); }, rest); for (int i = 0; i < 3600; i++) { H[i] = h[i].v; H1[i] = h[i].e; } }
    else if (t.kind == 2) { auto f = [&](int s, int k, int a) { return D1(0.0, d[s][k][a]); }; auto o = [](int, int, int) { return D1(); }; auto Y = [&](int s, int k, int a) { return D1(X[s][k][a]); }; auto h = t.stress ? run(D1(), Y, o, f, false) : run(D1(), Y, f, o, false); for (int i = 0; i < 3600; i++) H[i] = h[i].e; }
    else { auto f = [&](int s, int k, int a) { return D2(D1(0.0), D1(d[s][k][a], d1[s][k][a])); }; auto o = [](int, int, int) { return D2(); }; auto Y = [&](int s, int k, int a) { return D2(D1(X[s][k][a], X1[s][k][a]), D1(0.0)); }; auto h = t.stress ? run(D2(), Y, o, f, false) : run(D2(), Y, f, o, false); for (int i = 0; i < 3600; i++) { H[i] = h[i].e.v; H1[i] = h[i].e.e; } }
    if (change) { product(W, H1, R, R, p.w, Ke); product(W, H, Q, R, p.w, Ke); product(W, H, R, Q, p.w, Ke); } else product(W, H, R, R, p.w, Ke); } }

void flux_fint(const Model &m, const double *d, double *f) {
  using S = Rev<double>; visit(m, [&](const Joint &j, const Joint::Group &g, const Joint::Pt &p, size_t) { static thread_local Wide W[2]; V3 X[2][10], u[2][10]; for (int s = 0; s < 2; s++) { const Shell &Q = m.sh[j.patch[s]]; W[s].set(Q, g, s, p, 10); W[s].field(Q.P.data(), X[s], 10); W[s].field(Q.loc(d), u[s], 10); }
    auto &tape = Tape<double>::get(); tape.clear(); FluxIn<S> I; inputs<S, double>(m, j, p, false, false, [&](int s, int k, int a) { return X[s][k][a]; }, [&](int s, int k, int a) { return u[s][k][a]; }, [](int, int, int) { return 0.0; }, I);
    const auto &b = tape.back(energy(I, m.sh[j.patch[j.flux]].mat, j.flux, j.side[p.k]).i); for (int s = 0; s < 2; s++) { V3 c[10]; for (int i = 0; i < 30; i++) c[i / 3][i % 3] = b[30 * s + i]; W[s].add(c, p.w, m.sh[j.patch[s]].loc(f)); } }); }

void flux_dfint(const Model &m, const double *d, const double *dP, const double *dw, double *f) {
  using S = Rev<D1>; visit(m, [&](const Joint &j, const Joint::Group &g, const Joint::Pt &p, size_t) { static thread_local Wide W[2]; static thread_local double dR[2][10][MAXN]; V3 X[2][10], u[2][10], X1[2][10], u1[2][10];
    for (int s = 0; s < 2; s++) { const Shell &Q = m.sh[j.patch[s]]; W[s].set(Q, g, s, p, 10); W[s].field(Q.P.data(), X[s], 10); W[s].field(Q.loc(d), u[s], 10); W[s].turn(Q.loc(dw, 1), dR[s]); W[s].change(Q.P.data(), Q.loc(dP), dR[s], X1[s]); W[s].change(Q.loc(d), nullptr, dR[s], u1[s]); }
    auto &tape = Tape<D1>::get(); tape.clear(); FluxIn<S> I; inputs<S, D1>(m, j, p, false, false, [&](int s, int k, int a) { return D1(X[s][k][a], X1[s][k][a]); }, [&](int s, int k, int a) { return D1(u[s][k][a], u1[s][k][a]); }, [](int, int, int) { return D1(); }, I);
    const auto &b = tape.back(energy(I, m.sh[j.patch[j.flux]].mat, j.flux, j.side[p.k]).i);
    for (int s = 0; s < 2; s++) { V3 c[10]; double *q = m.sh[j.patch[s]].loc(f); for (int i = 0; i < 30; i++) c[i / 3][i % 3] = b[30 * s + i].e; W[s].add(c, p.w, q); for (int k = 0; k < 10; k++) for (int i = 0; i < W[s].nen; i++) for (int a = 0; a < 3; a++) q[3 * W[s].id[i] + a] += p.w * dR[s][k][i] * b[30 * s + 3 * k + a].v; } }); }

void flux_adjoint(const Model &m, int kind, const double *d_, const double *a_, const double *b_, const double *c_, Adj &A, size_t start) {
  visit(m, [&](const Joint &j, const Joint::Group &g, const Joint::Pt &p, size_t n) { static thread_local Wide W[2]; V3 X[2][15], F[4][2][15]; const double *fs[4] = {d_, a_, b_, c_};
    for (int s = 0; s < 2; s++) { const Shell &Q = m.sh[j.patch[s]]; W[s].set(Q, g, s, p, 15); W[s].field(Q.P.data(), X[s], 15); for (int f = 0; f < 4; f++) W[s].field(Q.loc(fs[f]), F[f][s], 15); }
    // seed: the number of a displacement from its parts along d, a, b, c; read(f, bar): derivative of the highest coefficient with respect to the part f
    auto go = [&](auto seed, auto top, auto read) { using T = decltype(seed(0., 0., 0., 0.)); using S = Rev<T>; auto &tape = Tape<T>::get(); tape.clear(); FluxIn<S> I; const bool stress = kind == 3;
      auto x = [&](int s, int k, int a) { return seed(stress ? 0.0 : F[0][s][k][a], F[1][s][k][a], F[2][s][k][a], F[3][s][k][a]); }; auto u = [&](int s, int k, int a) { return seed(F[0][s][k][a], 0., 0., 0.); };
      inputs<S, T>(m, j, p, stress, true, [&](int s, int k, int a) { return T(X[s][k][a]); }, x, u, I); const S w = energy(I, m.sh[j.patch[j.flux]].mat, j.flux, j.side[p.k]); const auto &b = tape.back(w.i);
      double *at = &A.points[start + 11 * n]; at[8] += top(w.v); A.v += p.w * top(w.v); auto bar = [&](const S &q) { return b[q.i]; };
      for (int s = 0; s < 2; s++) { const Shell &Q = m.sh[j.patch[s]]; double *gw = Q.loc(A.w.data(), 1); V3 c[10];
        auto use = [&](const V3 *c, const V3 *v, const double *f) { for (int e = 0; e < 2; e++) for (int k = 0; k < 10; k++) at[2 * s + e] += p.w * dot(c[k], v[UP[e][k]]); W[s].weights(c, f, v, p.w, gw); };
        for (int k = 0; k < 10; k++) for (int a = 0; a < 3; a++) c[k][a] = k ? top(bar(I.X[s][k][a])) : 0.0;
        W[s].add(c, p.w, Q.loc(A.P.data())); use(c, X[s], Q.P.data());
        for (int f = 0; f < 4; f++) { if (!fs[f]) continue; for (int k = 0; k < 10; k++) for (int a = 0; a < 3; a++) c[k][a] = read(f, bar((stress && !f ? I.u : I.x)[s][k][a])); if (!f) W[s].add(c, p.w, Q.loc(A.d.data())); use(c, F[f][s], Q.loc(fs[f])); }
        for (int a = 0; a < 2; a++) at[4 + 2 * s + a] += p.w * top(bar(I.r[s][a])); at[9 + s] += p.w * top(bar(I.e[s])); }
      for (int i = 0; i < 36; i++) A.C[36 * j.patch[j.flux] + i] += p.w * top(bar(I.C[i / 6][i % 6])); };
    auto t1 = [](const D1 &c) { return c.e; }; auto t2 = [](const D2 &c) { return c.e.e; }; auto t3 = [](const D3 &c) { return c.e.e.e; };
    if (kind == 0) go([](double u, double a, double, double) { return D1(u, a); }, t1, [](int f, const D1 &b) { return f == 0 ? b.e : f == 1 ? b.v : 0.0; });
    if (kind == 1) go([](double u, double a, double b, double) { return D2(D1(u, a), D1(b)); }, t2, [](int f, const D2 &b) { return f == 0 ? b.e.e : f == 1 ? b.e.v : f == 2 ? b.v.e : 0.0; });
    if (kind == 2 || kind == 3) go([](double u, double a, double b, double) { return D3(D2(D1(0.0, a), D1(b)), D2(u)); }, t3, [](int f, const D3 &b) { return f == 0 ? b.v.e.e : f == 1 ? b.e.e.v : f == 2 ? b.e.v.e : 0.0; });
    if (kind == 4) go([](double u, double a, double b, double c) { return D3(D2(D1(u, a), D1(b)), D2(c)); }, t3, [](int f, const D3 &b) { return f == 0 ? b.e.e.e : f == 1 ? b.e.e.v : f == 2 ? b.e.v.e : b.v.e.e; }); }); }

std::vector<double> flux_state(const Model &m, int joint, const double *d) {
  using S = Rev<double>; std::vector<double> r; const Joint *J = &m.joint.at(joint); if (J->flux < 0) return r; r.resize(5 * J->side.size()); size_t n = 0;
  visit(m, [&](const Joint &j, const Joint::Group &g, const Joint::Pt &p, size_t) { if (&j != J) return; static thread_local Wide W[2]; V3 X[2][10], u[2][10]; for (int s = 0; s < 2; s++) { const Shell &Q = m.sh[j.patch[s]]; W[s].set(Q, g, s, p, 10); W[s].field(Q.P.data(), X[s], 10); W[s].field(Q.loc(d), u[s], 10); }
    Tape<double>::get().clear(); FluxIn<S> I; inputs<S, double>(m, j, p, false, false, [&](int s, int k, int a) { return X[s][k][a]; }, [&](int s, int k, int a) { return u[s][k][a]; }, [](int, int, int) { return 0.0; }, I);
    const FluxOut<S> O = flux(I, m.sh[j.patch[j.flux]].mat, j.flux, j.side[p.k]); const double sg = j.flux ? 1 : -1; double *o = &r[5 * n++]; for (int a = 0; a < 3; a++) o[a] = sg * O.f[a].v; o[3] = -sg * O.f[3].v; o[4] = work(O.f, O.o).v; }); return r; }
