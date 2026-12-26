// Mass, loads, results and the Python module
#include "assemble.hpp"

void bind_sparse(py::module_ &m, int &(*threads)());                    // sparse.cpp
int &threads() { static int n = 1; return n; }

// ---- mass ---- I: three moments of the density for every patch. With displacements d the directors are those of the deformed shell.
template <int N> static void mass_at(const V3 *A, const V3 *a, const double *I, double *H) { mass<N, double>(A[0], A[1], a[0], a[1], I, *reinterpret_cast<double(*)[N][N]>(H)); }
static py::tuple massm(const Model &m, const In &I, const In &d_) {
  ptr(I, 3 * (int)m.sh.size(), "inertia"); const double *D = ptr(d_, m.nd, "d", true); auto data = m.zeros(); double *dat = data.mutable_data();
  m.assemble(m.surface(), dat, 3, 0, 1, true, [&](const Shell &s, const Point &x, double *H, double *) { V3 A[2], a[2]; x.all(s.P.data(), A, 1, 2); x.all(s.loc(D), a, 1, 2); reg(A, x); for (int k = 0; k < 2; k++) a[k] += A[k];
    const double *i = s.moments(x, &I[3 * (&s - m.sh.data())]); if (s.thick) mass_at<11>(A, a, i, H); else mass_at<9>(A, a, i, H); });
  return m.csr(data); }
static py::tuple dmass(const Model &m, const In &I, const In &d_, const In &dP_, const In &dw_, const In &dd_) {
  ptr(I, 3 * (int)m.sh.size(), "inertia"); const double *D = ptr(d_, m.nd, "d", true), *dP = ptr(dP_, 3 * m.nn, "dP"), *dw = ptr(dw_, m.nn, "dw"), *dd = ptr(dd_, m.nd, "dd", true); auto data = m.zeros(); double *dat = data.mutable_data();
  m.assemble(m.surface(), dat, 3, 0, 1, false, [&](const Shell &s, const Point &x, double *H, double *dH) { static thread_local double dR[6][MAXN]; s.dbasis(x, s.loc(dw, 1), dR); V3 X[2], X1[2], u[2], u1[2]; V<D1> A[2], a[2];
    x.all(s.P.data(), X, 1, 2); x.all(s.loc(D), u, 1, 2); s.change(x, dR, 3, s.P.data(), s.loc(dP), 1, 2, X1[0].x); s.change(x, dR, 3, s.loc(D), s.loc(dd), 1, 2, u1[0].x);
    for (int k = 0; k < 6; k++) { const int i = k / 3, j = k % 3; A[i][j] = D1(X[i][j], X1[i][j]); a[i][j] = D1(X[i][j] + u[i][j], X1[i][j] + u1[i][j]); }
    auto go = [&](auto n) { constexpr int N = decltype(n)::value; D1 h[N][N]; mass<N, D1>(A[0], A[1], a[0], a[1], s.moments(x, &I[3 * (&s - m.sh.data())]), h); for (int k = 0; k < N * N; k++) { H[k] = h[k / N][k % N].v; dH[k] = h[k / N][k % N].e; } };
    if (s.thick) go(std::integral_constant<int, 11>()); else go(std::integral_constant<int, 9>()); }, dw);
  return m.csr(data); }
static py::tuple adjoint_mass(const Model &m, const In &I, const In &d_, const In &a_, const In &b_) {
  ptr(I, 3 * (int)m.sh.size(), "inertia"); const double *Dd = ptr(d_, m.nd, "d", true), *Da = ptr(a_, m.nd, "a"), *Db = ptr(b_, m.nd, "b"); const auto jobs = m.surface(); Adj A(m, jobs, true);
  run(jobs, [&](const Job &J) { const Shell &s = m.sh[J.patch]; const double *d = s.loc(Dd), *a = s.loc(Da), *b = s.loc(Db); double *gw = s.loc(A.w.data(), 1); auto &part = A.part[J.index];
    s.loop(J, [&](const Point &x) { V3 X[6], u[6], al[6], be[6], cX[2], cx[2], ca[3], cb[3]; double ay[3][2] = {}, by[3][2] = {}, ka[1][2], kb[1][2], f[11], g[11], fa[11] = {}, fb[11] = {}; x.all(s.P.data(), X); x.all(d, u); x.all(a, al); x.all(b, be);
      if (s.thick) { x.shear(s.shear(Da), ay, 1); x.shear(s.shear(Db), by, 1); } for (int k = 0; k < 9; k++) { f[k] = al[k / 3][k % 3]; g[k] = be[k / 3][k % 3]; } for (int k = 0; k < 2; k++) { f[9 + k] = ay[0][k]; g[9 + k] = by[0][k]; }
      const double *mom = s.moments(x, &I[3 * J.patch]); double *tab = A.section(J.patch, x);
      // T: derivatives with respect to the reference, and with displacements also to the deformed base vectors
      auto go = [&](auto num, auto n) { using T = decltype(num); constexpr int N = decltype(n)::value; constexpr bool both = std::is_same<T, Gr<12>>::value; V<T> E[4]; for (int k = 0; k < 12; k++) { E[k / 3][k % 3] = T(X[1 + k / 3 % 2][k % 3] + (k < 6 ? 0.0 : u[1 + k / 3 % 2][k % 3])); if (both || k < 6) E[k / 3][k % 3].d[k] = 1; }
        T M[N][N], phi; mass<N, T>(E[0], E[1], E[both ? 2 : 0], E[both ? 3 : 1], mom, M);
        for (int k = 0; k < N; k++) for (int l = 0; l < N; l++) { phi += M[k][l] * (f[k] * g[l]); fa[k] += M[k][l].v * g[l]; fb[l] += M[k][l].v * f[k]; }
        for (int i = 0; i < 3; i++) { double e[3] = {0, 0, 0}, P[N][N]; e[i] = 1; V3 G[2] = {X[1], X[2]}, h[2] = {X[1] + u[1], X[2] + u[2]}; mass<N, double>(G[0], G[1], h[0], h[1], e, P); for (int k = 0; k < N; k++) for (int l = 0; l < N; l++) (tab ? tab[24 + i] : part.I[i]) += x.w * P[k][l] * f[k] * g[l] * (tab ? I[3 * J.patch + i] : 1.0); }
        part.v += x.w * phi.v; A.at(J.patch, x, phi.v); for (int k = 0; k < 6; k++) { if constexpr (both) cx[k / 3][k % 3] = phi.d[6 + k]; cX[k / 3][k % 3] = phi.d[k] + cx[k / 3][k % 3]; } };
      auto size = [&](auto n) { if (d) go(Gr<12>(), n); else go(Gr<6>(), n); };
      if (s.thick) size(std::integral_constant<int, 11>()); else size(std::integral_constant<int, 9>());
      for (int k = 0; k < 9; k++) { ca[k / 3][k % 3] = fa[k]; cb[k / 3][k % 3] = fb[k]; } for (int k = 0; k < 2; k++) { ka[0][k] = fa[9 + k]; kb[0][k] = fb[9 + k]; }
      x.add(cX, s.loc(A.P.data()), 1, 2); s.weights(x, cX, 1, 2, s.P.data(), X, gw); s.weights(x, ca, 0, 3, a, al, gw); s.weights(x, cb, 0, 3, b, be, gw); if (d) { x.add(cx, s.loc(A.d.data()), 1, 2); s.weights(x, cx, 1, 2, d, u, gw); }
      if (s.thick) { s.weights(x, ka, s.shear(Da), ay, gw, 1); s.weights(x, kb, s.shear(Db), by, gw, 1); } }, [](auto &) {}); });
  return A.get(); }

// ---- loads ---- weight: a force per mass on a surface whose section varies. A list of (patch, kind, where, three numbers, u, v), where: "surface", "u0", "u1", "v0", "v1", "point", or "curve" with the number of the curve in the place of u
using LoadIn = std::tuple<int, std::string, std::string, In, double, double>; using Loads = std::vector<LoadIn>;
// field: a pressure with a number for every quadrature point
struct LoadRules { Rule a, b; double t[2]; const double *tangent(const Point &x) const { return jobs[0].C ? x.t : t; } Load kind; bool weigh = false, field = false; double density(const Point &x) const { return weigh ? s->table[LAW * x.k + 24] : field ? values[x.k] : 1.0; } bool scaled() const { return weigh || field; } In par, values; std::vector<Job> jobs; const Shell *s; };
template <class F> static void each_load(const Model &m, const Loads &loads, F f) {
  for (auto &l : loads) { LoadRules L; const Shell &s = m.sh.at(std::get<0>(l)); const std::string &kind = std::get<1>(l), &where = std::get<2>(l); L.par = std::get<3>(l); const double u = std::get<4>(l), v = std::get<5>(l); L.s = &s;
    static const std::pair<const char *, Load> K[] = {{"surface", Load::Surface}, {"follower", Load::Follower}, {"pressure", Load::Pressure}, {"edge", Load::Edge}, {"moment", Load::Moment}, {"point", Load::Point}, {"turned", Load::Turned}, {"turned edge", Load::TurnedEdge}, {"piston", Load::Piston}, {"field", Load::Pressure}, {"field follower", Load::Follower}};
    bool ok = false; if (kind == "weight") { if ((s.table.empty() && s.points() > 0) || where != "surface") throw std::invalid_argument("weight: the section of the patch does not vary"); L.kind = Load::Surface; ok = L.weigh = true; } for (auto &k : K) if (kind == k.first) { L.kind = k.second; ok = true; } if (!ok) throw std::invalid_argument("unknown load " + kind);
    if (kind.rfind("field", 0) == 0) { L.field = true; L.values = L.par; L.par = {1, 0, 0}; if ((int)L.values.size() != s.points() || where != "surface") throw std::invalid_argument("pressures at " + std::to_string(L.values.size()) + " points for " + std::to_string(s.points()) + " quadrature points"); }
    if (L.par.size() < (L.kind == Load::Piston ? 6u : 3u)) throw std::invalid_argument("load " + kind + " with " + std::to_string(L.par.size()) + " numbers");
    auto at = [&](bool first, double t) { return first ? Rule::point(s.U, s.p, s.nu, t) : Rule::point(s.W, s.q, s.nv, t); }; L.t[0] = where[0] != 'u'; L.t[1] = where[0] == 'u';
    if (where == "curve") { L.jobs.push_back(Job{std::get<0>(l), 0, 0, nullptr, nullptr, 0, 0, 0, 0, nullptr, &m.curves.at((int)u)}); if (L.jobs[0].C->patch != L.jobs[0].patch) throw std::invalid_argument("the curve belongs to another patch"); f(L); continue; }
    const List *pts = nullptr; if (where == "surface") { L.a = s.ru; L.b = s.rv; if (!s.list.start.empty()) pts = &s.list; } else if (where == "point") { L.a = at(true, u); L.b = at(false, v); }
    else if (where == "u0" || where == "u1") { L.a = at(true, where == "u0" ? s.U[s.p] : s.U[s.nu]); L.b = s.rv; } else if (where == "v0" || where == "v1") { L.a = s.ru; L.b = at(false, where == "v0" ? s.W[s.q] : s.W[s.nv]); }
    else throw std::invalid_argument("unknown edge " + where);
    make_jobs(L.jobs, std::get<0>(l), L.a, L.b, pts); f(L); } }
static In load_vector(const Model &m, const Loads &loads, const In &d_, const In &v_) {
  const double *D = ptr(d_, m.nd, "d", true), *W = ptr(v_, m.nd, "v", true); In f(m.nd, 0.0);
  each_load(m, loads, [&](const LoadRules &L) { const Shell &s = *L.s; const double *d = s.loc(D);
    run(L.jobs, [&](const Job &J) { s.loop(J, [&](const Point &x) { const V3 A1 = x.at(1, s.P.data()), A2 = x.at(2, s.P.data()); V3 c[3]; double cy[1][2]; load<double>(L.kind, L.par.data(), L.tangent(x), A1, A2, A1 + x.at(1, d), A2 + x.at(2, d), x.at(0, s.loc(W)), c, cy[0]); if (L.scaled()) c[0] = c[0] * L.density(x); x.add(c, s.loc(f.data()), 0, 3); if (s.thick) x.add_shear(cy, s.shear(f.data()), 1); }, [](auto &) {}); }); });
  return f; }
static In dload(const Model &m, const Loads &loads, const In &d_, const In &dP_, const In &dw_) {
  const double *D = ptr(d_, m.nd, "d", true), *DP = ptr(dP_, 3 * m.nn, "dP"), *Dw = ptr(dw_, m.nn, "dw"); In f_(m.nd, 0.0);
  each_load(m, loads, [&](const LoadRules &L) { const Shell &s = *L.s; const double *d = s.loc(D), *dP = s.loc(DP), *dw = s.loc(Dw, 1); double *f = s.loc(f_.data());
    run(L.jobs, [&](const Job &J) { static thread_local double dR[6][MAXN]; s.loop(J, [&](const Point &x) { s.dbasis(x, dw, dR); V<D1> A[4], c[3]; D1 cy[2]; const D1 r[2] = {L.tangent(x)[0], L.tangent(x)[1]}; V3 c1[3]; double *fy = s.shear(f_.data());
      for (int k = 0; k < 4; k++) { const int j = 1 + k % 2; V3 X = x.at(j, s.P.data()), Y = x.at(j, dP); if (k > 1) X += x.at(j, d);
        for (int i = 0; i < x.nen; i++) for (int a = 0; a < 3; a++) Y[a] += dR[j][i] * (s.P[3 * x.id[i] + a] + (k > 1 && d ? d[3 * x.id[i] + a] : 0));
        for (int a = 0; a < 3; a++) A[k][a] = D1(X[a], Y[a]); }
      load<D1>(L.kind, L.par.data(), r, A[0], A[1], A[2], A[3], V<D1>(), c, cy); if (L.scaled()) c[0] = c[0] * L.density(x); for (int k = 0; k < 9; k++) c1[k / 3][k % 3] = c[k / 3][k % 3].e;
      x.add(c1, f, 0, 3); for (int k = 0; k < 3; k++) for (int i = 0; i < x.nen; i++) for (int a = 0; a < 3; a++) f[3 * x.id[i] + a] += x.w * dR[k][i] * c[k][a].v;
      if (fy) for (int i = 0; i < x.nen; i++) for (int a = 0; a < 2; a++) fy[2 * x.id[i] + a] += x.w * (x.R[0][i] * cy[a].e + dR[0][i] * cy[a].v); }, [](auto &) {}); }); });
  return f_; }
static py::tuple load_tangent(const Model &m, const Loads &loads, const In &d_, const In &v_) {
  const double *D = ptr(d_, m.nd, "d", true), *W = ptr(v_, m.nd, "v", true); using T = Gr<6>; auto data = m.zeros(); double *dat = data.mutable_data();
  each_load(m, loads, [&](const LoadRules &L) {
    m.assemble(L.jobs, dat, 3, 0, 0, false, [&](const Shell &s, const Point &x, double *H, double *) { const V3 A[2] = {x.at(1, s.P.data()), x.at(2, s.P.data())}; V<T> a[2], c[3]; T cy[2]; const T r[2] = {L.tangent(x)[0], L.tangent(x)[1]}; const double *d = s.loc(D);
      for (int k = 0; k < 6; k++) { a[k / 3][k % 3] = T(A[k / 3][k % 3] + x.at(1 + k / 3, d)[k % 3]); a[k / 3][k % 3].d[k] = 1; } load<T>(L.kind, L.par.data(), r, V<T>(A[0]), V<T>(A[1]), a[0], a[1], V<T>(x.at(0, s.loc(W))), c, cy); if (L.field) for (int k = 0; k < 9; k++) c[k / 3][k % 3] = c[k / 3][k % 3] * L.density(x);
      for (int r = 0; r < 9; r++) for (int k = 0; k < 9; k++) H[9 * r + k] = k < 3 ? 0 : c[r / 3][r % 3].d[k - 3]; }); });
  return m.csr(data); }
// derivative of the pressure of a flow with respect to the velocity, symmetric
static py::tuple load_rate(const Model &m, const Loads &loads, const In &d_) {
  const double *D = ptr(d_, m.nd, "d", true); auto data = m.zeros(); double *dat = data.mutable_data();
  each_load(m, loads, [&](const LoadRules &L) { if (L.kind != Load::Piston) return;
    m.assemble(L.jobs, dat, 1, 0, 0, true, [&](const Shell &s, const Point &x, double *H, double *) { const double *d = s.loc(D); const V3 n = cross(x.at(1, s.P.data()) + x.at(1, d), x.at(2, s.P.data()) + x.at(2, d)); const double f = -L.par[1] / std::sqrt(dot(n, n));
      for (int r = 0; r < 3; r++) for (int k = 0; k < 3; k++) H[3 * r + k] = f * n[r] * n[k]; }); });
  return m.csr(data); }
// a . fext(d), or with b: a' KL(d) b, the derivative of the former along b
static py::tuple load_adjoint(const Model &m, const Loads &loads, const In &d_, const In &a_, const In &b_, const In &v_) {
  const double *W = ptr(v_, m.nd, "v", true), *D_ = ptr(d_, m.nd, "d", true), *Da = ptr(a_, m.nd, "a"), *Db = ptr(b_, m.nd, "b", true); using G = Gr<17>; using T = D<G>; In at_points; bool weigh = false; for (auto &l : loads) weigh = weigh || std::get<1>(l) == "weight"; Adj R(m, {}, weigh);
  each_load(m, loads, [&](const LoadRules &L) { const Shell &s = *L.s; const double *d = s.loc(D_), *a = s.loc(Da), *b = s.loc(Db); double *gw = s.loc(R.w.data(), 1); In v(L.jobs.size(), 0.0); const size_t first = at_points.size(); if (L.field) at_points.resize(first + L.values.size(), 0.0);
    run(L.jobs, [&](const Job &J) { s.loop(J, [&](const Point &x) { V3 X[6], w[6], al[6], be[6], cX[2], cx[2], ca[3], cb[2]; double ay[3][2] = {}, ka[1][2] = {}; if (s.thick) x.shear(s.shear(Da), ay); x.all(s.P.data(), X); x.all(d, w); x.all(a, al); x.all(b, be); V3 vel[6], cv[3]; const double *move = L.kind == Load::Piston ? s.loc(W) : nullptr; x.all(move, vel); G phi, along;
      auto go = [&](auto zero, auto set, auto top) { using N = decltype(zero); V<N> A[4], c[3]; N cy[2], r[2]; for (int k = 0; k < 2; k++) { G g(L.tangent(x)[k]); g.d[12 + k] = 1; r[k] = set(g, 0.0); }
        for (int k = 0; k < 12; k++) { const int j = k / 3, i = k % 3; G g(X[1 + j % 2][i] + (j > 1 ? w[1 + j % 2][i] : 0)); g.d[k] = 1; A[j][i] = set(g, j > 1 ? be[1 + j % 2][i] : 0.0); }
        V<N> z; for (int i = 0; i < 3; i++) { G g(vel[0][i]); g.d[14 + i] = 1; z[i] = set(g, 0.0); }
        load<N>(L.kind, L.par.data(), r, A[0], A[1], A[2], A[3], z, c, cy); if (L.field) { G q; double skip; for (int i = 0; i < 3; i++) { const G was = phi; top(c[0][i], al[0][i], skip); q += phi - was; phi = was; } at_points[first + x.k] = x.w * q.v; along = G(); } if (L.scaled()) c[0] = c[0] * L.density(x); for (int k = 0; k < 9; k++) top(c[k / 3][k % 3], al[k / 3][k % 3], ca[k / 3][k % 3]); if (s.thick) for (int k = 0; k < 2; k++) top(cy[k], ay[0][k], ka[0][k]); };
      if (!b) go(G(), [](const G &g, double) { return g; }, [&](const G &c, double f, double &q) { phi += c * f; q = c.v; });
      else go(T(), [](const G &g, double e) { return T(g, G(e)); }, [&](const T &c, double f, double &q) { phi += c.e * f; along += c.v * f; q = c.e.v; });
      if (L.weigh) if (double *tab = R.section(J.patch, x)) for (int i = 0; i < 3; i++) tab[24] += x.w * ca[0][i] * al[0][i] / L.density(x);
      v[J.index] += x.w * phi.v; if (!J.C) { if (L.jobs[0].L) R.at(J.patch, x, phi.v); }
      for (int k = 0; k < 6; k++) { cx[k / 3][k % 3] = phi.d[6 + k]; cX[k / 3][k % 3] = phi.d[k] + phi.d[6 + k]; cb[k / 3][k % 3] = along.d[6 + k]; }
      x.add(cX, s.loc(R.P.data()), 1, 2); x.add(cx, s.loc(R.d.data()), 1, 2); s.weights(x, cX, 1, 2, s.P.data(), X, gw); s.weights(x, cx, 1, 2, d, w, gw); s.weights(x, ca, 0, 3, a, al, gw); s.weights(x, cb, 1, 2, b, be, gw); if (move) { cv[0] = V3(phi.d[14], phi.d[15], phi.d[16]); s.weights(x, cv, 0, 1, move, vel, gw); }
      if (J.C) { double at[5] = {}; moved(3, cX->x, 1, 2, X->x, at); moved(3, cx->x, 1, 2, w->x, at); moved(3, ca->x, 0, 3, al->x, at); moved(3, cb->x, 1, 2, be->x, at); if (s.thick) moved(2, ka[0], 0, 1, ay[0], at);
        for (int k = 0; k < 2; k++) { at[k] *= x.w; at[2 + k] = x.w * phi.d[12 + k]; } at[4] = phi.v; R.points.insert(R.points.end(), at, at + 5); }      // derivatives with respect to (u, v), the chart tangent and the weight
      if (s.thick) s.weights(x, ka, s.shear(Da), ay, gw, 1); }, [](auto &) {}); });
    for (double e : v) R.v += e; });
  return R.get() + py::make_tuple(out(at_points)); }

// ---- results ---- rational functions and their derivatives at points: (ids, values [point][derivative][function])
template <class F> static void at(const Shell &s, double u, double v, F f) { const Rule A = Rule::point(s.U, s.p, s.nu, u), B = Rule::point(s.W, s.q, s.nv, v); s.loop(Job{0, 0, 0, &A, &B, 0, 1, 0, 1}, f, [](auto &) {}); }
static py::tuple functions(const Model &M, int patch, const Arr &uv) {
  const Shell &s = M.sh.at(patch);
  const int m = (int)uv.shape(0), n = s.local ? s.local->nmax : (s.p + 1) * (s.q + 1); py::array_t<int> ids({m, n}); py::array_t<double> R({m, 6, n}); std::fill(ids.mutable_data(), ids.mutable_data() + ids.size(), 0); std::fill(R.mutable_data(), R.mutable_data() + R.size(), 0.0);
  for (int k = 0; k < m; k++) at(s, uv.at(k, 0), uv.at(k, 1), [&](const Point &x) { for (int i = 0; i < x.nen; i++) { ids.mutable_at(k, i) = x.id[i]; for (int d = 0; d < 6; d++) R.mutable_at(k, d, i) = x.R[d][i]; } });      // locally refined: filled up with zeros
  return py::make_tuple(ids, R); }
static std::pair<In, In> gauss_rule(const Knots &U, int p, int g) { const Rule R = Rule::integral(U, p, (int)U.size() - p - 1, g); std::pair<In, In> r; for (auto &s : R.span) for (auto &q : s.pt) { r.first.push_back(q.u); r.second.push_back(q.w); } return r; }

PYBIND11_MODULE(_core, m) {
  using namespace py::literals;
  m.doc() = "Kernel of structiga: assembly over the elements of patches and over the joints between them.";
  py::class_<Model>(m, "Model").def(py::init<>()).def("add", &Model::add)
    .def("add", [](Model &s, int p, int q, const Knots &U, const Knots &V, const In &w, const In &P, int gu, int gv) { return s.add(p, q, U, V, w, P, gauss_rule(U, p, gu), gauss_rule(V, q, gv), {}); }).def("add_local", &Model::add_local).def("material", &Model::material).def("joint_flux", &Model::joint_flux).def("joint_table", &Model::joint_table).def_readwrite("warm", &Model::warm).def("joint_more", [](Model &s, int j, double x, double y) { s.joint.at(j).more = x; s.joint.at(j).stiff = y; }, "j"_a, "more"_a, "stiff"_a = 0.0).def_readwrite("penalty_only", &Model::penalty_only).def("join", &Model::join).def("soften", [](Model &s, int j, double a, double b) { s.joint.at(j).soft[0] = a; s.joint.at(j).soft[1] = b; }).def("curve", &Model::curve).def_readwrite("keep", &Model::keep)
    .def("table", &Model::table).def("joint_law", &Model::joint_law).def("points", [](const Model &s, int i) { return s.sh.at(i).points(); }).def("moved", &Model::moved).def("heat", &Model::heat)
    .def("fint", [](const Model &s, const In &d, bool heat) { return out(fint(s, d, heat)); }, "d"_a, "heat"_a = false).def("dfint", [](const Model &s, const In &d, const In &P, const In &w, bool heat) { return out(dfint(s, d, P, w, heat)); }, "d"_a, "dP"_a, "dw"_a, "heat"_a = false)
    .def("tangent", &tangent, "d"_a, "previous"_a, "heat"_a = false).def("geometric", &geometric).def("dmatrix", &dmatrix, "kind"_a, "d"_a, "dP"_a, "dw"_a, "dd"_a, "heat"_a = false).def("adjoint", &adjoint, "kind"_a, "d"_a, "a"_a, "b"_a, "c"_a = In(), "heat"_a = false).def("mean_fint", [](const Model &s, const In &d0, const In &d1, double w0, double w1, bool heat) { return out(mean_fint(s, d0, d1, w0, w1, heat)); }).def("mean_tangent", &mean_tangent, "d0"_a, "d1"_a, "w0"_a, "w1"_a, "heat"_a, "fast"_a = false).def("mean_adjoint", &mean_adjoint).def("rate_fint", [](const Model &s, const In &d, const In &v) { return out(rate_fint(s, d, v)); }).def("rate_tangent", &rate_tangent).def("rate_adjoint", &rate_adjoint)
    .def("mass", &massm).def("dmass", &dmass).def("adjoint_mass", &adjoint_mass)
    .def("load", [](const Model &s, const Loads &l, const In &d, const In &v) { return out(load_vector(s, l, d, v)); }, "loads"_a, "d"_a, "v"_a = In()).def("dload", [](const Model &s, const Loads &l, const In &d, const In &dP, const In &dw) { return out(dload(s, l, d, dP, dw)); })
    .def("load_tangent", &load_tangent, "loads"_a, "d"_a, "v"_a = In()).def("load_rate", &load_rate).def("load_adjoint", &load_adjoint, "loads"_a, "d"_a, "a"_a, "b"_a, "v"_a = In()).def("functions", &functions).def("strains", &strains).def("strains_adjoint", &strains_adjoint).def("joint", &joint_state).def("prescribed", [](const Model &s) { return out(prescribed(s)); }).def("prescribed_adjoint", &prescribed_adjoint);
  bind_sparse(m, threads);
  m.def("threads", [](int n) { if (n > 0) threads() = n; return threads(); });
  m.def("gauss", &gauss_rule);
  m.def("refine", [](const Knots &U, int p, const Knots &Uf, int q) { const Triplets t = refine(U, p, (int)U.size() - p - 1, Uf, q, (int)Uf.size() - q - 1); return py::make_tuple(py::array_t<int>(t.i.size(), t.i.data()), py::array_t<int>(t.j.size(), t.j.data()), Arr(t.v.size(), t.v.data())); });
}
