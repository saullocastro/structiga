// Mass, loads, results and the Python module
#include "assemble.hpp"

int &threads() { static int n = 1; return n; }

// ---- mass ---- I: three moments of the density for every patch
static py::tuple massm(const Model &m, const In &I) {
  ptr(I, 3 * (int)m.sh.size(), "inertia"); auto data = m.zeros(); double *dat = data.mutable_data();
  m.assemble(m.surface(), dat, 3, 0, true, [&](const Shell &s, const Point &x, double *H, double *) { V3 A1 = x.at(1, s.P.data()), A2 = x.at(2, s.P.data()); mass<double>(A1, A2, &I[3 * (&s - m.sh.data())], *reinterpret_cast<double(*)[9][9]>(H)); });
  return m.csr(data); }
static py::tuple dmass(const Model &m, const In &I, const In &dP_, const In &dw_) {
  ptr(I, 3 * (int)m.sh.size(), "inertia"); const double *dP = ptr(dP_, 3 * m.nn, "dP"), *dw = ptr(dw_, m.nn, "dw"); auto data = m.zeros(); double *dat = data.mutable_data();
  m.assemble(m.surface(), dat, 3, 0, false, [&](const Shell &s, const Point &x, double *H, double *dH) { static thread_local double dR[6][MAXN]; s.dbasis(x, s.loc(dw, 1), dR); V<D1> A[2];
    for (int k = 0; k < 2; k++) { const V3 X = x.at(k + 1, s.P.data()); V3 Y = x.at(k + 1, s.loc(dP)); for (int i = 0; i < x.nen; i++) for (int a = 0; a < 3; a++) Y[a] += dR[k + 1][i] * s.P[3 * x.id[i] + a]; for (int a = 0; a < 3; a++) A[k][a] = D1(X[a], Y[a]); }
    D1 h[9][9]; mass<D1>(A[0], A[1], &I[3 * (&s - m.sh.data())], h); for (int k = 0; k < 81; k++) { H[k] = h[k / 9][k % 9].v; dH[k] = h[k / 9][k % 9].e; } }, dw);
  return m.csr(data); }
static py::tuple adjoint_mass(const Model &m, const In &I, const In &a_, const In &b_) {
  ptr(I, 3 * (int)m.sh.size(), "inertia"); const double *Da = ptr(a_, 3 * m.nn, "a"), *Db = ptr(b_, 3 * m.nn, "b"); const auto jobs = m.surface(); Adj A(m, jobs); using T = Gr<6>;
  run(jobs, [&](const Job &J) { const Shell &s = m.sh[J.patch]; const double *a = s.loc(Da), *b = s.loc(Db); double *gw = s.loc(A.w.data(), 1); auto &part = A.part[J.index];
    s.loop(J, [&](const Point &x) { V3 X[6], al[6], be[6], cX[2], ca[3], cb[3]; x.all(s.P.data(), X); x.all(a, al); x.all(b, be); V<T> E[2]; for (int k = 0; k < 6; k++) { E[k / 3][k % 3] = T(X[1 + k / 3][k % 3]); E[k / 3][k % 3].d[k] = 1; }
      T M[9][9], phi; mass<T>(E[0], E[1], &I[3 * J.patch], M);
      for (int k = 0; k < 9; k++) for (int l = 0; l < 9; l++) { const double ak = al[k / 3][k % 3], bl = be[l / 3][l % 3]; phi += M[k][l] * (ak * bl); ca[k / 3][k % 3] += M[k][l].v * bl; cb[l / 3][l % 3] += M[k][l].v * ak; }
      for (int i = 0; i < 3; i++) { double e[3] = {0, 0, 0}, N[9][9]; e[i] = 1; mass<double>(X[1], X[2], e, N); for (int k = 0; k < 81; k++) part.I[i] += x.w * N[k / 9][k % 9] * al[k / 27][k / 9 % 3] * be[k % 9 / 3][k % 3]; }
      part.v += x.w * phi.v; for (int k = 0; k < 6; k++) cX[k / 3][k % 3] = phi.d[k];
      x.add(cX, s.loc(A.P.data()), 1, 2); s.weights(x, cX, 1, 2, s.P.data(), X, gw); s.weights(x, ca, 0, 3, a, al, gw); s.weights(x, cb, 0, 3, b, be, gw); }, [](auto &) {}); });
  return A.get(); }

// ---- loads ---- a list of (patch, kind, where, three numbers, u, v), where: "surface", "u0", "u1", "v0", "v1" or "point"
using LoadIn = std::tuple<int, std::string, std::string, In, double, double>; using Loads = std::vector<LoadIn>;
struct LoadRules { Rule a, b; int along; Load kind; In par; std::vector<Job> jobs; const Shell *s; };
template <class F> static void each_load(const Model &m, const Loads &loads, F f) {
  for (auto &l : loads) { LoadRules L; const Shell &s = m.sh.at(std::get<0>(l)); const std::string &kind = std::get<1>(l), &where = std::get<2>(l); L.par = std::get<3>(l); const double u = std::get<4>(l), v = std::get<5>(l); L.s = &s;
    static const std::pair<const char *, Load> K[] = {{"surface", Load::Surface}, {"follower", Load::Follower}, {"pressure", Load::Pressure}, {"edge", Load::Edge}, {"moment", Load::Moment}, {"point", Load::Point}};
    bool ok = false; for (auto &k : K) if (kind == k.first) { L.kind = k.second; ok = true; } if (!ok) throw std::invalid_argument("unknown load " + kind);
    auto at = [&](bool first, double t) { return first ? Rule::point(s.U, s.p, s.nu, t) : Rule::point(s.W, s.q, s.nv, t); }; L.along = where[0] == 'u';
    if (where == "surface") { L.a = s.ru; L.b = s.rv; } else if (where == "point") { L.a = at(true, u); L.b = at(false, v); }
    else if (where == "u0" || where == "u1") { L.a = at(true, where == "u0" ? s.U[s.p] : s.U[s.nu]); L.b = s.rv; } else if (where == "v0" || where == "v1") { L.a = s.ru; L.b = at(false, where == "v0" ? s.W[s.q] : s.W[s.nv]); }
    else throw std::invalid_argument("unknown edge " + where);
    make_jobs(L.jobs, std::get<0>(l), L.a, L.b); f(L); } }
static In load_vector(const Model &m, const Loads &loads, const In &d_) {
  const double *D = ptr(d_, 3 * m.nn, "d", true); In f(3 * m.nn, 0.0);
  each_load(m, loads, [&](const LoadRules &L) { const Shell &s = *L.s; const double *d = s.loc(D);
    run(L.jobs, [&](const Job &J) { s.loop(J, [&](const Point &x) { const V3 A1 = x.at(1, s.P.data()), A2 = x.at(2, s.P.data()); V3 c[3]; load<double>(L.kind, L.par.data(), L.along, A1, A2, A1 + x.at(1, d), A2 + x.at(2, d), c); x.add(c, s.loc(f.data()), 0, 3); }, [](auto &) {}); }); });
  return f; }
static In dload(const Model &m, const Loads &loads, const In &d_, const In &dP_, const In &dw_) {
  const double *D = ptr(d_, 3 * m.nn, "d", true), *DP = ptr(dP_, 3 * m.nn, "dP"), *Dw = ptr(dw_, m.nn, "dw"); In f_(3 * m.nn, 0.0);
  each_load(m, loads, [&](const LoadRules &L) { const Shell &s = *L.s; const double *d = s.loc(D), *dP = s.loc(DP), *dw = s.loc(Dw, 1); double *f = s.loc(f_.data());
    run(L.jobs, [&](const Job &J) { static thread_local double dR[6][MAXN]; s.loop(J, [&](const Point &x) { s.dbasis(x, dw, dR); V<D1> A[4], c[3]; V3 c1[3];
      for (int k = 0; k < 4; k++) { const int j = 1 + k % 2; V3 X = x.at(j, s.P.data()), Y = x.at(j, dP); if (k > 1) X += x.at(j, d);
        for (int i = 0; i < x.nen; i++) for (int a = 0; a < 3; a++) Y[a] += dR[j][i] * (s.P[3 * x.id[i] + a] + (k > 1 && d ? d[3 * x.id[i] + a] : 0));
        for (int a = 0; a < 3; a++) A[k][a] = D1(X[a], Y[a]); }
      load<D1>(L.kind, L.par.data(), L.along, A[0], A[1], A[2], A[3], c); for (int k = 0; k < 9; k++) c1[k / 3][k % 3] = c[k / 3][k % 3].e;
      x.add(c1, f, 0, 3); for (int k = 0; k < 3; k++) for (int i = 0; i < x.nen; i++) for (int a = 0; a < 3; a++) f[3 * x.id[i] + a] += x.w * dR[k][i] * c[k][a].v; }, [](auto &) {}); }); });
  return f_; }
static py::tuple load_tangent(const Model &m, const Loads &loads, const In &d_) {
  const double *D = ptr(d_, 3 * m.nn, "d", true); using T = Gr<6>; auto data = m.zeros(); double *dat = data.mutable_data();
  each_load(m, loads, [&](const LoadRules &L) {
    m.assemble(L.jobs, dat, 3, 0, false, [&](const Shell &s, const Point &x, double *H, double *) { const V3 A[2] = {x.at(1, s.P.data()), x.at(2, s.P.data())}; V<T> a[2], c[3]; const double *d = s.loc(D);
      for (int k = 0; k < 6; k++) { a[k / 3][k % 3] = T(A[k / 3][k % 3] + x.at(1 + k / 3, d)[k % 3]); a[k / 3][k % 3].d[k] = 1; } load<T>(L.kind, L.par.data(), L.along, V<T>(A[0]), V<T>(A[1]), a[0], a[1], c);
      for (int r = 0; r < 9; r++) for (int k = 0; k < 9; k++) H[9 * r + k] = k < 3 ? 0 : c[r / 3][r % 3].d[k - 3]; }); });
  return m.csr(data); }
// a . fext(d), or with b: a' KL(d) b, the derivative of the former along b
static py::tuple load_adjoint(const Model &m, const Loads &loads, const In &d_, const In &a_, const In &b_) {
  const double *D_ = ptr(d_, 3 * m.nn, "d", true), *Da = ptr(a_, 3 * m.nn, "a"), *Db = ptr(b_, 3 * m.nn, "b", true); using G = Gr<12>; using T = D<G>; Adj R(m, {}); 
  each_load(m, loads, [&](const LoadRules &L) { const Shell &s = *L.s; const double *d = s.loc(D_), *a = s.loc(Da), *b = s.loc(Db); double *gw = s.loc(R.w.data(), 1); In v(L.jobs.size(), 0.0);
    run(L.jobs, [&](const Job &J) { s.loop(J, [&](const Point &x) { V3 X[6], w[6], al[6], be[6], cX[2], cx[2], ca[3], cb[2]; x.all(s.P.data(), X); x.all(d, w); x.all(a, al); x.all(b, be); G phi, along;
      auto go = [&](auto zero, auto set, auto top) { using N = decltype(zero); V<N> A[4], c[3];
        for (int k = 0; k < 12; k++) { const int j = k / 3, i = k % 3; G g(X[1 + j % 2][i] + (j > 1 ? w[1 + j % 2][i] : 0)); g.d[k] = 1; A[j][i] = set(g, j > 1 ? be[1 + j % 2][i] : 0.0); }
        load<N>(L.kind, L.par.data(), L.along, A[0], A[1], A[2], A[3], c); for (int k = 0; k < 9; k++) top(c[k / 3][k % 3], al[k / 3][k % 3], ca[k / 3][k % 3]); };
      if (!b) go(G(), [](const G &g, double) { return g; }, [&](const G &c, double f, double &q) { phi += c * f; q = c.v; });
      else go(T(), [](const G &g, double e) { return T(g, G(e)); }, [&](const T &c, double f, double &q) { phi += c.e * f; along += c.v * f; q = c.e.v; });
      v[J.index] += x.w * phi.v; for (int k = 0; k < 6; k++) { cx[k / 3][k % 3] = phi.d[6 + k]; cX[k / 3][k % 3] = phi.d[k] + phi.d[6 + k]; cb[k / 3][k % 3] = along.d[6 + k]; }
      x.add(cX, s.loc(R.P.data()), 1, 2); x.add(cx, s.loc(R.d.data()), 1, 2); s.weights(x, cX, 1, 2, s.P.data(), X, gw); s.weights(x, cx, 1, 2, d, w, gw); s.weights(x, ca, 0, 3, a, al, gw); s.weights(x, cb, 1, 2, b, be, gw); }, [](auto &) {}); });
    for (double e : v) R.v += e; });
  return R.get(); }

// ---- results ---- rational functions and their derivatives at points: (ids, values [point][derivative][function])
template <class F> static void at(const Shell &s, double u, double v, F f) { const Rule A = Rule::point(s.U, s.p, s.nu, u), B = Rule::point(s.W, s.q, s.nv, v); s.loop(Job{0, 0, 0, &A, &B, 0, 1, 0, 1}, f, [](auto &) {}); }
static py::tuple functions(const Model &M, int patch, const Arr &uv) {
  const Shell &s = M.sh.at(patch);
  const int m = (int)uv.shape(0), n = (s.p + 1) * (s.q + 1); py::array_t<int> ids({m, n}); py::array_t<double> R({m, 6, n});
  for (int k = 0; k < m; k++) at(s, uv.at(k, 0), uv.at(k, 1), [&](const Point &x) { for (int i = 0; i < n; i++) { ids.mutable_at(k, i) = x.id[i]; for (int d = 0; d < 6; d++) R.mutable_at(k, d, i) = x.R[d][i]; } });
  return py::make_tuple(ids, R); }
// strains in the frame f1, f2 (6), the frame itself (9): exact or linear in d
static py::tuple strains(const Model &M, int patch, const Arr &uv, const In &d_, bool linear) {
  const Shell &s = M.sh.at(patch); const double *d = ptr(d_, 3 * s.nn, "d"); const int m = (int)uv.shape(0); py::array_t<double> e({m, 6}), fr({m, 3, 3});
  for (int k = 0; k < m; k++) at(s, uv.at(k, 0), uv.at(k, 1), [&](const Point &x) {
    V3 G[5], u[5]; x.all(s.P.data(), G, 1, 5); x.all(d, u, 1, 5); reg(G, x); double q[6], t[3][3]; const Forms<double> F = forms(G); const Frame<double> R = frame(G, F, s.mat); turn(R.c, t);
    if (linear) { V<D1> g[5]; for (int i = 0; i < 15; i++) g[i / 3][i % 3] = D1(G[i / 3][i % 3], u[i / 3][i % 3]); const auto f = forms(g); for (int i = 0; i < 6; i++) q[i] = f.q[i].e; }
    else { V3 g[5]; for (int i = 0; i < 5; i++) g[i] = G[i] + u[i]; const auto f = forms(g); for (int i = 0; i < 6; i++) q[i] = f.q[i] - F.q[i]; }
    for (int i = 0; i < 6; i++) { const int a = 3 * (i / 3); e.mutable_at(k, i) = t[i % 3][0] * q[a] + t[i % 3][1] * q[a + 1] + t[i % 3][2] * q[a + 2]; }
    for (int i = 0; i < 3; i++) { fr.mutable_at(k, 0, i) = R.f1[i]; fr.mutable_at(k, 1, i) = R.f2[i]; fr.mutable_at(k, 2, i) = F.a3[i]; } });
  return py::make_tuple(e, fr); }

PYBIND11_MODULE(_core, m) {
  m.doc() = "Kernel of structiga: assembly over the elements of patches and over the joints between them.";
  py::class_<Model>(m, "Model").def(py::init<>()).def("add", &Model::add).def("material", [](Model &s, int i, const In &C, const In &d) { s.sh.at(i).material(C, d); }).def("join", &Model::join)
    .def("fint", [](const Model &s, const In &d) { return out(fint(s, d)); }).def("dfint", [](const Model &s, const In &d, const In &P, const In &w) { return out(dfint(s, d, P, w)); })
    .def("tangent", &tangent).def("geometric", &geometric).def("dmatrix", &dmatrix).def("adjoint", &adjoint).def("mass", &massm).def("dmass", &dmass).def("adjoint_mass", &adjoint_mass)
    .def("load", [](const Model &s, const Loads &l, const In &d) { return out(load_vector(s, l, d)); }).def("dload", [](const Model &s, const Loads &l, const In &d, const In &dP, const In &dw) { return out(dload(s, l, d, dP, dw)); })
    .def("load_tangent", &load_tangent).def("load_adjoint", &load_adjoint).def("functions", &functions).def("strains", &strains).def("joint", &joint_state);
  m.def("threads", [](int n) { if (n > 0) threads() = n; return threads(); });
  m.def("refine", [](const Knots &U, int p, const Knots &Uf, int q) { const Triplets t = refine(U, p, (int)U.size() - p - 1, Uf, q, (int)Uf.size() - q - 1); return py::make_tuple(py::array_t<int>(t.i.size(), t.i.data()), py::array_t<int>(t.j.size(), t.j.data()), Arr(t.v.size(), t.v.data())); });
}
