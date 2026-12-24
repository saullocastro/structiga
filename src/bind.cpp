// Mass, loads, results and the Python module
#include "assemble.hpp"

// ---- mass ----
static py::tuple massm(const Shell &s, const In &I) {
  return s.assemble(s.ru, s.rv, 3, 0, true, [&](const Point &x, double *H, double *) { V3 A1 = x.at(1, s.P.data()), A2 = x.at(2, s.P.data()); mass<double>(A1, A2, I.data(), *reinterpret_cast<double(*)[9][9]>(H)); }); }
static py::tuple dmass(const Shell &s, const In &I, const In &dP_, const In &dw_) {
  const double *dP = ptr(dP_, 3 * s.nn, "dP"), *dw = ptr(dw_, s.nn, "dw"); static thread_local double dR[6][MAXN];
  return s.assemble(s.ru, s.rv, 3, 0, false, [&](const Point &x, double *H, double *dH) { s.dbasis(x, dw, dR); V<D1> A[2];
    for (int k = 0; k < 2; k++) { const V3 X = x.at(k + 1, s.P.data()); V3 Y = x.at(k + 1, dP); for (int i = 0; i < x.nen; i++) for (int a = 0; a < 3; a++) Y[a] += dR[k + 1][i] * s.P[3 * x.id[i] + a]; for (int a = 0; a < 3; a++) A[k][a] = D1(X[a], Y[a]); }
    D1 h[9][9]; mass<D1>(A[0], A[1], I.data(), h); for (int k = 0; k < 81; k++) { H[k] = h[k / 9][k % 9].v; dH[k] = h[k / 9][k % 9].e; } }, dw); }
static py::tuple adjoint_mass(const Shell &s, const In &I, const In &a_, const In &b_) {
  const double *a = ptr(a_, 3 * s.nn, "a"), *b = ptr(b_, 3 * s.nn, "b"); Adj A(s); using T = Gr<6>;
  s.loop(s.ru, s.rv, [&](const Point &x) { V3 X[6], al[6], be[6], cX[2], ca[3], cb[3]; x.all(s.P.data(), X); x.all(a, al); x.all(b, be); V<T> E[2]; for (int k = 0; k < 6; k++) { E[k / 3][k % 3] = T(X[1 + k / 3][k % 3]); E[k / 3][k % 3].d[k] = 1; }
    T M[9][9], phi; mass<T>(E[0], E[1], I.data(), M);
    for (int k = 0; k < 9; k++) for (int l = 0; l < 9; l++) { const double ak = al[k / 3][k % 3], bl = be[l / 3][l % 3]; phi += M[k][l] * (ak * bl); ca[k / 3][k % 3] += M[k][l].v * bl; cb[l / 3][l % 3] += M[k][l].v * ak; }
    A.v += x.w * phi.v; for (int k = 0; k < 6; k++) cX[k / 3][k % 3] = phi.d[k];
    x.add(cX, A.P.data(), 1, 2); s.weights(x, cX, 1, 2, s.P.data(), X, A.w.data()); s.weights(x, ca, 0, 3, a, al, A.w.data()); s.weights(x, cb, 0, 3, b, be, A.w.data()); }, [](auto &) {});
  return A.get(); }

// ---- loads ---- where: "surface", "u0", "u1", "v0", "v1" or "point"
struct LoadRules { Rule a, b; int along; Load kind; };
static LoadRules rules(const Shell &s, const std::string &kind, const std::string &where, double u, double v) {
  LoadRules L; static const std::pair<const char *, Load> K[] = {{"surface", Load::Surface}, {"follower", Load::Follower}, {"pressure", Load::Pressure}, {"edge", Load::Edge}, {"moment", Load::Moment}, {"point", Load::Point}};
  bool ok = false; for (auto &k : K) if (kind == k.first) { L.kind = k.second; ok = true; } if (!ok) throw std::invalid_argument("unknown load " + kind);
  auto at = [&](bool first, double t) { return first ? Rule::point(s.U, s.p, s.nu, t) : Rule::point(s.W, s.q, s.nv, t); }; L.along = where[0] == 'u';
  if (where == "surface") { L.a = s.ru; L.b = s.rv; } else if (where == "point") { L.a = at(true, u); L.b = at(false, v); }
  else if (where == "u0" || where == "u1") { L.a = at(true, where == "u0" ? s.U[s.p] : s.U[s.nu]); L.b = s.rv; } else if (where == "v0" || where == "v1") { L.a = s.ru; L.b = at(false, where == "v0" ? s.W[s.q] : s.W[s.nv]); }
  else throw std::invalid_argument("unknown edge " + where);
  return L; }
static In load_vector(const Shell &s, const std::string &kind, const std::string &where, const In &par, double u, double v, const In &d_) {
  const double *d = ptr(d_, 3 * s.nn, "d", true); const LoadRules L = rules(s, kind, where, u, v); In f(3 * s.nn, 0.0);
  s.loop(L.a, L.b, [&](const Point &x) { const V3 A1 = x.at(1, s.P.data()), A2 = x.at(2, s.P.data()); V3 c[3]; load<double>(L.kind, par.data(), L.along, A1, A2, A1 + x.at(1, d), A2 + x.at(2, d), c); x.add(c, f.data(), 0, 3); }, [](auto &) {});
  return f; }
static In dload(const Shell &s, const std::string &kind, const std::string &where, const In &par, double u, double v, const In &d_, const In &dP_, const In &dw_) {
  const double *d = ptr(d_, 3 * s.nn, "d", true), *dP = ptr(dP_, 3 * s.nn, "dP"), *dw = ptr(dw_, s.nn, "dw"); const LoadRules L = rules(s, kind, where, u, v); In f(3 * s.nn, 0.0); static thread_local double dR[6][MAXN];
  s.loop(L.a, L.b, [&](const Point &x) { s.dbasis(x, dw, dR); V<D1> A[4], c[3]; V3 c1[3];
    for (int k = 0; k < 4; k++) { const int j = 1 + k % 2; V3 X = x.at(j, s.P.data()), Y = x.at(j, dP); if (k > 1) X += x.at(j, d);
      for (int i = 0; i < x.nen; i++) for (int a = 0; a < 3; a++) Y[a] += dR[j][i] * (s.P[3 * x.id[i] + a] + (k > 1 && d ? d[3 * x.id[i] + a] : 0));
      for (int a = 0; a < 3; a++) A[k][a] = D1(X[a], Y[a]); }
    load<D1>(L.kind, par.data(), L.along, A[0], A[1], A[2], A[3], c); for (int k = 0; k < 9; k++) c1[k / 3][k % 3] = c[k / 3][k % 3].e;
    x.add(c1, f.data(), 0, 3); for (int k = 0; k < 3; k++) for (int i = 0; i < x.nen; i++) for (int a = 0; a < 3; a++) f[3 * x.id[i] + a] += x.w * dR[k][i] * c[k][a].v; }, [](auto &) {});
  return f; }
static py::tuple load_tangent(const Shell &s, const std::string &kind, const std::string &where, const In &par, double u, double v, const In &d_) {
  const double *d = ptr(d_, 3 * s.nn, "d", true); const LoadRules L = rules(s, kind, where, u, v); using T = Gr<6>;
  return s.assemble(L.a, L.b, 3, 0, false, [&](const Point &x, double *H, double *) { const V3 A[2] = {x.at(1, s.P.data()), x.at(2, s.P.data())}; V<T> a[2], c[3];
    for (int k = 0; k < 6; k++) { a[k / 3][k % 3] = T(A[k / 3][k % 3] + x.at(1 + k / 3, d)[k % 3]); a[k / 3][k % 3].d[k] = 1; } load<T>(L.kind, par.data(), L.along, V<T>(A[0]), V<T>(A[1]), a[0], a[1], c);
    for (int r = 0; r < 9; r++) for (int k = 0; k < 9; k++) H[9 * r + k] = k < 3 ? 0 : c[r / 3][r % 3].d[k - 3]; }); }
static py::tuple load_adjoint(const Shell &s, const std::string &kind, const std::string &where, const In &par, double u, double v, const In &d_, const In &a_) {
  const double *d = ptr(d_, 3 * s.nn, "d", true), *a = ptr(a_, 3 * s.nn, "a"); const LoadRules L = rules(s, kind, where, u, v); using T = Gr<12>; Adj R(s);
  s.loop(L.a, L.b, [&](const Point &x) { V3 X[6], w[6], al[6], cX[2], cx[2], ca[3]; x.all(s.P.data(), X); x.all(d, w); x.all(a, al); V<T> A[4], c[3];
    for (int k = 0; k < 12; k++) { const int j = k / 3, i = k % 3; A[j][i] = T(X[1 + j % 2][i] + (j > 1 ? w[1 + j % 2][i] : 0)); A[j][i].d[k] = 1; } load<T>(L.kind, par.data(), L.along, A[0], A[1], A[2], A[3], c);
    T phi; for (int k = 0; k < 9; k++) { phi += c[k / 3][k % 3] * al[k / 3][k % 3]; ca[k / 3][k % 3] = c[k / 3][k % 3].v; }
    R.v += x.w * phi.v; for (int k = 0; k < 6; k++) { cx[k / 3][k % 3] = phi.d[6 + k]; cX[k / 3][k % 3] = phi.d[k] + phi.d[6 + k]; }
    x.add(cX, R.P.data(), 1, 2); x.add(cx, R.d.data(), 1, 2); s.weights(x, cX, 1, 2, s.P.data(), X, R.w.data()); s.weights(x, cx, 1, 2, d, w, R.w.data()); s.weights(x, ca, 0, 3, a, al, R.w.data()); }, [](auto &) {});
  return R.get(); }

// ---- results ---- rational functions and their derivatives at points: (ids, values [point][derivative][function])
static py::tuple functions(const Shell &s, const Arr &uv) {
  const int m = (int)uv.shape(0), n = (s.p + 1) * (s.q + 1); py::array_t<int> ids({m, n}); py::array_t<double> R({m, 6, n});
  for (int k = 0; k < m; k++) s.loop(Rule::point(s.U, s.p, s.nu, uv.at(k, 0)), Rule::point(s.W, s.q, s.nv, uv.at(k, 1)), [&](const Point &x) { for (int i = 0; i < n; i++) { ids.mutable_at(k, i) = x.id[i]; for (int d = 0; d < 6; d++) R.mutable_at(k, d, i) = x.R[d][i]; } }, [](auto &) {});
  return py::make_tuple(ids, R); }
// strains in the frame f1, f2 (6), the frame itself (9): exact or linear in d
static py::tuple strains(const Shell &s, const Arr &uv, const In &d_, bool linear) {
  const double *d = ptr(d_, 3 * s.nn, "d"); const int m = (int)uv.shape(0); py::array_t<double> e({m, 6}), fr({m, 3, 3});
  for (int k = 0; k < m; k++) s.loop(Rule::point(s.U, s.p, s.nu, uv.at(k, 0)), Rule::point(s.W, s.q, s.nv, uv.at(k, 1)), [&](const Point &x) {
    V3 G[5], u[5]; x.all(s.P.data(), G, 1, 5); x.all(d, u, 1, 5); reg(G, x); double q[6], t[3][3]; const Forms<double> F = forms(G); const Frame<double> R = frame(G, F, s.mat); turn(R.c, t);
    if (linear) { V<D1> g[5]; for (int i = 0; i < 15; i++) g[i / 3][i % 3] = D1(G[i / 3][i % 3], u[i / 3][i % 3]); const auto f = forms(g); for (int i = 0; i < 6; i++) q[i] = f.q[i].e; }
    else { V3 g[5]; for (int i = 0; i < 5; i++) g[i] = G[i] + u[i]; const auto f = forms(g); for (int i = 0; i < 6; i++) q[i] = f.q[i] - F.q[i]; }
    for (int i = 0; i < 6; i++) { const int a = 3 * (i / 3); e.mutable_at(k, i) = t[i % 3][0] * q[a] + t[i % 3][1] * q[a + 1] + t[i % 3][2] * q[a + 2]; }
    for (int i = 0; i < 3; i++) { fr.mutable_at(k, 0, i) = R.f1[i]; fr.mutable_at(k, 1, i) = R.f2[i]; fr.mutable_at(k, 2, i) = F.a3[i]; } }, [](auto &) {});
  return py::make_tuple(e, fr); }

PYBIND11_MODULE(_core, m) {
  m.doc() = "Kernel of structiga: assembly over the elements of one patch.";
  py::class_<Shell>(m, "Shell").def(py::init<int, int, Knots, Knots, In, In, int, int>()).def("material", &Shell::material)
    .def("fint", [](const Shell &s, const In &d) { return out(fint(s, d)); }).def("dfint", [](const Shell &s, const In &d, const In &P, const In &w) { return out(dfint(s, d, P, w)); }).def("tangent", &tangent).def("geometric", &geometric).def("dmatrix", &dmatrix).def("adjoint", &adjoint)
    .def("mass", &massm).def("dmass", &dmass).def("adjoint_mass", &adjoint_mass)
    .def("load", [](const Shell &s, const std::string &k, const std::string &w, const In &p, double u, double v, const In &d) { return out(load_vector(s, k, w, p, u, v, d)); })
    .def("dload", [](const Shell &s, const std::string &k, const std::string &w, const In &p, double u, double v, const In &d, const In &dP, const In &dw) { return out(dload(s, k, w, p, u, v, d, dP, dw)); })
    .def("load_tangent", &load_tangent).def("load_adjoint", &load_adjoint).def("functions", &functions).def("strains", &strains);
  m.def("refine", [](const Knots &U, int p, const Knots &Uf, int q) { const Triplets t = refine(U, p, (int)U.size() - p - 1, Uf, q, (int)Uf.size() - q - 1); return py::make_tuple(py::array_t<int>(t.i.size(), t.i.data()), py::array_t<int>(t.j.size(), t.j.data()), Arr(t.v.size(), t.v.data())); });
}
