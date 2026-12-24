// Joints between patches: contributions to all vectors, matrices and derivatives. They are lines, so their cost is small and one thread is enough.
#include "assemble.hpp"

void Model::join(int a, int b, const Arr &uva, const Arr &uvb, const Arr &ra, const Arr &rb, const In &w, double ad, double ar) {
  const int n = (int)w.size(); Joint j; j.patch[0] = a; j.patch[1] = b; j.a[0] = ad; j.a[1] = ar; const Arr *uv[2] = {&uva, &uvb}, *r[2] = {&ra, &rb};
  for (int s = 0; s < 2; s++) { if (j.patch[s] < 0 || j.patch[s] >= (int)sh.size()) throw std::invalid_argument("joint with patch " + std::to_string(j.patch[s]) + " of " + std::to_string(sh.size()));
    if (uv[s]->ndim() != 2 || r[s]->ndim() != 2 || uv[s]->shape(0) != n || r[s]->shape(0) != n || uv[s]->shape(1) != 2 || r[s]->shape(1) != 2) throw std::invalid_argument("joint: arrays of points, tangents and weights do not fit"); }
  int last[4] = {-1, -1, -1, -1};
  for (int k = 0; k < n; k++) { Joint::Pt p; int f[4]; p.w = w[k];
    for (int s = 0; s < 2; s++) { const Shell &S = sh[j.patch[s]]; const double u = uv[s]->at(k, 0), v = uv[s]->at(k, 1);
      const Rule A = Rule::point(S.U, S.p, S.nu, u), B = Rule::point(S.W, S.q, S.nv, v); p.u[s] = A.span[0].pt[0]; p.v[s] = B.span[0].pt[0]; const int a0 = f[2 * s] = A.span[0].first, b0 = f[2 * s + 1] = B.span[0].first;
      for (int c = 0; c < 2; c++) p.g.r[s][c] = r[s]->at(k, c);
      p.g.q[s] = std::fabs(p.g.r[s][1]) * (S.U[a0 + S.p + 1] - S.U[a0 + S.p]) + std::fabs(p.g.r[s][0]) * (S.W[b0 + S.q + 1] - S.W[b0 + S.q]); }
    if (!std::equal(f, f + 4, last)) { j.group.emplace_back(); for (int s = 0; s < 2; s++) sh[j.patch[s]].ids(f[2 * s], f[2 * s + 1], j.group.back().id[s]); std::copy(f, f + 4, last); }
    j.group.back().pt.push_back(p); }
  joint.push_back(std::move(j)); ready = false; }

// ---- fields at a point ---- values of both sides: base vectors (_1, _2) in the order a, a, b, b, and the jump of the value
static void base(const Model &m, const Joint &j, const Point *x, V3 *G) {
  for (int s = 0; s < 2; s++) { const Shell &S = m.sh[j.patch[s]]; x[s].all(S.P.data(), G + 2 * s, 1, 2); reg(G + 2 * s, x[s]); } }
static V3 field(const Model &m, const Joint &j, const Point *x, const double *f, V3 *g) {
  V3 v[2]; for (int s = 0; s < 2; s++) { const double *q = m.sh[j.patch[s]].loc(f); v[s] = x[s].at(0, q); x[s].all(q, g + 2 * s, 1, 2); } return v[0] - v[1]; }
static void add(const Model &m, const Joint &j, const Point *x, const V3 *c, const V3 &cj, double *f) {
  for (int s = 0; s < 2; s++) { const V3 q[3] = {cj * (s ? -1.0 : 1.0), c[2 * s], c[2 * s + 1]}; x[s].add(q, m.sh[j.patch[s]].loc(f), 0, 3); } }

void joint_fint(const Model &m, const double *d, double *f) {
  m.joints([&](const Joint &j, const JointK &k, const JointPt &p, const Point *x) { V3 G[4], g[4], c[4], cj; base(m, j, x, G); const V3 u = field(m, j, x, d, g); for (int i = 0; i < 4; i++) g[i] += G[i];
    joint_gradient<double>(G, g, u, p, k, nullptr, c, cj, nullptr); add(m, j, x, c, cj, f); }, [](auto &, auto &) {}); }

// ---- matrices ---- both sides as one element with nen_a + nen_b functions and six derivatives: value, _1, _2 of a, then of b
struct Both { int n, na; double R[6][2 * MAXN]; const double *r[6];
  void set(const double *const *a, const double *const *b, int na_, int nb) { na = na_; n = na + nb; for (int k = 0; k < 6; k++) { r[k] = R[k]; std::fill(R[k], R[k] + n, 0.0); } for (int k = 0; k < 3; k++) { std::copy(a[k], a[k] + na, R[k]); std::copy(b[k], b[k] + nb, R[3 + k] + na); } } };
static void scatter(const Model &m, const Joint &j, const Joint::Group &g, const std::vector<double> &Ke, double *dat) {
  std::vector<int> id; for (int s = 0; s < 2; s++) for (int i : g.id[s]) id.push_back(m.sh[j.patch[s]].off + i);
  const int n = (int)id.size(); const Layout &L = m.lay;
  for (int i = 0; i < n; i++) { double *d = dat + L.base[id[i]]; const int row = 3 * L.count(id[i]);
    for (int k = 0; k < n; k++) { const int pos = 3 * L.find(id[i], id[k]); const double *K = &Ke[9 * n * k + i]; for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) d[a * row + pos + b] += K[(3 * a + b) * n]; } } }
template <class F> static void matrix(const Model &m, double *dat, const double *dw, F fill) {      // fill(..., H, dH) as in Model::assemble
  if (m.joint.empty()) return;
  std::vector<double> Ke; auto B = std::make_unique<Both>(), dB = std::make_unique<Both>(); static thread_local double dR[2][6][MAXN];
  m.joints([&](const Joint &j, const JointK &k, const JointPt &p, const Point *x) { double H[324], dH[324]; B->set(x[0].r, x[1].r, x[0].nen, x[1].nen); const int n = B->n; if (Ke.empty()) Ke.assign(9 * n * n, 0.0);
    fill(j, k, p, x, H, dH); for (double &h : H) h *= x[0].w;
    if (!dw) { add_btHb(n, 6, H, B->r, B->r, false, Ke.data()); return; }
    for (double &h : dH) h *= x[0].w;
    const double *r[2][3]; for (int s = 0; s < 2; s++) { const Shell &S = m.sh[j.patch[s]]; S.dbasis(x[s], S.loc(dw, 1), dR[s]); for (int i = 0; i < 3; i++) r[s][i] = dR[s][i]; } dB->set(r[0], r[1], x[0].nen, x[1].nen);
    add_btHb(n, 6, dH, B->r, B->r, false, Ke.data()); add_btHb(n, 6, H, dB->r, B->r, false, Ke.data()); add_btHb(n, 6, H, B->r, dB->r, false, Ke.data());
  }, [&](const Joint &j, const Joint::Group &g) { scatter(m, j, g, Ke, dat); Ke.clear(); }); }

void joint_tangent(const Model &m, const double *d, const double *prev, double *dat) {
  matrix(m, dat, nullptr, [&](const Joint &j, const JointK &k, const JointPt &p, const Point *x, double *H, double *) { V3 G[4], g[4]; base(m, j, x, G); field(m, j, x, d, g); for (int i = 0; i < 4; i++) g[i] += G[i];
    double e[2]; if (prev) { V3 q[4]; V<D1> h[4]; field(m, j, x, prev, q); for (int i = 0; i < 12; i++) { const double a = G[i / 3][i % 3] + q[i / 3][i % 3]; h[i / 3][i % 3] = D1(a, g[i / 3][i % 3] - a); }
      const auto F = angle(G, p); const auto f = angle(h, p); e[0] = f.c.v + f.c.e - F.c; e[1] = f.s.v + f.s.e - F.s; }
    joint_hessian<double>(G, g, p, k, *reinterpret_cast<double(*)[18][18]>(H), prev ? e : nullptr); }); }

void joint_geometric(const Model &m, const double *d, double *dat) {
  matrix(m, dat, nullptr, [&](const Joint &j, const JointK &k, const JointPt &p, const Point *x, double *H, double *) { V3 X[4], u[4]; base(m, j, x, X); field(m, j, x, d, u); V<D1> G[4], g[4]; D1 h[18][18];
    for (int i = 0; i < 12; i++) { G[i / 3][i % 3] = D1(X[i / 3][i % 3]); g[i / 3][i % 3] = D1(X[i / 3][i % 3], u[i / 3][i % 3]); }
    joint_hessian<D1>(G, g, p, k, h); for (int i = 0; i < 324; i++) H[i] = h[i / 18][i % 18].e; }); }

// change of a field along (df, dw), the functions change with the weights
static V3 change(const Model &m, const Joint &j, const Point *x, const double *f_, const double *df, const double *dw, V3 *g) {
  static thread_local double dR[6][MAXN]; V3 v = field(m, j, x, df, g); if (!f_) return v;
  for (int s = 0; s < 2; s++) { const Shell &S = m.sh[j.patch[s]]; const double *f = f_ == S.P.data() ? f_ : S.loc(f_); S.dbasis(x[s], S.loc(dw, 1), dR);
    for (int i = 0; i < x[s].nen; i++) for (int a = 0; a < 3; a++) { const double q = f[3 * x[s].id[i] + a]; v[a] += (s ? -1 : 1) * dR[0][i] * q; for (int k = 0; k < 2; k++) g[2 * s + k][a] += dR[k + 1][i] * q; } }
  return v; }
static In control_points(const Model &m) { In P; for (auto &s : m.sh) P.insert(P.end(), s.P.begin(), s.P.end()); return P; }

void joint_dmatrix(const Model &m, bool geom, const double *d, const double *dP, const double *dw, const double *dd, double *dat) {
  if (m.joint.empty()) return;
  const In P = control_points(m);
  matrix(m, dat, dw, [&](const Joint &j, const JointK &k, const JointPt &p, const Point *x, double *H, double *dH) { V3 X[4], X1[4], u[4], u1[4]; base(m, j, x, X); change(m, j, x, P.data(), dP, dw, X1); field(m, j, x, d, u); change(m, j, x, d, dd, dw, u1);
    if (!geom) { V<D1> G[4], g[4]; D1 h[18][18]; for (int i = 0; i < 12; i++) { const int a = i / 3, b = i % 3; G[a][b] = D1(X[a][b], X1[a][b]); g[a][b] = D1(X[a][b] + u[a][b], X1[a][b] + u1[a][b]); }
      joint_hessian<D1>(G, g, p, k, h); for (int i = 0; i < 324; i++) { H[i] = h[i / 18][i % 18].v; dH[i] = h[i / 18][i % 18].e; } }
    else { V<D2> G[4], g[4]; D2 h[18][18]; for (int i = 0; i < 12; i++) { const int a = i / 3, b = i % 3; G[a][b] = D2(D1(X[a][b], X1[a][b]), D1(0.0)); g[a][b] = D2(D1(X[a][b], X1[a][b]), D1(u[a][b], u1[a][b])); }
      joint_hessian<D2>(G, g, p, k, h); for (int i = 0; i < 324; i++) { H[i] = h[i / 18][i % 18].e.v; dH[i] = h[i / 18][i % 18].e.e; } } }); }

void joint_dfint(const Model &m, const double *d, const double *dP, const double *dw, double *f) {
  if (m.joint.empty()) return;
  const In P = control_points(m); static thread_local double dR[6][MAXN];
  m.joints([&](const Joint &j, const JointK &k, const JointPt &p, const Point *x) { V3 X[4], X1[4], u[4], u1[4]; base(m, j, x, X); change(m, j, x, P.data(), dP, dw, X1); const V3 w = field(m, j, x, d, u), w1 = change(m, j, x, d, nullptr, dw, u1);
    V<D1> G[4], g[4], c[4], q, cj; for (int i = 0; i < 12; i++) { const int a = i / 3, b = i % 3; G[a][b] = D1(X[a][b], X1[a][b]); g[a][b] = D1(X[a][b] + u[a][b], X1[a][b] + u1[a][b]); } for (int a = 0; a < 3; a++) q[a] = D1(w[a], w1[a]);
    joint_gradient<D1>(G, g, q, p, k, nullptr, c, cj, nullptr); V3 v[4], e[4], vj, ej; for (int i = 0; i < 12; i++) { v[i / 3][i % 3] = c[i / 3][i % 3].v; e[i / 3][i % 3] = c[i / 3][i % 3].e; } for (int a = 0; a < 3; a++) { vj[a] = cj[a].v; ej[a] = cj[a].e; }
    add(m, j, x, e, ej, f);
    for (int s = 0; s < 2; s++) { const Shell &S = m.sh[j.patch[s]]; S.dbasis(x[s], S.loc(dw, 1), dR); double *fl = S.loc(f); const V3 t[3] = {vj * (s ? -1.0 : 1.0), v[2 * s], v[2 * s + 1]};
      for (int r = 0; r < 3; r++) for (int i = 0; i < x[s].nen; i++) for (int a = 0; a < 3; a++) fl[3 * x[s].id[i] + a] += x[s].w * dR[r][i] * t[r][a]; } }, [](auto &, auto &) {}); }

void joint_adjoint(const Model &m, int kind, const double *d_, const double *a_, const double *b_, Adj &A) {
  m.joints([&](const Joint &j, const JointK &k, const JointPt &p, const Point *x) {
    V3 X[2][6], u[2][6], al[2][6], be[2][6]; V3 cX[4], cx[4], ca[4], cb[4], jx, ja, jb; double K[4];
    for (int s = 0; s < 2; s++) { const Shell &S = m.sh[j.patch[s]]; x[s].all(S.P.data(), X[s]); reg(X[s] + 1, x[s]); x[s].all(S.loc(d_), u[s]); x[s].all(S.loc(a_), al[s]); x[s].all(S.loc(b_), be[s]); }
    auto go = [&](auto zero, auto make, auto jump, auto take, auto top) { using T = decltype(zero); V<T> G[4], g[4], SG[4], Sg[4], q, Sj; T SK[4];
      for (int i = 0; i < 12; i++) { const int s = i / 6, r = 1 + i / 3 % 2, a = i % 3; G[i / 3][a] = T(X[s][r][a]); g[i / 3][a] = make(s, r, a); } for (int a = 0; a < 3; a++) q[a] = jump(a);
      joint_gradient<T>(G, g, q, p, k, SG, Sg, Sj, SK); for (int i = 0; i < 12; i++) take(cX[i / 3][i % 3], cx[i / 3][i % 3], ca[i / 3][i % 3], cb[i / 3][i % 3], SG[i / 3][i % 3], Sg[i / 3][i % 3]);
      double skip; for (int a = 0; a < 3; a++) take(skip, jx[a], ja[a], jb[a], T(0.0), Sj[a]);
      for (int i = 0; i < 4; i++) K[i] = top(SK[i]); };
    auto J = [&](const V3 (*f)[6], int a) { return f[0][0][a] - f[1][0][a]; };
    if (kind == 0) go(D1(), [&](int s, int r, int a) { return D1(X[s][r][a] + u[s][r][a], al[s][r][a]); }, [&](int a) { return D1(J(u, a), J(al, a)); },
                      [](double &cX, double &cx, double &ca, double &, const D1 &G, const D1 &g) { cX = G.e + g.e; cx = g.e; ca = g.v; }, [](const D1 &c) { return c.e; });
    if (kind == 1) go(D2(), [&](int s, int r, int a) { return D2(D1(X[s][r][a] + u[s][r][a], al[s][r][a]), D1(be[s][r][a])); }, [&](int a) { return D2(D1(J(u, a), J(al, a)), D1(J(be, a))); },
                      [](double &cX, double &cx, double &ca, double &cb, const D2 &G, const D2 &g) { cX = G.e.e + g.e.e; cx = g.e.e; ca = g.e.v; cb = g.v.e; }, [](const D2 &c) { return c.e.e; });
    if (kind == 2) go(D3(), [&](int s, int r, int a) { return D3(D2(D1(X[s][r][a], al[s][r][a]), D1(be[s][r][a])), D2(u[s][r][a])); }, [&](int a) { return D3(D2(D1(0.0, J(al, a)), D1(J(be, a))), D2(J(u, a))); },
                      [](double &cX, double &cx, double &ca, double &cb, const D3 &G, const D3 &g) { cX = G.e.e.e + g.e.e.e; cx = g.v.e.e; ca = g.e.e.v; cb = g.e.v.e; }, [](const D3 &c) { return c.e.e.e; });
    for (int s = 0; s < 2; s++) { const Shell &S = m.sh[j.patch[s]]; const double sg = s ? -1 : 1, *P = S.P.data(), *d = S.loc(d_), *a = S.loc(a_), *b = S.loc(b_); double *gw = S.loc(A.w.data(), 1);
      const V3 qx[3] = {jx * sg, cx[2 * s], cx[2 * s + 1]}, qa[3] = {ja * sg, ca[2 * s], ca[2 * s + 1]}, qb[3] = {jb * sg, cb[2 * s], cb[2 * s + 1]};
      for (int r = 0; r < 3; r++) A.v += x[s].w * dot(al[s][r], qa[r]);
      x[s].add(cX + 2 * s, S.loc(A.P.data()), 1, 2); x[s].add(qx, S.loc(A.d.data()), 0, 3);
      S.weights(x[s], cX + 2 * s, 1, 2, P, X[s], gw); S.weights(x[s], qx, 0, 3, d, u[s], gw); S.weights(x[s], qa, 0, 3, a, al[s], gw); S.weights(x[s], qb, 0, 3, b, be[s], gw);
      double *C = &A.C[36 * j.patch[s]]; for (int i : {0, 7}) C[i] += 0.5 * x[s].w * K[s]; for (int i : {21, 28}) C[i] += 0.5 * x[s].w * K[2 + s]; }      // A = (C11 + C22) / 2, D = (C44 + C55) / 2
  }, [](auto &, auto &) {}); }

// at the points of a joint: position, jump of the displacements, change of the angle, force and moment per length, energy per length, length
py::tuple joint_state(const Model &m, int jn, const In &d_) {
  if (jn < 0 || jn >= (int)m.joint.size()) throw std::invalid_argument("joint " + std::to_string(jn) + " of " + std::to_string(m.joint.size()));
  const double *d = ptr(d_, 3 * m.nn, "d"); std::vector<In> r(7);
  m.joints([&](const Joint &j, const JointK &k, const JointPt &p, const Point *x) { if (&j != &m.joint[jn]) return; V3 G[4], g[4]; base(m, j, x, G); const V3 X = x[0].at(0, m.sh[j.patch[0]].P.data()), u = field(m, j, x, d, g); for (int i = 0; i < 4; i++) g[i] += G[i];
    const auto M = metric(G, p, k); const auto F = angle(G, p), f = angle(g, p); const double kd = 2 * k.a[0] / M.xd, kr = 2 * k.a[1] / M.xr, dc = f.c - F.c, ds = f.s - F.s, sn = f.s * F.c - f.c * F.s;
    for (int a = 0; a < 3; a++) { r[0].push_back(X[a]); r[1].push_back(u[a]); r[3].push_back(kd * u[a]); } r[2].push_back(std::atan2(sn, f.c * F.c + f.s * F.s)); r[4].push_back(kr * sn);
    r[5].push_back(0.5 * (kd * dot(u, u) + kr * (dc * dc + ds * ds))); r[6].push_back(x[0].w * M.L); }, [](auto &, auto &) {});
  py::list l; for (auto &v : r) l.append(out(v)); return py::tuple(l); }
