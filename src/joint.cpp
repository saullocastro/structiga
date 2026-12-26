// Joints between patches: contributions to all vectors, matrices and derivatives. They are lines, so their cost is small and one thread is enough.
#include "assemble.hpp"
#include "motion.hpp"

void Model::join(int a, int b, const Arr &uva, const Arr &uvb, const Arr &ra, const Arr &rb, const In &w, double ad, double ar, const IArr &ela, const IArr &elb, const In &arm, const In &Q, bool ground, bool single, const In &v, bool plane, const Arr &grow) {
  const int n = (int)w.size(); Joint j; j.patch[0] = a; j.patch[1] = b; j.a[0] = ad; j.a[1] = ar; const Arr *uv[2] = {&uva, &uvb}, *r[2] = {&ra, &rb}; const IArr *el[2] = {&ela, &elb};
  j.ground = ground; j.single = single; j.plane = plane; for (int s = 0; s < 2; s++) { j.arm[s] = arm.at(s); if (el[s]->size() && (el[s]->ndim() != 2 || el[s]->shape(0) != n || el[s]->shape(1) != 2)) throw std::invalid_argument("joint: elements of the wrong shape"); }
  for (int k = 0; k < 9; k++) j.Q[k / 3][k % 3] = Q.empty() ? (k % 4 == 0) : Q.at(k);
  if (!v.empty()) j.v = V3(v.at(0), v.at(1), v.at(2));
  for (int s = 0; s < 2; s++) { if (j.patch[s] < 0 || j.patch[s] >= (int)sh.size()) throw std::invalid_argument("joint with patch " + std::to_string(j.patch[s]) + " of " + std::to_string(sh.size()));
    if (uv[s]->ndim() != 2 || r[s]->ndim() != 2 || uv[s]->shape(0) != n || r[s]->shape(0) != n || uv[s]->shape(1) != 2 || r[s]->shape(1) != 2) throw std::invalid_argument("joint: arrays of points, tangents and weights do not fit"); }
  if (grow.size() && (grow.ndim() != 2 || grow.shape(0) != n || grow.shape(1) != 2)) throw std::invalid_argument("joint: factors of the sizes of the elements of the wrong shape");
  int last[4] = {-1, -1, -1, -1};
  for (int k = 0; k < n; k++) { Joint::Pt p; int f[4], leaf[2]; Site z[2]; p.w = w[k];
    for (int s = 0; s < 2; s++) { const int e[2] = {el[s]->size() ? el[s]->at(k, 0) : 0, el[s]->size() ? el[s]->at(k, 1) : 0}; const Shell &S = sh[j.patch[s]]; z[s] = S.site(uv[s]->at(k, 0), uv[s]->at(k, 1), el[s]->size() ? e : nullptr);
      p.u[s] = z[s].u; p.v[s] = z[s].v; p.a[s] = z[s].a; p.b[s] = z[s].b; leaf[s] = z[s].leaf; f[2 * s] = S.local ? z[s].leaf : z[s].a; f[2 * s + 1] = S.local ? 0 : z[s].b;
      for (int c = 0; c < 2; c++) p.g.r[s][c] = r[s]->at(k, c);
      const double by = grow.size() ? grow.at(k, s) : 1.0; p.g.s[s][0] = z[s].hu * by; p.g.s[s][1] = z[s].hv * by; p.g.q[s] = std::hypot(p.g.r[s][1] * p.g.s[s][0], p.g.r[s][0] * p.g.s[s][1]); }
    if (!std::equal(f, f + 4, last)) { j.group.emplace_back(); for (int s = 0; s < 2; s++) { sh[j.patch[s]].ids(z[s], j.group.back().id[s]); j.group.back().leaf[s] = leaf[s]; } std::copy(f, f + 4, last); }
    p.k = k; j.group.back().pt.push_back(p); }
  joint.push_back(std::move(j)); ready = false; kept.reset(); }
int Model::curve(int patch, const Arr &uv, const Arr &r, const In &w, const IArr &el) {
  const Shell &S = sh.at(patch); Curve c; c.patch = patch; int last[3] = {-1, -1, -1};
  for (int k = 0; k < (int)w.size(); k++) { CurvePt p; const int e[2] = {el.size() ? el.at(k, 0) : 0, el.size() ? el.at(k, 1) : 0}; const Site z = S.site(uv.at(k, 0), uv.at(k, 1), el.size() ? e : nullptr); p.w = w[k]; p.t[0] = r.at(k, 0); p.t[1] = r.at(k, 1); p.u = z.u; p.v = z.v;
    const int f[3] = {z.leaf, z.a, z.b}; if (!std::equal(f, f + 3, last)) { c.group.emplace_back(); S.ids(z, c.group.back().id); c.group.back().leaf = z.leaf; std::copy(f, f + 3, last); }
    c.group.back().pt.push_back(p); }
  curves.push_back(std::move(c)); return (int)curves.size() - 1; }

int Model::add_local(int p, int q, const std::vector<Knots> &U, const std::vector<Knots> &V, const Knots &lx, const Knots &ly, const IArr &leaf, const IArr &count_, const IArr &ids_, const IArr &plain_, const Arr &E_, In w, In P, const std::pair<In, In> &gu, const std::pair<In, In> &gv, const std::vector<In> &pts) {
  const auto list = [](const IArr &x) { return std::vector<int>(x.data(), x.data() + x.size()); }; const std::vector<int> count = list(count_), ids = list(ids_), plain = list(plain_);
  auto L = std::make_shared<Local>(); L->U = U; L->W = V; L->lx = lx; L->ly = ly; L->E.assign(E_.data(), E_.data() + E_.size()); const int m = (int)count.size(), nb = (p + 1) * (q + 1), nn = (int)w.size();
  if (U.empty() || U.size() != V.size() || leaf.ndim() != 2 || leaf.shape(0) != m || leaf.shape(1) != 5 || (int)plain.size() != m || pts.empty()) throw std::invalid_argument("locally refined patch: arrays that do not fit");
  for (size_t l = 0; l < U.size(); l++) for (int c = 0; c < 2; c++) { Knots k = c ? V[l] : U[l]; k.erase(std::unique(k.begin(), k.end()), k.end()); (c ? L->y : L->x).push_back(k); }
  const int ny = (int)L->y[0].size() - 1, base = ((int)L->x[0].size() - 1) * ny; L->node.assign(base, {-1, -1}); L->first.assign(base + 1, 0); size_t at = 0, e = 0; int last = 0;
  for (int k = 0; k < m; k++) { Leaf f; const int l = f.level = leaf.at(k, 0), i = leaf.at(k, 1), j = leaf.at(k, 2); f.a = leaf.at(k, 3); f.b = leaf.at(k, 4);
    if (count[k] > MAXN) throw std::invalid_argument("an element of the locally refined patch has " + std::to_string(count[k]) + " functions, at most " + std::to_string(MAXN) + " are possible: use a lower degree");
    f.id.assign(ids.begin() + at, ids.begin() + at + count[k]); at += count[k]; for (int d : f.id) if (d < 0 || d >= nn) throw std::invalid_argument("locally refined patch: function " + std::to_string(d) + " of " + std::to_string(nn));
    f.e0 = plain[k] ? -1 : (int)e; if (!plain[k]) e += (size_t)count[k] * nb; L->nmax = std::max(L->nmax, count[k]);
    int t = (i >> l) * ny + (j >> l); if (t < last) throw std::invalid_argument("the leaves are not in the order of the elements"); last = t; L->first[t + 1]++;
    for (int s = l - 1; s >= 0; s--) { if (L->node[t].child < 0) { L->node[t].child = (int)L->node.size(); L->node.resize(L->node.size() + 4, {-1, -1}); } t = L->node[t].child + 2 * ((i >> s) & 1) + ((j >> s) & 1); }
    L->node[t].leaf = k; L->leaf.push_back(std::move(f)); }
  if (at != ids.size() || e != L->E.size()) throw std::invalid_argument("locally refined patch: functions or matrices left over");
  for (auto &x : L->node) if ((x.leaf < 0) == (x.child < 0)) throw std::invalid_argument("the leaves do not cover the patch once");
  for (int t = 0; t < base; t++) L->first[t + 1] += L->first[t];
  sh.emplace_back(p, q, U[0], V[0], w, P, gu, gv, pts, L); sh.back().off = this->nn; this->nn += sh.back().nn; number(); return (int)sh.size() - 1; }

// ---- fields at a point ---- values of both sides: base vectors (_1, _2) in the order a, a, b, b, and the jump of the value
static void base(const Model &m, const Joint &j, const Point *x, V3 *G) {
  for (int s = 0; s < 2; s++) { const Shell &S = m.sh[j.patch[s]]; x[s].all(S.P.data(), G + 2 * s, 1, 2); reg(G + 2 * s, x[s]); } }
static V3 field(const Model &m, const Joint &j, const Point *x, const double *f, V3 *g) {
  V3 v[2]; for (int s = 0; s < 2; s++) { const double *q = s && j.ground ? nullptr : m.sh[j.patch[s]].loc(f); v[s] = x[s].at(0, q); x[s].all(q, g + 2 * s, 1, 2); } return v[0] - v[1]; }
// shear strains of both sides, zero in a thin shell; the energy sees them (null otherwise) only if one side has them
static bool thick(const Model &m, const Joint &j) { return m.sh[j.patch[0]].thick || m.sh[j.patch[1]].thick; }
static void shear(const Model &m, const Joint &j, const Point *x, const double *f, double (*y)[2]) { for (int s = 0; s < 2; s++) x[s].shear(s && j.ground ? nullptr : m.sh[j.patch[s]].shear(f), y + s, 1); }
template <class T> static const T (*opt(bool on, const T (*y)[2]))[2] { return on ? y : nullptr; }
static void add(const Model &m, const Joint &j, const Point *x, const V3 *c, const V3 &cj, const double (*cy)[2], double *f) {
  for (int s = 0; s < (j.ground ? 1 : 2); s++) { const Shell &S = m.sh[j.patch[s]]; const V3 q[3] = {cj * (s ? -1.0 : 1.0), c[2 * s], c[2 * s + 1]}; x[s].add(q, S.loc(f), 0, 3); if (S.thick) x[s].add_shear(cy + s, S.shear(f), 1); } }

// prescribed: the forces for zero displacements of the shell and the displacement -v of the ground, only in supports with such a displacement
void joint_fint(const Model &m, const double *d, double *f, bool prescribed) {
  m.joints([&](const Joint &j, const JointK &k, const JointPt &p, const Point *x) { if (prescribed && dot(j.v, j.v) == 0) return; V3 G[4], g[4], c[4], cj; double y[2][2], cy[2][2] = {}; base(m, j, x, G); V3 u = field(m, j, x, d, g); if (prescribed) u = j.v; for (int i = 0; i < 4; i++) g[i] += G[i]; shear(m, j, x, d, y);
    joint_gradient<double>(G, g, u, opt<double>(thick(m, j), y), p, k, nullptr, c, cj, cy, nullptr); add(m, j, x, c, cj, cy, f); }, [](auto &, auto &) {}); if (!prescribed) flux_fint(m, d, f); }

// ---- matrices ---- both sides as one element with nen_a + nen_b functions and six derivatives: value, _1, _2 of a, then of b; shear variables: the values of both sides
struct Both { int n; double R[6][3 * MAXN]; const double *r[6], *y[2];
  void set(const double *const *a, const double *const *b, int na, int nb, int more = 0) { n = na + nb + more; for (int k = 0; k < 6; k++) { r[k] = R[k]; std::fill(R[k], R[k] + n, 0.0); } for (int k = 0; k < 3; k++) { std::copy(a[k], a[k] + na, R[k]); std::copy(b[k], b[k] + nb, R[3 + k] + na); } y[0] = R[0]; y[1] = R[3]; } };
void Mats::start(int n) { if (on) return; e.assign(9 * n * n, 0.0); s.assign(6 * n * n, 0.0); if (full) t.assign(6 * n * n, 0.0); y.assign(4 * n * n, 0.0); on = true; }
void Mats::add(const double *H, const Both &a, const Both &b, bool thick) { add_btHb(a.n, 6, 3, 6, 3, H, 22, a.r, b.r, false, e.data()); if (thick) { add_btHb(a.n, 6, 3, 2, 2, H + 18, 22, a.r, b.y, false, s.data()); if (full) add_btHb(a.n, 2, 2, 6, 3, H + 18 * 22, 22, a.y, b.r, false, t.data()); add_btHb(a.n, 2, 2, 2, 2, H + 18 * 23, 22, a.y, b.y, false, y.data()); } }
static void scatter(const Model &m, const Joint &j, const Joint::Group &g, const Mats &K, double *dat) {
  std::vector<int> id; std::vector<char> th; for (int s = 0; s < 2; s++) for (int i : g.id[s]) { id.push_back(m.sh[j.patch[s]].off + i); th.push_back(m.sh[j.patch[s]].thick); }
  if (j.flux >= 0) for (int i : g.ext) { id.push_back(m.sh[j.patch[j.flux]].off + i); th.push_back(m.sh[j.patch[j.flux]].thick); }
  const int n = (int)id.size(); const Layout &L = m.lay;
  for (int i = 0; i < n; i++) { double *d = dat + L.base[id[i]], *e = dat + L.sbase[id[i]]; const int row = L.row(id[i]), c = 3 * L.count(id[i]);
    for (int k = 0; k < n; k++) { const int q = L.find(id[i], id[k]), pos = 3 * q, py = c + 2 * L.before(id[i], q); const double *E = &K.e[9 * n * k + i], *A = &K.s[6 * n * k + i], *B = K.full ? nullptr : &K.s[6 * n * i + k], *Y = &K.y[4 * n * k + i];      // the matrix is symmetric, so B is the transpose of A
      for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) d[a * row + pos + b] += E[(3 * a + b) * n];
      if (th[k]) for (int a = 0; a < 3; a++) for (int b = 0; b < 2; b++) d[a * row + py + b] += A[(2 * a + b) * n];
      if (th[i]) for (int a = 0; a < 3; a++) for (int b = 0; b < 2; b++) e[b * row + pos + a] += B ? B[(2 * a + b) * n] : K.t[6 * n * k + i + (3 * b + a) * n];
      if (th[i] && th[k]) for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) e[a * row + py + b] += Y[(2 * a + b) * n]; } } }
template <class F> static void matrix(const Model &m, double *dat, const double *dw, F fill, bool full = false, const FluxTask *task = nullptr, bool alone = false) {      // fill(..., H, dH) as in Model::assemble
  if (m.joint.empty()) return;
  // the threads make the matrices of some pieces, which are then added in the order of the joints: the result does not depend on the threads
  struct Work { std::unique_ptr<Both> B = std::make_unique<Both>(), dB = std::make_unique<Both>(); Point x[2]; Work() { for (auto &y : x) for (int k = 0; k < 6; k++) y.r[k] = y.R[k]; } };
  std::vector<std::pair<const Joint *, const Joint::Group *>> todo; for (auto &j : m.joint) if (!(m.penalty_only && j.flux >= 0 && !j.ground)) for (auto &g : j.group) todo.push_back({&j, &g});
  std::vector<JointK> laws; for (auto &j : m.joint) laws.push_back(m.factors(j));
  constexpr int PIECES = 256; std::vector<Mats> all(std::min<size_t>(PIECES, todo.size())); for (auto &K : all) K.full = full;
  auto one = [&](const Joint &J, const Joint::Group &g, Work &W, Mats &K) { static thread_local double dR[2][6][MAXN]; auto &B = W.B; auto &dB = W.dB; JointK law = laws[&J - m.joint.data()];
  if (!alone) m.joint_group(J, law, g, W.x, [&](const Joint &j, const JointK &k, const JointPt &p, const Point *x) { double H[484], dH[484]; const bool th = thick(m, j); B->set(x[0].r, x[1].r, x[0].nen, x[1].nen, (int)g.ext.size()); K.start(B->n); if (j.ground) for (auto &R : B->R) std::fill(R + x[0].nen, R + B->n, 0.0);
    fill(j, k, p, x, H, dH); for (double &h : H) h *= x[0].w;
    if (!dw) { K.add(H, *B, *B, th); return; }
    for (double &h : dH) h *= x[0].w;
    const double *r[2][3]; for (int s = 0; s < 2; s++) { const Shell &S = m.sh[j.patch[s]]; S.dbasis(x[s], S.loc(dw, 1), dR[s]); for (int i = 0; i < 3; i++) r[s][i] = dR[s][i]; } dB->set(r[0], r[1], x[0].nen, x[1].nen, (int)g.ext.size()); if (j.ground) for (auto &R : dB->R) std::fill(R + x[0].nen, R + B->n, 0.0);
    K.add(dH, *B, *B, th); K.add(H, *dB, *B, th); K.add(H, *B, *dB, th);
  }); if (task && J.flux >= 0 && !m.penalty_only) flux_matrix(m, *task, J, g, K); };
  for (size_t at = 0; at < todo.size(); at += PIECES) { const int n = (int)std::min<size_t>(PIECES, todo.size() - at); std::atomic<int> next(0); std::vector<std::exception_ptr> err(n);
    auto work = [&] { Work W; for (int i; (i = next++) < n;) try { one(*todo[at + i].first, *todo[at + i].second, W, all[i]); } catch (...) { err[i] = std::current_exception(); } };
    { py::gil_scoped_release nogil; std::vector<std::thread> T; for (int i = 1; i < std::min(threads(), (n + 7) / 8); i++) T.emplace_back(work); work(); for (auto &t : T) t.join(); }
    for (auto &e : err) if (e) std::rethrow_exception(e);
    for (int i = 0; i < n; i++) if (all[i].on) { scatter(m, *todo[at + i].first, *todo[at + i].second, all[i], dat); all[i].on = false; } } }

void flux_only(const Model &m, const FluxTask &t, double *dat) { matrix(m, dat, nullptr, [](auto &, auto &, auto &, auto, double *, double *) {}, t.mean != nullptr, &t, true); }
void joint_tangent(const Model &m, const double *d, const double *prev, double *dat) {
  FluxTask task{0, d, nullptr, nullptr, nullptr, false}; task.previous = prev;
  matrix(m, dat, nullptr, [&](const Joint &j, const JointK &k, const JointPt &p, const Point *x, double *H, double *) { V3 G[4], g[4]; double y[2][2]; base(m, j, x, G); const V3 u = field(m, j, x, d, g); for (int i = 0; i < 4; i++) g[i] += G[i]; shear(m, j, x, d, y); const bool th = thick(m, j);
    double e[5]; if (prev) { V3 q[4]; V<D1> h[4]; double z[2][2]; D1 w[2][2]; field(m, j, x, prev, q); shear(m, j, x, prev, z); for (int i = 0; i < 12; i++) { const double a = G[i / 3][i % 3] + q[i / 3][i % 3]; h[i / 3][i % 3] = D1(a, g[i / 3][i % 3] - a); }
      for (int i = 0; i < 4; i++) { const double a = z[i / 2][i % 2]; w[i / 2][i % 2] = D1(a, y[i / 2][i % 2] - a); }
      const auto F = angle<double>(G, nullptr, p); const auto f = angle(h, opt<D1>(th, w), p); e[0] = f.c.v + f.c.e - F.c; e[1] = f.s.v + f.s.e - F.s;
      for (int a = 0; a < 3; a++) e[2 + a] = u[a] + k.arm[0] * (f.m[0][a].v + f.m[0][a].e - F.m[0][a]) - k.arm[1] * (f.m[1][a].v + f.m[1][a].e - F.m[1][a]); }
    joint_hessian<double>(G, g, u, opt<double>(th, y), p, k, *reinterpret_cast<double(*)[22][22]>(H), prev ? e : nullptr); }, false, &task); }

// The part of the stresses keeps the stiffness of a joint: with normals that turn, the opening before the buckling would couple displacements along and across the shell without the quadratic term that belongs to it
static JointK held(JointK k, bool stress) { k.fixed = k.fixed || stress; return k; }
// cosine, sine and jump less the reference, for numbers that carry derivatives
template <class T> static void residual(const V<T> *G, const V<T> *g, const V<T> &j, const T (*y)[2], const JointPt &p, const JointK &k, T *r) {
  const auto F = angle<T>(G, nullptr, p), f = angle<T>(g, y, p); r[0] = f.c - F.c; r[1] = f.s - F.s; for (int a = 0; a < 3; a++) r[2 + a] = j[a] + (f.m[0][a] - F.m[0][a]) * k.arm[0] - (f.m[1][a] - F.m[1][a]) * k.arm[1]; }

void joint_geometric(const Model &m, const double *d, bool stress, double *dat) {
  const FluxTask task{2, d, nullptr, nullptr, nullptr, stress};
  matrix(m, dat, nullptr, [&](const Joint &j, const JointK &k, const JointPt &p, const Point *x, double *H, double *) { V3 X[4], u[4]; double z[2][2]; base(m, j, x, X); const V3 uj = field(m, j, x, d, u); shear(m, j, x, d, z); V<D1> G[4], g[4], J; for (int a = 0; a < 3; a++) J[a] = D1(0.0, uj[a]); D1 h[22][22], y[2][2];
    for (int i = 0; i < 12; i++) { G[i / 3][i % 3] = D1(X[i / 3][i % 3]); g[i / 3][i % 3] = D1(X[i / 3][i % 3], u[i / 3][i % 3]); } for (int i = 0; i < 4; i++) y[i / 2][i % 2] = D1(0.0, z[i / 2][i % 2]);
    D1 e[5]; if (stress) { residual<D1>(G, g, J, opt<D1>(thick(m, j), y), p, k, e); for (int i = 0; i < 4; i++) { g[i] = G[i]; y[i / 2][i % 2] = D1(0.0); } J = V<D1>(); }
    joint_hessian<D1>(G, g, J, opt<D1>(thick(m, j), y), p, held(k, stress), h, stress ? e : nullptr); for (int i = 0; i < 484; i++) H[i] = h[i / 22][i % 22].e; }, false, &task); }

// change of a field along (df, dw), the functions change with the weights
static V3 change(const Model &m, const Joint &j, const Point *x, const double *f_, const double *df, const double *dw, V3 *g) {
  static thread_local double dR[6][MAXN]; V3 v[2], r[3];
  for (int s = 0; s < 2; s++) { const Shell &S = m.sh[j.patch[s]]; if (s && j.ground && f_) { g[2] = g[3] = V3(); continue; } S.dbasis(x[s], S.loc(dw, 1), dR); S.change(x[s], dR, 3, f_ ? S.loc(f_) : S.P.data(), S.loc(df), 0, 3, r[0].x); v[s] = r[0]; g[2 * s] = r[1]; g[2 * s + 1] = r[2]; }
  return v[0] - v[1]; }
static void change_shear(const Model &m, const Joint &j, const Point *x, const double *d, const double *dd, const double *dw, double (*y)[2]) {
  static thread_local double dR[6][MAXN]; for (int s = 0; s < 2; s++) { const Shell &S = m.sh[j.patch[s]]; if (s && j.ground) { y[1][0] = y[1][1] = 0; continue; } S.dbasis(x[s], S.loc(dw, 1), dR); S.change(x[s], dR, 2, S.shear(d), S.shear(dd), 0, 1, y[s]); } }
struct Changes { V3 X[4], X1[4], u[4], u1[4], w, w1; double y[2][2], y1[2][2]; };
static void changes(const Model &m, const Joint &j, const Point *x, const double *d, const double *dP, const double *dw, const double *dd, Changes &c) {      // d null: zero
  base(m, j, x, c.X); change(m, j, x, nullptr, dP, dw, c.X1); shear(m, j, x, d, c.y); c.w = field(m, j, x, d, c.u); change_shear(m, j, x, d, dd, dw, c.y1); if (d) c.w1 = change(m, j, x, d, dd, dw, c.u1); else c.w1 = field(m, j, x, dd, c.u1); }

void joint_dmatrix(const Model &m, int kind, const double *d, const double *dP, const double *dw, const double *dd, double *dat) {
  const FluxTask task{kind ? 3 : 1, d, dP, dw, dd, kind == 2};
  matrix(m, dat, dw, [&](const Joint &j, const JointK &k, const JointPt &p, const Point *x, double *H, double *dH) { Changes c; changes(m, j, x, d, dP, dw, dd, c); const bool th = thick(m, j);
    if (!kind) { V<D1> G[4], g[4], J; D1 h[22][22], y[2][2]; for (int a = 0; a < 3; a++) J[a] = D1(c.w[a], c.w1[a]); for (int i = 0; i < 12; i++) { const int a = i / 3, b = i % 3; G[a][b] = D1(c.X[a][b], c.X1[a][b]); g[a][b] = D1(c.X[a][b] + c.u[a][b], c.X1[a][b] + c.u1[a][b]); }
      for (int i = 0; i < 4; i++) y[i / 2][i % 2] = D1(c.y[i / 2][i % 2], c.y1[i / 2][i % 2]);
      joint_hessian<D1>(G, g, J, opt<D1>(th, y), p, k, h); for (int i = 0; i < 484; i++) { H[i] = h[i / 22][i % 22].v; dH[i] = h[i / 22][i % 22].e; } }
    else { V<D2> G[4], g[4], J; D2 h[22][22], y[2][2]; for (int a = 0; a < 3; a++) J[a] = D2(D1(0.0), D1(c.w[a], c.w1[a])); for (int i = 0; i < 12; i++) { const int a = i / 3, b = i % 3; G[a][b] = D2(D1(c.X[a][b], c.X1[a][b]), D1(0.0)); g[a][b] = D2(D1(c.X[a][b], c.X1[a][b]), D1(c.u[a][b], c.u1[a][b])); }
      for (int i = 0; i < 4; i++) y[i / 2][i % 2] = D2(D1(0.0), D1(c.y[i / 2][i % 2], c.y1[i / 2][i % 2]));
      D2 e[5]; if (kind == 2) { residual<D2>(G, g, J, opt<D2>(th, y), p, k, e); for (D2 &r : e) r.v = D1(0.0); for (int i = 0; i < 4; i++) { g[i] = G[i]; y[i / 2][i % 2] = D2(0.0); } J = V<D2>(); }
      joint_hessian<D2>(G, g, J, opt<D2>(th, y), p, held(k, kind == 2), h, kind == 2 ? e : nullptr); for (int i = 0; i < 484; i++) { H[i] = h[i / 22][i % 22].e.v; dH[i] = h[i / 22][i % 22].e.e; } } }, false, &task); }

void joint_dfint(const Model &m, const double *d, const double *dP, const double *dw, double *f) {
  static thread_local double dR[6][MAXN];
  m.joints([&](const Joint &j, const JointK &k, const JointPt &p, const Point *x) { Changes q; changes(m, j, x, d, dP, dw, nullptr, q); const bool th = thick(m, j);
    V<D1> G[4], g[4], c[4], w, cj; D1 y[2][2], cy[2][2]; for (int i = 0; i < 12; i++) { const int a = i / 3, b = i % 3; G[a][b] = D1(q.X[a][b], q.X1[a][b]); g[a][b] = D1(q.X[a][b] + q.u[a][b], q.X1[a][b] + q.u1[a][b]); } for (int a = 0; a < 3; a++) w[a] = D1(q.w[a], q.w1[a]);
    for (int i = 0; i < 4; i++) y[i / 2][i % 2] = D1(q.y[i / 2][i % 2], q.y1[i / 2][i % 2]);
    joint_gradient<D1>(G, g, w, opt<D1>(th, y), p, k, nullptr, c, cj, cy, nullptr); V3 v[4], e[4], vj, ej; double ey[2][2]; for (int i = 0; i < 12; i++) { v[i / 3][i % 3] = c[i / 3][i % 3].v; e[i / 3][i % 3] = c[i / 3][i % 3].e; } for (int a = 0; a < 3; a++) { vj[a] = cj[a].v; ej[a] = cj[a].e; }
    for (int i = 0; i < 4; i++) ey[i / 2][i % 2] = cy[i / 2][i % 2].e;
    add(m, j, x, e, ej, ey, f);
    for (int s = 0; s < (j.ground ? 1 : 2); s++) { const Shell &S = m.sh[j.patch[s]]; S.dbasis(x[s], S.loc(dw, 1), dR); double *fl = S.loc(f), *fy = S.shear(f); const V3 t[3] = {vj * (s ? -1.0 : 1.0), v[2 * s], v[2 * s + 1]};
      for (int i = 0; i < x[s].nen; i++) { for (int r = 0; r < 3; r++) for (int a = 0; a < 3; a++) fl[3 * x[s].id[i] + a] += x[s].w * dR[r][i] * t[r][a]; if (fy) for (int a = 0; a < 2; a++) fy[2 * x[s].id[i] + a] += x[s].w * dR[0][i] * cy[s][a].v; } } }, [](auto &, auto &) {}); flux_dfint(m, d, dP, dw, f); }

void joint_adjoint(const Model &m, int kind, const double *d_, const double *a_, const double *b_, Adj &A, bool prescribed, const double *c_) {
  const size_t start = A.points.size();
  m.joints([&](const Joint &j, const JointK &k, const JointPt &p, const Point *x) { const bool th = thick(m, j); if (prescribed && dot(j.v, j.v) == 0) { A.points.insert(A.points.end(), 11, 0.0); A.links.insert(A.links.end(), 6, 0.0); return; }
    V3 X[2][6], u[2][6], al[2][6], be[2][6], ga[2][6]; V3 cX[4], cx[4], ca[4], cb[4], cc[4], jx, ja, jb, jc; double K[6], sr[2][2], se[2], y[2][2], ay[2][2], by[2][2], gy[2][2], yx[2][2], ya[2][2], yb[2][2], yc[2][2];
    for (int s = 0; s < 2; s++) { const Shell &S = m.sh[j.patch[s]]; x[s].all(S.P.data(), X[s]); reg(X[s] + 1, x[s]); const bool g = s && j.ground; x[s].all(g ? nullptr : S.loc(d_), u[s]); x[s].all(g ? nullptr : S.loc(a_), al[s]); x[s].all(g ? nullptr : S.loc(b_), be[s]); x[s].all(g ? nullptr : S.loc(c_), ga[s]); }
    if (prescribed) be[1][0] = j.v * -1.0;      // the jump along b is v
    shear(m, j, x, d_, y); shear(m, j, x, a_, ay); shear(m, j, x, b_, by); shear(m, j, x, c_, gy);
    // make(reference, displacement, a, b) seeds a number, take(...) reads the derivatives with respect to P, d, a, b
    auto go = [&](auto zero, auto make, auto take, auto top) { using T = decltype(zero); V<T> G[4], g[4], SG[4], Sg[4], q, Sj; T SK[6], z[2][2], Sz[2][2], Sr[2][2], Se[2], more[5], Sm[5]; V<D1> h[4], H0[4], Sh[4], hj; D1 w[2][2], Sw[2][2], lin[5], rb[2]; auto J = [&](const V3 (*f)[6], int a) { return f[0][0][a] - f[1][0][a]; };
      for (int i = 0; i < 12; i++) { const int s = i / 6, r = 1 + i / 3 % 2, a = i % 3; G[i / 3][a] = T(X[s][r][a]); g[i / 3][a] = make(X[s][r][a], u[s][r][a], al[s][r][a], be[s][r][a], ga[s][r][a]); } for (int a = 0; a < 3; a++) q[a] = make(0.0, J(u, a), J(al, a), J(be, a), J(ga, a));
      for (int i = 0; i < 4; i++) z[i / 2][i % 2] = make(0.0, y[i / 2][i % 2], ay[i / 2][i % 2], by[i / 2][i % 2], gy[i / 2][i % 2]);
      if constexpr (std::is_same_v<T, D3>) if (kind == 3) { for (int i = 0; i < 12; i++) { const int s = i / 6, r = 1 + i / 3 % 2, a = i % 3; H0[i / 3][a] = D1(X[s][r][a]); h[i / 3][a] = D1(X[s][r][a], u[s][r][a]); } for (int a = 0; a < 3; a++) hj[a] = D1(0.0, J(u, a));
        for (int i = 0; i < 4; i++) w[i / 2][i % 2] = D1(0.0, y[i / 2][i % 2]);
        residual<D1>(H0, h, hj, opt<D1>(th, w), p, k, lin); for (int i = 0; i < 5; i++) more[i] = D3(D2(0.0), D2(lin[i].e)); }
      joint_gradient<T>(G, g, q, opt<T>(th, z), p, held(k, kind == 3), SG, Sg, Sj, Sz, SK, Sr, Se, static_cast<const double *>(nullptr), kind == 3 ? more : nullptr, Sm);
      for (int i = 0; i < 12; i++) take(cX[i / 3][i % 3], cx[i / 3][i % 3], ca[i / 3][i % 3], cb[i / 3][i % 3], cc[i / 3][i % 3], SG[i / 3][i % 3], Sg[i / 3][i % 3]);
      double skip; for (int a = 0; a < 3; a++) take(skip, jx[a], ja[a], jb[a], jc[a], T(0.0), Sj[a]);
      for (int i = 0; i < 4; i++) take(skip, yx[i / 2][i % 2], ya[i / 2][i % 2], yb[i / 2][i % 2], yc[i / 2][i % 2], T(0.0), Sz[i / 2][i % 2]);
      K[4] = top(SK[4]); K[5] = top(SK[5]); for (int i = 0; i < 4; i++) { K[i] = top(SK[i]); sr[i / 2][i % 2] = top(Sr[i / 2][i % 2]); } for (int s = 0; s < 2; s++) se[s] = top(Se[s]);
      if constexpr (std::is_same_v<T, D3>) if (kind == 3) { V3 f; for (int a = 0; a < 3; a++) f[a] = Sm[2 + a].v.e.e; jx = f; if (k.single) { for (int i = 0; i < 4; i++) cx[i] = V3(); return; }      // forces of a and b together on the linear change of the angle and the jump
        const V<D1> lj(f), mx[2] = {lj * k.arm[0], lj * -k.arm[1]}; const auto A = angle<D1>(h, opt<D1>(th, w), p); angle_t<D1>(h, opt<D1>(th, w), p, A, D1(Sm[0].v.e.e), D1(Sm[1].v.e.e), Sh, Sw, mx, rb);
        for (int i = 0; i < 12; i++) { cx[i / 3][i % 3] = Sh[i / 3][i % 3].v; cX[i / 3][i % 3] += Sh[i / 3][i % 3].e; } for (int i = 0; i < 4; i++) yx[i / 2][i % 2] = th ? Sw[i / 2][i % 2].v : 0.0;
        for (int a = 0; a < 2; a++) sr[0][a] += rb[a].e;
        for (int s = 0; s < 2; s++) se[s] += dot(lj, A.m[s]).e * (s ? -1.0 : 1.0); } };
    if (kind == 0) go(D1(), [](double X, double u, double a, double, double) { return D1(X + u, a); }, [](double &cX, double &cx, double &ca, double &, double &, const D1 &G, const D1 &g) { cX = G.e + g.e; cx = g.e; ca = g.v; }, [](const D1 &c) { return c.e; });
    if (kind == 1) go(D2(), [](double X, double u, double a, double b, double) { return D2(D1(X + u, a), D1(b)); },
                      [](double &cX, double &cx, double &ca, double &cb, double &, const D2 &G, const D2 &g) { cX = G.e.e + g.e.e; cx = g.e.e; ca = g.e.v; cb = g.v.e; }, [](const D2 &c) { return c.e.e; });
    if (kind == 2) go(D3(), [](double X, double u, double a, double b, double) { return D3(D2(D1(X, a), D1(b)), D2(u)); },
                      [](double &cX, double &cx, double &ca, double &cb, double &, const D3 &G, const D3 &g) { cX = G.e.e.e + g.e.e.e; cx = g.v.e.e; ca = g.e.e.v; cb = g.e.v.e; }, [](const D3 &c) { return c.e.e.e; });
    if (kind == 3) go(D3(), [](double X, double, double a, double b, double) { return D3(D2(D1(X, a), D1(b)), D2(0.0)); },
                      [](double &cX, double &, double &ca, double &cb, double &, const D3 &G, const D3 &g) { cX = G.e.e.e + g.e.e.e; ca = g.e.e.v; cb = g.e.v.e; }, [](const D3 &c) { return c.e.e.e; });
    if (kind == 4) go(D3(), [](double X, double u, double a, double b, double c) { return D3(D2(D1(X + u, a), D1(b)), D2(c)); },
                      [](double &cX, double &cx, double &ca, double &cb, double &cc, const D3 &G, const D3 &g) { cX = G.e.e.e + g.e.e.e; cx = g.e.e.e; ca = g.e.e.v; cb = g.e.v.e; cc = g.v.e.e; }, [](const D3 &c) { return c.e.e.e; });
    double at[11] = {};                                                 // derivatives with respect to (u, v) of a and of b, to the chart tangents of a and of b, the weight and the arms
    for (int s = 0; s < 2; s++) { const Shell &S = m.sh[j.patch[s]]; const bool gr = s && j.ground; const double sg = s ? -1 : 1, *P = S.P.data(), *d = gr ? nullptr : S.loc(d_), *a = gr ? nullptr : S.loc(a_), *b = gr ? nullptr : S.loc(b_), *c = gr ? nullptr : S.loc(c_); double *gw = S.loc(A.w.data(), 1);
      const V3 qx[3] = {jx * sg, cx[2 * s], cx[2 * s + 1]}, qa[3] = {ja * sg, ca[2 * s], ca[2 * s + 1]}, qb[3] = {jb * sg, cb[2 * s], cb[2 * s + 1]}, qc[3] = {jc * sg, cc[2 * s], cc[2 * s + 1]};
      for (int r = 0; r < 3; r++) at[8] += dot(al[s][r], qa[r]);
      if (S.thick && !gr) for (int i = 0; i < 2; i++) at[8] += ay[s][i] * ya[s][i];
      double *mv = at + 2 * s; moved(3, cX[2 * s].x, 1, 2, X[s]->x, mv); moved(3, qx->x, 0, 3, u[s]->x, mv); moved(3, qa->x, 0, 3, al[s]->x, mv); if (b_ && !gr) moved(3, qb->x, 0, 3, be[s]->x, mv); if (c) moved(3, qc->x, 0, 3, ga[s]->x, mv);
      if (S.thick && !gr) { const std::pair<const double *, const double *> F[4] = {{d_, yx[s]}, {a_, ya[s]}, {b_, yb[s]}, {c_, yc[s]}}; for (auto &f : F) if (f.first) { double z[3][2]; x[s].shear(S.shear(f.first), z); moved(2, f.second, 0, 1, z[0], mv); } }
      x[s].add(cX + 2 * s, S.loc(A.P.data()), 1, 2); if (!gr) x[s].add(qx, S.loc(A.d.data()), 0, 3);
      S.weights(x[s], cX + 2 * s, 1, 2, P, X[s], gw); S.weights(x[s], qx, 0, 3, d, u[s], gw); S.weights(x[s], qa, 0, 3, a, al[s], gw); S.weights(x[s], qb, 0, 3, b, be[s], gw); S.weights(x[s], qc, 0, 3, c, ga[s], gw);
      if (S.thick && !gr) { x[s].add_shear(yx + s, S.shear(A.d.data()), 1);
        auto wy = [&](const double (*c)[2], const double *f, const double (*v)[2]) { const double e[3][2] = {{v[s][0], v[s][1]}}; S.weights(x[s], c + s, S.shear(f), e, gw, 1); }; wy(yx, d_, y); wy(ya, a_, ay); wy(yb, b_, by); wy(yc, c_, gy); }
      if (!j.law[s].empty()) continue;
      double *C = &A.C[36 * j.patch[s]]; for (int i : {0, 7}) C[i] += 0.5 * x[s].w * K[s]; for (int i : {21, 28}) C[i] += 0.5 * x[s].w * K[2 + s]; for (int i : {0, 3}) A.S[4 * j.patch[s] + i] += 0.5 * x[s].w * K[4 + s]; }      // A = (C11 + C22) / 2, D = (C44 + C55) / 2, H = (S11 + S22) / 2
    const double w = x[0].w; A.v += w * at[8]; for (int i = 0; i < 4; i++) { at[i] *= w; at[4 + i] = w * sr[i / 2][i % 2]; } for (int i = 0; i < 2; i++) at[9 + i] = w * se[i]; A.points.insert(A.points.end(), at, at + 11); for (double q : K) A.links.push_back(w * q);
  }, [](auto &, auto &) {}); if (!prescribed) flux_adjoint(m, kind, d_, a_, b_, c_, A, start); }

// ---- the mean force between two states, motion.hpp ----
template <class T> static void numbers(const Model &m, const Joint &j, const JointK &k, const JointPt &p, const Point *x, const double *const d[2], JointIn<T> &I) {
  V3 G[4], g[4]; double y[2][2]; base(m, j, x, G); for (int i = 0; i < 4; i++) I.G[i] = V<T>(G[i]);
  for (int s = 0; s < 2; s++) { const V3 u = field(m, j, x, d[s], g); shear(m, j, x, d[s], y); I.j[s] = V<T>(u); for (int i = 0; i < 4; i++) { I.g[s][i] = V<T>(G[i] + g[i]); I.y[s][i / 2][i % 2] = T(y[i / 2][i % 2]); } }
  for (int s = 0; s < 2; s++) { I.r[s][0] = T(p.r[s][0]); I.r[s][1] = T(p.r[s][1]); I.K[s] = T(k.ad[s]); I.K[2 + s] = T(k.dd[s]); I.K[4 + s] = T(k.is[s]); I.arm[s] = T(k.arm[s]); } }
static void numbers(const Model &m, const Joint &j, const JointK &k, const JointPt &p, const Point *x, const double *const d[2], JointIn<double> &I) {
  base(m, j, x, I.G); for (int s = 0; s < 2; s++) { I.j[s] = field(m, j, x, d[s], I.g[s]); shear(m, j, x, d[s], I.y[s]); for (int i = 0; i < 4; i++) I.g[s][i] += I.G[i]; I.r[s][0] = p.r[s][0]; I.r[s][1] = p.r[s][1]; I.K[s] = k.ad[s]; I.K[2 + s] = k.dd[s]; I.K[4 + s] = k.is[s]; I.arm[s] = k.arm[s]; } }

void joint_mean_fint(const Model &m, const double *d0, const double *d1, double *f) {
  const double *d[2] = {d0, d1};
  m.joints([&](const Joint &j, const JointK &k, const JointPt &p, const Point *x) { JointIn<double> I; numbers(m, j, k, p, x, d, I); V3 c[4], cj; double cy[2][2] = {}; joint_mean<double>(I, p, k, thick(m, j), c, cj, cy); add(m, j, x, c, cj, cy, f); }, [](auto &, auto &) {}); }

void joint_mean_tangent(const Model &m, const double *d0, const double *d1, double *dat) {
  const double *d[2] = {d0, d1};
  matrix(m, dat, nullptr, [&](const Joint &j, const JointK &k, const JointPt &p, const Point *x, double *H, double *) { JointIn<D1> I; numbers<D1>(m, j, k, p, x, d, I); const bool th = thick(m, j); std::fill(H, H + 484, 0.0); const int n = th ? 19 : 15;
    auto at = [](int i) { return i < 3 ? i : i < 15 ? (i - 3) / 6 * 9 + 3 + (i - 3) % 6 : 3 + i; };      // places as in joint_hessian
    for (int i = 0; i < n; i++) { D1 &seed = i < 3 ? I.j[1][i] : i < 15 ? I.g[1][(i - 3) / 3][(i - 3) % 3] : I.y[1][(i - 15) / 2][(i - 15) % 2]; seed.e = 1; V<D1> S[4], Sj; D1 Sy[2][2]; joint_mean<D1>(I, p, k, th, S, Sj, Sy); seed.e = 0;
      for (int l = 0; l < n; l++) { const double h = l < 3 ? Sj[l].e : l < 15 ? S[(l - 3) / 3][(l - 3) % 3].e : Sy[(l - 15) / 2][(l - 15) % 2].e; const int r = at(l), c = at(i); H[22 * r + c] = h; if (l < 3) H[22 * (9 + r) + c] = -h; if (i < 3) H[22 * r + 9 + c] = -h; if (l < 3 && i < 3) H[22 * (9 + r) + 9 + c] = h; } } }, true); }

// The number a . force is differentiated with respect to all its inputs at once
void joint_mean_adjoint(const Model &m, const double *d0, const double *d1, const double *a_, Adj &A, double *first) {
  using T = Gr<62>; const double *d[2] = {d0, d1};
  m.joints([&](const Joint &j, const JointK &k, const JointPt &p, const Point *x) { JointIn<T> I; numbers<T>(m, j, k, p, x, d, I); const bool th = thick(m, j); int n = 0; auto seed = [&](T &t) { t.d[n++] = 1; };
    for (auto &v : I.G) for (T &t : v.x) seed(t); for (auto &g : I.g) for (auto &v : g) for (T &t : v.x) seed(t); for (auto &v : I.j) for (T &t : v.x) seed(t); for (auto &y : I.y) for (auto &v : y) for (T &t : v) seed(t); for (T &t : I.K) seed(t); for (auto &r : I.r) for (T &t : r) seed(t); for (T &t : I.arm) seed(t);
    V<T> S[4], Sj; T Sy[2][2], sum; V3 al[4], ca[4], ja; double ay[2][2], ya[2][2]; const V3 aj = field(m, j, x, a_, al); shear(m, j, x, a_, ay); joint_mean<T>(I, p, k, th, S, Sj, Sy);
    for (int i = 0; i < 12; i++) { const T &s = S[i / 3][i % 3]; sum += s * al[i / 3][i % 3]; ca[i / 3][i % 3] = s.v; } for (int i = 0; i < 3; i++) { sum += Sj[i] * aj[i]; ja[i] = Sj[i].v; } if (th) for (int i = 0; i < 4; i++) sum += Sy[i / 2][i % 2] * ay[i / 2][i % 2]; for (int i = 0; i < 4; i++) ya[i / 2][i % 2] = th ? Sy[i / 2][i % 2].v : 0.0;
    for (int s = 0; s < 2; s++) if (k.own[s] != 0) { sum.d[50 + s] += sum.d[54 + s] * k.own[s] / (k.ad[s] * k.ad[s]); sum.d[54 + s] = 0; }      // there is = -own / A
    const double *D = sum.d; double at[11] = {}; at[8] = sum.v;
    for (int s = 0; s < 2; s++) { const Shell &Q = m.sh[j.patch[s]]; const bool gr = s && j.ground; const double sg = s ? -1 : 1; double *gw = Q.loc(A.w.data(), 1), *mv = at + 2 * s; V3 X[6], cX[2]; x[s].all(Q.P.data(), X); auto vec = [&](int at) { return V3(D[at], D[at + 1], D[at + 2]); };
      for (int a = 0; a < 2; a++) { const int i = 6 * s + 3 * a; cX[a] = vec(i) + vec(12 + i) + vec(24 + i); }
      auto use = [&](const double *f, const V3 *c, bool sum) { if (!f || gr) return; V3 u[6]; x[s].all(Q.loc(f), u); moved(3, c->x, 0, 3, u->x, mv); Q.weights(x[s], c, 0, 3, Q.loc(f), u, gw); if (sum) x[s].add(c, Q.loc(f == d0 ? first : A.d.data()), 0, 3); };
      auto usey = [&](const double *f, const double *c, bool sum) { if (!Q.thick || gr) return; const double q[1][2] = {{c[0], c[1]}}; double z[3][2]; x[s].shear(Q.shear(f), z); moved(2, c, 0, 1, z[0], mv); Q.weights(x[s], q, Q.shear(f), z, gw, 1); if (sum) x[s].add_shear(q, Q.shear(f == d0 ? first : A.d.data()), 1); };
      moved(3, cX->x, 1, 2, X->x, mv); x[s].add(cX, Q.loc(A.P.data()), 1, 2); Q.weights(x[s], cX, 1, 2, Q.P.data(), X, gw);
      for (int i = 0; i < 2; i++) { const V3 c[3] = {vec(36 + 3 * i) * sg, vec(12 + 12 * i + 6 * s), vec(15 + 12 * i + 6 * s)}; use(d[i], c, true); usey(d[i], D + 42 + 4 * i + 2 * s, true); }
      const V3 c[3] = {ja * sg, ca[2 * s], ca[2 * s + 1]}; use(a_, c, false); usey(a_, ya[s], false);
      if (!j.law[s].empty()) continue;
      const double *K = D + 50; double *C = &A.C[36 * j.patch[s]]; for (int i : {0, 7}) C[i] += 0.5 * x[s].w * K[s]; for (int i : {21, 28}) C[i] += 0.5 * x[s].w * K[2 + s]; for (int i : {0, 3}) A.S[4 * j.patch[s] + i] -= 0.5 * x[s].w * K[4 + s] * k.is[s] * k.is[s]; }      // is = 1 / H
    const double w = x[0].w; A.v += w * sum.v; for (int i = 0; i < 4; i++) { at[i] *= w; at[4 + i] = w * D[56 + i]; } for (int i = 0; i < 2; i++) at[9 + i] = w * D[60 + i]; A.points.insert(A.points.end(), at, at + 11);
    for (int i = 0; i < 6; i++) A.links.push_back(w * (i < 4 ? D[50 + i] : -D[50 + i] * k.is[i - 4] * k.is[i - 4])); }, [](auto &, auto &) {}); }

// at the points of a joint: position, jump of the displacements, change of the angle, force and moment per length, energy per length, length
// forces and their derivatives for displacements prescribed at supports
In prescribed(const Model &m) { In f(m.nd, 0.0); joint_fint(m, nullptr, f.data(), true); return f; }
py::tuple prescribed_adjoint(const Model &m, const In &a) { Adj A(m, {}); joint_adjoint(m, 1, nullptr, ptr(a, m.nd, "a"), nullptr, A, true); return A.get(); }

py::tuple joint_state(const Model &m, int jn, const In &d_, double factor) {
  if (jn < 0 || jn >= (int)m.joint.size()) throw std::invalid_argument("joint " + std::to_string(jn) + " of " + std::to_string(m.joint.size()));
  const double *d = ptr(d_, m.nd, "d"); std::vector<In> r(7); const std::vector<double> own = flux_state(m, jn, d); size_t at = 0;
  m.joints([&](const Joint &j, const JointK &k, const JointPt &p, const Point *x) { if (&j != &m.joint[jn]) return; V3 G[4], g[4]; double y[2][2], z[2]; base(m, j, x, G); const V3 X = x[0].at(0, m.sh[j.patch[0]].P.data()); V3 u = field(m, j, x, d, g) - j.v * factor; for (int i = 0; i < 4; i++) g[i] += G[i]; shear(m, j, x, d, y);
    const auto F = angle<double>(G, nullptr, p), f = angle(g, opt<double>(thick(m, j), y), p); u = project(k, u + (f.m[0] - F.m[0]) * k.arm[0] - (f.m[1] - F.m[1]) * k.arm[1]); double kr = 0, L = 1; V3 l;
    if (k.single) l = u * (2 * k.a[0] / (1 / k.ad[0] + 1 / k.ad[1])); else { const auto M = metric(G, p, k); const V3 n[2] = {(k.fixed ? F : f).n[0], (k.fixed ? F : f).n[k.ground ? 0 : 1]}; if (k.a[0] != 0) l = bond(M, k, n, u).l; kr = 2 * k.a[1] / M.xr; L = M.L; }
    const double dc = k.plane ? 0 : f.c - F.c, ds = f.s - F.s, sn = f.s * F.c - f.c * F.s; for (int s = 0; s < 2; s++) z[s] = (y[s][0] * p.r[s][0] + y[s][1] * p.r[s][1]) / L;
    if (k.plane) z[0] = z[1] = 0;
    const V3 plain = l; double more = 0, add = 0; if (!own.empty()) { const double *o = &own[5 * at++]; for (int a = 0; a < 3; a++) l[a] += o[a] / L; more = o[3] / L; add = o[4] / L; }      // with the forces of one side
    for (int a = 0; a < 3; a++) { r[0].push_back(X[a]); r[1].push_back(u[a]); r[3].push_back(l[a]); } r[2].push_back(std::atan2(sn, f.c * F.c + f.s * F.s)); r[4].push_back(kr * sn + more);
    r[5].push_back(add + 0.5 * (dot(plain, u) + kr * (dc * dc + ds * ds + z[0] * z[0] + z[1] * z[1] - 2 * F.c * z[0] * z[1]))); r[6].push_back(x[0].w * L); }, [](auto &, auto &) {});
  py::list l; for (auto &v : r) l.append(out(v)); return py::tuple(l); }
