// Assembly over the elements of the patches and over the joints between them
#pragma once
#include <functional>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <atomic>
#include <climits>
#include <cstring>
#include <exception>
#include <memory>
#include <thread>
#include "dense.hpp"
#include "joint.hpp"
#include "shell.hpp"
#include "spline.hpp"

namespace py = pybind11;
using namespace iga;
using Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using IArr = py::array_t<int, py::array::c_style | py::array::forcecast>;
using In = std::vector<double>;
using D1 = D<double>; using D2 = D<D1>; using D3 = D<D2>;


static constexpr int MAXN = 256;                                       // functions of an element: degrees up to 15
// Ke(i, j) += sum_kl Ra[k][i] H(k, l) Rb[l][j] with blocks of ca x cb numbers (at most 3); H has rows of the length ld. Ke is stored as [j][block][i] for the vector loop
FAST static void add_btHb(int nen, int na, int ca, int nb, int cb, const double *H, int ld, const double *const *Ra, const double *const *Rb, bool sym, double *Ke) {
  const int m = ca * na, c = ca * cb;
  for (int j = 0; j < nen; j++) {
    double HB[18][3]; for (int r = 0; r < m; r++) for (int b = 0; b < cb; b++) { double s = 0; for (int l = 0; l < nb; l++) s += H[r * ld + cb * l + b] * Rb[l][j]; HB[r][b] = s; }
    const int ni = sym ? j + 1 : nen; double *K = Ke + c * nen * j;
    for (int a = 0; a < ca; a++) for (int b = 0; b < cb; b++) { double *q = K + (cb * a + b) * nen; double h[6]; for (int k = 0; k < na; k++) h[k] = HB[ca * k + a][b];
      if (na == 5) { const double *R0 = Ra[0], *R1 = Ra[1], *R2 = Ra[2], *R3 = Ra[3], *R4 = Ra[4]; for (int i = 0; i < ni; i++) q[i] += R0[i] * h[0] + R1[i] * h[1] + R2[i] * h[2] + R3[i] * h[3] + R4[i] * h[4]; }     // in one pass
      else for (int k = 0; k < na; k++) { const double *R = Ra[k], g = h[k]; for (int i = 0; i < ni; i++) q[i] += R[i] * g; } } } }

struct Point {                                                         // a quadrature point: functions and their derivatives 1, _1, _2, _11, _22, _12
  int nen, job = 0, k = 0; const int *id; double t[2] = {0, 0}, w, R[6][MAXN]; double u, v; const double *r[6]; const double *E = nullptr;      // E: extraction matrix of a locally refined element
  V3 at(int k, const double *f) const { V3 s; if (f) for (int i = 0; i < nen; i++) { const double *q = f + 3 * id[i]; s += V3(q[0], q[1], q[2]) * R[k][i]; } return s; }
  void all(const double *f, V3 *g, int k0 = 0, int n = 6) const { if (!f) { std::fill(g, g + n, V3()); return; } double q[MAXN][4], o[6][4]; for (int i = 0; i < nen; i++) { const double *a = f + 3 * id[i]; q[i][0] = a[0]; q[i][1] = a[1]; q[i][2] = a[2]; q[i][3] = 0; }
    const double *S[6]; int lo[6] = {}, hi[6]; for (int k = 0; k < n; k++) { S[k] = R[k0 + k]; hi[k] = nen; } dense::gather(S, lo, hi, n, q, o); for (int k = 0; k < n; k++) g[k] = V3(o[k][0], o[k][1], o[k][2]); }
  void add(const V3 *c, double *f, int k0, int n) const { double q[MAXN][4], o[6][4]; std::fill(&q[0][0], &q[0][0] + 4 * nen, 0.0); const double *S[6]; int lo[6] = {}, hi[6]; for (int k = 0; k < n; k++) { S[k] = R[k0 + k]; hi[k] = nen; for (int a = 0; a < 4; a++) o[k][a] = a < 3 ? w * c[k][a] : 0.0; }
    dense::scatter(S, lo, hi, n, o, q); for (int i = 0; i < nen; i++) for (int a = 0; a < 3; a++) f[3 * id[i] + a] += q[i][a]; }
  // shear strains (two components) and their derivatives _1, _2
  void shear(const double *f, double (*y)[2], int n = 3) const { for (int k = 0; k < n; k++) for (int a = 0; a < 2; a++) { double s = 0; if (f) for (int i = 0; i < nen; i++) s += R[k][i] * f[2 * id[i] + a]; y[k][a] = s; } }
  void add_shear(const double (*c)[2], double *f, int n = 3) const { for (int k = 0; k < n; k++) for (int i = 0; i < nen; i++) for (int a = 0; a < 2; a++) f[2 * id[i] + a] += w * R[k][i] * c[k][a]; }
};

// ---- threads ---- A job is a strip of elements. Strips are wider than a function, so those of one colour share no unknown and need no locks. The division
// depends on the mesh only, never on the number of threads: every sum is made in the same order, and the results are equal to the last bit.
struct List { std::vector<int> start, k; std::vector<double> u, v, w; };  // any points, sorted by elements: those of the element (s, t) are start[s nb + t] to start[s nb + t + 1] - 1; k: their places in the input
struct CurvePt { double w, t[2]; Rule::Pt u, v; }; struct Curve { int patch; struct Group { std::vector<int> id; std::vector<CurvePt> pt; int leaf = -1; }; std::vector<Group> group; };   // points along a curve on a patch, or single points; t: chart tangent
struct Job { int patch, colour, index; const Rule *A, *B; int a0, a1, b0, b1; const List *L = nullptr; const Curve *C = nullptr; bool own = false; };      // own: the job may touch unknowns of others of its colour, so its results are kept apart and added in the order of the jobs
int &threads();                                                        // bind.cpp
inline void make_jobs(std::vector<Job> &J, int patch, const Rule &A, const Rule &B, const List *L = nullptr) {
  const int na = (int)A.span.size(), nb = (int)B.span.size(), n = std::max(na, nb), d = na >= nb ? A.p : B.p, width = na * nb < 32 ? n : std::max(d + 1, (n + 31) / 32);
  for (int s = 0, c = 0; s < n; c++) { int e = std::min(n, s + width); if (n - e < d + 1) e = n;                    // a rest that is too narrow joins the last strip
    J.push_back(na >= nb ? Job{patch, c % 2, (int)J.size(), &A, &B, s, e, 0, nb, L} : Job{patch, c % 2, (int)J.size(), &A, &B, 0, na, s, e, L}); s = e; } }
// Strips leave most threads without work on a small mesh. There a job is a block of few elements, all of one colour, for loops that keep the results of the jobs apart
inline void make_blocks(std::vector<Job> &J, int patch, const Rule &A, const Rule &B, const List *L) {
  const int na = (int)A.span.size(), nb = (int)B.span.size(); if (na * nb < 8 || na * nb > 1600) return make_jobs(J, patch, A, B, L);
  // single elements in the smallest meshes: at a hole one element can have as many points as all others, cut or divided as it is
  const bool one = na * nb <= 256; const int ka = one ? na : std::min(8, (na + 1) / 2), kb = one ? nb : std::min(8, (nb + 1) / 2);
  for (int i = 0; i < ka; i++) for (int j = 0; j < kb; j++) J.push_back(Job{patch, 0, (int)J.size(), &A, &B, na * i / ka, na * (i + 1) / ka, nb * j / kb, nb * (j + 1) / kb, L, nullptr, true}); }
template <class F> void run(const std::vector<Job> &J, F f) {
  py::gil_scoped_release nogil; std::vector<std::exception_ptr> err(J.size());
  for (int colour = 0; colour < 2; colour++) {
    std::vector<const Job *> L; for (auto &j : J) if (j.colour == colour) L.push_back(&j);
    std::atomic<int> next(0); auto work = [&] { for (int k; (k = next++) < (int)L.size();) try { f(*L[k]); } catch (...) { err[L[k]->index] = std::current_exception(); } };
    const int n = std::min(threads(), (int)L.size()); std::vector<std::thread> T; for (int i = 1; i < n; i++) T.emplace_back(work); work(); for (auto &t : T) t.join(); }
  for (auto &e : err) if (e) std::rethrow_exception(e); }              // the first one in the order of the mesh

// f(0) to f(n - 1), in any order: only for parts that share nothing
template <class F> void side_by_side(int n, F f) { std::atomic<int> next(0); auto work = [&] { for (int k; (k = next++) < n;) f(k); }; std::vector<std::thread> T; for (int i = 1; i < std::min(threads(), n); i++) T.emplace_back(work); work(); for (auto &t : T) t.join(); }

// Laminates that vary over the shell: a row of numbers for every quadrature point, in the order of the points
//   21 of [A B; B D] (upper triangle, row by row), 3 of the shear stiffness (11, 12, 22), 3 moments of the density, 6 resultants of the temperature.
// The derivatives with respect to the first 27 come back in the same order; for a temperature those to its six resultants are in the first six places
static constexpr int LAW = 33, DLAW = 27;
inline void unpack(const double *t, Material &M) {
  for (int i = 0; i < 6; i++) for (int k = i; k < 6; k++) M.C[i][k] = M.C[k][i] = *t++;
  M.S[0][0] = t[0]; M.S[0][1] = M.S[1][0] = t[1]; M.S[1][1] = t[2]; for (int i = 0; i < 6; i++) M.heat[i] = t[6 + i]; }

// Local refinement: truncated hierarchical B-splines (python/structiga/hierarchy.py). The elements are the leaves of a quadtree over every element of the coarse mesh.
// On a leaf of the level l every function is a combination of the (p + 1)(q + 1) B-splines of this level, so a leaf needs its functions and one constant matrix, and
// everything that is built from functions at points stays as it is. The weights belong to the truncated functions, which are not negative and have the sum 1.
struct Leaf { int level, a, b, e0; std::vector<int> id; };             // a, b: first B-splines of the level; e0: place of its matrix E [function][B-spline], or -1 if its functions are the B-splines themselves
struct Local {
  std::vector<Knots> U, W; std::vector<Leaf> leaf; In E; std::vector<int> first;                               // knots of the levels; first: leaves of the coarse elements, in their order
  std::vector<Knots> x, y; Knots lx, ly; struct Node { int leaf, child; }; std::vector<Node> node;              // breaks of the levels; lines: all breaks between leaves; nodes: the coarse elements come first
  int nmax = 0;
  int find(double u, double v) const { const int m = (int)x[0].size() - 1, n = (int)y[0].size() - 1; auto in = [](const Knots &k, int n, double t) { return std::min(n - 1, std::max(0, int(std::upper_bound(k.begin(), k.end(), t) - k.begin()) - 1)); };
    int i = in(x[0], m, u), j = in(y[0], n, v), k = i * n + j;
    for (int l = 1; node[k].leaf < 0; l++) { const bool r = u >= x[l][2 * i + 1], s = v >= y[l][2 * j + 1]; i = 2 * i + r; j = 2 * j + s; k = node[k].child + 2 * r + s; }
    return node[k].leaf; } };
// a point in its element: place of the first functions, size of the element
struct Site { int leaf = -1, a = 0, b = 0; Rule::Pt u, v; double hu = 0, hv = 0; };

inline void make_jobs_(std::vector<Job> &J, int patch, const Rule &A, const Rule &B, const List *L) { make_jobs(J, patch, A, B, L); }
struct Shell {
  int p, q, nu, nv; Knots U, W; In w, P; Rule ru, rv; List list; Material mat; int nn, off = 0;      // off: number of the first control point in the model
  std::shared_ptr<const Local> local;                                   // null: a tensor product mesh
  In table;                                                             // empty: the same section everywhere
  bool thick = false; int soff = 0;                                     // with transverse shear; soff: place of its first shear variable in the vectors of the model
  // rules of both directions, also used along the edges, and, if wanted, a list of points for the surface: any points (u, v) with weights
  Shell(int p, int q, Knots U_, Knots V_, In w_, In P_, const std::pair<In, In> &gu, const std::pair<In, In> &gv, const std::vector<In> &pts, std::shared_ptr<const Local> loc = nullptr) : p(p), q(q), nu((int)U_.size() - p - 1), nv((int)V_.size() - q - 1), U(U_), W(V_), w(w_), P(P_), nn(loc ? (int)w_.size() : nu * nv), local(loc) {
    if (p > 15 || q > 15) throw std::invalid_argument("degree above 15");
    if ((int)w.size() != nn || (int)P.size() != 3 * nn) throw std::invalid_argument("numbers of control points, weights and knots do not fit");
    ru = Rule::given(U, p, nu, gu.first, gu.second); rv = Rule::given(W, q, nv, gv.first, gv.second); std::memset(mat.C, 0, sizeof mat.C); std::memset(mat.S, 0, sizeof mat.S);
    if (pts.empty()) return;
    const In &u = pts.at(0), &v = pts.at(1), &g = pts.at(2); const int m = (int)g.size(), nb = (int)rv.span.size(); std::vector<int> a(nu, -1), b(nv, -1), el(m); list.start.assign((local ? local->leaf.size() : ru.span.size() * nb) + 1, 0);
    for (int i = 0; i < (int)ru.span.size(); i++) a[ru.span[i].first + p] = i;
    for (int i = 0; i < nb; i++) b[rv.span[i].first + q] = i;
    for (int k = 0; k < m; k++) { el[k] = local ? local->find(u[k], v[k]) : a[find_span(U, p, nu, u[k])] * nb + b[find_span(W, q, nv, v[k])]; list.start[el[k] + 1]++; }
    for (size_t k = 1; k < list.start.size(); k++) list.start[k] += list.start[k - 1];
    std::vector<int> at(list.start.begin(), list.start.end() - 1); list.k.resize(m); list.u.resize(m); list.v.resize(m); list.w.resize(m);
    for (int k = 0; k < m; k++) { const int i = at[el[k]]++; list.k[i] = k; list.u[i] = u[k]; list.v[i] = v[k]; list.w[i] = g[k]; } }
  void material(const In &C, const In &S, const In &m) { std::copy(C.begin(), C.end(), &mat.C[0][0]); thick = !S.empty(); if (thick) std::copy(S.begin(), S.end(), &mat.S[0][0]); mat.vec = !m.empty(); if (mat.vec) mat.m = V3(m[0], m[1], m[2]); }
  const Material &law(const Point &x) const { if (table.empty()) return mat; static thread_local Material M; M.vec = mat.vec; M.m = mat.m; unpack(&table[LAW * x.k], M); return M; }
  // moments of the density: I itself, or its product with those of the table
  const double *moments(const Point &x, const double *I) const { if (table.empty()) return I; static thread_local double J[3]; for (int i = 0; i < 3; i++) J[i] = I[i] * table[LAW * x.k + 24 + i]; return J; }
  int points() const { return list.start.empty() ? ru.total * rv.total : (int)list.u.size(); }
  template <class T> T *loc(T *f, int k = 3) const { return f ? f + k * off : nullptr; }                       // the part of this patch in a vector of the model
  template <class T> T *shear(T *f) const { return f && thick ? f + soff : nullptr; }                          // its shear variables

  void ids(int a, int b, std::vector<int> &id) const { id.resize((p + 1) * (q + 1)); for (int i = 0, k = 0; i <= p; i++) for (int j = 0; j <= q; j++) id[k++] = (a + i) * nv + b + j; }
  // the element of a point. el: its number (i, j) between the lines of the mesh, for points on a line, or null
  Site site(double u, double v, const int *el) const {
    Site s; const Knots *A = &U, *B = &W; int i, j;
    if (local) { const Local &L = *local; for (int c = 0; el && c < 2; c++) if (el[c] < 0 || el[c] + 1 >= (int)(c ? L.ly : L.lx).size()) throw std::invalid_argument("element " + std::to_string(el[c]) + " of " + std::to_string((c ? L.ly : L.lx).size() - 1));
      s.leaf = el ? L.find(0.5 * (L.lx[el[0]] + L.lx[el[0] + 1]), 0.5 * (L.ly[el[1]] + L.ly[el[1] + 1])) : L.find(u, v); const Leaf &f = L.leaf[s.leaf]; A = &L.U[f.level]; B = &L.W[f.level]; s.a = f.a; s.b = f.b; i = f.a + p; j = f.b + q; }
    else { auto at = [&](const Rule &R, int k) { if (k < 0 || k >= (int)R.span.size()) throw std::invalid_argument("element " + std::to_string(k) + " of " + std::to_string(R.span.size())); return R.span[k].first + R.p; };
      i = el ? at(ru, el[0]) : find_span(U, p, nu, u); j = el ? at(rv, el[1]) : find_span(W, q, nv, v); s.a = i - p; s.b = j - q; }
    s.u.u = u; s.v.u = v; s.u.w = s.v.w = 1; basis(*A, p, i, u, s.u.N); basis(*B, q, j, v, s.v.N); s.hu = (*A)[i + 1] - (*A)[i]; s.hv = (*B)[j + 1] - (*B)[j]; return s; }
  void ids(const Site &s, std::vector<int> &id) const { if (local) id = local->leaf[s.leaf].id; else ids(s.a, s.b, id); }
  const double *extraction(int leaf) const { return leaf < 0 || local->leaf[leaf].e0 < 0 ? nullptr : &local->E[local->leaf[leaf].e0]; }
  // point(Point), then element(ids) after the points of an element
  template <class F, class G> void loop(const Job &J, F point, G element) const {
    Point q0; q0.nen = (p + 1) * (q + 1); q0.job = J.index; std::vector<int> id(q0.nen); q0.id = id.data(); for (int k = 0; k < 6; k++) q0.r[k] = q0.R[k];
    if (J.C) { for (auto &g : J.C->group) { id = g.id; q0.id = id.data(); q0.nen = (int)id.size(); q0.E = extraction(g.leaf); for (auto &p : g.pt) { basis2(p.u, p.v, q0); q0.w = p.w; q0.t[0] = p.t[0]; q0.t[1] = p.t[1]; point(q0); q0.k++; } element(id); } return; }
    if (local) { const Local &L = *local; int now = -1; auto to = [&](int l) { if (now >= 0) element(id); now = l; if (l < 0) return; id = L.leaf[l].id; q0.id = id.data(); q0.nen = (int)id.size(); q0.E = extraction(l); };
      const int nb = (int)J.B->span.size();
      for (int s = J.a0; s < J.a1; s++) for (int t = J.b0; t < J.b1; t++) {
        if (J.L) { for (int l = L.first[s * nb + t]; l < L.first[s * nb + t + 1]; l++) { if (J.L->start[l] == J.L->start[l + 1]) continue;
            to(l); const Leaf &f = L.leaf[l]; const Knots &A = L.U[f.level], &B = L.W[f.level];
            for (int k = J.L->start[l]; k < J.L->start[l + 1]; k++) { Rule::Pt x, y; x.u = J.L->u[k]; y.u = J.L->v[k]; x.w = J.L->w[k]; y.w = 1; basis(A, p, f.a + p, x.u, x.N); basis(B, q, f.b + q, y.u, y.N); basis2(x, y, q0); q0.k = J.L->k[k]; point(q0); } } }
        else for (auto &x : J.A->span[s].pt) for (auto &y : J.B->span[t].pt) { Site z = site(x.u, y.u, nullptr); if (z.leaf != now) to(z.leaf); z.u.w = x.w; z.v.w = y.w; basis2(z.u, z.v, q0); point(q0); } }      // lines and single points
      to(-1); return; }
    for (int s = J.a0; s < J.a1; s++) for (int t = J.b0; t < J.b1; t++) { const auto &a = J.A->span[s], &b = J.B->span[t]; ids(a.first, b.first, id);
      if (J.L) { const int e = s * (int)J.B->span.size() + t; if (J.L->start[e] == J.L->start[e + 1]) continue;              // an element outside a trimmed patch
        for (int k = J.L->start[e]; k < J.L->start[e + 1]; k++) { Rule::Pt x, y; x.u = J.L->u[k]; y.u = J.L->v[k]; x.w = J.L->w[k]; y.w = 1; basis(U, p, a.first + p, x.u, x.N); basis(W, q, b.first + q, y.u, y.N); basis2(x, y, q0); q0.k = J.L->k[k]; point(q0); } }
      else { if (a.pt.empty() || b.pt.empty()) continue; int i = 0; for (auto &x : a.pt) { int j = 0; for (auto &y : b.pt) { basis2(x, y, q0); q0.k = (a.at + i) * J.B->total + b.at + j++; point(q0); } i++; } }
      element(id); } }
  void basis2(const Rule::Pt &x, const Rule::Pt &y, Point &o) const {
    static const int ku[6] = {0, 1, 0, 2, 0, 1}, kv[6] = {0, 0, 1, 0, 2, 1}; double S[6] = {0, 0, 0, 0, 0, 0}; const int n = o.nen; o.w = x.w * y.w; o.u = x.u; o.v = y.u;
    if (!o.E) { for (int k = 0; k < 6; k++) for (int i = 0, c = 0; i <= p; i++) for (int j = 0; j <= q; j++, c++) S[k] += o.R[k][c] = x.N[ku[k]][i] * y.N[kv[k]][j] * w[o.id[c]]; }
    else { const int m = (p + 1) * (q + 1); double B[MAXN][6]; for (int i = 0, c = 0; i <= p; i++) for (int j = 0; j <= q; j++, c++) for (int k = 0; k < 6; k++) B[c][k] = x.N[ku[k]][i] * y.N[kv[k]][j];
      for (int f = 0; f < n; f++) { double r[6] = {0, 0, 0, 0, 0, 0}; const double *e = o.E + m * f, g = w[o.id[f]]; for (int c = 0; c < m; c++) if (e[c] != 0) for (int k = 0; k < 6; k++) r[k] += e[c] * B[c][k]; for (int k = 0; k < 6; k++) S[k] += o.R[k][f] = r[k] * g; } }
    const double g = 1 / S[0]; auto *R = o.R;
    for (int c = 0; c < n; c++) { R[0][c] *= g; R[1][c] = (R[1][c] - R[0][c] * S[1]) * g; R[2][c] = (R[2][c] - R[0][c] * S[2]) * g; R[3][c] = (R[3][c] - 2 * R[1][c] * S[1] - R[0][c] * S[3]) * g;
      R[4][c] = (R[4][c] - 2 * R[2][c] * S[2] - R[0][c] * S[4]) * g; R[5][c] = (R[5][c] - R[1][c] * S[2] - R[2][c] * S[1] - R[0][c] * S[5]) * g; } }

  // derivatives of f_i R_i with respect to the weights: d R_i / d w_i-direction = R_i (r_i - r), r_i = w'_i / w_i, r = sum R_i r_i
  void dbasis(const Point &x, const double *dw, double dR[6][MAXN]) const {
    double r[6] = {0, 0, 0, 0, 0, 0}; for (int k = 0; k < 6; k++) for (int i = 0; i < x.nen; i++) r[k] += x.R[k][i] * dw[x.id[i]] / w[x.id[i]];
    for (int i = 0; i < x.nen; i++) { double t[6]; prod(x, i, r, t); const double a = dw[x.id[i]] / w[x.id[i]]; for (int k = 0; k < 6; k++) dR[k][i] = x.R[k][i] * a - t[k]; } }
  static void prod(const Point &x, int i, const double f[6], double t[6]) {   // derivatives of R_i f
    const auto &R = x.R; t[0] = R[0][i] * f[0]; t[1] = R[1][i] * f[0] + R[0][i] * f[1]; t[2] = R[2][i] * f[0] + R[0][i] * f[2]; t[3] = R[3][i] * f[0] + 2 * R[1][i] * f[1] + R[0][i] * f[3];
    t[4] = R[4][i] * f[0] + 2 * R[2][i] * f[2] + R[0][i] * f[4]; t[5] = R[5][i] * f[0] + R[1][i] * f[2] + R[2][i] * f[1] + R[0][i] * f[5]; }
  // gradient with respect to the weights of sum_k c[k] . f_k for the field f with the point values v
  void weights(const Point &x, const V3 *c, int k0, int n, const double *f, const V3 v[6], double *gw) const { weights(x, 3, c->x, k0, n, f, v->x, 6, gw); }
  void weights(const Point &x, const double (*c)[2], const double *f, const double (*v)[2], double *gw, int n = 3) const { weights(x, 2, *c, 0, n, f, *v, 3, gw); }
  void weights(const Point &x, int nc, const double *c, int k0, int n, const double *f, const double *v, int nv, double *gw) const {      // nc components; v has nv of the six derivatives
    if (!f) return;
    // the first nc columns multiply the values of the field, the last one is what does not depend on the function: derivatives of R f for the point values v
    static const int terms[6][4][2] = {{{0, 0}}, {{1, 0}, {0, 1}}, {{2, 0}, {0, 2}}, {{3, 0}, {1, 1}, {0, 3}}, {{4, 0}, {2, 2}, {0, 4}}, {{5, 0}, {1, 2}, {2, 1}, {0, 5}}}, many[6] = {1, 2, 2, 3, 3, 4}; double q[6][4] = {}, u[MAXN][4]; std::fill(&u[0][0], &u[0][0] + 4 * x.nen, 0.0);
    for (int k = k0; k < k0 + n; k++) for (int a = 0; a < nc; a++) { const double g = c[nc * (k - k0) + a]; q[k][a] = g; for (int t = 0; t < many[k]; t++) { const int *to = terms[k][t]; if (to[1] < nv) q[to[0]][3] -= g * (k > 2 && k < 5 && t == 1 ? 2.0 : 1.0) * v[nc * to[1] + a]; } }
    const double *S[6]; int lo[6] = {}, hi[6]; for (int k = 0; k < 6; k++) { S[k] = x.R[k]; hi[k] = k < k0 + n ? x.nen : 0; } dense::scatter(S, lo, hi, 6, q, u);
    for (int i = 0; i < x.nen; i++) { const double *fi = f + nc * x.id[i]; double s = u[i][3]; for (int a = 0; a < nc; a++) s += u[i][a] * fi[a]; gw[x.id[i]] += x.w * s / w[x.id[i]]; } }
  // change of the derivatives k0 .. of a field with nc components when its values change by df (may be null) and the functions by dR
  void change(const Point &x, const double dR[6][MAXN], int nc, const double *f, const double *df, int k0, int n, double *r) const {
    for (int k = 0; k < n; k++) for (int a = 0; a < nc; a++) { double s = 0; for (int i = 0; i < x.nen; i++) { const int m = nc * x.id[i] + a; if (df) s += x.R[k0 + k][i] * df[m]; if (f) s += dR[k0 + k][i] * f[m]; } r[nc * k + a] = s; } }
  int lo(int i, int d) const { return std::max(0, i - d); }
  int cnt(int i, int d, int n) const { return std::min(n - 1, i + d) - lo(i, d) + 1; }
};

// ---- joints ---- two sides with their points; consecutive points in the same pair of elements form a group
// ground: side b is the reference surface of side a, which does not move: a support. single: the points are single points and not a curve. Q: projector on the directions that are coupled;
// arm: lengths of the rigid arms along the directors; soft: 1 if the side may give way along its normal, 0 if shells behind it carry forces of that direction in their planes (joints.py, _soft); v: displacement prescribed at a support
struct Joint { int patch[2]; bool ground, single, plane = false; double Q[3][3], arm[2], soft[2] = {1, 1}; V3 v; struct Pt { JointPt g; double w; Rule::Pt u[2], v[2]; int k = 0, a[2], b[2]; }; struct Group { std::vector<int> id[2]; std::vector<Pt> pt; int leaf[2] = {-1, -1}, ea = 0, eb = 0; std::vector<int> ext; }; std::vector<Group> group; double a[2]; In law[2]; double more = 1, stiff = 0; int flux = -1; In side, back, per, table[2]; double smooth = 0, kz = 0; int other = 0; bool ext = false; };      // stiff: JointK::own if the side does not give way along its normal. flux: side whose forces and moments act on the opening (flux.hpp), or -1: penalty alone; side: outer normal of its edge at every point, +-1 times (r1, -r0). back: the same of the other side. ext: the forces come from the polynomials of the element (ea, eb) with the functions ext. per: two factors of the penalty at every point, for the forces in the surface with the moments, and for the shear force. smooth, kz, other: see FluxLaw
// law: mean stiffnesses A, D, H of a side at every point, if its section varies; table: then its rows (see LAW) and their derivatives along u and v

// Sparsity by control points, with sorted columns. A row of a displacement or of a shear variable of a control point has first the displacements of all neighbours
// (three each), then the shear variables (two each) of the neighbours in patches with transverse shear.
struct Layout {
  std::vector<long long> base, sbase; std::vector<int> ptr, col, sh; std::vector<std::vector<int>> table;   // base, sbase: first entry of the rows of displacements and shear variables; sh: neighbours with shear before this one;
  long long nnz = 0;                                                    // table: for control points near a joint, places of the columns of their own patch
  int count(int I) const { return ptr[I + 1] - ptr[I]; }
  int row(int I) const { return 3 * count(I) + 2 * sh[ptr[I + 1] + I]; }                                    // length; sh has one entry more per control point, the total
  int before(int I, int k) const { return sh[ptr[I] + I + k]; }
  int find(int I, int J) const { return int(std::lower_bound(col.begin() + ptr[I], col.begin() + ptr[I + 1], J) - (col.begin() + ptr[I])); } };

// Four points of an element side by side for a program (program.hpp): copies of the functions, and the numbers N of each point. use(points, count, numbers) is called for each four, and for the rest at the end of an element
template <class N> struct Four { Point x[4]; N s[4]; int n = 0; Four() { for (auto &y : x) for (int k = 0; k < 6; k++) y.r[k] = y.R[k]; } static Four &room() { static thread_local std::unique_ptr<Four> f; if (!f) f.reset(new Four); f->n = 0; return *f; }
  N &take(const Point &p) { Point &q = x[n]; q.nen = p.nen; q.job = p.job; q.k = p.k; q.id = p.id; q.t[0] = p.t[0]; q.t[1] = p.t[1]; q.w = p.w; q.u = p.u; q.v = p.v; q.E = p.E; for (int k = 0; k < 6; k++) std::copy(p.R[k], p.R[k] + p.nen, q.R[k]); return s[n++]; }
  void numbers(const double **b) const { for (int l = 0; l < 4; l++) b[l] = reinterpret_cast<const double *>(&s[std::min(l, n - 1)]); } };
// fill of Model::assemble in steps: matrix = start(shell) once for a strip of elements, read(shell, point, numbers), and matrix(numbers of four points, H, dH), which gives the matrices of the four points, one after the other
template <class N, class R, class M> struct ByFour { using Numbers = N; R read; M start; }; template <class N, class R, class M> ByFour<N, R, M> by_four(R r, M m) { return {r, m}; } template <class T> struct IsByFour : std::false_type {}; template <class N, class R, class M> struct IsByFour<ByFour<N, R, M>> : std::true_type {};

struct Model {
  std::vector<Shell> sh; std::vector<Joint> joint; std::vector<Curve> curves; bool keep = false; int nn = 0, nd = 0; bool thick = false;      // nd: unknowns, 3 nn displacements and then the shear variables
  mutable Layout lay; mutable bool ready = false; mutable std::shared_ptr<const struct Kept> kept;      // kept: functions at the points of the joints, see flux.cpp
  int add(int p, int q, Knots U, Knots V, In w, In P, const std::pair<In, In> &gu, const std::pair<In, In> &gv, const std::vector<In> &pts) { sh.emplace_back(p, q, U, V, w, P, gu, gv, pts); sh.back().off = nn; nn += sh.back().nn; number(); return (int)sh.size() - 1; }
  // a locally refined patch: knots of all levels, lines, and of every leaf (level, element i, j of the level, first functions a, b), functions and matrices one after the other
  int add_local(int p, int q, const std::vector<Knots> &U, const std::vector<Knots> &V, const Knots &lx, const Knots &ly, const IArr &leaf, const IArr &count_, const IArr &ids_, const IArr &plain_, const Arr &E_, In w, In P, const std::pair<In, In> &gu, const std::pair<In, In> &gv, const std::vector<In> &pts);      // joint.cpp
  void material(int i, const In &C, const In &S, const In &m) { sh.at(i).material(C, S, m); number(); }
  // the same model with other control points: joints, supports and curves keep their places (u, v)
  Model moved(const In &dP) const { Model m = *this; m.kept.reset(); if ((int)dP.size() != 3 * nn) throw std::invalid_argument("moved: " + std::to_string(dP.size()) + " values, expected " + std::to_string(3 * nn)); for (auto &s : m.sh) for (int i = 0; i < 3 * s.nn; i++) s.P[i] += dP[3 * s.off + i]; return m; }
  void table(int i, const In &t) { Shell &s = sh.at(i); if ((int)t.size() != LAW * s.points()) throw std::invalid_argument("table of the section with " + std::to_string(t.size()) + " numbers for " + std::to_string(s.points()) + " points"); s.table = t; }
  double warm = 0;                                                     // factor of the temperature in the forces of the joints that are given back
  bool penalty_only = false;                                           // matrices without the joints that use the forces of a side
  void joint_flux(int j, int side, const In &n, const In &back, double smooth, double kz, int other, const In &per, const IArr &ext);                                   // flux.cpp
  void joint_table(int j, int side, const In &t) { Joint &J = joint.at(j); size_t n = 0; for (auto &g : J.group) n += g.pt.size(); if (t.size() != 3 * LAW * n) throw std::invalid_argument("joint: table of a section of the wrong size"); J.table[side] = t; }
  void joint_law(int j, int side, const In &t) { Joint &J = joint.at(j); size_t n = 0; for (auto &g : J.group) n += g.pt.size(); if (t.size() != 3 * n) throw std::invalid_argument("joint: stiffnesses for " + std::to_string(t.size() / 3) + " of " + std::to_string(n) + " points"); J.law[side] = t; }
  void heat(int i, const In &n) { for (int k = 0; k < 6; k++) sh.at(i).mat.heat[k] = n.at(k); }
  void number() { nd = 3 * nn; thick = false; for (auto &s : sh) { s.soff = nd; if (s.thick) { nd += 2 * s.nn; thick = true; } } ready = false; kept.reset(); }
  // el: elements (i, j) of the points, or empty: found from (u, v). They matter on knot lines
  void join(int a, int b, const Arr &uva, const Arr &uvb, const Arr &ra, const Arr &rb, const In &w, double ad, double ar, const IArr &ela, const IArr &elb, const In &arm, const In &Q, bool ground, bool single, const In &v, bool plane, const Arr &grow);      // joint.cpp; grow: factors of the sizes of the elements, (n, 2) or empty
  int curve(int patch, const Arr &uv, const Arr &r, const In &w, const IArr &el);
  JointK factors(const Joint &j) const { JointK k; for (int i = 0; i < 2; i++) { const Shell &S = sh[j.patch[i]]; const auto &C = S.mat.C;
      static const double f[] = {1, 0.1, 0.1, 10, 1000}; k.f[i] = j.soft[i] ? f[std::min(4, std::min(S.p, S.q))] : 1e300; k.is[i] = S.thick && j.soft[i] ? 2 / (S.mat.S[0][0] + S.mat.S[1][1]) : 0; k.ground = j.ground; k.fixed = dot(j.v, j.v) > 0;      // f: measured, see doc/source/structures.md
      k.a[i] = j.a[i]; k.ad[i] = 0.5 * (C[0][0] + C[1][1]); k.dd[i] = 0.5 * (C[3][3] + C[4][4]); k.arm[i] = j.arm[i]; } k.single = j.single; k.plane = j.plane; std::copy(&j.Q[0][0], &j.Q[0][0] + 9, &k.Q[0][0]);
    if (j.flux >= 0 && penalty_only) k.a[1] = 0;                         // a support, see matrix()
    else if (j.flux >= 0) { const int s = j.flux, o = 1 - s; const Shell &S = sh[j.patch[s]]; const double p = std::max(S.p, S.q), t = (p + 1) * (p + 1); double c = 0; for (int n = 1; n <= p; n++) c += (2 * n + 1.0) * n * n * (n + 1) * (n + 1);
      // the penalty that makes the sum positive, twice the largest quotient of the squares of a polynomial, or of its slope, at the end of an element and of its mean over the element. That is enough for joints at all four sides of an element, as the forces
      // depend on slopes, of the degree p - 1 across the side: 2 p (p + 1) < 2 (p + 1)^2. More makes coarse meshes too stiff and rounding larger
      if (k.a[1] != 0) k.a[1] = t * j.more; k.dd[o] = 1e300; if (j.ground) return k;      // the moment of a support acts on its rotation; its displacements keep their penalty
      if (k.a[0] != 0) k.a[0] = t * j.more; k.f[s] = j.soft[s] ? c / t : 1e300; k.is[0] = k.is[1] = 0; k.own[s] = j.soft[s] ? 1 : j.stiff; k.is[s] = -k.own[s] / k.ad[s]; k.ad[o] = 1e300; k.f[o] = 1; }
    return k; }
  std::vector<Job> surface(bool blocks = false) const { std::vector<Job> J; for (int i = 0; i < (int)sh.size(); i++) (blocks ? make_blocks : make_jobs_)(J, i, sh[i].ru, sh[i].rv, sh[i].list.start.empty() ? nullptr : &sh[i].list); return J; }
  // the factors at a point, where they vary along the joint; k0: factors()
  void law_at(const Joint &j, const JointK &k0, const Joint::Pt &p, JointK &k) const {
    if (!j.per.empty()) { const double *q = &j.per[2 * p.k]; k.a[1] = k0.a[1] * q[0]; if (!j.ground) { k.a[0] = k0.a[0] * q[0]; k.f[j.flux] = k0.f[j.flux] * (q[1] / q[0]); } }
    for (int s = 0; s < 2; s++) if (!j.law[s].empty() && (j.flux < 0 || j.flux == s || j.ground)) { const double *t = &j.law[s][3 * p.k]; k.ad[s] = t[0]; if (!(s && j.ground && j.flux >= 0)) k.dd[s] = t[1]; if (k0.own[s] != 0) k.is[s] = -k0.own[s] / t[0]; else if (k0.is[s] != 0) k.is[s] = 1 / t[2]; } }
  // point(joint, group, point data, functions of the sides), then group(joint, group)
  template <class F> void joint_group(const Joint &j, JointK &k, const Joint::Group &g, Point *x, F point) const {
    for (int s = 0; s < 2; s++) { x[s].nen = (int)g.id[s].size(); x[s].id = g.id[s].data(); x[s].E = sh[j.patch[s]].extraction(g.leaf[s]); }
    const JointK k0 = k; for (auto &p : g.pt) { for (int s = 0; s < 2; s++) { sh[j.patch[s]].basis2(p.u[s], p.v[s], x[s]); x[s].w = p.w; } law_at(j, k0, p, k); point(j, k, p.g, x); } k = k0; }
  template <class F, class G> void joints(F point, G end) const {
    Point x[2]; for (auto &y : x) for (int k = 0; k < 6; k++) y.r[k] = y.R[k];
    for (auto &j : joint) { JointK k = factors(j); for (auto &g : j.group) { joint_group(j, k, g, x, [&](const Joint &j, const JointK &k, const JointPt &p, const Point *x) { point(j, k, p, x); }); end(j, g); } } }

  const Layout &layout() const {
    if (ready) return lay;
    Layout L; std::vector<std::vector<int>> extra(joint.empty() ? 0 : nn);
    for (auto &j : joint) for (auto &g : j.group) for (int a = 0; a < 2; a++) for (int i : g.id[a]) { auto &e = extra[sh[j.patch[a]].off + i]; for (int k : g.id[1 - a]) e.push_back(sh[j.patch[1 - a]].off + k); if (j.flux >= 0) for (int k : g.ext) { const int f = sh[j.patch[j.flux]].off + k; e.push_back(f); extra[f].push_back(sh[j.patch[a]].off + i); } }
    L.ptr.assign(1, 0); L.table.resize(extra.size()); std::vector<char> has(nn, 0); for (auto &s : sh) std::fill(has.begin() + s.off, has.begin() + s.off + s.nn, s.thick);
    for (auto &s : sh) { std::vector<std::vector<int>> of; if (s.local) { of.resize(s.nn); for (int l = 0; l < (int)s.local->leaf.size(); l++) for (int i : s.local->leaf[l].id) of[i].push_back(l); }
     for (int K = 0; K < s.nn; K++) { const int I = s.off + K, i = K / s.nv, k = K % s.nv; const size_t first = L.col.size();
      if (s.local) { std::vector<int> c; for (int l : of[K]) c.insert(c.end(), s.local->leaf[l].id.begin(), s.local->leaf[l].id.end()); std::sort(c.begin(), c.end()); c.erase(std::unique(c.begin(), c.end()), c.end()); for (int j : c) L.col.push_back(s.off + j); }
      else for (int r = s.lo(i, s.p); r <= std::min(s.nu - 1, i + s.p); r++) for (int t = s.lo(k, s.q); t <= std::min(s.nv - 1, k + s.q); t++) L.col.push_back(s.off + r * s.nv + t);
      if (!extra.empty() && !extra[I].empty()) { std::vector<int> own(L.col.begin() + first, L.col.end()), all = own; all.insert(all.end(), extra[I].begin(), extra[I].end()); std::sort(all.begin(), all.end()); all.erase(std::unique(all.begin(), all.end()), all.end());
        L.col.resize(first); L.col.insert(L.col.end(), all.begin(), all.end()); for (int c : own) L.table[I].push_back(int(std::lower_bound(all.begin(), all.end(), c) - all.begin())); }
      int m = 0; for (size_t c = first; c < L.col.size(); c++) { L.sh.push_back(m); m += has[L.col[c]]; } L.sh.push_back(m); L.ptr.push_back((int)L.col.size()); } }
    for (int I = 0; I < nn; I++) { L.base.push_back(L.nnz); L.nnz += 3LL * L.row(I); }
    for (int I = 0; I < nn; I++) { L.sbase.push_back(L.nnz); if (has[I]) L.nnz += 2LL * L.row(I); }
    if (L.nnz > INT_MAX) throw std::invalid_argument("matrix with more than 2^31 entries: too large for 32-bit indices");
    lay = std::move(L); ready = true; return lay; }
  // element matrices of the displacements (Ke, 3 x 3), and with ny also of the displacements with the shear variables (Ks, 3 x 2) and of these (Ky, 2 x 2)
  // Kt: the block of the rows of the shear variables with the displacements (2 x 3), if the matrix is not symmetric
  void scatter(const Shell &s, const std::vector<int> &id, const double *Ke, const double *Ks, const double *Ky, bool sym, double *data, const double *Kt = nullptr) const {
    const int n = (int)id.size();
    for (int i = 0; i < n; i++) { const int I = id[i], iu = I / s.nv, iv = I % s.nv, cv = s.cnt(iv, s.q, s.nv), G = s.off + I, row = lay.row(G); double *d = data + lay.base[G]; const int *t = lay.table.empty() || lay.table[G].empty() ? nullptr : lay.table[G].data();
      const int *at = lay.col.data() + lay.ptr[G]; int c = 0;                                                     // for locally refined patches: the functions of an element are sorted, as the columns
      for (int j = 0; j < n; j++) { const int J = id[j]; int k; if (s.local) { while (at[c] != s.off + J) c++; k = c; } else { k = (J / s.nv - s.lo(iu, s.p)) * cv + J % s.nv - s.lo(iv, s.q); k = t ? t[k] : k; } const int pos = 3 * k; const bool up = !sym || i <= j; const double *K = up ? Ke + 9 * n * j + i : Ke + 9 * n * i + j;
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) d[a * row + pos + b] += K[(up ? 3 * a + b : 3 * b + a) * n];
        if (!Ks) continue;
        const int q = 3 * lay.count(G) + 2 * lay.before(G, k); double *e = data + lay.sbase[G]; const double *A = Ks + 6 * n * j + i, *B = Ks + 6 * n * i + j; K = up ? Ky + 4 * n * j + i : Ky + 4 * n * i + j;
        for (int a = 0; a < 3; a++) for (int b = 0; b < 2; b++) { d[a * row + q + b] += A[(2 * a + b) * n]; e[b * row + pos + a] += Kt ? Kt[(6 * n * j + i) + (3 * b + a) * n] : B[(2 * a + b) * n]; }
        for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) e[a * row + q + b] += K[(up ? 2 * a + b : 2 * b + a) * n]; } } }
  py::tuple csr(py::array_t<double> data) const {
    py::array_t<int> ind(lay.nnz), ptr(nd + 1); { int *I = ind.mutable_data(), *t = ptr.mutable_data(); std::vector<int> sc(nn, -1); py::gil_scoped_release nogil;
    for (auto &s : sh) if (s.thick) for (int i = 0; i < s.nn; i++) sc[s.off + i] = s.soff + 2 * i;
    const int part = 512, parts = (nn + part - 1) / part; t[nd] = (int)lay.nnz;
    side_by_side(parts, [&](int q) { for (int i = q * part; i < std::min(nn, (q + 1) * part); i++) for (int shear = 0; shear < (sc[i] < 0 ? 1 : 2); shear++) for (int a = 0; a < (shear ? 2 : 3); a++) { long long k = (shear ? lay.sbase[i] : lay.base[i]) + (long long)a * lay.row(i); t[shear ? sc[i] + a : 3 * i + a] = (int)k;
      for (int c = lay.ptr[i]; c < lay.ptr[i + 1]; c++) for (int b = 0; b < 3; b++) I[k++] = 3 * lay.col[c] + b;
      for (int c = lay.ptr[i]; c < lay.ptr[i + 1]; c++) if (sc[lay.col[c]] >= 0) for (int b = 0; b < 2; b++) I[k++] = sc[lay.col[c]] + b; } }); }
    return py::make_tuple(data, ind, ptr); }
  py::array_t<double> zeros() const { layout(); py::array_t<double> d(lay.nnz); double *p = d.mutable_data(); py::gil_scoped_release nogil; const long long part = 1 << 18, n = (lay.nnz + part - 1) / part; side_by_side((int)n, [&](int k) { std::fill(p + k * part, p + std::min(lay.nnz, (k + 1) * part), 0.0); }); return d; }

  // data += matrices of the elements. fill(shell, x, H, dH) gives the matrix for the derivatives k0 .. k0 + nb - 1 of the displacements and, in patches with
  // shear, the first ny of 1, _1, _2 of the shear variables: N x N, N = 3 nb + 2 ny. With dw the element matrix is R' dH R + dR' H R + R' H dR, otherwise R' H R
  template <class F> void assemble(const std::vector<Job> &J, double *dat, int nb, int k0, int ny, bool sym, F fill, const double *dw_ = nullptr) const {
    struct Piece { std::vector<int> id; std::vector<double> e, s, y, t; }; std::vector<std::vector<Piece>> apart(J.size()); const bool keep = threads() > 1;      // one thread makes the same sums in the same order at once
    run(J, [&](const Job &job) { const Shell &s = sh[job.patch]; const double *dw = s.loc(dw_, 1); const int big = s.local ? s.local->nmax : (s.p + 1) * (s.q + 1), m = s.thick ? ny : 0, N = 3 * nb + 2 * m; int n = big; static thread_local double dR[6][MAXN];
      std::vector<double> Ke(9 * n * n, 0.0), Ks(m ? 6 * n * n : 0, 0.0), Kt(m && !sym ? 6 * n * n : 0, 0.0), Ky(m ? 4 * n * n : 0, 0.0), H(N * N), dH(N * N); static thread_local dense::Batch B; bool open = false;
      auto shear = [&](const double *h, const double *const *a, const double *const *b, bool half) { add_btHb(n, nb, 3, m, 2, h + 3 * nb, N, a + k0, b, false, Ks.data());
        if (!sym) add_btHb(n, m, 2, nb, 3, h + 3 * nb * N, N, a, b + k0, false, Kt.data()); add_btHb(n, m, 2, m, 2, h + 3 * nb * (N + 1), N, a, b, half, Ky.data()); };
      auto add = [&](const double *h, const double *const *a, const double *const *b, bool half) { add_btHb(n, nb, 3, nb, 3, h, N, a + k0, b + k0, half, Ke.data()); if (m) shear(h, a, b, half); };
      auto one = [&](const Point &x, double *H, double *dH) { n = x.nen; for (int k = 0; k < N * N; k++) H[k] *= x.w;
        if (!dw) { if (!open) { B.start(n, sym); open = true; } if (B.r + nb > dense::Batch::ROWS) product(B, Ke.data()); rows_of_point(B, nb, H, N, x.r + k0); if (m) shear(H, x.r, x.r, sym); return; }
        for (int k = 0; k < N * N; k++) dH[k] *= x.w;
        const double *r[6]; s.dbasis(x, dw, dR); for (int k = 0; k < 6; k++) r[k] = dR[k];
        add(dH, x.r, x.r, false); add(H, r, x.r, false); add(H, x.r, r, false); };
      std::function<void()> rest; auto points = [&](auto point) { s.loop(job, point, [&](const std::vector<int> &id) { if (rest) rest(); if (open) { product(B, Ke.data()); mirror(B, Ke.data()); open = false; }
        if (job.own && keep) { Piece q; q.id = id; q.e.assign(Ke.begin(), Ke.begin() + 9 * n * n); if (m) { q.s.assign(Ks.begin(), Ks.begin() + 6 * n * n); q.y.assign(Ky.begin(), Ky.begin() + 4 * n * n); q.t = Kt; } apart[job.index].push_back(std::move(q)); }
        else scatter(s, id, Ke.data(), m ? Ks.data() : nullptr, Ky.data(), sym && !dw, dat, Kt.empty() ? nullptr : Kt.data()); std::fill(Ke.begin(), Ke.begin() + 9 * n * n, 0.0); if (m) { std::fill(Ks.begin(), Ks.begin() + 6 * n * n, 0.0); std::fill(Kt.begin(), Kt.end(), 0.0); std::fill(Ky.begin(), Ky.begin() + 4 * n * n, 0.0); } }); };
      if constexpr (IsByFour<F>::value) { auto &Q = Four<typename F::Numbers>::room(); H.resize(4 * N * N); dH.resize(4 * N * N); const auto matrix = fill.start(s); rest = [&] { if (!Q.n) return; const double *b[4]; Q.numbers(b); matrix(b, H.data(), dH.data()); for (int l = 0; l < Q.n; l++) one(Q.x[l], &H[l * N * N], &dH[l * N * N]); Q.n = 0; };
        points([&](const Point &x) { fill.read(s, x, Q.take(x)); if (Q.n == 4) rest(); }); }
      else points([&](const Point &x) { fill(s, x, H.data(), dH.data()); one(x, H.data(), dH.data()); }); });
    // the elements of a patch have no row of another one, so the patches are independent
    side_by_side((int)sh.size(), [&](int p) { for (auto &job : J) if (job.patch == p) for (auto &q : apart[job.index]) { scatter(sh[job.patch], q.id, q.e.data(), q.s.empty() ? nullptr : q.s.data(), q.y.data(), sym && !dw_, dat, q.t.empty() ? nullptr : q.t.data()); q = Piece(); } }); }
};

inline const double *ptr(const In &a, int n, const char *what, bool optional = false) {
  if (a.empty() && optional) return nullptr;
  if ((int)a.size() != n) throw std::invalid_argument(std::string(what) + " has " + std::to_string(a.size()) + " values, expected " + std::to_string(n));
  return a.data(); }
inline Arr out(const In &a) { return Arr((py::ssize_t)a.size(), a.data()); }
inline void reg(const V3 *G, const Point &x) {
  const V3 n = cross(G[0], G[1]); if (!(dot(n, n) > 1e-24 * dot(G[0], G[0]) * dot(G[1], G[1]))) throw std::invalid_argument("the surface has no normal at u = " + std::to_string(x.u) + ", v = " + std::to_string(x.v) + " (degenerate control net)"); }

// value and derivatives with respect to P, w, d, and for every patch to C (6 x 6), the moments of the mass (3) and the shear stiffness (2 x 2)
struct Adj {
  struct Part { double v = 0, C[36] = {}, I[3] = {}, S[4] = {}; }; std::vector<Part> part; std::vector<int> patch; int np; In P, w, d, C, I, S; double v = 0;
  std::vector<In> law; In links, flux;        // derivatives with respect to the tables of varying sections; at every point of a joint those to A, D and H of both sides (A_a, A_b, D_a, D_b, H_a, H_b)
  std::vector<In> dens; In points;      // on request (Model::keep) the integrand at every point given for the surfaces; at the points of joints and curves the derivatives with respect to their place
  Adj(const Model &m, const std::vector<Job> &J, bool sections = false) : part(J.size()), np((int)m.sh.size()), P(3 * m.nn, 0.0), w(m.nn, 0.0), d(m.nd, 0.0), C(36 * np, 0.0), I(3 * np, 0.0), S(4 * np, 0.0) { for (auto &j : J) patch.push_back(j.patch); if (sections) for (auto &s : m.sh) law.emplace_back(s.table.empty() ? 0 : DLAW * s.points(), 0.0); if (m.keep) for (auto &s : m.sh) dens.emplace_back(s.list.u.size(), 0.0); }
  double *section(int patch, const Point &x) { return law.empty() || law[patch].empty() ? nullptr : &law[patch][DLAW * x.k]; }
  void at(int patch, const Point &x, double f) { if (!dens.empty() && x.k < (int)dens[patch].size()) dens[patch][x.k] += f; }
  py::tuple get() { for (size_t k = 0; k < part.size(); k++) { v += part[k].v; for (int i = 0; i < 36; i++) C[36 * patch[k] + i] += part[k].C[i]; for (int i = 0; i < 3; i++) I[3 * patch[k] + i] += part[k].I[i]; for (int i = 0; i < 4; i++) S[4 * patch[k] + i] += part[k].S[i]; }
    return py::make_tuple(v, out(P), out(w), out(d), out(C), out(I), out(S), out(points), [&] { py::list l; for (auto &x : dens) l.append(out(x)); return l; }(), [&] { py::list l; for (auto &x : law) l.append(out(x)); return l; }(), out(links), out(flux)); } };
// change of sum_k c[k] . f_k, k = 0, 1, 2 for the value, _1 and _2 of a field with nc components, when the point moves along u and along v; f: value, _1, _2, _11, _22, _12
inline void moved(int nc, const double *c, int n0, int n, const double *f, double *r) {
  static const int to[2][3] = {{1, 3, 5}, {2, 5, 4}};
  for (int d = 0; d < 2; d++) for (int k = 0; k < n; k++) for (int a = 0; a < nc; a++) r[d] += c[nc * k + a] * f[nc * to[d][n0 + k] + a]; }

// energy.cpp
In fint(const Model &m, const In &d, bool heat);
In dfint(const Model &m, const In &d, const In &dP, const In &dw, bool heat);
py::tuple tangent(const Model &m, const In &d, const In &previous, bool heat);
py::tuple geometric(const Model &m, const In &d, bool stress);
py::tuple dmatrix(const Model &m, int kind, const In &d, const In &dP, const In &dw, const In &dd, bool heat);
py::tuple adjoint(const Model &m, int kind, const In &d, const In &a, const In &b, const In &c, bool heat);
py::tuple strains(const Model &m, int patch, const Arr &uv, const In &d, bool linear);
py::tuple strains_adjoint(const Model &m, int patch, const Arr &uv, const Arr &c, const In &d, bool linear);
// joint.cpp: the same for the joints, added to the results of the patches
void joint_fint(const Model &m, const double *d, double *f, bool prescribed = false);
// flux.cpp: the part of the forces of a side. kind: 0 tangent at d; 1 its derivative; 2 geometric stiffness along d, of the stresses only (stress) or complete; 3 its derivative
struct FluxTask { int kind; const double *d, *dP, *dw, *dd; bool stress; bool heat = false; const double *mean = nullptr, *d1 = nullptr, *previous = nullptr; bool fast = false; };      // previous: displacements of the last iteration, for the mixed method. mean: begin of the step to d1 (energy-momentum scheme), fast: see mean_matrix
struct Mats { std::vector<double> e, s, t, y; bool on = false, full = false; void start(int n, bool thick = true); void add(const double *H, const struct Both &a, const struct Both &b, bool thick); };      // full: not symmetric, t is the block of the shear variables with the displacements
int flux_size(const Joint &j, const Joint::Group &g);      // number of functions of both sides and of the element of the forces
void flux_matrix(const Model &m, const FluxTask &t, const Joint &j, const Joint::Group &g, Mats &K);
void joint_block(const Model &m, const FluxTask &t, const Joint &j, const Joint::Group &g, const JointK &law, int part, Mats &K);      // part: 1 penalty, 2 forces of a side
void flux_only(const Model &m, const FluxTask &t, double *dat);      // these alone, into the matrix of the model
void flux_fint(const Model &m, const double *d, double *f, bool heat = false);
void flux_dfint(const Model &m, const double *d, const double *dP, const double *dw, double *f, bool heat = false);
std::vector<double> flux_state(const Model &m, int joint, const double *d);      // at every point of a joint: force on the jump u_a - u_b, moment on the opening, energy, per dt
void flux_adjoint(const Model &m, int kind, const double *d, const double *a, const double *b, const double *c, Adj &A, bool heat = false);
// a force along the step from d0 to d1 that keeps momentum, angular momentum and energy (energy-momentum scheme)
void flux_mean_fint(const Model &m, const double *d0, const double *d1, double *f, bool heat = false);
void flux_mean_adjoint(const Model &m, const double *d0, const double *d1, const double *a, Adj &A, double *first, size_t start, bool heat = false);
void joint_dfint(const Model &m, const double *d, const double *dP, const double *dw, double *f);
void joint_tangent(const Model &m, const double *d, const double *previous, double *dat);
void joint_geometric(const Model &m, const double *d, bool stress, double *dat);
void joint_dmatrix(const Model &m, int kind, const double *d, const double *dP, const double *dw, const double *dd, double *dat);
void joint_adjoint(const Model &m, int kind, const double *d, const double *a, const double *b, Adj &A, bool prescribed = false, const double *c = nullptr);
void joint_mean_fint(const Model &m, const double *d0, const double *d1, double *f);
void joint_mean_tangent(const Model &m, const double *d0, const double *d1, double *dat);
void joint_mean_adjoint(const Model &m, const double *d0, const double *d1, const double *a, Adj &A, double *first);
// motion.cpp
In mean_fint(const Model &m, const In &d0, const In &d1, double w0, double w1, bool heat);
py::tuple mean_tangent(const Model &m, const In &d0, const In &d1, double w0, double w1, bool heat, bool fast);
py::tuple mean_adjoint(const Model &m, const In &d0, const In &d1, const In &a, double w0, double w1, bool heat);
In rate_fint(const Model &m, const In &d, const In &v);
py::tuple rate_tangent(const Model &m, const In &d, const In &v, bool by_d);
py::tuple rate_adjoint(const Model &m, const In &d, const In &a, const In &v);
py::tuple joint_state(const Model &m, int j, const In &d, double factor);
In prescribed(const Model &m);
py::tuple prescribed_adjoint(const Model &m, const In &a);
