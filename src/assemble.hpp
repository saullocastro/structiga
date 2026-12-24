// Assembly over the elements of the patches and over the joints between them
#pragma once
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <atomic>
#include <climits>
#include <cstring>
#include <exception>
#include <thread>
#include "joint.hpp"
#include "shell.hpp"
#include "spline.hpp"

namespace py = pybind11;
using namespace iga;
using Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using In = std::vector<double>;
using D1 = D<double>; using D2 = D<D1>; using D3 = D<D2>;

// the inner loop for the instructions of the machine it runs on
#if defined(__GNUC__) && !defined(__clang__) && defined(__linux__) && defined(__x86_64__)
#define FAST __attribute__((target_clones("arch=haswell", "default")))
#else
#define FAST
#endif

static constexpr int MAXN = 256;                                       // functions of an element: degrees up to 15
// Ke(i, j) += sum_kl Ra[k][i] H(k, l) Rb[l][j], 3 x 3 blocks; Ke[9 (j nen + i)...] stored as [j][ab][i] for the vector loop
FAST static void add_btHb(int nen, int nb, const double *H, const double *const *Ra, const double *const *Rb, bool sym, double *Ke) {
  const int m = 3 * nb;
  for (int j = 0; j < nen; j++) {
    double HB[18][3]; for (int r = 0; r < m; r++) for (int b = 0; b < 3; b++) { double s = 0; for (int l = 0; l < nb; l++) s += H[r * m + 3 * l + b] * Rb[l][j]; HB[r][b] = s; }
    const int ni = sym ? j + 1 : nen; double *K = Ke + 9 * nen * j;
    for (int k = 0; k < nb; k++) { const double *R = Ra[k];
      for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) { const double h = HB[3 * k + a][b]; double *q = K + (3 * a + b) * nen; for (int i = 0; i < ni; i++) q[i] += R[i] * h; } } } }

struct Point {                                                         // a quadrature point: functions and their derivatives 1, _1, _2, _11, _22, _12
  int nen, job = 0; const int *id; double w, R[6][MAXN]; double u, v; const double *r[6];
  V3 at(int k, const double *f) const { V3 s; if (f) for (int i = 0; i < nen; i++) { const double *q = f + 3 * id[i]; s += V3(q[0], q[1], q[2]) * R[k][i]; } return s; }
  void all(const double *f, V3 *g, int k0 = 0, int n = 6) const { for (int k = 0; k < n; k++) g[k] = at(k0 + k, f); }
  void add(const V3 *c, double *f, int k0, int n) const { for (int k = 0; k < n; k++) for (int i = 0; i < nen; i++) for (int a = 0; a < 3; a++) f[3 * id[i] + a] += w * R[k0 + k][i] * c[k][a]; }
};

// ---- threads ---- A job is a strip of elements. Strips are wider than a function, so those of one colour share no unknown and need no locks. The division
// depends on the mesh only, never on the number of threads: every sum is made in the same order, and the results are equal to the last bit.
struct Job { int patch, colour, index; const Rule *A, *B; int a0, a1, b0, b1; };
int &threads();                                                        // bind.cpp
inline void make_jobs(std::vector<Job> &J, int patch, const Rule &A, const Rule &B) {
  const int na = (int)A.span.size(), nb = (int)B.span.size(), n = std::max(na, nb), d = na >= nb ? A.p : B.p, width = na * nb < 32 ? n : std::max(d + 1, (n + 31) / 32);
  for (int s = 0, c = 0; s < n; c++) { int e = std::min(n, s + width); if (n - e < d + 1) e = n;                    // a rest that is too narrow joins the last strip
    J.push_back(na >= nb ? Job{patch, c % 2, (int)J.size(), &A, &B, s, e, 0, nb} : Job{patch, c % 2, (int)J.size(), &A, &B, 0, na, s, e}); s = e; } }
template <class F> void run(const std::vector<Job> &J, F f) {
  py::gil_scoped_release nogil; std::vector<std::exception_ptr> err(J.size());
  for (int colour = 0; colour < 2; colour++) {
    std::vector<const Job *> L; for (auto &j : J) if (j.colour == colour) L.push_back(&j);
    std::atomic<int> next(0); auto work = [&] { for (int k; (k = next++) < (int)L.size();) try { f(*L[k]); } catch (...) { err[L[k]->index] = std::current_exception(); } };
    const int n = std::min(threads(), (int)L.size()); std::vector<std::thread> T; for (int i = 1; i < n; i++) T.emplace_back(work); work(); for (auto &t : T) t.join(); }
  for (auto &e : err) if (e) std::rethrow_exception(e); }              // the first one in the order of the mesh

struct Shell {
  int p, q, nu, nv; Knots U, W; In w, P; Rule ru, rv; Material mat; int nn, off = 0;      // off: number of the first control point in the model
  Shell(int p, int q, Knots U_, Knots V_, In w_, In P_, int gu, int gv) : p(p), q(q), nu((int)U_.size() - p - 1), nv((int)V_.size() - q - 1), U(U_), W(V_), w(w_), P(P_), nn(nu * nv) {
    if (p > 15 || q > 15) throw std::invalid_argument("degree above 15");
    if ((int)w.size() != nn || (int)P.size() != 3 * nn) throw std::invalid_argument("numbers of control points, weights and knots do not fit");
    ru = Rule::integral(U, p, nu, gu); rv = Rule::integral(W, q, nv, gv); std::memset(mat.C, 0, sizeof mat.C); }
  void material(const In &C, const In &m) { std::copy(C.begin(), C.end(), &mat.C[0][0]); mat.vec = !m.empty(); if (mat.vec) mat.m = V3(m[0], m[1], m[2]); }
  template <class T> T *loc(T *f, int k = 3) const { return f ? f + k * off : nullptr; }                       // the part of this patch in a vector of the model

  void ids(int a, int b, std::vector<int> &id) const { id.resize((p + 1) * (q + 1)); for (int i = 0, k = 0; i <= p; i++) for (int j = 0; j <= q; j++) id[k++] = (a + i) * nv + b + j; }
  // point(Point), then element(ids) after the points of an element
  template <class F, class G> void loop(const Job &J, F point, G element) const {
    Point q0; q0.nen = (p + 1) * (q + 1); q0.job = J.index; std::vector<int> id(q0.nen); q0.id = id.data(); for (int k = 0; k < 6; k++) q0.r[k] = q0.R[k];
    for (int s = J.a0; s < J.a1; s++) for (int t = J.b0; t < J.b1; t++) { const auto &a = J.A->span[s], &b = J.B->span[t]; ids(a.first, b.first, id);
      for (auto &x : a.pt) for (auto &y : b.pt) { basis2(x, y, q0); point(q0); }
      element(id); } }
  void basis2(const Rule::Pt &x, const Rule::Pt &y, Point &o) const {
    static const int ku[6] = {0, 1, 0, 2, 0, 1}, kv[6] = {0, 0, 1, 0, 2, 1}; double S[6] = {0, 0, 0, 0, 0, 0}; const int n = o.nen; o.w = x.w * y.w; o.u = x.u; o.v = y.u;
    for (int k = 0; k < 6; k++) for (int i = 0, c = 0; i <= p; i++) for (int j = 0; j <= q; j++, c++) S[k] += o.R[k][c] = x.N[ku[k]][i] * y.N[kv[k]][j] * w[o.id[c]];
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
  void weights(const Point &x, const V3 *c, int k0, int n, const double *f, const V3 v[6], double *gw) const {
    if (!f) return;
    for (int i = 0; i < x.nen; i++) { double s = 0; const double *fi = f + 3 * x.id[i];
      for (int a = 0; a < 3; a++) { double e[6], t[6]; for (int k = 0; k < 6; k++) e[k] = v[k][a]; prod(x, i, e, t); for (int k = 0; k < n; k++) s += c[k][a] * (x.R[k0 + k][i] * fi[a] - t[k0 + k]); }
      gw[x.id[i]] += x.w * s / w[x.id[i]]; } }
  int lo(int i, int d) const { return std::max(0, i - d); }
  int cnt(int i, int d, int n) const { return std::min(n - 1, i + d) - lo(i, d) + 1; }
};

// ---- joints ---- two sides with their points; consecutive points in the same pair of elements form a group
struct Joint { int patch[2]; struct Pt { JointPt g; double w; Rule::Pt u[2], v[2]; }; struct Group { std::vector<int> id[2]; std::vector<Pt> pt; }; std::vector<Group> group; double a[2]; };

// sparsity by control points: rows of 3 x 3 blocks with sorted columns
struct Layout {
  std::vector<long long> base; std::vector<int> ptr, col; std::vector<std::vector<int>> table;       // base: first entry; table: for control points near a joint, places of the columns of their own patch
  int count(int I) const { return ptr[I + 1] - ptr[I]; }
  int find(int I, int J) const { return int(std::lower_bound(col.begin() + ptr[I], col.begin() + ptr[I + 1], J) - (col.begin() + ptr[I])); } };

struct Model {
  std::vector<Shell> sh; std::vector<Joint> joint; int nn = 0; mutable Layout lay; mutable bool ready = false;
  int add(int p, int q, Knots U, Knots V, In w, In P, int gu, int gv) { sh.emplace_back(p, q, U, V, w, P, gu, gv); sh.back().off = nn; nn += sh.back().nn; ready = false; return (int)sh.size() - 1; }
  void join(int a, int b, const Arr &uva, const Arr &uvb, const Arr &ra, const Arr &rb, const In &w, double ad, double ar);      // joint.cpp
  JointK factors(const Joint &j) const { JointK k; for (int i = 0; i < 2; i++) { const auto &C = sh[j.patch[i]].mat.C; k.a[i] = j.a[i]; k.ad[i] = 0.5 * (C[0][0] + C[1][1]); k.dd[i] = 0.5 * (C[3][3] + C[4][4]); } return k; }
  std::vector<Job> surface() const { std::vector<Job> J; for (int i = 0; i < (int)sh.size(); i++) make_jobs(J, i, sh[i].ru, sh[i].rv); return J; }
  // point(joint, group, point data, functions of the sides), then group(joint, group)
  template <class F, class G> void joints(F point, G end) const {
    Point x[2]; for (auto &y : x) for (int k = 0; k < 6; k++) y.r[k] = y.R[k];
    for (auto &j : joint) { const JointK k = factors(j); for (auto &g : j.group) { for (int s = 0; s < 2; s++) { x[s].nen = (int)g.id[s].size(); x[s].id = g.id[s].data(); }
      for (auto &p : g.pt) { for (int s = 0; s < 2; s++) { sh[j.patch[s]].basis2(p.u[s], p.v[s], x[s]); x[s].w = p.w; } point(j, k, p.g, x); }
      end(j, g); } } }

  const Layout &layout() const {
    if (ready) return lay;
    Layout L; std::vector<std::vector<int>> extra(joint.empty() ? 0 : nn);
    for (auto &j : joint) for (auto &g : j.group) for (int a = 0; a < 2; a++) for (int i : g.id[a]) { auto &e = extra[sh[j.patch[a]].off + i]; for (int k : g.id[1 - a]) e.push_back(sh[j.patch[1 - a]].off + k); }
    L.ptr.assign(1, 0); L.base.assign(1, 0); L.table.resize(extra.size());
    for (auto &s : sh) for (int i = 0; i < s.nu; i++) for (int k = 0; k < s.nv; k++) { const int I = s.off + i * s.nv + k; const size_t first = L.col.size();
      for (int r = s.lo(i, s.p); r <= std::min(s.nu - 1, i + s.p); r++) for (int t = s.lo(k, s.q); t <= std::min(s.nv - 1, k + s.q); t++) L.col.push_back(s.off + r * s.nv + t);
      if (!extra.empty() && !extra[I].empty()) { std::vector<int> own(L.col.begin() + first, L.col.end()), all = own; all.insert(all.end(), extra[I].begin(), extra[I].end()); std::sort(all.begin(), all.end()); all.erase(std::unique(all.begin(), all.end()), all.end());
        L.col.resize(first); L.col.insert(L.col.end(), all.begin(), all.end()); for (int c : own) L.table[I].push_back(int(std::lower_bound(all.begin(), all.end(), c) - all.begin())); }
      L.base.push_back(L.base.back() + 9LL * (long long)(L.col.size() - first)); if (L.base.back() > INT_MAX) throw std::invalid_argument("matrix with more than 2^31 entries: too large for 32-bit indices"); L.ptr.push_back((int)L.col.size()); }
    lay = std::move(L); ready = true; return lay; }
  void scatter(const Shell &s, const std::vector<int> &id, const double *Ke, bool sym, double *data) const {
    const int n = (int)id.size();
    for (int i = 0; i < n; i++) { const int I = id[i], iu = I / s.nv, iv = I % s.nv, cv = s.cnt(iv, s.q, s.nv), G = s.off + I, row = 3 * lay.count(G); double *d = data + lay.base[G]; const int *t = lay.table.empty() || lay.table[G].empty() ? nullptr : lay.table[G].data();
      for (int j = 0; j < n; j++) { const int J = id[j]; int pos = (J / s.nv - s.lo(iu, s.p)) * cv + J % s.nv - s.lo(iv, s.q); pos = 3 * (t ? t[pos] : pos); const bool up = !sym || i <= j; const double *K = up ? Ke + 9 * n * j + i : Ke + 9 * n * i + j;
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) d[a * row + pos + b] += K[(up ? 3 * a + b : 3 * b + a) * n]; } } }
  py::tuple csr(py::array_t<double> data) const {
    py::array_t<int> ind(lay.base[nn]), ptr(3 * nn + 1); int *I = ind.mutable_data(), *t = ptr.mutable_data(); long long k = 0; t[0] = 0;
    for (int i = 0; i < nn; i++) for (int a = 0; a < 3; a++) { for (int c = lay.ptr[i]; c < lay.ptr[i + 1]; c++) for (int b = 0; b < 3; b++) I[k++] = 3 * lay.col[c] + b; t[3 * i + a + 1] = (int)k; }
    return py::make_tuple(data, ind, ptr); }
  py::array_t<double> zeros() const { layout(); py::array_t<double> d(lay.base[nn]); std::fill(d.mutable_data(), d.mutable_data() + lay.base[nn], 0.0); return d; }

  // data += matrices of the elements. fill(shell, x, H, dH) gives the 3nb x 3nb matrix for the derivatives k0 .. k0 + nb - 1;
  // with dw the element matrix is R' dH R + dR' H R + R' H dR, otherwise R' H R
  template <class F> void assemble(const std::vector<Job> &J, double *dat, int nb, int k0, bool sym, F fill, const double *dw_ = nullptr) const {
    run(J, [&](const Job &job) { const Shell &s = sh[job.patch]; const double *dw = s.loc(dw_, 1); const int n = (s.p + 1) * (s.q + 1); std::vector<double> Ke(9 * n * n, 0.0), H(9 * nb * nb), dH(9 * nb * nb); static thread_local double dR[6][MAXN];
      s.loop(job, [&](const Point &x) {
        fill(s, x, H.data(), dH.data()); for (double &h : H) h *= x.w;
        if (!dw) { add_btHb(n, nb, H.data(), x.r + k0, x.r + k0, sym, Ke.data()); return; }
        for (double &h : dH) h *= x.w;
        const double *r[6]; s.dbasis(x, dw, dR); for (int k = 0; k < 6; k++) r[k] = dR[k];
        add_btHb(n, nb, dH.data(), x.r + k0, x.r + k0, false, Ke.data()); add_btHb(n, nb, H.data(), r + k0, x.r + k0, false, Ke.data()); add_btHb(n, nb, H.data(), x.r + k0, r + k0, false, Ke.data());
      }, [&](const std::vector<int> &id) { scatter(s, id, Ke.data(), sym && !dw, dat); std::fill(Ke.begin(), Ke.end(), 0.0); }); }); }
};

inline const double *ptr(const In &a, int n, const char *what, bool optional = false) {
  if (a.empty() && optional) return nullptr;
  if ((int)a.size() != n) throw std::invalid_argument(std::string(what) + " has " + std::to_string(a.size()) + " values, expected " + std::to_string(n));
  return a.data(); }
inline Arr out(const In &a) { return Arr((py::ssize_t)a.size(), a.data()); }
inline void reg(const V3 *G, const Point &x) {
  const V3 n = cross(G[0], G[1]); if (!(dot(n, n) > 1e-24 * dot(G[0], G[0]) * dot(G[1], G[1]))) throw std::invalid_argument("the surface has no normal at u = " + std::to_string(x.u) + ", v = " + std::to_string(x.v) + " (degenerate control net)"); }

// value and derivatives with respect to P, w, d, and for every patch to C (6 x 6) and the moments of the mass (3)
struct Adj {
  struct Part { double v = 0, C[36] = {}, I[3] = {}; }; std::vector<Part> part; std::vector<int> patch; int np; In P, w, d, C, I; double v = 0;
  Adj(const Model &m, const std::vector<Job> &J) : part(J.size()), np((int)m.sh.size()), P(3 * m.nn, 0.0), w(m.nn, 0.0), d(3 * m.nn, 0.0), C(36 * np, 0.0), I(3 * np, 0.0) { for (auto &j : J) patch.push_back(j.patch); }
  py::tuple get() { for (size_t k = 0; k < part.size(); k++) { v += part[k].v; for (int i = 0; i < 36; i++) C[36 * patch[k] + i] += part[k].C[i]; for (int i = 0; i < 3; i++) I[3 * patch[k] + i] += part[k].I[i]; }
    return py::make_tuple(v, out(P), out(w), out(d), out(C), out(I)); } };

// energy.cpp
In fint(const Model &m, const In &d);
In dfint(const Model &m, const In &d, const In &dP, const In &dw);
py::tuple tangent(const Model &m, const In &d, const In &previous);
py::tuple geometric(const Model &m, const In &d);
py::tuple dmatrix(const Model &m, bool geom, const In &d, const In &dP, const In &dw, const In &dd);
py::tuple adjoint(const Model &m, int kind, const In &d, const In &a, const In &b);
// joint.cpp: the same for the joints, added to the results of the patches
void joint_fint(const Model &m, const double *d, double *f);
void joint_dfint(const Model &m, const double *d, const double *dP, const double *dw, double *f);
void joint_tangent(const Model &m, const double *d, const double *previous, double *dat);
void joint_geometric(const Model &m, const double *d, double *dat);
void joint_dmatrix(const Model &m, bool geom, const double *d, const double *dP, const double *dw, const double *dd, double *dat);
void joint_adjoint(const Model &m, int kind, const double *d, const double *a, const double *b, Adj &A);
py::tuple joint_state(const Model &m, int j, const In &d);
