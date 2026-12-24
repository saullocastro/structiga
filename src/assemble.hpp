// Assembly over the elements of one patch
#pragma once
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <climits>
#include <cstring>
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
  int nen; const int *id; double w, R[6][MAXN]; double u, v; const double *r[6];
  V3 at(int k, const double *f) const { V3 s; if (f) for (int i = 0; i < nen; i++) { const double *q = f + 3 * id[i]; s += V3(q[0], q[1], q[2]) * R[k][i]; } return s; }
  void all(const double *f, V3 *g, int k0 = 0, int n = 6) const { for (int k = 0; k < n; k++) g[k] = at(k0 + k, f); }
  void add(const V3 *c, double *f, int k0, int n) const { for (int k = 0; k < n; k++) for (int i = 0; i < nen; i++) for (int a = 0; a < 3; a++) f[3 * id[i] + a] += w * R[k0 + k][i] * c[k][a]; }
};

struct Shell {
  int p, q, nu, nv; Knots U, W; In w, P; Rule ru, rv; Material mat; int nn;
  Shell(int p, int q, Knots U_, Knots V_, In w_, In P_, int gu, int gv) : p(p), q(q), nu((int)U_.size() - p - 1), nv((int)V_.size() - q - 1), U(U_), W(V_), w(w_), P(P_), nn(nu * nv) {
    if (p > 15 || q > 15) throw std::invalid_argument("degree above 15");
    if ((int)w.size() != nn || (int)P.size() != 3 * nn) throw std::invalid_argument("numbers of control points, weights and knots do not fit");
    ru = Rule::integral(U, p, nu, gu); rv = Rule::integral(W, q, nv, gv); std::memset(mat.C, 0, sizeof mat.C); }
  void material(const In &C, const In &m) { std::copy(C.begin(), C.end(), &mat.C[0][0]); mat.vec = !m.empty(); if (mat.vec) mat.m = V3(m[0], m[1], m[2]); }

  // point(Point), then element(ids) after the points of an element
  template <class F, class G> void loop(const Rule &A, const Rule &B, F point, G element) const {
    Point q0; q0.nen = (p + 1) * (q + 1); std::vector<int> id(q0.nen); q0.id = id.data(); for (int k = 0; k < 6; k++) q0.r[k] = q0.R[k];
    for (auto &a : A.span) for (auto &b : B.span) {
      for (int i = 0, k = 0; i <= p; i++) for (int j = 0; j <= q; j++) id[k++] = (a.first + i) * nv + b.first + j;
      for (auto &x : a.pt)
        for (auto &y : b.pt) { basis2(x, y, id, q0); point(q0); }
      element(id); } }
  void basis2(const Rule::Pt &x, const Rule::Pt &y, const std::vector<int> &id, Point &o) const {
    static const int ku[6] = {0, 1, 0, 2, 0, 1}, kv[6] = {0, 0, 1, 0, 2, 1}; double S[6] = {0, 0, 0, 0, 0, 0}; const int n = o.nen; o.w = x.w * y.w; o.u = x.u; o.v = y.u;
    for (int k = 0; k < 6; k++) for (int i = 0, c = 0; i <= p; i++) for (int j = 0; j <= q; j++, c++) S[k] += o.R[k][c] = x.N[ku[k]][i] * y.N[kv[k]][j] * w[id[c]];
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

  // sparsity: node (i, j) is coupled with |i - i'| <= p, |j - j'| <= q
  int lo(int i, int d) const { return std::max(0, i - d); }
  int cnt(int i, int d, int n) const { return std::min(n - 1, i + d) - lo(i, d) + 1; }
  struct Csr { std::vector<long long> base; long long nnz; };
  Csr pattern() const { Csr c; c.base.resize(nn + 1); c.base[0] = 0; for (int i = 0; i < nu; i++) for (int j = 0; j < nv; j++) c.base[i * nv + j + 1] = c.base[i * nv + j] + 9LL * cnt(i, p, nu) * cnt(j, q, nv);
    c.nnz = c.base[nn]; if (c.nnz > INT_MAX) throw std::invalid_argument("matrix with " + std::to_string(c.nnz) + " entries: too large for 32-bit indices"); return c; }
  void scatter(const Csr &c, const std::vector<int> &id, const double *Ke, bool sym, double *data) const {
    const int n = (int)id.size();
    for (int i = 0; i < n; i++) { const int I = id[i], iu = I / nv, iv = I % nv, cv = cnt(iv, q, nv), row = 3 * cnt(iu, p, nu) * cv; double *d = data + c.base[I];
      for (int j = 0; j < n; j++) { const int J = id[j], pos = 3 * ((J / nv - lo(iu, p)) * cv + J % nv - lo(iv, q)); const bool up = !sym || i <= j; const double *K = up ? Ke + 9 * n * j + i : Ke + 9 * n * i + j;
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) d[a * row + pos + b] += K[(up ? 3 * a + b : 3 * b + a) * n]; } } }
  py::tuple csr(const Csr &c, py::array_t<double> data) const {
    py::array_t<int> ind(c.nnz), ptr(3 * nn + 1); int *I = ind.mutable_data(), *t = ptr.mutable_data(); long long k = 0; t[0] = 0;
    for (int i = 0; i < nu; i++) for (int j = 0; j < nv; j++) for (int a = 0; a < 3; a++) {
      for (int r = lo(i, p); r <= std::min(nu - 1, i + p); r++) for (int s = lo(j, q); s <= std::min(nv - 1, j + q); s++) for (int b = 0; b < 3; b++) I[k++] = 3 * (r * nv + s) + b;
      t[3 * (i * nv + j) + a + 1] = (int)k; }
    return py::make_tuple(data, ind, ptr); }

  // generic assembly: H(point, H) fills the 3nb x 3nb matrix for the derivatives k0 .. k0 + nb - 1
  template <class F> py::tuple assemble(const Rule &A, const Rule &B, int nb, int k0, bool sym, F fill, const double *dw = nullptr) const {
    // fill(x, H, dH): with dw the result is R' dH R + dR' H R + R' H dR, otherwise R' H R
    const Csr c = pattern(); py::array_t<double> data(c.nnz); double *dat = data.mutable_data(); std::fill(dat, dat + c.nnz, 0.0);
    const int n = (p + 1) * (q + 1); std::vector<double> Ke(9 * n * n, 0.0), H(9 * nb * nb), dH(9 * nb * nb); static thread_local double dR[6][MAXN];
    { py::gil_scoped_release nogil;
      loop(A, B, [&](const Point &x) {
        fill(x, H.data(), dH.data()); for (double &h : H) h *= x.w;
        if (!dw) { add_btHb(n, nb, H.data(), x.r + k0, x.r + k0, sym, Ke.data()); return; }
        for (double &h : dH) h *= x.w; const double *r[6]; dbasis(x, dw, dR); for (int k = 0; k < 6; k++) r[k] = dR[k];
        add_btHb(n, nb, dH.data(), x.r + k0, x.r + k0, false, Ke.data()); add_btHb(n, nb, H.data(), r + k0, x.r + k0, false, Ke.data()); add_btHb(n, nb, H.data(), x.r + k0, r + k0, false, Ke.data());
      }, [&](const std::vector<int> &id) { scatter(c, id, Ke.data(), sym && !dw, dat); std::fill(Ke.begin(), Ke.end(), 0.0); }); }
    return csr(c, data); }
};

inline const double *ptr(const In &a, int n, const char *what, bool optional = false) {
  if (a.empty() && optional) return nullptr;
  if ((int)a.size() != n) throw std::invalid_argument(std::string(what) + " has " + std::to_string(a.size()) + " values, expected " + std::to_string(n));
  return a.data(); }
inline Arr out(const In &a) { return Arr((py::ssize_t)a.size(), a.data()); }
inline void reg(const V3 *G, const Point &x) {
  const V3 n = cross(G[0], G[1]); if (!(dot(n, n) > 1e-24 * dot(G[0], G[0]) * dot(G[1], G[1]))) throw std::invalid_argument("the surface has no normal at u = " + std::to_string(x.u) + ", v = " + std::to_string(x.v) + " (degenerate control net)"); }

// value and derivatives with respect to P, w and d
struct Adj { double v = 0; In P, w, d; Adj(const Shell &s) : P(3 * s.nn, 0.0), w(s.nn, 0.0), d(3 * s.nn, 0.0) {} py::tuple get() const { return py::make_tuple(v, out(P), out(w), out(d)); } };


// energy.cpp
In fint(const Shell &s, const In &d);
In dfint(const Shell &s, const In &d, const In &dP, const In &dw);
py::tuple tangent(const Shell &s, const In &d);
py::tuple geometric(const Shell &s, const In &d);
py::tuple dmatrix(const Shell &s, bool geom, const In &d, const In &dP, const In &dw, const In &dd);
py::tuple adjoint(const Shell &s, int kind, const In &d, const In &a, const In &b);
