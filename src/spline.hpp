// B-spline bases, quadrature rules of one direction, and the refinement matrix
#pragma once
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
#include "num.hpp"

namespace iga {
using Knots = std::vector<double>;

inline int find_span(const Knots &U, int p, int n, double u) {     // U[s] <= u < U[s+1], the last span for the end
  if (u >= U[n]) { int s = n - 1; while (s > p && U[s] == U[s + 1]) s--; return s; }
  return std::max(p, int(std::upper_bound(U.begin() + p, U.begin() + n, u) - U.begin()) - 1); }

// N[k][r]: derivative k of the function s - p + r at u, for k = 0, 1, 2
inline void basis(const Knots &U, int p, int s, double u, double N[3][16]) {
  auto up = [&](int d, const double *a, double *b, bool der) {      // values (or, from any derivative of degree d - 1, the next derivative) of degree d
    for (int r = 0; r <= d; r++) { const int i = s - d + r; b[r] = 0;
      if (r > 0) { const double h = U[i + d] - U[i]; if (h > 0) b[r] += a[r - 1] * (der ? d : u - U[i]) / h; }
      if (r < d) { const double h = U[i + d + 1] - U[i + 1]; if (h > 0) b[r] += a[r] * (der ? -d : U[i + d + 1] - u) / h; } } };
  double T[17][16]; T[0][0] = 1; for (int d = 1; d <= p; d++) up(d, T[d - 1], T[d], false);
  std::copy(T[p], T[p] + p + 1, N[0]); std::fill(N[1], N[1] + p + 1, 0.0); std::fill(N[2], N[2] + p + 1, 0.0);
  if (p > 0) up(p, T[p - 1], N[1], true);
  if (p > 1) { double t[16]; up(p - 1, T[p - 2], t, true); up(p, t, N[2], true); } }

inline void gauss(int n, std::vector<double> &x, std::vector<double> &w) {
  x.resize(n); w.resize(n);
  for (int i = 0; i < n; i++) { double z = std::cos(3.14159265358979323846 * (i + 0.75) / (n + 0.5)), dp = 1;
    for (int it = 0; it < 100; it++) { double a = 1, b = 0; for (int k = 1; k <= n; k++) { const double c = ((2 * k - 1) * z * a - (k - 1) * b) / k; b = a; a = c; }
      dp = n * (z * a - b) / (z * z - 1); const double dz = a / dp; z -= dz; if (std::fabs(dz) < 1e-16) break; }
    x[n - 1 - i] = z; w[n - 1 - i] = 2 / ((1 - z * z) * dp * dp); } }

// points of one direction, grouped by knot span
struct Rule {
  struct Pt { double u, w, N[3][16]; };
  struct Span { int first; std::vector<Pt> pt; int at = 0; };        // first: number of the first function that is not zero; at: points in the spans before this one
  int p, total = 0; std::vector<Span> span;
  void count() { total = 0; for (auto &s : span) { s.at = total; total += (int)s.pt.size(); } }
  static Rule integral(const Knots &U, int p, int n, int ng) {
    Rule R; R.p = p; std::vector<double> x, w; gauss(ng, x, w);
    for (int s = p; s < n; s++) { const double h = U[s + 1] - U[s]; if (!(h > 0)) continue; Span S; S.first = s - p;
      for (int g = 0; g < ng; g++) { Pt q; q.u = U[s] + 0.5 * h * (x[g] + 1); q.w = 0.5 * h * w[g]; basis(U, p, s, q.u, q.N); S.pt.push_back(q); }
      R.span.push_back(S); }
    return R; }
  // given points and weights; a span without points stays in the list
  static Rule given(const Knots &U, int p, int n, const std::vector<double> &x, const std::vector<double> &w) {
    Rule R; R.p = p; std::vector<int> num(n, -1);
    for (int s = p; s < n; s++) if (U[s + 1] > U[s]) { num[s] = (int)R.span.size(); R.span.push_back({s - p, {}, 0}); }
    for (size_t k = 0; k < x.size(); k++) { const int s = find_span(U, p, n, x[k]); Pt q; q.u = x[k]; q.w = w[k]; basis(U, p, s, q.u, q.N); R.span[num[s]].pt.push_back(q); }
    R.count(); return R; }
  // one point; s: the span from which the functions are taken, for a point on a knot line
  static Rule point(const Knots &U, int p, int n, double u, int s = -1) {
    Rule R; R.p = p; if (s < 0) s = find_span(U, p, n, u); Pt q; q.u = u; q.w = 1; basis(U, p, s, u, q.N); R.span.push_back({s - p, {q}, 0}); return R; }
};

// Coefficients of the coarse functions in the refined basis. The coefficient j of a function in a basis of degree q on the knots Uf is its
// polar form of degree q at Uf[j+1..j+q]; that of a polynomial of lower degree p is the mean of its polar form over the choices of p arguments.
struct Triplets { std::vector<int> i, j; std::vector<double> v; };
inline Triplets refine(const Knots &U, int p, int n, const Knots &Uf, int q, int nf) {
  Triplets R; std::vector<char> pick(q);
  for (int j = 0; j < nf; j++) {
    int k = j; while (!(Uf[k + 1] > Uf[k])) k++;                      // a span on which the refined function lives; the polar form of its polynomial piece
    const int s = find_span(U, p, n, 0.5 * (Uf[k] + Uf[k + 1])); std::vector<double> sum(p + 1, 0.0); int count = 0;
    std::fill(pick.begin(), pick.end(), 0); std::fill(pick.end() - p, pick.end(), 1);
    do { std::vector<double> t; for (int a = 0; a < q; a++) if (pick[a]) t.push_back(Uf[j + 1 + a]);
      for (int m = 0; m <= p; m++) { std::vector<double> b(p + 1, 0.0); b[m] = 1;
        for (int d = 1; d <= p; d++) for (int r = p; r >= d; r--) { const int i = s - p + r; const double a = (t[d - 1] - U[i]) / (U[i + p - d + 1] - U[i]); b[r] = (1 - a) * b[r - 1] + a * b[r]; }
        sum[m] += b[p]; }
      count++;
    } while (std::next_permutation(pick.begin(), pick.end()));
    for (int m = 0; m <= p; m++) { const double v = sum[m] / count; if (std::fabs(v) > 1e-15) { R.i.push_back(j); R.j.push_back(s - p + m); R.v.push_back(v); } } }
  return R; }
}  // namespace iga
