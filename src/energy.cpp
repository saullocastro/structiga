// Internal force, tangent and geometric stiffness, and their derivatives with respect to the control points
#include "assemble.hpp"

// ---- shell energy ----
In fint(const Shell &s, const In &d_) {
  const double *d = ptr(d_, 3 * s.nn, "d"); In f(3 * s.nn, 0.0);
  s.loop(s.ru, s.rv, [&](const Point &x) { V3 G[5], g[5], c[5]; x.all(s.P.data(), G, 1, 5); x.all(d, g, 1, 5); reg(G, x); for (int k = 0; k < 5; k++) g[k] += G[k]; gradient<double>(G, g, s.mat, nullptr, c); x.add(c, f.data(), 1, 5); }, [](auto &) {});
  return f; }

py::tuple tangent(const Shell &s, const In &d_) {
  const double *d = ptr(d_, 3 * s.nn, "d", true);
  return s.assemble(s.ru, s.rv, 5, 1, true, [&](const Point &x, double *H, double *) { V3 G[5], g[5]; x.all(s.P.data(), G, 1, 5); x.all(d, g, 1, 5); reg(G, x); for (int k = 0; k < 5; k++) g[k] += G[k]; hessian<double>(G, g, s.mat, *reinterpret_cast<double(*)[15][15]>(H)); }); }

py::tuple geometric(const Shell &s, const In &d_) {
  const double *d = ptr(d_, 3 * s.nn, "d");
  return s.assemble(s.ru, s.rv, 5, 1, true, [&](const Point &x, double *H, double *) { V<D1> G[5], g[5]; V3 X[5], e[5]; x.all(s.P.data(), X, 1, 5); x.all(d, e, 1, 5); reg(X, x);
    for (int k = 0; k < 5; k++) for (int a = 0; a < 3; a++) { G[k][a] = D1(X[k][a]); g[k][a] = D1(X[k][a], e[k][a]); }
    D1 h[15][15]; hessian<D1>(G, g, s.mat, h); for (int k = 0; k < 225; k++) H[k] = h[k / 15][k % 15].e; }); }

// derivative of the tangent (geom: of the geometric matrix) in the direction (dP, dw, dd)
py::tuple dmatrix(const Shell &s, bool geom, const In &d_, const In &dP_, const In &dw_, const In &dd_) {
  const double *d = ptr(d_, 3 * s.nn, "d", true), *dP = ptr(dP_, 3 * s.nn, "dP"), *dw = ptr(dw_, s.nn, "dw"), *dd = ptr(dd_, 3 * s.nn, "dd", true); static thread_local double dR[6][MAXN];
  bool fixed = true; for (int i = 0; i < s.nn; i++) fixed = fixed && dw[i] == 0;      // constant functions: only R' dH R is left, a third of the work
  return s.assemble(s.ru, s.rv, 5, 1, fixed, [&](const Point &x, double *H, double *dH) {
    s.dbasis(x, dw, dR); V3 X[5], X1[5], u[5], u1[5]; x.all(s.P.data(), X, 1, 5); x.all(dP, X1, 1, 5); x.all(d, u, 1, 5); x.all(dd, u1, 1, 5); reg(X, x);
    for (int k = 0; k < 5; k++) for (int i = 0; i < x.nen; i++) for (int a = 0; a < 3; a++) { X1[k][a] += dR[k + 1][i] * s.P[3 * x.id[i] + a]; if (d) u1[k][a] += dR[k + 1][i] * d[3 * x.id[i] + a]; }
    if (!geom) { V<D1> G[5], g[5]; for (int k = 0; k < 5; k++) for (int a = 0; a < 3; a++) { G[k][a] = D1(X[k][a], X1[k][a]); g[k][a] = D1(X[k][a] + u[k][a], X1[k][a] + u1[k][a]); }
      D1 h[15][15]; hessian<D1>(G, g, s.mat, h); for (int k = 0; k < 225; k++) { H[k] = h[k / 15][k % 15].v; dH[k] = h[k / 15][k % 15].e; } }
    else { V<D2> G[5], g[5]; for (int k = 0; k < 5; k++) for (int a = 0; a < 3; a++) { G[k][a] = D2(D1(X[k][a], X1[k][a]), D1(0.0)); g[k][a] = D2(D1(X[k][a], X1[k][a]), D1(u[k][a], u1[k][a])); }
      D2 h[15][15]; hessian<D2>(G, g, s.mat, h); for (int k = 0; k < 225; k++) { H[k] = h[k / 15][k % 15].e.v; dH[k] = h[k / 15][k % 15].e.e; } }
    if (fixed) std::copy(dH, dH + 225, H);
  }, fixed ? nullptr : dw); }

// kind 0: a . fint(d);  1: a' KT(d) b;  2: a' KG(d) b
py::tuple adjoint(const Shell &s, int kind, const In &d_, const In &a_, const In &b_) {
  const double *d = ptr(d_, 3 * s.nn, "d", kind == 1), *a = ptr(a_, 3 * s.nn, "a"), *b = ptr(b_, 3 * s.nn, "b", kind == 0); Adj A(s);
  s.loop(s.ru, s.rv, [&](const Point &x) {
    V3 X[6], u[6], al[6], be[6], cX[5], cx[5], ca[5], cb[5], sum[5]; x.all(s.P.data(), X); x.all(d, u); x.all(a, al); x.all(b, be); reg(X + 1, x);
    auto run = [&](auto zero, auto make, auto take) { using T = decltype(zero); V<T> G[5], g[5], SG[5], Sg[5];
      for (int k = 0; k < 5; k++) for (int i = 0; i < 3; i++) { G[k][i] = T(X[k + 1][i]); g[k][i] = make(k + 1, i); } gradient<T>(G, g, s.mat, SG, Sg);
      for (int k = 0; k < 5; k++) for (int i = 0; i < 3; i++) take(k, i, SG[k][i], Sg[k][i]); };
    if (kind == 0) run(D1(), [&](int k, int i) { return D1(X[k][i] + u[k][i], al[k][i]); }, [&](int k, int i, const D1 &G, const D1 &g) { cX[k][i] = G.e; cx[k][i] = g.e; ca[k][i] = g.v; });
    if (kind == 1) run(D2(), [&](int k, int i) { return D2(D1(X[k][i] + u[k][i], al[k][i]), D1(be[k][i])); }, [&](int k, int i, const D2 &G, const D2 &g) { cX[k][i] = G.e.e; cx[k][i] = g.e.e; ca[k][i] = g.e.v; cb[k][i] = g.v.e; });
    if (kind == 2) run(D3(), [&](int k, int i) { return D3(D2(D1(X[k][i], al[k][i]), D1(be[k][i])), D2(u[k][i])); },
                       [&](int k, int i, const D3 &G, const D3 &g) { cX[k][i] = G.e.e.e + g.e.e.e; cx[k][i] = g.v.e.e; ca[k][i] = g.e.e.v; cb[k][i] = g.e.v.e; });
    for (int k = 0; k < 5; k++) { sum[k] = kind == 2 ? cX[k] : cX[k] + cx[k]; A.v += x.w * dot(al[k + 1], ca[k]); }
    x.add(sum, A.P.data(), 1, 5); x.add(cx, A.d.data(), 1, 5);
    s.weights(x, sum, 1, 5, s.P.data(), X, A.w.data()); s.weights(x, cx, 1, 5, d, u, A.w.data()); s.weights(x, ca, 1, 5, a, al, A.w.data()); if (b) s.weights(x, cb, 1, 5, b, be, A.w.data());
  }, [](auto &) {});
  return A.get(); }


In dfint(const Shell &s, const In &d_, const In &dP_, const In &dw_) {
  const double *d = ptr(d_, 3 * s.nn, "d"), *dP = ptr(dP_, 3 * s.nn, "dP"), *dw = ptr(dw_, s.nn, "dw"); In f(3 * s.nn, 0.0); static thread_local double dR[6][MAXN];
  s.loop(s.ru, s.rv, [&](const Point &x) { s.dbasis(x, dw, dR); V3 X[5], u[5], X1[5], u1[5], c[5], c1[5]; x.all(s.P.data(), X, 1, 5); x.all(d, u, 1, 5); x.all(dP, X1, 1, 5); reg(X, x); V<D1> G[5], g[5], S[5];
    for (int k = 0; k < 5; k++) for (int a = 0; a < 3; a++) { for (int i = 0; i < x.nen; i++) { X1[k][a] += dR[k + 1][i] * s.P[3 * x.id[i] + a]; u1[k][a] += dR[k + 1][i] * d[3 * x.id[i] + a]; }
      G[k][a] = D1(X[k][a], X1[k][a]); g[k][a] = D1(X[k][a] + u[k][a], X1[k][a] + u1[k][a]); }
    gradient<D1>(G, g, s.mat, nullptr, S); for (int k = 0; k < 15; k++) { c[k / 3][k % 3] = S[k / 3][k % 3].v; c1[k / 3][k % 3] = S[k / 3][k % 3].e; }
    x.add(c1, f.data(), 1, 5); for (int k = 0; k < 5; k++) for (int i = 0; i < x.nen; i++) for (int a = 0; a < 3; a++) f[3 * x.id[i] + a] += x.w * dR[k + 1][i] * c[k][a]; }, [](auto &) {});
  return f; }
