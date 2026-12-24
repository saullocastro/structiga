// Internal force, tangent and geometric stiffness, and their derivatives with respect to the control points
#include "assemble.hpp"

In fint(const Model &m, const In &d_) {
  const double *D = ptr(d_, 3 * m.nn, "d"); In f(3 * m.nn, 0.0);
  run(m.surface(), [&](const Job &J) { const Shell &s = m.sh[J.patch]; const double *d = s.loc(D); double *fl = s.loc(f.data());
    s.loop(J, [&](const Point &x) { V3 G[5], g[5], c[5]; x.all(s.P.data(), G, 1, 5); x.all(d, g, 1, 5); reg(G, x); for (int k = 0; k < 5; k++) g[k] += G[k]; gradient<double>(G, g, s.mat, nullptr, c); x.add(c, fl, 1, 5); }, [](auto &) {}); });
  joint_fint(m, D, f.data()); return f; }

// With the displacements `previous` of the last iteration the forces in the geometric part are those of Newton's method with stresses as independent unknowns
// at the integration points: there the law of the material holds in linearised form, sigma = C (e(d0) + e'(d0) (d - d0)), and the stresses are eliminated
// point by point. The residual and so the solution are unchanged.
py::tuple tangent(const Model &m, const In &d_, const In &prev_) {
  const double *D = ptr(d_, 3 * m.nn, "d", true), *Q = ptr(prev_, 3 * m.nn, "previous", true); auto data = m.zeros(); double *dat = data.mutable_data();
  m.assemble(m.surface(), dat, 5, 1, true, [&](const Shell &s, const Point &x, double *H, double *) { V3 G[5], g[5]; x.all(s.P.data(), G, 1, 5); x.all(s.loc(D), g, 1, 5); reg(G, x); for (int k = 0; k < 5; k++) g[k] += G[k];
    double e[6]; if (Q) { V<D1> h[5]; V3 u[5]; x.all(s.loc(Q), u, 1, 5); for (int k = 0; k < 15; k++) { const double a = G[k / 3][k % 3] + u[k / 3][k % 3]; h[k / 3][k % 3] = D1(a, g[k / 3][k % 3] - a); }
      const auto F = forms(G); const auto p = forms(h); for (int i = 0; i < 6; i++) e[i] = p.q[i].v + p.q[i].e - F.q[i]; }
    hessian<double>(G, g, s.mat, *reinterpret_cast<double(*)[15][15]>(H), Q ? e : nullptr); });
  joint_tangent(m, D, Q, dat); return m.csr(data); }

py::tuple geometric(const Model &m, const In &d_) {
  const double *D = ptr(d_, 3 * m.nn, "d"); auto data = m.zeros(); double *dat = data.mutable_data();
  m.assemble(m.surface(), dat, 5, 1, true, [&](const Shell &s, const Point &x, double *H, double *) { V<D1> G[5], g[5]; V3 X[5], e[5]; x.all(s.P.data(), X, 1, 5); x.all(s.loc(D), e, 1, 5); reg(X, x);
    for (int k = 0; k < 5; k++) for (int a = 0; a < 3; a++) { G[k][a] = D1(X[k][a]); g[k][a] = D1(X[k][a], e[k][a]); }
    D1 h[15][15]; hessian<D1>(G, g, s.mat, h); for (int k = 0; k < 225; k++) H[k] = h[k / 15][k % 15].e; });
  joint_geometric(m, D, dat); return m.csr(data); }

// derivative of the tangent (geom: of the geometric matrix) in the direction (dP, dw, dd)
py::tuple dmatrix(const Model &m, bool geom, const In &d_, const In &dP_, const In &dw_, const In &dd_) {
  const double *Dd = ptr(d_, 3 * m.nn, "d", true), *DP = ptr(dP_, 3 * m.nn, "dP"), *Dw = ptr(dw_, m.nn, "dw"), *Dq = ptr(dd_, 3 * m.nn, "dd", true); auto data = m.zeros(); double *dat = data.mutable_data();
  bool fixed = true; for (double v : dw_) fixed = fixed && v == 0;      // constant functions: only R' dH R is left, a third of the work
  m.assemble(m.surface(), dat, 5, 1, fixed, [&](const Shell &s, const Point &x, double *H, double *dH) { static thread_local double dR[6][MAXN]; const double *d = s.loc(Dd);
    s.dbasis(x, s.loc(Dw, 1), dR); V3 X[5], X1[5], u[5], u1[5]; x.all(s.P.data(), X, 1, 5); x.all(s.loc(DP), X1, 1, 5); x.all(d, u, 1, 5); x.all(s.loc(Dq), u1, 1, 5); reg(X, x);
    for (int k = 0; k < 5; k++) for (int i = 0; i < x.nen; i++) for (int a = 0; a < 3; a++) { X1[k][a] += dR[k + 1][i] * s.P[3 * x.id[i] + a]; if (d) u1[k][a] += dR[k + 1][i] * d[3 * x.id[i] + a]; }
    if (!geom) { V<D1> G[5], g[5]; for (int k = 0; k < 5; k++) for (int a = 0; a < 3; a++) { G[k][a] = D1(X[k][a], X1[k][a]); g[k][a] = D1(X[k][a] + u[k][a], X1[k][a] + u1[k][a]); }
      D1 h[15][15]; hessian<D1>(G, g, s.mat, h); for (int k = 0; k < 225; k++) { H[k] = h[k / 15][k % 15].v; dH[k] = h[k / 15][k % 15].e; } }
    else { V<D2> G[5], g[5]; for (int k = 0; k < 5; k++) for (int a = 0; a < 3; a++) { G[k][a] = D2(D1(X[k][a], X1[k][a]), D1(0.0)); g[k][a] = D2(D1(X[k][a], X1[k][a]), D1(u[k][a], u1[k][a])); }
      D2 h[15][15]; hessian<D2>(G, g, s.mat, h); for (int k = 0; k < 225; k++) { H[k] = h[k / 15][k % 15].e.v; dH[k] = h[k / 15][k % 15].e.e; } }
    if (fixed) std::copy(dH, dH + 225, H);
  }, fixed ? nullptr : Dw);
  joint_dmatrix(m, geom, Dd, DP, Dw, Dq, dat); return m.csr(data); }

// kind 0: a . fint(d);  1: a' KT(d) b;  2: a' KG(d) b
py::tuple adjoint(const Model &m, int kind, const In &d_, const In &a_, const In &b_) {
  const double *Dd = ptr(d_, 3 * m.nn, "d", kind == 1), *Da = ptr(a_, 3 * m.nn, "a"), *Db = ptr(b_, 3 * m.nn, "b", kind == 0); const auto jobs = m.surface(); Adj A(m, jobs);
  run(jobs, [&](const Job &J) { const Shell &s = m.sh[J.patch]; const double *d = s.loc(Dd), *a = s.loc(Da), *b = s.loc(Db); double *gP = s.loc(A.P.data()), *gw = s.loc(A.w.data(), 1), *gd = s.loc(A.d.data()); auto &part = A.part[J.index];
    s.loop(J, [&](const Point &x) {
      V3 X[6], u[6], al[6], be[6], cX[5], cx[5], ca[5], cb[5], sum[5]; x.all(s.P.data(), X); x.all(d, u); x.all(a, al); x.all(b, be); reg(X + 1, x);
      auto go = [&](auto zero, auto make, auto take, auto top) { using T = decltype(zero); V<T> G[5], g[5], SG[5], Sg[5]; T SC[36];
        for (int k = 0; k < 5; k++) for (int i = 0; i < 3; i++) { G[k][i] = T(X[k + 1][i]); g[k][i] = make(k + 1, i); }
        gradient<T>(G, g, s.mat, SG, Sg, SC);
        for (int k = 0; k < 5; k++) for (int i = 0; i < 3; i++) take(k, i, SG[k][i], Sg[k][i]);
        for (int k = 0; k < 36; k++) part.C[k] += x.w * top(SC[k]);
      };
      if (kind == 0) go(D1(), [&](int k, int i) { return D1(X[k][i] + u[k][i], al[k][i]); }, [&](int k, int i, const D1 &G, const D1 &g) { cX[k][i] = G.e; cx[k][i] = g.e; ca[k][i] = g.v; }, [](const D1 &c) { return c.e; });
      if (kind == 1) go(D2(), [&](int k, int i) { return D2(D1(X[k][i] + u[k][i], al[k][i]), D1(be[k][i])); }, [&](int k, int i, const D2 &G, const D2 &g) { cX[k][i] = G.e.e; cx[k][i] = g.e.e; ca[k][i] = g.e.v; cb[k][i] = g.v.e; }, [](const D2 &c) { return c.e.e; });
      if (kind == 2) go(D3(), [&](int k, int i) { return D3(D2(D1(X[k][i], al[k][i]), D1(be[k][i])), D2(u[k][i])); },
                         [&](int k, int i, const D3 &G, const D3 &g) { cX[k][i] = G.e.e.e + g.e.e.e; cx[k][i] = g.v.e.e; ca[k][i] = g.e.e.v; cb[k][i] = g.e.v.e; }, [](const D3 &c) { return c.e.e.e; });
      for (int k = 0; k < 5; k++) { sum[k] = kind == 2 ? cX[k] : cX[k] + cx[k]; part.v += x.w * dot(al[k + 1], ca[k]); }
      x.add(sum, gP, 1, 5); x.add(cx, gd, 1, 5);
      s.weights(x, sum, 1, 5, s.P.data(), X, gw); s.weights(x, cx, 1, 5, d, u, gw); s.weights(x, ca, 1, 5, a, al, gw);
      if (b) s.weights(x, cb, 1, 5, b, be, gw);
    }, [](auto &) {}); });
  joint_adjoint(m, kind, Dd, Da, Db, A); return A.get(); }

In dfint(const Model &m, const In &d_, const In &dP_, const In &dw_) {
  const double *Dd = ptr(d_, 3 * m.nn, "d"), *DP = ptr(dP_, 3 * m.nn, "dP"), *Dw = ptr(dw_, m.nn, "dw"); In f(3 * m.nn, 0.0);
  run(m.surface(), [&](const Job &J) { const Shell &s = m.sh[J.patch]; const double *d = s.loc(Dd), *dP = s.loc(DP), *dw = s.loc(Dw, 1); double *fl = s.loc(f.data()); static thread_local double dR[6][MAXN];
    s.loop(J, [&](const Point &x) { s.dbasis(x, dw, dR); V3 X[5], u[5], X1[5], u1[5], c[5], c1[5]; x.all(s.P.data(), X, 1, 5); x.all(d, u, 1, 5); x.all(dP, X1, 1, 5); reg(X, x); V<D1> G[5], g[5], S[5];
      for (int k = 0; k < 5; k++) for (int a = 0; a < 3; a++) { for (int i = 0; i < x.nen; i++) { X1[k][a] += dR[k + 1][i] * s.P[3 * x.id[i] + a]; u1[k][a] += dR[k + 1][i] * d[3 * x.id[i] + a]; }
        G[k][a] = D1(X[k][a], X1[k][a]); g[k][a] = D1(X[k][a] + u[k][a], X1[k][a] + u1[k][a]); }
      gradient<D1>(G, g, s.mat, nullptr, S); for (int k = 0; k < 15; k++) { c[k / 3][k % 3] = S[k / 3][k % 3].v; c1[k / 3][k % 3] = S[k / 3][k % 3].e; }
      x.add(c1, fl, 1, 5); for (int k = 0; k < 5; k++) for (int i = 0; i < x.nen; i++) for (int a = 0; a < 3; a++) fl[3 * x.id[i] + a] += x.w * dR[k + 1][i] * c[k][a]; }, [](auto &) {}); });
  joint_dfint(m, Dd, DP, Dw, f.data()); return f; }
