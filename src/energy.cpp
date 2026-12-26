// Internal force, tangent and geometric stiffness, and their derivatives with respect to the control points
#include "assemble.hpp"

// deformed and reference geometry and the shear strains at a point
struct Fields { V3 G[5], g[5]; double y[3][2]; const double (*py)[2]; };
static void fields(const Shell &s, const Point &x, const double *D, Fields &f) {
  x.all(s.P.data(), f.G, 1, 5); x.all(s.loc(D), f.g, 1, 5); reg(f.G, x); for (int k = 0; k < 5; k++) f.g[k] += f.G[k]; f.py = nullptr; if (s.thick) { x.shear(s.shear(D), f.y); f.py = f.y; } }
template <class T> static const T (*opt(bool on, const T (*y)[2]))[2] { return on ? y : nullptr; }
// hessian of the size that the theory needs, handed over as a flat array of numbers T
template <class T, class F> static void hess(const Shell &s, const Point &x, const V<T> *G, const V<T> *g, const T (*y)[2], F take, const T *sm = nullptr, bool heat = false) {
  const Material &M = s.law(x); const double *t = heat ? M.heat : nullptr;
  if (s.thick) { T h[21][21]; hessian<21, T>(G, g, y, M, h, sm, t); for (int k = 0; k < 441; k++) take(k, h[k / 21][k % 21]); }
  else { T h[15][15]; hessian<15, T>(G, g, nullptr, M, h, sm, t); for (int k = 0; k < 225; k++) take(k, h[k / 15][k % 15]); } }

// heat: the force of the temperature, the gradient of the integral of heat . strains, in the place of the internal force; likewise in all functions below. Joints have none
In fint(const Model &m, const In &d_, bool heat) {
  const double *D = ptr(d_, m.nd, "d"); In f(m.nd, 0.0);
  const auto jobs = m.surface(true); std::vector<In> own(jobs.size()), ownY(jobs.size());
  run(jobs, [&](const Job &J) { const Shell &s = m.sh[J.patch]; double *fl = s.loc(f.data()), *fy = s.shear(f.data()); if (J.own) { own[J.index].assign(3 * s.nn, 0.0); fl = own[J.index].data(); if (fy) { ownY[J.index].assign(2 * s.nn, 0.0); fy = ownY[J.index].data(); } }
    s.loop(J, [&](const Point &x) { Fields q; fields(s, x, D, q); V3 c[5]; double cy[3][2] = {}; const Material &M = s.law(x); gradient<double>(q.G, q.g, q.py, M, nullptr, c, cy, nullptr, nullptr, nullptr, nullptr, nullptr, heat ? M.heat : nullptr); x.add(c, fl, 1, 5); if (fy) x.add_shear(cy, fy); }, [](auto &) {}); });
  for (auto &J : jobs) if (J.own) { const Shell &s = m.sh[J.patch]; double *a = s.loc(f.data()), *b = s.shear(f.data()); const In &x = own[J.index], &y = ownY[J.index]; for (size_t i = 0; i < x.size(); i++) a[i] += x[i]; for (size_t i = 0; i < y.size(); i++) b[i] += y[i]; }
  if (!heat) joint_fint(m, D, f.data()); else flux_fint(m, D, f.data(), true);
  return f; }

// With the displacements `previous` of the last iteration the forces in the geometric part are those of Newton's method with stresses as independent unknowns
// at the integration points: there the law of the material holds in linearised form, sigma = C (e(d0) + e'(d0) (d - d0)), and the stresses are eliminated
// point by point. The residual and so the solution are unchanged.
py::tuple tangent(const Model &m, const In &d_, const In &prev_, bool heat) {
  const double *D = ptr(d_, m.nd, "d", true), *Q = ptr(prev_, m.nd, "previous", true); auto data = m.zeros(); double *dat = data.mutable_data();
  m.assemble(m.surface(true), dat, 5, 1, 3, true, [&](const Shell &s, const Point &x, double *H, double *) { Fields q; fields(s, x, D, q);
    double e[6]; if (Q) { V<D1> h[5], v; V3 u[5]; double z[3][2]; D1 y[3][2], l[6]; x.all(s.loc(Q), u, 1, 5); for (int k = 0; k < 15; k++) { const double a = q.G[k / 3][k % 3] + u[k / 3][k % 3]; h[k / 3][k % 3] = D1(a, q.g[k / 3][k % 3] - a); }
      if (s.thick) { x.shear(s.shear(Q), z); for (int k = 0; k < 6; k++) y[k / 2][k % 2] = D1(z[k / 2][k % 2], q.y[k / 2][k % 2] - z[k / 2][k % 2]); }
      const auto F = forms(q.G); Forms<D1> o; for (int i = 0; i < 6; i++) o.q[i] = F.q[i]; strain(o, h, forms(h), opt<D1>(s.thick, y), l, v); for (int i = 0; i < 6; i++) e[i] = l[i].v + l[i].e; }
    hess<double>(s, x, q.G, q.g, q.py, [&](int k, double h) { H[k] = h; }, Q ? e : nullptr, heat); });
  if (!heat) joint_tangent(m, D, Q, dat); else flux_only(m, {0, D, nullptr, nullptr, nullptr, false, true}, dat);
  return m.csr(data); }

// strains linear in the displacements (ends of the numbers h, z), as strains to be added
template <class T> static void linear(const Shell &s, const V<T> *G, const V<T> *h, const T (*z)[2], T *l) { V<T> w; strain(forms(G), h, forms(h), opt<T>(s.thick, z), l, w); }

// the derivative of the tangent along d; stress: only the part of the stresses, without that of the displacements before the buckling
py::tuple geometric(const Model &m, const In &d_, bool stress) {
  const double *D = ptr(d_, m.nd, "d"); auto data = m.zeros(); double *dat = data.mutable_data();
  m.assemble(m.surface(true), dat, 5, 1, 3, true, [&](const Shell &s, const Point &x, double *H, double *) { V<D1> G[5], g[5]; V3 X[5], e[5]; double z[3][2]; D1 y[3][2]; x.all(s.P.data(), X, 1, 5); x.all(s.loc(D), e, 1, 5); reg(X, x);
    for (int k = 0; k < 5; k++) for (int a = 0; a < 3; a++) { G[k][a] = D1(X[k][a]); g[k][a] = D1(X[k][a], e[k][a]); }
    if (s.thick) { x.shear(s.shear(D), z); for (int k = 0; k < 6; k++) y[k / 2][k % 2] = D1(0.0, z[k / 2][k % 2]); }
    D1 l[6]; if (stress) { linear<D1>(s, G, g, y, l); for (int k = 0; k < 5; k++) g[k] = G[k]; for (int k = 0; k < 6; k++) y[k / 2][k % 2] = D1(0.0); }
    hess<D1>(s, x, G, g, y, [&](int k, const D1 &h) { H[k] = h.e; }, stress ? l : nullptr); });
  joint_geometric(m, D, stress, dat); return m.csr(data); }

// changes of the geometry, the displacements and the shear strains at a point along (dP, dw, dd)
struct Change { V3 X[5], X1[5], u[5], u1[5]; double y[3][2], y1[3][2]; };
static void changes(const Shell &s, const Point &x, const double dR[6][MAXN], const double *D, const double *DP, const double *DD, Change &c) {
  x.all(s.P.data(), c.X, 1, 5); reg(c.X, x); x.all(s.loc(D), c.u, 1, 5); s.change(x, dR, 3, s.P.data(), s.loc(DP), 1, 5, c.X1[0].x); s.change(x, dR, 3, s.loc(D), s.loc(DD), 1, 5, c.u1[0].x);
  if (s.thick) { x.shear(s.shear(D), c.y); s.change(x, dR, 2, s.shear(D), s.shear(DD), 0, 3, c.y1[0]); } }

// derivative of the tangent (kind 0) or of the geometric matrix (1, or 2 for the part of the stresses) in the direction (dP, dw, dd)
py::tuple dmatrix(const Model &m, int kind, const In &d_, const In &dP_, const In &dw_, const In &dd_, bool heat) {
  const double *Dd = ptr(d_, m.nd, "d", true), *DP = ptr(dP_, 3 * m.nn, "dP"), *Dw = ptr(dw_, m.nn, "dw"), *Dq = ptr(dd_, m.nd, "dd", true); auto data = m.zeros(); double *dat = data.mutable_data();
  bool fixed = true; for (double v : dw_) fixed = fixed && v == 0;      // constant functions: only R' dH R is left, a third of the work
  m.assemble(m.surface(true), dat, 5, 1, 3, fixed, [&](const Shell &s, const Point &x, double *H, double *dH) { static thread_local double dR[6][MAXN]; s.dbasis(x, s.loc(Dw, 1), dR); Change c; changes(s, x, dR, Dd, DP, Dq, c); const int N = s.thick ? 441 : 225;
    if (!kind) { V<D1> G[5], g[5]; D1 y[3][2]; for (int k = 0; k < 5; k++) for (int a = 0; a < 3; a++) { G[k][a] = D1(c.X[k][a], c.X1[k][a]); g[k][a] = D1(c.X[k][a] + c.u[k][a], c.X1[k][a] + c.u1[k][a]); }
      if (s.thick) for (int k = 0; k < 6; k++) y[k / 2][k % 2] = D1(c.y[k / 2][k % 2], c.y1[k / 2][k % 2]);
      hess<D1>(s, x, G, g, y, [&](int k, const D1 &h) { H[k] = h.v; dH[k] = h.e; }, nullptr, heat); }
    else { V<D2> G[5], g[5]; D2 y[3][2]; for (int k = 0; k < 5; k++) for (int a = 0; a < 3; a++) { G[k][a] = D2(D1(c.X[k][a], c.X1[k][a]), D1(0.0)); g[k][a] = D2(D1(c.X[k][a], c.X1[k][a]), D1(c.u[k][a], c.u1[k][a])); }
      if (s.thick) for (int k = 0; k < 6; k++) y[k / 2][k % 2] = D2(D1(0.0), D1(c.y[k / 2][k % 2], c.y1[k / 2][k % 2]));
      D2 l[6]; if (kind == 2) { linear<D2>(s, G, g, y, l); for (int k = 0; k < 5; k++) g[k] = G[k]; for (int k = 0; k < 6; k++) y[k / 2][k % 2] = D2(0.0); }
      hess<D2>(s, x, G, g, y, [&](int k, const D2 &h) { H[k] = h.e.v; dH[k] = h.e.e; }, kind == 2 ? l : nullptr); }
    if (fixed) std::copy(dH, dH + N, H);
  }, fixed ? nullptr : Dw);
  if (!heat) joint_dmatrix(m, kind, Dd, DP, Dw, Dq, dat); else flux_only(m, {1, Dd, DP, Dw, Dq, false, true}, dat);
  return m.csr(data); }

// kind 0: a . fint(d);  1: a' KT(d) b;  2: a' KG(d) b;  3: the same with the part of the stresses only. The latter is l(d) . C . e_ab with the linear strains l and the second
// derivative e_ab of the strains: the energy of the strains e(a, b) + t l has it as a mixed derivative, and l depends on the displacements and the geometry
// 4: the derivative of a' KT(d) b along c, for any d: the third derivative of the energy; that with respect to d is then the fourth derivative along a, b and c
py::tuple adjoint(const Model &m, int kind, const In &d_, const In &a_, const In &b_, const In &c_, bool heat) {
  const double *Dd = ptr(d_, m.nd, "d", kind == 1), *Da = ptr(a_, m.nd, "a"), *Db = ptr(b_, m.nd, "b", kind == 0), *Dc = ptr(c_, m.nd, "c", kind != 4); const auto jobs = m.surface(true); Adj A(m, jobs, true); struct Own { In P, w, d, y; }; std::vector<Own> own(jobs.size());
  run(jobs, [&](const Job &J) { const Shell &s = m.sh[J.patch]; const double *d = s.loc(Dd), *a = s.loc(Da), *b = s.loc(Db), *c = s.loc(Dc); double *gP = s.loc(A.P.data()), *gw = s.loc(A.w.data(), 1), *gd = s.loc(A.d.data()), *gsh = s.shear(A.d.data()); auto &part = A.part[J.index];
    if (J.own) { Own &o = own[J.index]; o.P.assign(3 * s.nn, 0.0); o.w.assign(s.nn, 0.0); o.d.assign(3 * s.nn, 0.0); gP = o.P.data(); gw = o.w.data(); gd = o.d.data(); if (s.thick) { o.y.assign(2 * s.nn, 0.0); gsh = o.y.data(); } }
    s.loop(J, [&](const Point &x) {
      V3 X[6], u[6], al[6], be[6], ga[6], cX[5], cx[5], ca[5], cb[5], cc[5], sum[5]; x.all(s.P.data(), X); x.all(d, u); x.all(a, al); x.all(b, be); x.all(c, ga); reg(X + 1, x);
      const Material &M = s.law(x); double *tab = A.section(J.patch, x);
      double y[3][2], ay[3][2], by[3][2], gy[3][2], ky[3][2], ka[3][2], kb[3][2], kc[3][2]; if (s.thick) { x.shear(s.shear(Dd), y); x.shear(s.shear(Da), ay); x.shear(s.shear(Db), by); x.shear(s.shear(Dc), gy); }
      auto go = [&](auto zero, auto make, auto take, auto top) { using T = decltype(zero); V<T> G[5], g[5], SG[5], Sg[5]; T SC[36], SS[4], z[3][2], Sy[3][2], more[6], Sm[6]; double skip; V<D1> h[5], H0[5], Sh[5]; D1 w[3][2], Sw[3][2], lin[6], lam[6];
        for (int k = 0; k < 5; k++) for (int i = 0; i < 3; i++) { G[k][i] = T(X[k + 1][i]); g[k][i] = make(X[k + 1][i], u[k + 1][i], al[k + 1][i], be[k + 1][i], ga[k + 1][i]); }
        if (s.thick) for (int k = 0; k < 6; k++) z[k / 2][k % 2] = make(0.0, y[k / 2][k % 2], ay[k / 2][k % 2], by[k / 2][k % 2], gy[k / 2][k % 2]);
        if constexpr (std::is_same_v<T, D3>) if (kind == 3) { for (int k = 0; k < 15; k++) { H0[k / 3][k % 3] = D1(X[k / 3 + 1][k % 3]); h[k / 3][k % 3] = D1(X[k / 3 + 1][k % 3], u[k / 3 + 1][k % 3]); } if (s.thick) for (int k = 0; k < 6; k++) w[k / 2][k % 2] = D1(0.0, y[k / 2][k % 2]);
          linear<D1>(s, H0, h, w, lin); for (int k = 0; k < 6; k++) more[k] = D3(D2(0.0), D2(lin[k].e)); }
        gradient<T>(G, g, opt<T>(s.thick, z), M, SG, Sg, Sy, SC, SS, nullptr, kind == 3 ? more : nullptr, Sm, heat ? M.heat : nullptr);
        for (int k = 0; k < 5; k++) for (int i = 0; i < 3; i++) take(SG[k][i], Sg[k][i], cX[k][i], cx[k][i], ca[k][i], cb[k][i], cc[k][i]);
        if (!tab) for (int k = 0; k < 36; k++) part.C[k] += x.w * top(SC[k]);
        else if (heat) for (int k = 0; k < 6; k++) tab[k] += x.w * top(SC[k]);
        else for (int i = 0, n = 0; i < 6; i++) for (int k = i; k < 6; k++, n++) tab[n] += x.w * (top(SC[6 * i + k]) + (i == k ? 0.0 : top(SC[6 * k + i])));
        if (s.thick) { for (int k = 0; k < 6; k++) { const int i = k / 2, j = k % 2; take(T(0.0), Sy[i][j], skip, ky[i][j], ka[i][j], kb[i][j], kc[i][j]); } if (!tab) for (int k = 0; k < 4; k++) part.S[k] += x.w * top(SS[k]); else if (!heat) for (int k = 0; k < 4; k++) tab[21 + (k + 1) / 2] += x.w * top(SS[k]); }
        if constexpr (std::is_same_v<T, D3>) if (kind == 3) { for (int k = 0; k < 6; k++) lam[k] = D1(Sm[k].v.e.e); const auto f = forms(h); V<D1> v; D1 l[6]; strain(f, h, f, opt<D1>(s.thick, w), l, v); strain_t(h, f, opt<D1>(s.thick, w), v, lam, Sh, Sw);
          for (int k = 0; k < 15; k++) { cx[k / 3][k % 3] = Sh[k / 3][k % 3].v; cX[k / 3][k % 3] += Sh[k / 3][k % 3].e; } if (s.thick) for (int k = 0; k < 6; k++) ky[k / 2][k % 2] = Sw[k / 2][k % 2].v; }
      };
      if (kind == 0) go(D1(), [](double X, double u, double a, double, double) { return D1(X + u, a); }, [](const D1 &G, const D1 &g, double &cX, double &cx, double &ca, double &cb, double &) { cX = G.e; cx = g.e; ca = g.v; cb = 0; }, [](const D1 &c) { return c.e; });
      if (kind == 1) go(D2(), [](double X, double u, double a, double b, double) { return D2(D1(X + u, a), D1(b)); }, [](const D2 &G, const D2 &g, double &cX, double &cx, double &ca, double &cb, double &) { cX = G.e.e; cx = g.e.e; ca = g.e.v; cb = g.v.e; }, [](const D2 &c) { return c.e.e; });
      if (kind == 2) go(D3(), [](double X, double u, double a, double b, double) { return D3(D2(D1(X, a), D1(b)), D2(u)); },
                         [](const D3 &G, const D3 &g, double &cX, double &cx, double &ca, double &cb, double &) { cX = G.e.e.e + g.e.e.e; cx = g.v.e.e; ca = g.e.e.v; cb = g.e.v.e; }, [](const D3 &c) { return c.e.e.e; });
      if (kind == 3) go(D3(), [](double X, double, double a, double b, double) { return D3(D2(D1(X, a), D1(b)), D2(0.0)); },
                         [](const D3 &G, const D3 &g, double &cX, double &, double &ca, double &cb, double &) { cX = G.e.e.e + g.e.e.e; ca = g.e.e.v; cb = g.e.v.e; }, [](const D3 &c) { return c.e.e.e; });
      if (kind == 4) go(D3(), [](double X, double u, double a, double b, double c) { return D3(D2(D1(X + u, a), D1(b)), D2(c)); },
                         [](const D3 &G, const D3 &g, double &cX, double &cx, double &ca, double &cb, double &cc) { cX = G.e.e.e + g.e.e.e; cx = g.e.e.e; ca = g.e.e.v; cb = g.e.v.e; cc = g.v.e.e; }, [](const D3 &c) { return c.e.e.e; });
      double dens = 0; for (int k = 0; k < 5; k++) { sum[k] = kind > 1 ? cX[k] : cX[k] + cx[k]; dens += dot(al[k + 1], ca[k]); }
      if (s.thick) for (int k = 0; k < 6; k++) dens += ay[k / 2][k % 2] * ka[k / 2][k % 2];
      part.v += x.w * dens; A.at(J.patch, x, dens);
      x.add(sum, gP, 1, 5); x.add(cx, gd, 1, 5);
      s.weights(x, sum, 1, 5, s.P.data(), X, gw); s.weights(x, cx, 1, 5, d, u, gw); s.weights(x, ca, 1, 5, a, al, gw);
      if (b) s.weights(x, cb, 1, 5, b, be, gw);
      if (c) s.weights(x, cc, 1, 5, c, ga, gw);
      if (!s.thick) return;
      x.add_shear(ky, gsh); s.weights(x, ky, s.shear(Dd), y, gw); s.weights(x, ka, s.shear(Da), ay, gw); if (b) s.weights(x, kb, s.shear(Db), by, gw); if (c) s.weights(x, kc, s.shear(Dc), gy, gw);
    }, [](auto &) {}); });
  for (auto &J : jobs) if (J.own) { const Shell &s = m.sh[J.patch]; Own &o = own[J.index]; auto to = [](const In &x, double *y) { for (size_t i = 0; i < x.size(); i++) y[i] += x[i]; }; to(o.P, s.loc(A.P.data())); to(o.w, s.loc(A.w.data(), 1)); to(o.d, s.loc(A.d.data())); to(o.y, s.shear(A.d.data())); }
  if (!heat) joint_adjoint(m, kind, Dd, Da, Db, A, false, Dc); else flux_adjoint(m, kind, Dd, Da, Db, Dc, A, 0, true);
  return A.get(); }

In dfint(const Model &m, const In &d_, const In &dP_, const In &dw_, bool heat) {
  const double *Dd = ptr(d_, m.nd, "d"), *DP = ptr(dP_, 3 * m.nn, "dP"), *Dw = ptr(dw_, m.nn, "dw"); In f(m.nd, 0.0);
  run(m.surface(), [&](const Job &J) { const Shell &s = m.sh[J.patch]; double *fl = s.loc(f.data()), *fy = s.shear(f.data()); static thread_local double dR[6][MAXN];
    s.loop(J, [&](const Point &x) { s.dbasis(x, s.loc(Dw, 1), dR); Change q; changes(s, x, dR, Dd, DP, nullptr, q); V3 c[5], c1[5]; V<D1> G[5], g[5], S[5]; D1 y[3][2], Sy[3][2];
      for (int k = 0; k < 5; k++) for (int a = 0; a < 3; a++) { G[k][a] = D1(q.X[k][a], q.X1[k][a]); g[k][a] = D1(q.X[k][a] + q.u[k][a], q.X1[k][a] + q.u1[k][a]); }
      if (fy) for (int k = 0; k < 6; k++) y[k / 2][k % 2] = D1(q.y[k / 2][k % 2], q.y1[k / 2][k % 2]);
      const Material &M = s.law(x); gradient<D1>(G, g, opt<D1>(fy, y), M, nullptr, S, Sy, nullptr, nullptr, nullptr, nullptr, nullptr, heat ? M.heat : nullptr); for (int k = 0; k < 15; k++) { c[k / 3][k % 3] = S[k / 3][k % 3].v; c1[k / 3][k % 3] = S[k / 3][k % 3].e; }
      x.add(c1, fl, 1, 5); for (int k = 0; k < 5; k++) for (int i = 0; i < x.nen; i++) for (int a = 0; a < 3; a++) fl[3 * x.id[i] + a] += x.w * dR[k + 1][i] * c[k][a];
      if (fy) for (int k = 0; k < 3; k++) for (int i = 0; i < x.nen; i++) for (int a = 0; a < 2; a++) fy[2 * x.id[i] + a] += x.w * (x.R[k][i] * Sy[k][a].e + dR[k][i] * Sy[k][a].v); }, [](auto &) {}); });
  if (!heat) joint_dfint(m, Dd, DP, Dw, f.data()); else flux_dfint(m, Dd, DP, Dw, f.data(), true);
  return f; }

// Strains in the frame f1, f2 (6, and 2 of the transverse shear) and the frame itself (9) at points of a patch, exact or linear in d
template <class F> static void at(const Shell &s, double u, double v, F f) { const Rule A = Rule::point(s.U, s.p, s.nu, u), B = Rule::point(s.W, s.q, s.nv, v); s.loop(Job{0, 0, 0, &A, &B, 0, 1, 0, 1}, f, [](auto &) {}); }
py::tuple strains(const Model &M, int patch, const Arr &uv, const In &d_, bool linear) {
  const Shell &s = M.sh.at(patch); const double *D = ptr(d_, M.nd, "d"); const int m = (int)uv.shape(0), n = s.thick ? 8 : 6; py::array_t<double> e({m, n}), fr({m, 3, 3});
  for (int k = 0; k < m; k++) at(s, uv.at(k, 0), uv.at(k, 1), [&](const Point &x) {
    Fields q; fields(s, x, D, q); double z[6], t[3][3]; V3 v; const Forms<double> F = forms(q.G); const Frame<double> R = frame(q.G, F, s.mat); turn(R.c, t); 
    if (linear) { V<D1> g[5], w; D1 y[3][2], l[6]; for (int i = 0; i < 15; i++) g[i / 3][i % 3] = D1(q.G[i / 3][i % 3], q.g[i / 3][i % 3] - q.G[i / 3][i % 3]); if (s.thick) for (int i = 0; i < 6; i++) y[i / 2][i % 2] = D1(0.0, q.y[i / 2][i % 2]);
      strain(Forms<D1>(), g, forms(g), opt<D1>(s.thick, y), l, w); for (int i = 0; i < 6; i++) z[i] = l[i].e; }
    else strain(F, q.g, forms(q.g), q.py, z, v);
    for (int i = 0; i < 6; i++) { const int a = 3 * (i / 3); e.mutable_at(k, i) = t[i % 3][0] * z[a] + t[i % 3][1] * z[a + 1] + t[i % 3][2] * z[a + 2]; }
    for (int i = 6; i < n; i++) e.mutable_at(k, i) = R.c[i - 6][0] * q.y[0][0] + R.c[i - 6][1] * q.y[0][1];
    for (int i = 0; i < 3; i++) { fr.mutable_at(k, 0, i) = R.f1[i]; fr.mutable_at(k, 1, i) = R.f2[i]; fr.mutable_at(k, 2, i) = F.a3[i]; } });
  return py::make_tuple(e, fr); }

// Derivative of the sum over the points of c . strains (as above), for given coefficients c: one evaluation of the gradient per point
py::tuple strains_adjoint(const Model &M, int patch, const Arr &uv, const Arr &c, const In &d_, bool linear) {
  const Shell &s = M.sh.at(patch); const double *D = ptr(d_, M.nd, "d"), *d = s.loc(D), *dy = s.shear(D); Adj A(M, {}); double *gP = s.loc(A.P.data()), *gw = s.loc(A.w.data(), 1), *gd = s.loc(A.d.data()); const int n = s.thick ? 8 : 6;
  if (c.ndim() != 2 || c.shape(0) != uv.shape(0) || c.shape(1) != n) throw std::invalid_argument("strains: one coefficient per point and strain is needed");
  for (int k = 0; k < (int)uv.shape(0); k++) { double t[8]; for (int i = 0; i < n; i++) t[i] = c.at(k, i);
    at(s, uv.at(k, 0), uv.at(k, 1), [&](const Point &x) { V3 X[6], u[6], cX[5], cx[5]; double y[3][2] = {}, ky[3][2] = {}; x.all(s.P.data(), X); x.all(d, u); reg(X + 1, x); if (dy) x.shear(dy, y);
      auto go = [&](auto zero, auto make, auto take) { using T = decltype(zero); V<T> G[5], g[5], SG[5], Sg[5]; T z[3][2] = {}, Sy[3][2] = {}; double skip;
        for (int j = 0; j < 15; j++) { const int a = j / 3, i = j % 3; G[a][i] = T(X[a + 1][i]); g[a][i] = make(X[a + 1][i], u[a + 1][i]); }
        for (int j = 0; j < 6; j++) z[j / 2][j % 2] = make(0.0, y[j / 2][j % 2]);
        gradient<T>(G, g, opt<T>(dy, z), s.mat, SG, Sg, Sy, nullptr, nullptr, t);
        for (int j = 0; j < 15; j++) take(SG[j / 3][j % 3], Sg[j / 3][j % 3], cX[j / 3][j % 3], cx[j / 3][j % 3]);
        for (int j = 0; j < 6; j++) take(T(0.0), Sy[j / 2][j % 2], skip, ky[j / 2][j % 2]); };
      if (linear) go(D1(), [](double X, double u) { return D1(X, u); }, [](const D1 &G, const D1 &g, double &cX, double &cx) { cX = G.e + g.e; cx = g.v; });
      else go(0.0, [](double X, double u) { return X + u; }, [](double G, double g, double &cX, double &cx) { cX = G + g; cx = g; });
      x.add(cX, gP, 1, 5); x.add(cx, gd, 1, 5); s.weights(x, cX, 1, 5, s.P.data(), X, gw); s.weights(x, cx, 1, 5, d, u, gw);
      if (dy) { x.add_shear(ky, s.shear(A.d.data())); s.weights(x, ky, dy, y, gw); } }); }
  return A.get(); }
