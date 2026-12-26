// Mean forces of a time step (motion.hpp) and forces that depend on the rate of the strains, with their derivatives
#include "assemble.hpp"
#include "motion.hpp"

// two states of a shell at a point: strains weighted by w0, w1, the mean state, and the reverse through both
struct Two {
  V3 G[5], g[2][5]; double y[2][3][2] = {}, s[2][6], w[2]; bool thick, same; Surface<double> S[2]; Mean<double> M; Frame<double> R; Forms<double> F; double t[3][3], Ch[6][6];
  // same: one state, given by d1
  void set(const Shell &s_, const Point &x, const double *d0, const double *d1, double w0, double w1, const Material &m) {
    thick = s_.thick; same = d0 == d1; w[0] = w0; w[1] = w1; x.all(s_.P.data(), G, 1, 5); reg(G, x); const double *d[2] = {d0, d1};
    F = forms(G); R = frame(G, F, m); ::iga::turn(R.c, t); stiffness(t, F.j, m, Ch);
    for (int i = same ? 1 : 0; i < 2; i++) { x.all(s_.loc(d[i]), g[i], 1, 5); for (int k = 0; k < 5; k++) g[i][k] += G[k]; if (thick) x.shear(s_.shear(d[i]), y[i]); const double(*yi)[2] = thick ? y[i] : nullptr;
      S[i] = surface(g[i], yi ? yi[0] : nullptr); V3 v; strain(F, g[i], S[i].f, yi, s[i], v); }
    if (same) { std::copy(g[1], g[1] + 5, g[0]); std::copy(&y[1][0][0], &y[1][0][0] + 6, &y[0][0][0]); std::copy(s[1], s[1] + 6, s[0]); S[0] = S[1]; }
    for (int k = 0; k < 5; k++) M.g[k] = (g[0][k] + g[1][k]) * 0.5; M.t = (S[0].t + S[1].t) * 0.5; M.frame(); }
  const double (*shear(const double (*z)[2]) const)[2] { return thick ? z : nullptr; }
  void mean(double *e) const { for (int k = 0; k < 6; k++) e[k] = w[0] * s[0][k] + w[1] * s[1][k]; }
  void apply(const double *e, double *N) const { for (int i = 0; i < 6; i++) { N[i] = 0; for (int k = 0; k < 6; k++) N[i] += Ch[i][k] * e[k]; } }
  void heat(const double *h, double *N) const { for (int i = 0; i < 6; i++) { N[i] = 0; for (int k = 0; k < 3; k++) N[i] += t[k][i % 3] * h[i / 3 * 3 + k] * F.j; } }
  // J c' S c y: the forces of the shear strains
  void slide(const Material &m, const double *z, double *q) const { double l[2], n[2]; for (int i = 0; i < 2; i++) l[i] = R.c[i][0] * z[0] + R.c[i][1] * z[1]; for (int i = 0; i < 2; i++) n[i] = (m.S[i][0] * l[0] + m.S[i][1] * l[1]) * F.j; for (int a = 0; a < 2; a++) q[a] = R.c[0][a] * n[0] + R.c[1][a] * n[1]; }
  // derivatives of N . (weighted strains) and of a function with the derivatives (Mb, tb) to the mean state, to the two states i
  void split(int i, const double *N, const V3 *Mb, const V3 &tb, V3 *out, double (*yb)[2]) const {
    if (N) { double n[6]; for (int k = 0; k < 6; k++) n[k] = w[i] * N[k]; strain_t<double>(g[i], S[i].f, shear(y[i]), S[i].v, n, out, yb); }
    if (Mb) { for (int k = 0; k < 5; k++) out[k] += Mb[k] * 0.5; director_t<double>(g[i], thick ? y[i][0] : nullptr, S[i], tb * 0.5, out, yb[0]); } } };

// mean force of the step from d0 to d1, with the stresses of the strains w0 e0 + w1 e1; heat as in fint
In mean_fint(const Model &m, const In &d0_, const In &d1_, double w0, double w1, bool heat) {
  const double *d0 = ptr(d0_, m.nd, "d0"), *d1 = ptr(d1_, m.nd, "d1"); In f(m.nd, 0.0);
  run(m.surface(), [&](const Job &J) { const Shell &s = m.sh[J.patch]; double *fl = s.loc(f.data()), *fy = s.shear(f.data());
    s.loop(J, [&](const Point &x) { Two q; const Material &M = s.law(x); q.set(s, x, d0, d1, w0, w1, M); double e[6], N[6], cy[3][2] = {}; V3 c[5]; if (heat) q.heat(M.heat, N); else { q.mean(e); q.apply(e, N); } force_of(q.M, N, c, fy ? cy : nullptr);
      if (fy && !heat) { const double z[2] = {w0 * q.y[0][0][0] + w1 * q.y[1][0][0], w0 * q.y[0][0][1] + w1 * q.y[1][0][1]}; double n[2]; q.slide(M, z, n); for (int a = 0; a < 2; a++) cy[0][a] += n[a]; }
      x.add(c, fl, 1, 5); if (fy) x.add_shear(cy, fy); }, [](auto &) {}); });
  if (!heat) joint_mean_fint(m, d0, d1, f.data()); flux_mean_fint(m, d0, d1, f.data(), heat);
  return f; }

// its derivative with respect to d1, not symmetric
py::tuple mean_tangent(const Model &m, const In &d0_, const In &d1_, double w0, double w1, bool heat) {
  const double *d0 = ptr(d0_, m.nd, "d0"), *d1 = ptr(d1_, m.nd, "d1"); auto data = m.zeros(); double *dat = data.mutable_data();
  m.assemble(m.surface(true), dat, 5, 1, 3, false, [&](const Shell &s, const Point &x, double *H, double *) { Two q; const Material &M = s.law(x); q.set(s, x, d0, d1, w0, w1, M); double e[6], N[6]; const int n = s.thick ? 21 : 15; if (heat) q.heat(M.heat, N); else { q.mean(e); q.apply(e, N); }
    for (int i = 0; i < n; i++) { V3 a[5], Mb[5], out[5]; double z[3][2] = {}, yb[3][2] = {}, B[6]; (i < 15 ? a[i / 3][i % 3] : z[(i - 15) / 2][(i - 15) % 2]) = 1; const Strains E = strains_of(q.M, a, q.shear(z)); const V3 tb = back(q.M, a, E, N, Mb); q.apply(E.e, B); q.split(1, heat ? nullptr : B, Mb, tb, out, yb);
      if (s.thick && !heat && (i == 15 || i == 16)) { double r[2]; q.slide(M, z[0], r); for (int k = 0; k < 2; k++) yb[0][k] += w1 * r[k]; }
      for (int k = 0; k < 15; k++) H[i * n + k] = out[k / 3][k % 3]; if (s.thick) for (int k = 0; k < 6; k++) H[i * n + 15 + k] = yb[k / 2][k % 2]; } });
  if (!heat) joint_mean_tangent(m, d0, d1, dat); { In mid(m.nd); for (int i = 0; i < m.nd; i++) mid[i] = 0.5 * (d0[i] + d1[i]); flux_only(m, {0, mid.data(), nullptr, nullptr, nullptr, false, heat, d0, d1}, dat); }
  return m.csr(data); }

static V3 raise_flat(const V3 *G, const Forms<double> &F, const double *y) { return cross(G[1] * y[0] - G[0] * y[1], F.a3) * F.i; }      // y_al a^al
// derivatives with respect to the reference and to the section of  N . E + J (c y)' S (c z), where N = Ch s are the forces of the strains s and E other strains: the mixed derivative of the energy along both. The place of s that depends on the
// reference is its part -q(G) times the factor `own`. The energy takes only shear strains below 1, and rates may be larger: s and ys are made smaller by the factor f, the results larger
static void by_reference(const Two &q, const Shell &sh, const Point &x, const Material &M, const double *s, const double *E, const double *ys, const double *yE, double own, bool heat, V3 *SG, double *tab, double *C, double *S) {
  V<D1> G[5], g[5], dG[5], dg[5]; D1 y[3][2], Sy[3][2], more[6], l[6], SC[36], SS[4]; const bool th = q.thick && !heat; V<D1> v; for (int k = 0; k < 5; k++) g[k] = G[k] = V<D1>(q.G[k]);
  double f = 1; if (th) { const V3 z = raise_flat(q.G, q.F, ys); f = 1 / (1 + 10 * std::sqrt(dot(z, z))); for (int a = 0; a < 2; a++) y[0][a] = D1(ys[a] * f, yE[a]); } const double b = 1 / f;
  const Forms<D1> F = forms(G); strain<D1>(F, g, F, th ? y : nullptr, l, v); for (int k = 0; k < 6; k++) more[k] = D1(s[k] * f, E[k]) - l[k];
  gradient<D1>(G, g, th ? y : nullptr, M, dG, dg, Sy, SC, SS, nullptr, more, nullptr, heat ? M.heat : nullptr); for (int k = 0; k < 15; k++) SG[k / 3][k % 3] = dG[k / 3][k % 3].e * b;
  if (b != own) { double N[6]; q.apply(E, N); for (double &n : N) n *= b - own; V3 r[5]; forms_t<double>(q.G, q.F, N, r); for (int k = 0; k < 5; k++) SG[k] += r[k]; }      // take back what belongs to -q(G)
  if (!tab) { for (int k = 0; k < 36; k++) C[k] += x.w * b * SC[k].e; if (th) for (int k = 0; k < 4; k++) S[k] += x.w * b * SS[k].e; return; }
  if (heat) { for (int k = 0; k < 6; k++) tab[k] += x.w * SC[k].e; return; }
  for (int i = 0, n = 0; i < 6; i++) for (int k = i; k < 6; k++, n++) tab[n] += x.w * b * (SC[6 * i + k].e + (i == k ? 0.0 : SC[6 * k + i].e)); if (th) for (int k = 0; k < 4; k++) tab[21 + (k + 1) / 2] += x.w * b * SS[k].e; }

// derivatives of a . mean_fint(d0, d1): those with respect to d1 in the place of d, and those to d0 besides. rate: of the force of the rates a . rate_fint(d1, d0), where the field d0 is the velocity; that with respect to it is zero here
static py::tuple two_adjoint(const Model &m, const In &d0_, const In &d1_, const In &a_, double w0, double w1, bool heat, bool rate) {
  const double *D0 = ptr(d0_, m.nd, "d0"), *D1_ = ptr(d1_, m.nd, "d1"), *Da = ptr(a_, m.nd, "a"); const auto jobs = m.surface(); Adj A(m, jobs, true); In first(m.nd, 0.0);
  run(jobs, [&](const Job &J) { const Shell &s = m.sh[J.patch]; const double *d[2] = {s.loc(D0), s.loc(D1_)}, *a = s.loc(Da); double *gP = s.loc(A.P.data()), *gw = s.loc(A.w.data(), 1), *gd[2] = {s.loc(first.data()), s.loc(A.d.data())}, *gy[2] = {s.shear(first.data()), s.shear(A.d.data())}; auto &part = A.part[J.index];
    s.loop(J, [&](const Point &x) { Two q; const Material &M = s.law(x); q.set(s, x, rate ? D1_ : D0, D1_, w0, w1, M); V3 X[6], u[2][6], al[6], ca[5], cv[5], cg[2][5], SG[5], Mb[5]; double ay[3][2] = {}, vy[3][2] = {}, ka[3][2] = {}, kv[3][2] = {}, kg[2][3][2] = {}, e[6], N[6], B[6], ys[2] = {};
      x.all(s.P.data(), X); x.all(a, al); for (int i = 0; i < 2; i++) x.all(d[i], u[i]); if (s.thick) x.shear(s.shear(Da), ay); const Strains E = strains_of(q.M, al + 1, q.shear(ay)); double dens = 0;
      if (rate) { if (s.thick) x.shear(s.shear(D0), vy); const Strains V = strains_of(q.M, u[0] + 1, q.shear(vy)); std::copy(V.e, V.e + 6, e); ys[0] = vy[0][0]; ys[1] = vy[0][1]; q.apply(e, N); q.apply(E.e, B); const V3 t = back(q.M, al + 1, E, N, Mb) + back(q.M, u[0] + 1, V, B, Mb); q.split(0, nullptr, Mb, t, cg[1], kg[1]); q.split(1, nullptr, Mb, t, cg[1], kg[1]);
        force_of(q.M, B, cv, q.thick ? kv : nullptr); if (s.thick) { double r[2]; q.slide(M, ay[0], r); for (int k = 0; k < 2; k++) kv[0][k] += r[k]; } }
      else { q.mean(e); if (heat) q.heat(M.heat, N); else { q.apply(e, N); q.apply(E.e, B); } const V3 t = back(q.M, al + 1, E, N, Mb); for (int i = 0; i < 2; i++) q.split(i, heat ? nullptr : B, Mb, t, cg[i], kg[i]);
        if (s.thick && !heat) { double r[2]; q.slide(M, ay[0], r); for (int i = 0; i < 2; i++) for (int k = 0; k < 2; k++) kg[i][0][k] += q.w[i] * r[k]; for (int k = 0; k < 2; k++) ys[k] = w0 * q.y[0][0][k] + w1 * q.y[1][0][k]; } }
      force_of(q.M, N, ca, q.thick ? ka : nullptr); if (s.thick && !heat) { double r[2]; q.slide(M, ys, r); for (int k = 0; k < 2; k++) ka[0][k] += r[k]; }
      double zero[6] = {}; by_reference(q, s, x, M, heat ? zero : e, E.e, ys, ay[0], heat ? 1.0 : rate ? 0.0 : w0 + w1, heat, SG, A.section(J.patch, x), part.C, part.S);
      for (int k = 0; k < 5; k++) { dens += dot(al[k + 1], ca[k]); SG[k] += cg[0][k] + cg[1][k]; } if (s.thick) for (int k = 0; k < 6; k++) dens += ay[k / 2][k % 2] * ka[k / 2][k % 2];
      part.v += x.w * dens; A.at(J.patch, x, dens); x.add(SG, gP, 1, 5); s.weights(x, SG, 1, 5, s.P.data(), X, gw); s.weights(x, ca, 1, 5, a, al, gw); if (rate) s.weights(x, cv, 1, 5, d[0], u[0], gw);
      for (int i = rate; i < 2; i++) { x.add(cg[i], gd[i], 1, 5); s.weights(x, cg[i], 1, 5, d[i], u[i], gw); }
      if (!s.thick) return;
      s.weights(x, ka, s.shear(Da), ay, gw); if (rate) s.weights(x, kv, s.shear(D0), vy, gw); for (int i = rate; i < 2; i++) { x.add_shear(kg[i], gy[i]); s.weights(x, kg[i], s.shear(i ? D1_ : D0), q.y[i], gw); }
    }, [](auto &) {}); });
  const size_t links = A.points.size(); if (!heat && !rate) joint_mean_adjoint(m, D0, D1_, Da, A, first.data()); if (!rate) flux_mean_adjoint(m, D0, D1_, Da, A, first.data(), links, heat);
  if (rate) { A.points.assign(0, 0.0); }
  return py::make_tuple(A.get(), out(first)); }
py::tuple mean_adjoint(const Model &m, const In &d0, const In &d1, const In &a, double w0, double w1, bool heat) { return two_adjoint(m, d0, d1, a, w0, w1, heat, false); }

// force of the stresses C e'(d) v, which the rate of the strains causes: B(d)' C B(d) v. Joints have none
In rate_fint(const Model &m, const In &d_, const In &v_) {
  const double *d = ptr(d_, m.nd, "d"), *v = ptr(v_, m.nd, "v"); In f(m.nd, 0.0);
  run(m.surface(), [&](const Job &J) { const Shell &s = m.sh[J.patch]; double *fl = s.loc(f.data()), *fy = s.shear(f.data());
    s.loop(J, [&](const Point &x) { Two q; const Material &M = s.law(x); q.set(s, x, d, d, 0, 1, M); V3 u[5], c[5]; double vy[3][2] = {}, cy[3][2] = {}, N[6]; x.all(s.loc(v), u, 1, 5); if (fy) x.shear(s.shear(v), vy); q.apply(strains_of(q.M, u, q.shear(vy)).e, N); force_of(q.M, N, c, fy ? cy : nullptr);
      if (fy) { double n[2]; q.slide(M, vy[0], n); for (int a = 0; a < 2; a++) cy[0][a] += n[a]; } x.add(c, fl, 1, 5); if (fy) x.add_shear(cy, fy); }, [](auto &) {}); });
  return f; }
// its derivative with respect to v, the stiffness of the material, symmetric; or with respect to d
py::tuple rate_tangent(const Model &m, const In &d_, const In &v_, bool by_d) {
  const double *d = ptr(d_, m.nd, "d"), *v = ptr(v_, m.nd, "v", !by_d); auto data = m.zeros(); double *dat = data.mutable_data();
  m.assemble(m.surface(true), dat, 5, 1, 3, !by_d, [&](const Shell &s, const Point &x, double *H, double *) { Two q; const Material &M = s.law(x); q.set(s, x, d, d, 0, 1, M); const int n = s.thick ? 21 : 15; V3 u[5]; double vy[3][2] = {}, N[6]; Strains V;
    if (by_d) { x.all(s.loc(v), u, 1, 5); if (s.thick) x.shear(s.shear(v), vy); V = strains_of(q.M, u, q.shear(vy)); q.apply(V.e, N); }
    for (int i = 0; i < n; i++) { V3 a[5], out[5]; double z[3][2] = {}, yb[3][2] = {}, B[6]; (i < 15 ? a[i / 3][i % 3] : z[(i - 15) / 2][(i - 15) % 2]) = 1; const Strains E = strains_of(q.M, a, q.shear(z)); q.apply(E.e, B);
      if (by_d) { V3 Mb[5]; const V3 t = back(q.M, a, E, N, Mb) + back(q.M, u, V, B, Mb); q.split(0, nullptr, Mb, t, out, yb); q.split(1, nullptr, Mb, t, out, yb); }
      else { force_of(q.M, B, out, s.thick ? yb : nullptr); if (i == 15 || i == 16) { double r[2]; q.slide(M, z[0], r); for (int k = 0; k < 2; k++) yb[0][k] += r[k]; } }
      for (int k = 0; k < 15; k++) H[i * n + k] = out[k / 3][k % 3]; if (s.thick) for (int k = 0; k < 6; k++) H[i * n + 15 + k] = yb[k / 2][k % 2]; } });
  return m.csr(data); }
py::tuple rate_adjoint(const Model &m, const In &d, const In &a, const In &v) { return py::tuple(two_adjoint(m, v, d, a, 0, 1, false, true)[0]); }
