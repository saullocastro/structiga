// Internal force, tangent and geometric stiffness, and their derivatives with respect to the control points
#include "assemble.hpp"
#include "program.hpp"

// deformed and reference geometry and the shear strains at a point
struct Fields { V3 G[5], g[5]; double y[3][2]; const double (*py)[2]; };
static void fields(const Shell &s, const Point &x, const double *D, Fields &f) {
  x.all(s.P.data(), f.G, 1, 5); x.all(s.loc(D), f.g, 1, 5); reg(f.G, x); for (int k = 0; k < 5; k++) f.g[k] += f.G[k]; f.py = nullptr; if (s.thick) { x.shear(s.shear(D), f.y); f.py = f.y; } }
template <class T> static const T (*opt(bool on, const T (*y)[2]))[2] { return on ? y : nullptr; }

// ---- programs ---- What a program reads at a point: reference and four fields with their derivatives, the shear strains of the fields, and the law of the section
struct PatchPoint { V3 X[6], f[4][6]; double y[4][3][2], C[6][6], S[2][2], heat[6]; V3 m;
  void set(const Shell &s, const Point &x, int from = 1) { x.all(s.P.data(), X + from, from, 6 - from); reg(X + 1, x);      // from 0: with the values, for derivatives by the weights
    const Material &M = s.law(x); std::copy(&M.C[0][0], &M.C[0][0] + 36, &C[0][0]); std::copy(&M.S[0][0], &M.S[0][0] + 4, &S[0][0]); std::copy(M.heat, M.heat + 6, heat); m = M.m; }
  void field(const Shell &s, const Point &x, int i, const double *D, int from = 1) { x.all(s.loc(D), f[i] + from, from, 6 - from); if (s.thick) x.shear(s.shear(D), y[i]); } };
// the same numbers as symbols; the entries of a law that are zero everywhere in a patch are left out
struct PatchNames { const Shell &s; static Sym at(int i) { return Sym::of(Graph::now()->input(i)); } static Sym X(int k, int a) { return at(3 * k + a); } static Sym f(int i, int k, int a) { return at(18 + 18 * i + 3 * k + a); } static Sym y(int i, int k, int a) { return at(90 + 6 * i + 2 * k + a); }
  double value(int i) const { const Material &M = s.mat; return i < 36 ? s.table.empty() ? M.C[i / 6][i % 6] : 0.5 : i < 40 ? s.table.empty() ? M.S[(i - 36) / 2][i % 2] : 0.5 : i < 46 ? 0.5 : M.m[i - 46]; }
  Sym num(int i) const { const double v = value(i); return v == 0 || (i > 45 && v == 1) ? Sym(v) : at(114 + i); }
  MaterialOf<Sym> law() const { MaterialOf<Sym> M; for (int i = 0; i < 36; i++) M.C[i / 6][i % 6] = num(i); for (int i = 0; i < 4; i++) M.S[i / 2][i % 2] = num(36 + i); for (int i = 0; i < 6; i++) M.heat[i] = num(40 + i); M.vec = s.mat.vec; for (int i = 0; i < 3; i++) M.m[i] = num(46 + i); return M; }
  std::string key(int what, bool heat) const { std::string k = "surface " + std::to_string(what); k += heat ? 'h' : '-'; k += s.thick ? 'y' : '-'; k += s.mat.vec ? 'v' : '-'; for (int i = 0; i < (s.mat.vec ? 49 : 46); i++) { const double v = value(i); k += v == 0 ? '0' : i > 45 && v == 1 ? '1' : 'x'; } return k; } };
static_assert(sizeof(PatchPoint) == 163 * sizeof(double), "places of the inputs");
static std::vector<int> numbers(const std::vector<Sym> &x) { std::vector<int> r; for (const Sym &s : x) r.push_back(s.i); return r; }
// strains linear in the displacements (ends of the numbers h, z), as strains to be added
template <class T> static void linear(const V<T> *G, const V<T> *h, const T (*z)[2], T *l) { V<T> w; strain(forms(G), h, forms(h), z, l, w); }
// base vectors and shear strains as numbers made of the reference and the fields: make(X, k, a), and shear(k, a)
template <class T> struct PatchState { V<T> G[5], g[5]; T y[3][2]; const T (*py)[2]; template <class A, class B, class C> PatchState(bool thick, A ref, B make, C shear) : py(thick ? y : nullptr) { for (int k = 0; k < 5; k++) for (int a = 0; a < 3; a++) { G[k][a] = ref(k + 1, a); g[k][a] = make(k + 1, a); } for (int k = 0; k < 6; k++) y[k / 2][k % 2] = thick ? shear(k / 2, k % 2) : T(0.0); } };

static std::shared_ptr<const Program> force_program(const Shell &s, bool heat) { const PatchNames N{s}; return program(N.key(0, heat), [&](std::vector<int> &) { const PatchState<Sym> q(s.thick, PatchNames::X, [](int k, int a) { return PatchNames::X(k, a) + PatchNames::f(0, k, a); }, [](int k, int a) { return PatchNames::y(0, k, a); }); const auto M = N.law(); V<Sym> c[5]; Sym cy[3][2];
    gradient<Sym>(q.G, q.g, q.py, M, nullptr, c, cy, nullptr, nullptr, nullptr, nullptr, nullptr, heat ? M.heat : nullptr); std::vector<Sym> out; for (auto &v : c) for (const Sym &x : v.x) out.push_back(x); for (auto &v : cy) for (const Sym &x : v) out.push_back(x); return numbers(out); }); }
// Second derivatives, N x N. Fields: displacements, and their change or those of the last iteration; the change of the reference is field 2. kind 0: tangent; 1: with its change; 2: geometric matrix, 3: with its change, 4 and 5 the same for the part of the stresses
static std::shared_ptr<const Program> matrix_program(const Shell &s, int kind, bool heat, bool mixed) { const PatchNames N{s}; return program(N.key(8 + 2 * kind + mixed, heat), [&](std::vector<int> &) { using D1S = D<Sym>; using D2S = D<D1S>; const Sym o(0.0); const auto M = N.law(); const bool thick = s.thick; const int n = thick ? 21 : 15; std::vector<Sym> out(2 * n * n);
    auto X = [](int k, int a) { return PatchNames::X(k, a); }; auto u = [](int k, int a) { return PatchNames::f(0, k, a); }; auto u1 = [](int k, int a) { return PatchNames::f(1, k, a); }; auto X1 = [](int k, int a) { return PatchNames::f(2, k, a); }; auto y = [](int k, int a) { return PatchNames::y(0, k, a); }; auto y1 = [](int k, int a) { return PatchNames::y(1, k, a); };
    auto run = [&](auto &q, const auto *l, auto put) { using T = std::decay_t<decltype(q.y[0][0])>; auto go = [&](auto size) { constexpr int S = decltype(size)::value; auto h = std::make_unique<T[][S]>(S); hessian<S, T>(q.G, q.g, q.py, M, h.get(), l, heat ? M.heat : nullptr); for (int i = 0; i < S * S; i++) put(i, h[i / S][i % S]); }; if (thick) go(std::integral_constant<int, 21>()); else go(std::integral_constant<int, 15>()); };
    auto still = [&](auto &q, auto *l) { using T = std::decay_t<decltype(q.y[0][0])>; if (kind < 4) return false; linear<T>(q.G, q.g, q.py, l); for (int k = 0; k < 5; k++) q.g[k] = q.G[k]; for (int k = 0; k < 6; k++) q.y[k / 2][k % 2] = T(0.0); return true; };
    if (kind == 0) { PatchState<Sym> q(thick, X, [&](int k, int a) { return X(k, a) + u(k, a); }, y); Sym e[6]; if (mixed) { PatchState<D1S> p(thick, [&](int k, int a) { return D1S(X(k, a)); }, [&](int k, int a) { const Sym v = X(k, a) + u1(k, a); return D1S(v, X(k, a) + u(k, a) - v); }, [&](int k, int a) { return D1S(y1(k, a), y(k, a) - y1(k, a)); }); D1S l[6]; linear<D1S>(p.G, p.g, p.py, l); for (int i = 0; i < 6; i++) e[i] = l[i].v + l[i].e; }
      run(q, mixed ? e : nullptr, [&](int i, const Sym &h) { out[i] = h; }); }
    else if (kind == 1) { PatchState<D1S> q(thick, [&](int k, int a) { return D1S(X(k, a), X1(k, a)); }, [&](int k, int a) { return D1S(X(k, a) + u(k, a), X1(k, a) + u1(k, a)); }, [&](int k, int a) { return D1S(y(k, a), y1(k, a)); }); run(q, static_cast<const D1S *>(nullptr), [&](int i, const D1S &h) { out[i] = h.v; out[n * n + i] = h.e; }); }
    else if (kind % 2 == 0) { PatchState<D1S> q(thick, [&](int k, int a) { return D1S(X(k, a)); }, [&](int k, int a) { return D1S(X(k, a), u(k, a)); }, [&](int k, int a) { return D1S(o, y(k, a)); }); D1S l[6]; const bool on = still(q, l); run(q, on ? l : nullptr, [&](int i, const D1S &h) { out[i] = h.e; }); }
    else { PatchState<D2S> q(thick, [&](int k, int a) { return D2S(D1S(X(k, a), X1(k, a)), D1S(o)); }, [&](int k, int a) { return D2S(D1S(X(k, a), X1(k, a)), D1S(u(k, a), u1(k, a))); }, [&](int k, int a) { return D2S(D1S(o), D1S(y(k, a), y1(k, a))); }); D2S l[6]; const bool on = still(q, l); run(q, on ? l : nullptr, [&](int i, const D2S &h) { out[i] = h.e.v; out[n * n + i] = h.e.e; }); }
    return numbers(out); }); }
// the matrices of four points; change: the second half goes to dH, or to H if the functions do not change (only)
static void matrices(const Program &P, int n, const double *const *b, double *H, double *dH, bool change, bool only) { const double *v = follow(P, b); auto take = [&](const int *at, double *h) { for (int i = 0; i < n * n; i++) for (int l = 0; l < 4; l++) h[l * n * n + i] = at[i] < 0 ? 0.0 : v[4 * size_t(at[i]) + l]; };
  if (!only) take(P.out.data(), H); if (change) take(P.out.data() + n * n, only ? H : dH); }

// heat: the force of the temperature, the gradient of the integral of heat . strains, in the place of the internal force; likewise in all functions below. Joints have none
In fint(const Model &m, const In &d_, bool heat) {
  const double *D = ptr(d_, m.nd, "d"); In f(m.nd, 0.0);
  const auto jobs = m.surface(true); std::vector<In> own(jobs.size()), ownY(jobs.size());
  run(jobs, [&](const Job &J) { const Shell &s = m.sh[J.patch]; double *fl = s.loc(f.data()), *fy = s.shear(f.data()); if (J.own) { own[J.index].assign(3 * s.nn, 0.0); fl = own[J.index].data(); if (fy) { ownY[J.index].assign(2 * s.nn, 0.0); fy = ownY[J.index].data(); } }
    const auto P = force_program(s, heat); auto &Q = Four<PatchPoint>::room(); auto rest = [&] { if (!Q.n) return; const double *b[4]; Q.numbers(b); const double *v = follow(*P, b); for (int l = 0; l < Q.n; l++) { double c[21]; for (int i = 0; i < 21; i++) c[i] = P->out[i] < 0 ? 0.0 : v[4 * size_t(P->out[i]) + l]; V3 g[5]; std::copy(c, c + 15, g[0].x); Q.x[l].add(g, fl, 1, 5); if (fy) Q.x[l].add_shear(reinterpret_cast<const double(*)[2]>(c + 15), fy); } Q.n = 0; };
    s.loop(J, [&](const Point &x) { PatchPoint &p = Q.take(x); p.set(s, x); p.field(s, x, 0, D); if (Q.n == 4) rest(); }, [&](auto &) { rest(); }); });
  for (auto &J : jobs) if (J.own) { const Shell &s = m.sh[J.patch]; double *a = s.loc(f.data()), *b = s.shear(f.data()); const In &x = own[J.index], &y = ownY[J.index]; for (size_t i = 0; i < x.size(); i++) a[i] += x[i]; for (size_t i = 0; i < y.size(); i++) b[i] += y[i]; }
  if (!heat) joint_fint(m, D, f.data()); else flux_fint(m, D, f.data(), true);
  return f; }

// With the displacements `previous` of the last iteration the forces in the geometric part are those of Newton's method with stresses as independent unknowns
// at the integration points: there the law of the material holds in linearised form, sigma = C (e(d0) + e'(d0) (d - d0)), and the stresses are eliminated
// point by point. The residual and so the solution are unchanged.
py::tuple tangent(const Model &m, const In &d_, const In &prev_, bool heat) {
  const double *D = ptr(d_, m.nd, "d", true), *Q = ptr(prev_, m.nd, "previous", true); auto data = m.zeros(); double *dat = data.mutable_data();
  m.assemble(m.surface(true), dat, 5, 1, 3, true, by_four<PatchPoint>([&](const Shell &s, const Point &x, PatchPoint &p) { p.set(s, x); p.field(s, x, 0, D); if (Q) p.field(s, x, 1, Q); },
    [&](const Shell &s) { return [P = matrix_program(s, 0, heat, Q != nullptr), n = s.thick ? 21 : 15, only = false](const double *const *b, double *H, double *dH) { matrices(*P, n, b, H, dH, false, only); }; }));
  if (!heat) joint_tangent(m, D, Q, dat); else flux_only(m, {0, D, nullptr, nullptr, nullptr, false, true}, dat);
  return m.csr(data); }

// the derivative of the tangent along d; stress: only the part of the stresses, without that of the displacements before the buckling
py::tuple geometric(const Model &m, const In &d_, bool stress) {
  const double *D = ptr(d_, m.nd, "d"); auto data = m.zeros(); double *dat = data.mutable_data();
  m.assemble(m.surface(true), dat, 5, 1, 3, true, by_four<PatchPoint>([&](const Shell &s, const Point &x, PatchPoint &p) { p.set(s, x); p.field(s, x, 0, D); }, [&](const Shell &s) { return [P = matrix_program(s, stress ? 4 : 2, false, false), n = s.thick ? 21 : 15, only = false](const double *const *b, double *H, double *dH) { matrices(*P, n, b, H, dH, false, only); }; }));
  joint_geometric(m, D, stress, dat); return m.csr(data); }

// derivative of the tangent (kind 0) or of the geometric matrix (1, or 2 for the part of the stresses) in the direction (dP, dw, dd)
py::tuple dmatrix(const Model &m, int kind, const In &d_, const In &dP_, const In &dw_, const In &dd_, bool heat) {
  const double *Dd = ptr(d_, m.nd, "d", true), *DP = ptr(dP_, 3 * m.nn, "dP"), *Dw = ptr(dw_, m.nn, "dw"), *Dq = ptr(dd_, m.nd, "dd", true); auto data = m.zeros(); double *dat = data.mutable_data();
  bool fixed = true; for (double v : dw_) fixed = fixed && v == 0;      // constant functions: only R' dH R is left, a third of the work
  m.assemble(m.surface(true), dat, 5, 1, 3, fixed, by_four<PatchPoint>([&](const Shell &s, const Point &x, PatchPoint &p) { static thread_local double dR[6][MAXN]; p.set(s, x); p.field(s, x, 0, Dd); s.dbasis(x, s.loc(Dw, 1), dR); s.change(x, dR, 3, s.P.data(), s.loc(DP), 0, 6, p.f[2][0].x); s.change(x, dR, 3, s.loc(Dd), s.loc(Dq), 0, 6, p.f[1][0].x); if (s.thick) s.change(x, dR, 2, s.shear(Dd), s.shear(Dq), 0, 3, p.y[1][0]); },
    [&](const Shell &s) { return [P = matrix_program(s, 2 * kind + 1, heat, false), n = s.thick ? 21 : 15, only = fixed](const double *const *b, double *H, double *dH) { matrices(*P, n, b, H, dH, true, only); }; }), fixed ? nullptr : Dw);
  if (!heat) joint_dmatrix(m, kind, Dd, DP, Dw, Dq, dat); else flux_only(m, {1, Dd, DP, Dw, Dq, false, true}, dat);
  return m.csr(data); }

// Derivatives of the numbers of adjoint() at a point: the number itself, then those by the reference, by the fields d, a, b, c (15 each), by C and S, by the shear strains of the fields (6 each)
static std::shared_ptr<const Program> adjoint_program(const Shell &s, int kind, bool heat) { const PatchNames N{s}; return program(N.key(32 + kind, heat), [&](std::vector<int> &) { const bool thick = s.thick; const auto M = N.law(); std::vector<Sym> out(140); using D1S = D<Sym>; using D2S = D<D1S>; using D3S = D<D2S>; using Y = const Sym &; const Sym o(0.0);
    // seed: the number of a field from its parts d, a, b, c; read(f, bar): derivative of the highest coefficient with respect to the part f
    auto go = [&](auto seed, auto top, auto read) { using T = decltype(seed(o, o, o, o)); const bool stress = kind == 3; PatchState<T> q(thick, [](int k, int a) { return Lift<T>::of(PatchNames::X(k, a)); }, [&](int k, int a) { return Lift<T>::of(PatchNames::X(k, a)) + seed(stress ? o : PatchNames::f(0, k, a), PatchNames::f(1, k, a), PatchNames::f(2, k, a), PatchNames::f(3, k, a)); }, [&](int k, int a) { return seed(stress ? o : PatchNames::y(0, k, a), PatchNames::y(1, k, a), PatchNames::y(2, k, a), PatchNames::y(3, k, a)); });
      V<T> SG[5], Sg[5]; T SC[36], SS[4], Sy[3][2], more[6], Sm[6]; std::unique_ptr<PatchState<D1S>> h; D1S lin[6];
      if constexpr (std::is_same<T, D3S>::value) if (stress) { h.reset(new PatchState<D1S>(thick, [](int k, int a) { return D1S(PatchNames::X(k, a)); }, [](int k, int a) { return D1S(PatchNames::X(k, a), PatchNames::f(0, k, a)); }, [&](int k, int a) { return D1S(o, PatchNames::y(0, k, a)); })); linear<D1S>(h->G, h->g, h->py, lin); for (int k = 0; k < 6; k++) more[k] = D3S(D2S(0.0), D2S(lin[k].e)); }
      gradient<T>(q.G, q.g, q.py, M, SG, Sg, Sy, SC, SS, nullptr, stress ? more : nullptr, Sm, heat ? M.heat : nullptr);
      for (int i = 0; i < 15; i++) { out[1 + i] = top(SG[i / 3][i % 3]) + top(Sg[i / 3][i % 3]); for (int f = stress; f < 4; f++) out[16 + 15 * f + i] = read(f, Sg[i / 3][i % 3]); out[0] += PatchNames::f(1, 1 + i / 3, i % 3) * out[31 + i]; } for (int i = 0; i < 36; i++) out[76 + i] = top(SC[i]);
      if (thick) { for (int i = 0; i < 4; i++) out[112 + i] = top(SS[i]); for (int i = 0; i < 6; i++) { for (int f = stress; f < 4; f++) out[116 + 6 * f + i] = read(f, Sy[i / 2][i % 2]); out[0] += PatchNames::y(1, i / 2, i % 2) * out[122 + i]; } }
      if constexpr (std::is_same<T, D3S>::value) if (stress) { D1S lam[6], l[6], Sw[3][2]; V<D1S> Sh[5], v; for (int k = 0; k < 6; k++) lam[k] = D1S(Sm[k].v.e.e); const auto f = forms(h->g); strain(f, h->g, f, h->py, l, v); strain_t(h->g, f, h->py, v, lam, Sh, Sw);
          for (int i = 0; i < 15; i++) { out[16 + i] = Sh[i / 3][i % 3].v; out[1 + i] += Sh[i / 3][i % 3].e; } if (thick) for (int i = 0; i < 6; i++) out[116 + i] = Sw[i / 2][i % 2].v; } };
    auto t3 = [](const D3S &c) { return c.e.e.e; };
    if (kind == 0) go([](Y u, Y a, Y, Y) { return D1S(u, a); }, [](const D1S &c) { return c.e; }, [o](int f, const D1S &b) { return f == 0 ? b.e : f == 1 ? b.v : o; });
    if (kind == 1) go([](Y u, Y a, Y b, Y) { return D2S(D1S(u, a), D1S(b)); }, [](const D2S &c) { return c.e.e; }, [o](int f, const D2S &b) { return f == 0 ? b.e.e : f == 1 ? b.e.v : f == 2 ? b.v.e : o; });
    if (kind == 2 || kind == 3) go([](Y u, Y a, Y b, Y) { return D3S(D2S(D1S(0.0, a), D1S(b)), D2S(D1S(u))); }, t3, [o](int f, const D3S &b) { return f == 0 ? b.v.e.e : f == 1 ? b.e.e.v : f == 2 ? b.e.v.e : o; });
    if (kind == 4) go([](Y u, Y a, Y b, Y c) { return D3S(D2S(D1S(u, a), D1S(b)), D2S(D1S(c))); }, t3, [](int f, const D3S &b) { return f == 0 ? b.e.e.e : f == 1 ? b.e.e.v : f == 2 ? b.e.v.e : b.v.e.e; });
    return numbers(out); }); }

// kind 0: a . fint(d);  1: a' KT(d) b;  2: a' KG(d) b;  3: the same with the part of the stresses only. The latter is l(d) . C . e_ab with the linear strains l and the second
// derivative e_ab of the strains: the energy of the strains e(a, b) + t l has it as a mixed derivative, and l depends on the displacements and the geometry
// 4: the derivative of a' KT(d) b along c, for any d: the third derivative of the energy; that with respect to d is then the fourth derivative along a, b and c
py::tuple adjoint(const Model &m, int kind, const In &d_, const In &a_, const In &b_, const In &c_, bool heat) {
  const double *Dd = ptr(d_, m.nd, "d", kind == 1), *Da = ptr(a_, m.nd, "a"), *Db = ptr(b_, m.nd, "b", kind == 0), *Dc = ptr(c_, m.nd, "c", kind != 4); const auto jobs = m.surface(true); Adj A(m, jobs, true); struct Own { In P, w, d, y; }; std::vector<Own> own(jobs.size());
  run(jobs, [&](const Job &J) { const Shell &s = m.sh[J.patch]; double *gP = s.loc(A.P.data()), *gw = s.loc(A.w.data(), 1), *gd = s.loc(A.d.data()), *gsh = s.shear(A.d.data()); auto &part = A.part[J.index];
    if (J.own) { Own &o = own[J.index]; o.P.assign(3 * s.nn, 0.0); o.w.assign(s.nn, 0.0); o.d.assign(3 * s.nn, 0.0); gP = o.P.data(); gw = o.w.data(); gd = o.d.data(); if (s.thick) { o.y.assign(2 * s.nn, 0.0); gsh = o.y.data(); } }
    const auto P = adjoint_program(s, kind, heat); auto &Q = Four<PatchPoint>::room(); const double *fs[4] = {Dd, Da, Db, Dc};
    auto rest = [&] { if (!Q.n) return; const double *in[4]; Q.numbers(in); const double *v = follow(*P, in);
      for (int l = 0; l < Q.n; l++) { const Point &x = Q.x[l]; const PatchPoint &p = Q.s[l]; double q[140]; for (int i = 0; i < 140; i++) q[i] = P->out[i] < 0 ? 0.0 : v[4 * size_t(P->out[i]) + l]; V3 sum[5], c[4][5]; std::copy(q + 1, q + 16, sum[0].x); std::copy(q + 16, q + 76, c[0][0].x); const double *SC = q + 76, *SS = q + 112; double *tab = A.section(J.patch, x);
        if (!tab) for (int k = 0; k < 36; k++) part.C[k] += x.w * SC[k];
        else if (heat) for (int k = 0; k < 6; k++) tab[k] += x.w * SC[k];
        else for (int i = 0, n = 0; i < 6; i++) for (int k = i; k < 6; k++, n++) tab[n] += x.w * (SC[6 * i + k] + (i == k ? 0.0 : SC[6 * k + i]));
        if (s.thick) { if (!tab) for (int k = 0; k < 4; k++) part.S[k] += x.w * SS[k]; else if (!heat) for (int k = 0; k < 4; k++) tab[21 + (k + 1) / 2] += x.w * SS[k]; }
        part.v += x.w * q[0]; A.at(J.patch, x, q[0]); x.add(sum, gP, 1, 5); x.add(c[0], gd, 1, 5); s.weights(x, sum, 1, 5, s.P.data(), p.X, gw); for (int f = 0; f < 4; f++) s.weights(x, c[f], 1, 5, s.loc(fs[f]), p.f[f], gw);
        if (!s.thick) continue; auto cy = [&](int f) { return reinterpret_cast<const double(*)[2]>(q + 116 + 6 * f); };
        x.add_shear(cy(0), gsh); for (int f = 0; f < 4; f++) s.weights(x, cy(f), s.shear(fs[f]), p.y[f], gw); }
      Q.n = 0; };
    s.loop(J, [&](const Point &x) { PatchPoint &p = Q.take(x); p.set(s, x, 0); for (int f = 0; f < 4; f++) p.field(s, x, f, fs[f], 0); if (Q.n == 4) rest(); }, [&](auto &) { rest(); }); });
  for (auto &J : jobs) if (J.own) { const Shell &s = m.sh[J.patch]; Own &o = own[J.index]; auto to = [](const In &x, double *y) { for (size_t i = 0; i < x.size(); i++) y[i] += x[i]; }; to(o.P, s.loc(A.P.data())); to(o.w, s.loc(A.w.data(), 1)); to(o.d, s.loc(A.d.data())); to(o.y, s.shear(A.d.data())); }
  if (!heat) joint_adjoint(m, kind, Dd, Da, Db, A, false, Dc); else flux_adjoint(m, kind, Dd, Da, Db, Dc, A, true);
  return A.get(); }

// changes of the geometry, the displacements and the shear strains at a point along (dP, dw, dd)
struct Change { V3 X[5], X1[5], u[5], u1[5]; double y[3][2], y1[3][2]; };
static void changes(const Shell &s, const Point &x, const double dR[6][MAXN], const double *D, const double *DP, const double *DD, Change &c) {
  x.all(s.P.data(), c.X, 1, 5); reg(c.X, x); x.all(s.loc(D), c.u, 1, 5); s.change(x, dR, 3, s.P.data(), s.loc(DP), 1, 5, c.X1[0].x); s.change(x, dR, 3, s.loc(D), s.loc(DD), 1, 5, c.u1[0].x);
  if (s.thick) { x.shear(s.shear(D), c.y); s.change(x, dR, 2, s.shear(D), s.shear(DD), 0, 3, c.y1[0]); } }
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
