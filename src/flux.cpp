// Nitsche's term of the joints (flux.hpp): forces, matrices and derivatives. All come from one function of the inputs at a point and its tape.
#include "assemble.hpp"
#include "flux.hpp"
#include "program.hpp"
#include <numeric>

// functions of a side at a point with their derivatives up to the order 3 (n = 10) or 4 (n = 15)
// The functions at the points of the joints do not change with displacements or sections: made at the first use and kept, fifteen rows for each point and set, six where a penalty is all: the derivatives need one order more than the forces, with the vectors of the reference
// quotients: rows A_k(f) of the functions times weights become those of A_k / W, W = sum over f. terms: products c R_from that a row needs less
struct Term { int to, from; double c; };
FAST static void divide(double *const *R, int nen, int n, const Term *t, const Term *e, double i) { for (int k = 0; k < n; k++) { double *r = R[k]; for (; t < e && t->to == k; t++) { const double c = t->c, *q = R[t->from]; for (int f = 0; f < nen; f++) r[f] -= c * q[f]; } for (int f = 0; f < nen; f++) r[f] *= i; } }
struct Kept { struct Entry { size_t at = 0; int rows = 0, lo[15] = {}, hi[15] = {}; V3 X[15]; }; std::vector<size_t> first; std::vector<Entry> entry; std::vector<double> R; };
// id: numbers of the functions in their patch, to: places of what is added, the same or 0, 1, .. for a list of the group (local)
struct Wide { int nen; const int *id, *to; const double *R[15]; const Shell *S; const double *E; const V3 *X = nullptr; std::vector<double> room;
  static double binom(int n, int k) { static const double b[5][5] = {{1}, {1, 1}, {1, 2, 1}, {1, 3, 3, 1}, {1, 4, 6, 4, 1}}; return b[n][k]; }
  static int at(int a, int b) { static const int t[5][5] = {{0, 2, 4, 7, 11}, {1, 5, 9, 13, -1}, {3, 8, 14, -1, -1}, {6, 12, -1, -1, -1}, {10, -1, -1, -1, -1}}; return t[a][b]; }
  // derivative k of a product less the part a_k b_0
  template <class A, class B> static double rest(int k, A a, B b) { double s = 0; const int m = KU[k], n = KV[k]; for (int i = 0; i <= m; i++) for (int j = 0; j <= n; j++) if (i + j < m + n) s += binom(m, i) * binom(n, j) * a(at(i, j)) * b(at(m - i, n - j)); return s; }
  // the same as a list of terms
  template <class B> static int less(int k, B b, Term *t) { int n = 0; const int M = KU[k], N = KV[k]; for (int i = 0; i <= M; i++) for (int j = 0; j <= N; j++) if (i + j < M + N) t[n++] = {k, at(i, j), binom(M, i) * binom(N, j) * b(at(M - i, N - j))}; return n; }
  // derivatives of the functions of the span s by those of lower degree
  static void line(const Knots &U, int p, int s, double u, double N[5][16]) {
    double T[16][16]; T[0][0] = 1; auto up = [&](int d, const double *a, double *b, bool der) { for (int r = 0; r <= d; r++) { const int i = s - d + r; b[r] = 0; if (r > 0) { const double h = U[i + d] - U[i]; if (h > 0) b[r] += a[r - 1] * (der ? d : u - U[i]) / h; }
      if (r < d) { const double h = U[i + d + 1] - U[i + 1]; if (h > 0) b[r] += a[r] * (der ? -d : U[i + d + 1] - u) / h; } } };
    for (int d = 1; d <= p; d++) up(d, T[d - 1], T[d], false);
    for (int k = 0; k < 5; k++) { std::fill(N[k], N[k] + 16, 0.0); if (k > p) continue; double a[16], b[16]; std::copy(T[p - k], T[p - k] + p - k + 1, a); for (int d = p - k + 1; d <= p; d++) { up(d, a, b, true); std::copy(b, b + d + 1, a); } std::copy(a, a + p + 1, N[k]); } }
  int lo[15], hi[15];                                                     // outside of these the functions of a row are zero
  // side: 0 and 1, or 2 for the element from which the forces come
  void make(const Shell &s, const Joint::Group &g, int set, int side, const Joint::Pt &p, int n) { const std::vector<int> &ids = set == 2 ? g.ext : g.id[side]; S = &s; id = ids.data(); nen = (int)ids.size(); X = nullptr; if ((int)room.size() < n * nen) room.resize(n * nen); double *Q[15]; for (int k = 0; k < n; k++) R[k] = Q[k] = &room[size_t(k) * nen]; const int leaf = set == 2 ? g.ea : g.leaf[side]; E = s.local ? s.extraction(leaf) : nullptr; double A[5][16], B[5][16];
    to = id; const bool own = set < 2; const int l = s.local ? s.local->leaf[leaf].level : 0, a = own ? p.a[side] : s.local ? s.local->leaf[leaf].a : g.ea, b = own ? p.b[side] : s.local ? s.local->leaf[leaf].b : g.eb; line(s.local ? s.local->U[l] : s.U, s.p, a + s.p, p.u[side].u, A); line(s.local ? s.local->W[l] : s.W, s.q, b + s.q, p.v[side].u, B); const int m = (s.p + 1) * (s.q + 1); double W[15] = {};
    for (int k = 0; k < n; k++) { double t[MAXN]; for (int i = 0, c = 0; i <= s.p; i++) for (int j = 0; j <= s.q; j++, c++) t[c] = A[KU[k]][i] * B[KV[k]][j];
      for (int f = 0; f < nen; f++) { double r = 0; if (E) for (int c = 0; c < m; c++) r += E[m * f + c] * t[c]; else r = t[f]; W[k] += Q[k][f] = r * s.w[id[f]]; } }
    Term t[128]; int nt = 0; for (int k = 0; k < n; k++) nt += less(k, [&](int b) { return W[b]; }, t + nt); divide(Q, nen, n, t, t + nt, 1 / W[0]);
    for (int k = 0; k < n; k++) { lo[k] = 0; hi[k] = nen; while (lo[k] < hi[k] && R[k][lo[k]] == 0) lo[k]++; while (hi[k] > lo[k] && R[k][hi[k] - 1] == 0) hi[k]--; } }
  // f: nc numbers for each function, three displacements or two shear strains
  void field(const double *f, V3 *v, int n, int nc = 3) const { if (!f) { std::fill(v, v + n, V3()); return; } double u[MAXN][4], o[15][4]; for (int i = 0; i < nen; i++) for (int a = 0; a < 4; a++) u[i][a] = a < nc ? f[nc * id[i] + a] : 0.0; dense::gather(R, lo, hi, n, u, o); for (int k = 0; k < n; k++) v[k] = V3(o[k][0], o[k][1], o[k][2]); }
  void local() { static const std::vector<int> count = [] { std::vector<int> c(MAXN); std::iota(c.begin(), c.end(), 0); return c; }(); to = count.data(); }
  void add(const V3 *c, double w, double *f, int nc = 3, int rows = 10) const { if (!f) return; double u[MAXN][4], o[10][4]; std::fill(&u[0][0], &u[0][0] + 4 * nen, 0.0); for (int k = 0; k < rows; k++) for (int a = 0; a < 4; a++) o[k][a] = a < nc ? w * c[k][a] : 0.0; dense::scatter(R, lo, hi, rows, o, u); for (int i = 0; i < nen; i++) for (int a = 0; a < nc; a++) f[nc * to[i] + a] += u[i][a]; }
  void use(const Kept &K, const Kept::Entry &e, const Shell &s, const std::vector<int> &ids) { S = &s; to = id = ids.data(); nen = (int)ids.size(); X = e.X; for (int k = 0; k < 15; k++) { R[k] = K.R.data() + e.at + (k < e.rows ? size_t(k) * nen : 0); lo[k] = e.lo[k]; hi[k] = e.hi[k]; } }
  // change of the functions with their weights: R_i (r_i - r), r_i = w'_i / w_i, r = sum R_i r_i
  void turn(const double *dw, double (*dR)[MAXN]) const { double r[10]; for (int k = 0; k < 10; k++) { r[k] = 0; for (int i = 0; i < nen; i++) r[k] += R[k][i] * dw[id[i]] / S->w[id[i]]; }
    for (int i = 0; i < nen; i++) for (int k = 0; k < 10; k++) dR[k][i] = R[k][i] * (dw[id[i]] / S->w[id[i]] - r[0]) - rest(k, [&](int a) { return R[a][i]; }, [&](int b) { return r[b]; }); }
  void change(const double *f, const double *df, const double (*dR)[MAXN], V3 *v, int nc = 3) const { for (int k = 0; k < 10; k++) { V3 s; for (int i = 0; i < nen; i++) for (int a = 0; a < nc; a++) s[a] += (df ? R[k][i] * df[nc * id[i] + a] : 0.0) + (f ? dR[k][i] * f[nc * id[i] + a] : 0.0); v[k] = s; } }
  // gradient with respect to the weights of sum_k c[k] . f_k
  void weights(const V3 *c, const double *f, const V3 *v, double w, double *gw, int nc = 3, int rows = 10) const { if (!f) return; double q[10][4] = {}, u[MAXN][4] = {}; Term t[16];      // the first three columns multiply the field, the last one is the rest
    for (int k = 0; k < rows; k++) for (int a = 0; a < nc; a++) { q[k][a] = c[k][a]; q[k][3] -= c[k][a] * v[0][a]; for (int l = less(k, [&](int b) { return v[b][a]; }, t); l--;) q[t[l].from][3] -= c[k][a] * t[l].c; }
    dense::scatter(R, lo, hi, rows, q, u); for (int i = 0; i < nen; i++) { double s = u[i][3]; for (int a = 0; a < nc; a++) s += u[i][a] * f[nc * id[i] + a]; gw[to[i]] += w * s / S->w[id[i]]; } }
};

int flux_size(const Joint &, const Joint::Group &g) { return (int)(g.id[0].size() + g.id[1].size() + g.ext.size()); }
void Model::joint_flux(int j, int side, const In &n, const In &back, double smooth, double kz, int other, const In &per, const IArr &ext) {
  Joint &J = joint.at(j); size_t c = 0; for (auto &g : J.group) c += g.pt.size();
  if (side >= 0 && (n.size() != c || back.size() != c || side > (J.ground ? 0 : 1) || J.single || (!per.empty() && per.size() != 2 * c) || (ext.size() && (size_t)ext.size() != 2 * c))) throw std::invalid_argument("joint: a flux needs a side and " + std::to_string(c) + " normals");
  J.flux = side; J.side = n; J.back = back; J.smooth = smooth; J.kz = kz; J.other = other; J.per = per; J.ext = ext.size() > 0; J.table[0].clear(); J.table[1].clear();
  for (auto &g : J.group) { g.ext.clear(); if (J.ext) { const int k = g.pt[0].k; g.ea = ext.at(k, 0); g.eb = ext.at(k, 1); const Shell &S = sh[J.patch[side]]; if (!S.local) S.ids(g.ea, g.eb, g.ext); else { if (g.ea < 0 || g.ea >= (int)S.local->leaf.size()) throw std::invalid_argument("joint: no such leaf"); g.ext = S.local->leaf[g.ea].id; } } }
  ready = false; kept.reset(); }


// What is constant along a joint, and the sets of functions in use; fixed: the set without displacements, that of the ground
struct Set { FluxLaw L; double kz; int side[3], sets, off[3], fixed; const Shell *S[3]; bool arms, thick;
  Set(const Model &m, const Joint &j, const Joint::Group &g) { L.s = std::max(j.flux, 0); L.from = j.ext ? 2 : L.s; sets = j.ext ? 3 : 2; L.smooth = j.smooth; L.ground = j.ground; fixed = j.ground ? 1 : -1; L.other = j.other; side[0] = 0; side[1] = 1; side[2] = L.s; arms = j.arm[0] != 0 || j.arm[1] != 0; thick = false;
    for (int z = 0; z < 3; z++) S[z] = &m.sh[j.patch[side[z]]]; for (int s = 0; s < 2; s++) { L.M[s] = &S[s]->mat; L.thick[s] = S[s]->thick; L.varies[s] = !j.table[s].empty(); thick = thick || L.thick[s]; }
    const double p = std::max(S[1 - L.s]->p, S[1 - L.s]->q); kz = j.other > 1 ? 4 * (p + 1) * (p + 1) : j.kz; off[0] = 0; off[1] = (int)g.id[0].size(); off[2] = off[1] + (int)g.id[1].size(); }
  // functions of all sets at a point, n = 10 from those that are kept
  void functions(const Model &m, const Joint &j, const Joint::Group &g, const Joint::Pt &p, Wide *W) const; };
static const Kept &kept(const Model &m) {
  static std::mutex lock; std::lock_guard<std::mutex> hold(lock); if (m.kept) return *m.kept; auto K = std::make_shared<Kept>(); auto rows_of = [](const Joint &j) { return j.flux < 0 ? 6 : 15; }; size_t n = 0, size = 0; for (auto &j : m.joint) { K->first.push_back(n); for (auto &g : j.group) { n += g.pt.size(); size += rows_of(j) * g.pt.size() * (g.id[0].size() + g.id[1].size() + g.ext.size()); } } K->entry.resize(3 * n); K->R.resize(size); size = 0; Wide W;
  for (size_t i = 0; i < m.joint.size(); i++) { const Joint &j = m.joint[i]; const int rows = rows_of(j); for (auto &g : j.group) { const Set Z(m, j, g); for (auto &p : g.pt) for (int z = 0; z < Z.sets; z++) { W.make(*Z.S[z], g, z, Z.side[z], p, rows); Kept::Entry &e = K->entry[3 * (K->first[i] + p.k) + z]; e.at = size; e.rows = rows; W.field(Z.S[z]->P.data(), e.X, rows); if (z < 2) { Point x; x.u = p.u[z].u; x.v = p.v[z].u; reg(e.X + 1, x); }
        for (int k = 0; k < rows; k++) { std::copy(W.R[k], W.R[k] + W.nen, &K->R[size]); size += W.nen; e.lo[k] = W.lo[k]; e.hi[k] = W.hi[k]; } } } } m.kept = K; return *K; }
void Set::functions(const Model &m, const Joint &j, const Joint::Group &g, const Joint::Pt &p, Wide *W) const { const Kept &K = *m.kept; const size_t first = K.first[&j - m.joint.data()]; for (int z = 0; z < sets; z++) W[z].use(K, K.entry[3 * (first + p.k) + z], *S[z], z == 2 ? g.ext : g.id[z]); }      // after kept()
// Groups of points for the threads: work(joint, group, number of its first point, list) makes a list of numbers, done(joint, group, list) adds it, in the order of the groups, so the sums do not depend on the threads
template <class W, class D> static void by_groups(const Model &m, W work, D done) {
  struct Item { const Joint *j; const Joint::Group *g; size_t n; }; std::vector<Item> todo; size_t n = 0; for (auto &j : m.joint) for (auto &g : j.group) { todo.push_back({&j, &g, n}); n += g.pt.size(); } constexpr int PIECES = 512; std::vector<std::vector<double>> list(std::min<size_t>(PIECES, todo.size()));
  for (size_t at = 0; at < todo.size(); at += PIECES) { const int c = (int)std::min<size_t>(PIECES, todo.size() - at); std::atomic<int> next(0); std::vector<std::exception_ptr> err(c); auto run = [&] { for (int i; (i = next++) < c;) try { const Item &q = todo[at + i]; work(*q.j, *q.g, q.n, list[i]); } catch (...) { err[i] = std::current_exception(); } };
    { std::vector<std::thread> T; for (int i = 1; i < std::min(threads(), (c + 15) / 16); i++) T.emplace_back(run); run(); for (auto &t : T) t.join(); } for (auto &e : err) if (e) std::rethrow_exception(e); for (int i = 0; i < c; i++) done(*todo[at + i].j, *todo[at + i].g, list[i]); } }
template <class F> static void visit(const Model &m, F point) { kept(m); size_t n = 0; for (auto &j : m.joint) for (auto &g : j.group) for (auto &p : g.pt) { if (j.flux >= 0) point(j, g, p, n); n++; } }
// what: 0 reference, 1 displacement, 2 its shear strains, 3 and 4 the same for the stresses
struct JointFields { V3 f[5][3][15]; };
// The other numbers of a point: chart tangents of both sides (0 to 3), arms, outer normals, sizes of the element of the other side, factor of the penalty of its director
constexpr int NUMBERS = 38;
static double number(const Set &Z, const Joint &j, const Joint::Pt &p, int i) { return i < 4 ? p.g.r[i / 2][i % 2] : i < 6 ? j.arm[i - 4] : i == 6 ? j.side[p.k] : i == 7 ? j.back[p.k] : i < 10 ? p.g.s[1 - Z.L.s][i - 8] : Z.kz; }
// all of them, with sizes and factors of the penalty from 11 on
static void numbers(const Set &Z, const Joint &j, const Joint::Pt &p, const JointK &k, double *o) { for (int i = j.flux < 0 ? 6 : 0; i < 11; i++) o[i] = j.flux < 0 ? 0.0 : number(Z, j, p, i); if (j.flux < 0) for (int i = 0; i < 6; i++) o[i] = number(Z, j, p, i);
  o += 11; for (int i = 0; i < 4; i++) *o++ = p.g.s[i / 2][i % 2]; for (const double *q : {p.g.q, k.a, k.ad, k.dd, k.is, k.f, k.own}) for (int i = 0; i < 2; i++) *o++ = q[i]; for (int i = 0; i < 9; i++) *o++ = k.Q[i / 3][i % 3]; }
static void laws(const Model &m, const Joint &j, const Joint::Pt &p, bool heat, double C[2][3][36]) { for (int s = 0; s < 2; s++) { const Material &M = m.sh[j.patch[s]].mat; Material T = M; for (int k = 0; k < 3; k++) { if (!j.table[s].empty()) unpack(&j.table[s][LAW * (3 * size_t(p.k) + k)], T);
    for (int i = 0; i < 36; i++) C[s][k][i] = k && j.table[s].empty() ? 0.0 : !heat ? T.C[i / 6][i % 6] : i < 6 ? T.heat[i] : 0.0; } } }
// Inputs as numbers S made from those of get(what, set, k, a) and law(side, k, i); num(i): see number(). The displacements come first, so their places are known: x: 30 z + 3 k + a, y: 90 + 12 z + 2 k + a, without y and set 2 only the first 60
template <class S, class T, class G, class C, class N> INLINE void inputs(const Set &Z, bool stress, bool heat, bool all, G get, C law, N num, FluxIn<S> &I, bool plain = false) {
  auto in = [plain](bool on, const T &a) { return on && !plain ? S::input(a) : S(a, -1); }; I.stress = stress; I.arms = Z.arms || all; I.heat = heat; const bool wide = Z.sets > 2 || Z.thick;
  for (int z = 0; z < (wide ? 3 : 2); z++) for (int k = 0; k < 10; k++) for (int a = 0; a < 3; a++) I.x[z][k][a] = in(true, z < Z.sets ? get(1, z, k, a) : T(0.0));
  if (wide) for (int z = 0; z < 3; z++) for (int k = 0; k < 6; k++) for (int a = 0; a < 2; a++) I.y[z][k][a] = in(true, z < Z.sets ? get(2, z, k, a) : T(0.0));
  for (int z = 0; z < Z.sets; z++) { for (int k = 0; k < 10; k++) for (int a = 0; a < 3; a++) { I.X[z][k][a] = in(all, get(0, z, k, a)); if (stress) I.u[z][k][a] = in(all, get(3, z, k, a)); }
    if (stress && Z.thick) for (int k = 0; k < 6; k++) for (int a = 0; a < 2; a++) I.yu[z][k][a] = in(all, get(4, z, k, a)); }
  for (int s = 0; s < 2; s++) { for (int a = 0; a < 2; a++) I.r[s][a] = in(all, num(2 * s + a)); I.e[s] = in(all, num(4 + s)); if (s == Z.L.s || Z.L.other) for (int k = 0; k < (Z.L.varies[s] ? 3 : 1); k++) for (int i = 0; i < (heat ? 6 : 36); i++) I.C[s][k][i / 6][i % 6] = in(all, law(s, k, i)); }
  I.side = S(num(6), -1); I.back = S(num(7), -1); for (int a = 0; a < 2; a++) I.h[a] = S(num(8 + a), -1); I.kz = S(num(10), -1); }

// The inputs on which the second derivatives are not zero, in blocks of the components of one derivative of a field
struct Block { int set, k, nc, at; bool shear; };
struct Active { Block b[64]; int nb = 0, n = 0, place[NIN], col[NIN], nc = 0; bool sweep[NIN]; int value[2][3];      // value: the displacements of side s and of the other one
  Active(const Set &Z, bool flux = true) { const int s = Z.L.s, f = Z.L.from; auto put = [&](int z, int from, int to, int swept, bool shear) { for (int k = from; k <= to; k++) { const int nc = shear ? 2 : 3; if (!shear && k == 0 && z < 2) for (int a = 0; a < 3; a++) value[z != s][a] = n + a; b[nb++] = {z, k, nc, n, shear}; for (int a = 0; a < nc; a++) { place[n] = shear ? NX + 12 * z + 2 * k + a : 30 * z + 3 * k + a; sweep[n] = k <= swept && !(k == 0 && !shear && z != s); if (sweep[n]) col[nc_()] = n; n++; } } };
    if (!flux) { for (int z = 0; z < 2; z++) put(z, 0, 2, 2, false); for (int z = 0; z < 2; z++) if (Z.L.thick[z]) put(z, 0, 0, 0, true); return; }
    const int more = Z.arms ? 5 : 2, far = Z.arms || Z.L.other > 1; if (f == s) put(s, 0, 9, 5, false); else { put(s, 0, more, more, false); put(f, 1, 9, 5, false); } put(1 - s, 0, far ? 5 : 2, 5, false);
    if (Z.L.thick[s]) { put(f, 0, 5, 2, true); if (f != s) put(s, 0, 0, 0, true); } if (Z.L.thick[1 - s]) put(1 - s, 0, far ? 2 : 0, 2, true); }
  int nc_() { return nc++; } };

// ---- programs ---- What a program reads at a point: up to four states of the fields, laws and other numbers
struct Spot { JointFields F[4]; double C[2][3][36], num[NUMBERS]; };
constexpr int FIELDS = 5 * 3 * 15 * 3; static_assert(sizeof(Spot) == (4 * FIELDS + 216 + NUMBERS) * sizeof(double), "places of the inputs");
// The same inputs as symbols, zero where they are always zero
struct JointNames { const Set &Z; const double (*C)[3][36], *n; bool single, fixed, plane; int parts;      // parts: 1 penalty, 2 the forces of a side
  JointNames(const Set &Z, const Spot &S, const JointK &k, int parts) : Z(Z), C(S.C), n(S.num), single(k.single), fixed(k.fixed), plane(k.plane), parts(parts) {}
  static Sym input(int i) { return Sym::of(Graph::now()->input(i)); }
  Sym field(int f, int w, int z, int k, int a) const { return w > 0 && (z == Z.fixed || (w % 2 == 0 && !Z.S[z]->thick)) ? Sym(0.0) : input(FIELDS * f + 45 * (3 * w + z) + 3 * k + a); }
  Sym law(int s, int k, int i) const { return !Z.L.varies[s] && C[s][k][i] == 0 ? Sym(0.0) : input(4 * FIELDS + 108 * s + 36 * k + i); } // numbers that are zero or one all along a joint: arms, factors that are off, projector
  static bool plain(int i) { return i == 4 || i == 5 || i == 17 || i == 18 || i == 23 || i == 24 || i > 26; }
  Sym num(int i) const { return plain(i) && (n[i] == 0 || n[i] == 1) ? Sym(n[i]) : input(4 * FIELDS + 216 + i); }
  JointPtOf<Sym> point() const { JointPtOf<Sym> p; for (int i = 0; i < 4; i++) { p.r[i / 2][i % 2] = num(i); p.s[i / 2][i % 2] = num(11 + i); } for (int i = 0; i < 2; i++) p.q[i] = num(15 + i); return p; }
  JointKOf<Sym> law() const { JointKOf<Sym> k; int i = 17; for (Sym *q : {k.a, k.ad, k.dd, k.is, k.f, k.own}) for (int s = 0; s < 2; s++) q[s] = num(i++); for (int a = 0; a < 9; a++) k.Q[a / 3][a % 3] = num(i++); for (int s = 0; s < 2; s++) k.arm[s] = num(4 + s); k.single = single; k.ground = Z.L.ground; k.fixed = fixed; k.plane = plane; return k; }
  // all that the operations depend on besides the numbers
  std::string key(int what, bool stress, bool heat) const { std::string k; auto put = [&](const auto &x) { k.append(reinterpret_cast<const char *>(&x), sizeof x); }; const FluxLaw &L = Z.L; put(what); put(parts); for (int i = 0; i < NUMBERS; i++) if (plain(i)) k.push_back(n[i] == 0 ? '0' : n[i] == 1 ? '1' : 'x'); for (bool b : {single, fixed, plane, stress, heat, Z.arms, L.thick[0], L.thick[1], L.varies[0], L.varies[1], L.ground, L.M[0]->vec, L.M[1]->vec}) k.push_back(b ? '1' : '0');
    for (int i : {L.s, L.from, L.other, Z.sets}) put(i); put(L.smooth); for (int s = 0; s < 2; s++) { if (L.M[s]->vec) for (double x : L.M[s]->m.x) put(x); if (!L.varies[s]) for (int i = 0; i < 36; i++) k.push_back(C[s][0][i] != 0 ? '1' : '0'); } return k; } };
// base vectors, jump and shear strains of the sides for the penalty; w: 1, or 3 for the state of the stresses
template <class T> struct Sides { V<T> G[4], g[4], J; T y[2][2]; template <class F> Sides(F get, int w) { for (int s = 0; s < 2; s++) for (int b = 0; b < 2; b++) { y[s][b] = get(w + 1, s, 0, b); for (int a = 0; a < 3; a++) { G[2 * s + b][a] = get(0, s, 1 + b, a); g[2 * s + b][a] = G[2 * s + b][a] + get(w, s, 1 + b, a); } } for (int a = 0; a < 3; a++) J[a] = get(w, 0, 0, a) - get(w, 1, 0, a); } };
// the numbers of the program at four points; those of the results are at P.out
static const Pack *follow(const Program &P, const Spot *const *s) { static_assert(Pack::W == 4, "lanes"); const double *b[4]; for (int l = 0; l < 4; l++) b[l] = reinterpret_cast<const double *>(s[l]); return reinterpret_cast<const Pack *>(follow(P, b)); }

FAST static void second(Tape<Pack> &t, int q, int nc) { t.second(q, nc); }
template <class T> static void second(Tape<T> &t, int q, int nc) { t.second(q, nc); }
// second derivatives by the active displacements, H[A.n][A.n].  first: also the first derivatives
template <class T> static void curvature(const Set &Z, const Active &A, const FluxIn<Rev<T>> &I, T *H, T *first = nullptr) {
  using S = Rev<T>; auto &tape = Tape<T>::get(); const int n = A.n; std::fill(H, H + n * n, T(0.0));
  // the energy is linear in the third derivatives of the displacements, and the displacement of the other side acts as that of side s with the other sign: those columns follow from the symmetry
  // The operations are recorded once, with plain numbers; the second derivatives follow from some columns at a time along the record
  const S w = energy(I, Z.L); if (w.i < 0) return; const auto &g1 = tape.back(w.i); if (first) for (int k = 0; k < n; k++) first[k] = g1[A.place[k]];
  static thread_local std::vector<int> cols, rows; cols.resize(A.nc); for (int l = 0; l < A.nc; l++) cols[l] = A.place[A.col[l]]; rows.assign(A.place, A.place + n); tape.use(w.i, cols, rows); constexpr int W = Tape<T>::N;
  for (int c = 0, q = 0; c < A.nc; c += W, q++) { const int nc = std::min(W, A.nc - c); second(tape, q, nc); const auto &row = tape.pass[q].rows; const T *g = tape.value.data();
    for (int k = 0; k < n; k++) if (row[k] >= 0) for (int l = 0; l < nc; l++) { const T &v = g[W * row[k] + l]; H[n * k + A.col[c + l]] = v; H[n * A.col[c + l] + k] = v; } }
  for (int a = 0; a < 3; a++) { const int s = A.value[0][a], o = A.value[1][a]; for (int k = 0; k < n; k++) H[n * k + o] = H[n * k + s] * -1.0; } for (int a = 0; a < 3; a++) { const int s = A.value[0][a], o = A.value[1][a]; for (int k = 0; k < n; k++) H[n * o + k] = H[n * s + k] * -1.0; } }

// K += w R' H Q at four points; place: of the number (r, c) in H, or -1 where it is always zero; R, Q: functions of the three sets, or their changes; w = 0 for a lane without a point. The rows of a function that are zero at an edge are left out. half: K is symmetric, and only one half is made, see mirror()
struct Rows { const double *const *R[4][3]; const int *lo[4][3], *hi[4][3]; int nen[3]; };
struct Line { const double *r; int at, lane; };                           // functions that multiply row `at` of h at one of the points
// M functions and C components at once: with fewer sums side by side each addition would wait for the one before
template <int M, int C> static INLINE void lines(const Line *b, const Line *e, const double (*h)[3][Pack::W], int a, int i, double *q, int N) {
  if constexpr (M % 4 == 0) { typedef dense::V4 V4; V4 s[C][M / 4] = {}; for (; b < e; b++) { const double *r = b->r + i, *g = &h[b->at + a][0][b->lane]; for (int c = 0; c < C; c++) for (int k = 0; k < M / 4; k++) s[c][k] += *(const V4 *)(r + 4 * k) * g[c * Pack::W]; } for (int c = 0; c < C; c++) for (int k = 0; k < M / 4; k++) *(V4 *)(q + c * N + 4 * k) += s[c][k]; }
  else { double s[C] = {}; for (; b < e; b++) for (int c = 0; c < C; c++) s[c] += b->r[i] * h[b->at + a][c][b->lane]; for (int c = 0; c < C; c++) q[c * N] += s[c]; } }
template <int C> static INLINE void lines(int left, const Line *b, const Line *e, const double (*h)[3][Pack::W], int a, int i, double *q, int N) { if (left >= 8) return lines<8, C>(b, e, h, a, i, q, N); if (left >= 4) { lines<4, C>(b, e, h, a, i, q, N); left -= 4; i += 4; q += 4; } for (; left > 0; left--) lines<1, C>(b, e, h, a, i++, q++, N); }
FAST static void product(const Set &Z, const Active &A, const Pack *H, const int *place, const Rows &R, const Rows &Q, const double *w, int N, bool half, Mats &K) {
  constexpr int M = 8, W = Pack::W; const int n = A.n; static thread_local std::vector<Line> line; static thread_local std::vector<int> start[3][2]; line.clear();
  // for each set and each eight functions, what is not zero there
  for (int z = 0; z < Z.sets; z++) for (int shear = 0; shear < 2; shear++) { start[z][shear].assign(1, (int)line.size()); for (int i = 0; i < R.nen[z]; i += M) { for (int t = 0; t < A.nb; t++) { const Block &B = A.b[t]; if (B.set == z && B.shear == (shear > 0)) for (int l = 0; l < W; l++) if (w[l] != 0 && R.lo[l][z][B.k] < i + M && R.hi[l][z][B.k] > i) line.push_back({R.R[l][z][B.k], B.at, l}); } start[z][shear].push_back((int)line.size()); } }
  double h[NIN][3][W];
  // numbers of H by the columns of a block, those that are always zero and those that follow from the symmetry are left out
  struct Entry { int row, at; }; static thread_local std::vector<Entry> entry; static thread_local std::vector<int> from; entry.clear(); from.assign(1, 0);
  for (int l = 0; l < A.nb; l++) { const Block &B = A.b[l]; for (int c = 0; c < B.nc; c++) { for (int t = 0; t < A.nb; t++) { const Block &C = A.b[t]; if (half && C.shear == B.shear && C.set < B.set) continue; for (int r = C.at; r < C.at + C.nc; r++) if (const int q = place[n * r + B.at + c]; q >= 0) entry.push_back({3 * r + c, q}); } from.push_back((int)entry.size()); } }
  int column[64]; for (int l = 0, k = 0; l < A.nb; l++) { column[l] = k; k += A.b[l].nc; }
  for (int z = 0; z < Z.sets; z++) if (z != Z.fixed) for (int shear = 0; shear < (Z.S[z]->thick ? 2 : 1); shear++) for (int j = 0; j < Q.nen[z]; j++) { bool any = false; const int cc = shear ? 2 : 3, col = Z.off[z] + j;
    for (int l = 0; l < A.nb; l++) { const Block &B = A.b[l]; if (B.set != z || B.shear != (shear > 0)) continue; double b[W], big = 0; for (int k = 0; k < W; k++) { b[k] = w[k] != 0 ? w[k] * Q.R[k][z][B.k][j] : 0.0; big += b[k] * b[k]; } if (big == 0) continue; if (!any) std::fill(&h[0][0][0], &h[0][0][0] + n * 3 * W, 0.0); any = true;
      const dense::V4 g = *(const dense::V4 *)b; for (const Entry *e = entry.data() + from[column[l]], *end = entry.data() + from[column[l] + cc]; e < end; e++) *(dense::V4 *)h[0][e->row] += *(const dense::V4 *)H[e->at].v * g; }
    if (!any) continue;
    for (int y = 0; y < Z.sets; y++) for (int other = 0; other < (Z.S[y]->thick ? 2 : 1); other++) { const bool same = half && other == shear; if (same && y < z) continue; double *D = other ? (shear ? &K.y[4 * size_t(N) * col] : K.full ? &K.t[6 * size_t(N) * col] : nullptr) : shear ? &K.s[6 * size_t(N) * col] : &K.e[9 * size_t(N) * col]; if (!D) continue;
      const int nen = R.nen[y], *at = start[y][other].data(); for (int g = same && y == z ? j / M : 0; g * M < nen; g++) { const Line *b = line.data() + at[g], *e = line.data() + at[g + 1]; if (b == e) continue; const int i = g * M, left = nen - i;
        for (int a = 0; a < (other ? 2 : 3); a++) { double *q = D + size_t(cc * a) * N + Z.off[y] + i; if (cc == 3) lines<3>(left, b, e, h, a, i, q, N); else lines<2>(left, b, e, h, a, i, q, N); } } } } }
static void mirror(int N, Mats &K, bool shear) { for (int j = 0; j < N; j++) for (int i = j + 1; i < N; i++) { for (int a = 0; a < 3; a++) for (int c = 0; c < 3; c++) K.e[(9 * size_t(i) + 3 * c + a) * N + j] = K.e[(9 * size_t(j) + 3 * a + c) * N + i]; if (shear) for (int a = 0; a < 2; a++) for (int c = 0; c < 2; c++) K.y[(4 * size_t(i) + 2 * c + a) * N + j] = K.y[(4 * size_t(j) + 2 * a + c) * N + i]; } }

static void load(const Model &m, const Joint &j, const Set &Z, const Wide *W, const double *P, const double *d, JointFields &F, int n) { for (int z = 0; z < Z.sets; z++) { const Shell &S = *Z.S[z]; if (P && W[z].X) std::copy(W[z].X, W[z].X + n, F.f[0][z]); else if (P) W[z].field(S.P.data(), F.f[0][z], n); const bool on = z != Z.fixed; W[z].field(on ? S.loc(d) : nullptr, F.f[1][z], n); W[z].field(on ? S.shear(d) : nullptr, F.f[2][z], n, 2); } }

struct States; static void mean_block(const Model &m, const FluxTask &t, const Joint &j, const Joint::Group &g, Mats &K);
void flux_matrix(const Model &m, const FluxTask &t, const Joint &j, const Joint::Group &g, Mats &K) { mean_block(m, t, j, g, K); }

using D1P = D<Pack>;
// Second derivatives by the active displacements, [n][n], for the kinds of dmatrix() in energy.cpp: of the energy (0) or its part linear in the state (2), and their changes with a field (1, 3), which follow in the second half of the results
static std::shared_ptr<const Program> block_program(const Set &Z, const Active &A, const JointNames &N, int kind, bool stress, bool heat, bool mixed) {
  return program(N.key(kind + 8 * mixed, stress, heat), [&](std::vector<int> &) { const int n = A.n; const bool flux = N.parts & 2, thick = Z.thick; Sym given[5]; std::vector<int> out(n * n * (1 + kind % 2)); auto now = std::make_unique<FluxIn<Rev<Sym>>>(); Rev<Sym> mix[12];
    auto val = [&](int w, int z, int k, int a) { return N.field(0, w, z, k, a); }; auto der = [&](int w, int z, int k, int a) { return N.field(1, w, z, k, a); };
    auto run = [&](auto zero, auto get, auto put) { using T = decltype(zero); Tape<T>::get().clear(); auto I = std::make_unique<FluxIn<Rev<T>>>(); if constexpr (std::is_same<T, Sym>::value) I->mix = mixed ? mix : nullptr; inputs<Rev<T>, T>(Z, stress, heat, false, get, [&](int s, int k, int i) { return Lift<T>::of(N.law(s, k, i)); }, [&](int i) { return Lift<T>::of(N.num(i)); }, *I);
      std::vector<T> H(n * n); if (flux) curvature<T>(Z, A, *I, H.data());
      if (N.parts & 1) { Sides<T> q(get, stress ? 3 : 1); T e[5], h[22][22]; const auto p = N.point(); const auto k = N.law(); const T(*y)[2] = thick ? q.y : nullptr; if constexpr (std::is_same<T, Sym>::value) std::copy(given, given + 5, e);
        else if (stress) { residual<T>(q.G, q.g, q.J, y, p, k, e); for (T &r : e) r.v = 0.0; q.J = V<T>(); for (int i = 0; i < 4; i++) { q.g[i] = q.G[i]; q.y[i / 2][i % 2] = T(0.0); } }
        joint_hessian<T>(q.G, q.g, q.J, y, p, held(k, stress), h, stress || mixed ? e : nullptr); int to[22]; for (int i = 0; i < 22; i++) { const int c = i < 18 ? 30 * (i / 9) + i % 9 : NX + 12 * ((i - 18) / 2) + i % 2; to[i] = int(std::find(A.place, A.place + n, c) - A.place); }
        for (int r = 0; r < 22; r++) for (int c = 0; c < 22; c++) if (to[r] < n && to[c] < n) H[n * to[r] + to[c]] += h[r][c]; }
      for (int i = 0; i < n * n; i++) put(i, H[i]); };
    using D1S = D<Sym>; using D2S = D<D1S>; const Sym o(0.0);
    if (mixed) {                                            // forces and openings, linear from the last iteration to this one
      auto last = [&](int w, int z, int k, int a) { if (w == 0) return D1S(val(0, z, k, a)); const Sym v = der(w, z, k, a); return D1S(v, val(w, z, k, a) - v); };
      if (N.parts & 1) { const Sides<D1S> q(last, 1); const D1S(*y)[2] = thick ? q.y : nullptr; D1S e[5]; residual<D1S>(q.G, q.g, q.J, y, N.point(), N.law(), e); for (int i = 0; i < 5; i++) given[i] = e[i].v + e[i].e; }
      if (flux) { auto J = std::make_unique<FluxIn<Rev<D1S>>>(); inputs<Rev<D1S>, D1S>(Z, false, heat, false, last, [&](int s, int k, int i) { return D1S(N.law(s, k, i)); }, [&](int i) { return D1S(N.num(i)); }, *J, true);
      const auto O = iga::flux(*J, Z.L); for (int i = 0; i < 6; i++) { mix[i].v = O.f[i].v.v + O.f[i].v.e; mix[6 + i].v = O.o[i].v.v + O.o[i].v.e; } } }
    if (kind == 0) run(Sym(), val, [&](int i, const Sym &h) { out[i] = h.i; });
    else if (kind == 1) run(D1S(), [&](int w, int z, int k, int a) { return D1S(val(w, z, k, a), der(w, z, k, a)); }, [&](int i, const D1S &h) { out[i] = h.v.i; out[n * n + i] = h.e.i; });
    else if (kind == 2) run(D1S(), [&](int w, int z, int k, int a) { return w == 0 ? D1S(val(0, z, k, a)) : (w > 2) == stress ? D1S(o, val(w > 2 ? w - 2 : w, z, k, a)) : D1S(); }, [&](int i, const D1S &h) { out[i] = h.e.i; });
    else run(D2S(), [&](int w, int z, int k, int a) { return w == 0 ? D2S(D1S(val(0, z, k, a), der(0, z, k, a)), D1S(0.0)) : (w > 2) == stress ? D2S(D1S(0.0), D1S(val(w > 2 ? w - 2 : w, z, k, a), der(w > 2 ? w - 2 : w, z, k, a))) : D2S(); }, [&](int i, const D2S &h) { out[i] = h.e.v.i; out[n * n + i] = h.e.e.i; });
    return out; }); }
void joint_block(const Model &m, const FluxTask &t, const Joint &j, const Joint::Group &g, const JointK &law, int part, Mats &K) {      // part: see JointNames
  kept(m);
  const Set Z(m, j, g); const bool flux = part & 2; const Active A(Z, flux); const int N = flux_size(j, g), n = A.n, W4 = Pack::W; const bool change = t.kind & 1; K.start(N, Z.thick); JointK k = law; std::shared_ptr<const Program> P;
  struct Room { Wide W[4][3]; Spot S[4]; double dR[4][3][10][MAXN]; const double *row[4][3][10]; Room() { for (int l = 0; l < 4; l++) for (int z = 0; z < 3; z++) for (int k = 0; k < 10; k++) row[l][z][k] = dR[l][z][k]; } }; static thread_local std::unique_ptr<Room> room; if (!room) room.reset(new Room); Room &Q = *room;
  for (size_t at = 0; at < g.pt.size(); at += W4) { const int np = (int)std::min<size_t>(W4, g.pt.size() - at); const Spot *spot[4];
    for (int l = 0; l < W4; l++) { spot[l] = &Q.S[std::min(l, np - 1)]; if (l >= np) continue; const Joint::Pt &p = g.pt[at + l]; Spot &S = Q.S[l]; Z.functions(m, j, g, p, Q.W[l]); load(m, j, Z, Q.W[l], m.sh[0].P.data(), t.d, S.F[0], 10); if (flux) laws(m, j, p, t.heat, S.C); m.law_at(j, law, p, k); numbers(Z, j, p, k, S.num);
      if (change) for (int z = 0; z < Z.sets; z++) { const Shell &H = *Z.S[z]; auto &dR = Q.dR[l][z]; Q.W[l][z].turn(H.loc(t.dw, 1), dR); Q.W[l][z].change(H.P.data(), H.loc(t.dP), dR, S.F[1].f[0][z]); const bool on = z != Z.fixed; const double *no = nullptr; Q.W[l][z].change(on ? H.loc(t.d) : no, on ? H.loc(t.dd) : no, dR, S.F[1].f[1][z]); Q.W[l][z].change(on ? H.shear(t.d) : no, on ? H.shear(t.dd) : no, dR, S.F[1].f[2][z], 2); }
      else if (t.previous) load(m, j, Z, Q.W[l], nullptr, t.previous, S.F[1], 10); }
    if (!P) P = block_program(Z, A, JointNames(Z, Q.S[0], k, part), t.kind, t.stress, t.heat, t.previous != nullptr);
    const Pack *v = follow(*P, spot); const int *H = P->out.data(), *H1 = H + n * n;
    static const int none[10] = {}; int all[3][10]; double w[4]; Rows R, T; for (int z = 0; z < Z.sets; z++) { R.nen[z] = T.nen[z] = Q.W[0][z].nen; std::fill(all[z], all[z] + 10, R.nen[z]); }
    for (int l = 0; l < W4; l++) { w[l] = l < np ? g.pt[at + l].w : 0.0; for (int z = 0; z < Z.sets; z++) { const Wide &B = Q.W[std::min(l, np - 1)][z]; R.R[l][z] = B.R; R.lo[l][z] = B.lo; R.hi[l][z] = B.hi; T.R[l][z] = Q.row[std::min(l, np - 1)][z]; T.lo[l][z] = none; T.hi[l][z] = all[z]; if (z == Z.fixed) R.lo[l][z] = R.hi[l][z] = T.hi[l][z] = none; } }
    if (change) { product(Z, A, v, H1, R, R, w, N, true, K); product(Z, A, v, H, T, R, w, N, true, K); product(Z, A, v, H, R, T, w, N, true, K); } else product(Z, A, v, H, R, R, w, N, true, K); }
  mirror(N, K, Z.thick); }

// energy (or for grad = false only its value), its gradient by all displacements at a point
static double slope(const Set &Z, const Joint &j, const Joint::Pt &p, const JointFields &F, const double (*C)[3][36], bool heat, V3 (*gx)[3][10]) {
  using S = Rev<double>; auto &tape = Tape<double>::get(); tape.clear(); static thread_local FluxIn<S> I; I = FluxIn<S>(); inputs<S, double>(Z, false, heat, false, [&](int w, int z, int k, int a) { return F.f[w][z][k][a]; }, [&](int s, int k, int i) { return C[s][k][i]; }, [&](int i) { return number(Z, j, p, i); }, I);
  const S w = energy(I, Z.L); const auto &b = tape.back(w.i); for (int z = 0; z < Z.sets; z++) for (int k = 0; k < 10; k++) { for (int a = 0; a < 3; a++) gx[0][z][k][a] = b[I.x[z][k][a].i]; gx[1][z][k] = V3(); if (Z.thick && k < 6) for (int a = 0; a < 2; a++) gx[1][z][k][a] = b[I.y[z][k][a].i]; } return w.v; }
static void spread(const Set &Z, const Wide *W, const V3 (*g)[3][10], double w, double *f) { for (int z = 0; z < Z.sets; z++) if (z != Z.fixed) { W[z].add(g[0][z], w, Z.S[z]->loc(f)); W[z].add(g[1][z], w, Z.S[z]->shear(f), 2); } }
// first derivatives by all displacements, places of x and y as in the inputs; change: also their changes with a field
static std::shared_ptr<const Program> force_program(const Set &Z, const JointNames &N, bool heat, bool change) {
  return program(N.key(change ? 17 : 16, false, heat), [&](std::vector<int> &) { std::vector<int> out(NIN * (change ? 2 : 1), 0);
    auto run = [&](auto zero, auto get, auto put) { using T = decltype(zero); auto &tape = Tape<T>::get(); tape.clear(); auto I = std::make_unique<FluxIn<Rev<T>>>(); std::vector<T> f(NIN, T(0.0));
      if (N.parts & 2) { inputs<Rev<T>, T>(Z, false, heat, false, get, [&](int s, int k, int i) { return Lift<T>::of(N.law(s, k, i)); }, [&](int i) { return Lift<T>::of(N.num(i)); }, *I); const auto &b = tape.back(energy(*I, Z.L).i);
        for (int z = 0; z < Z.sets; z++) { for (int i = 0; i < 30; i++) f[30 * z + i] = b[I->x[z][i / 3][i % 3].i]; if (Z.S[z]->thick) for (int i = 0; i < 12; i++) f[NX + 12 * z + i] = b[I->y[z][i / 2][i % 2].i]; } }
      if (N.parts & 1) { const Sides<T> q(get, 1); V<T> c[4], cj; T cy[2][2]; joint_gradient<T>(q.G, q.g, q.J, Z.thick ? q.y : nullptr, N.point(), N.law(), nullptr, c, cj, cy, nullptr);
        for (int s = 0; s < 2; s++) { for (int a = 0; a < 3; a++) { f[30 * s + a] += cj[a] * (s ? -1.0 : 1.0); for (int b = 0; b < 2; b++) f[30 * s + 3 + 3 * b + a] += c[2 * s + b][a]; } if (Z.L.thick[s]) for (int a = 0; a < 2; a++) f[NX + 12 * s + a] += cy[s][a]; } }
      for (int i = 0; i < NIN; i++) if ((i < NX ? i / 30 : (i - NX) / 12) != Z.fixed) put(i, f[i]); };
    if (!change) run(Sym(), [&](int w, int z, int k, int a) { return N.field(0, w, z, k, a); }, [&](int i, const Sym &b) { out[i] = b.i; });
    else run(D<Sym>(), [&](int w, int z, int k, int a) { return D<Sym>(N.field(0, w, z, k, a), N.field(1, w, z, k, a)); }, [&](int i, const D<Sym> &b) { out[i] = b.v.i; out[NIN + i] = b.e.i; });
    return out; }); }
// forces on the derivatives of the fields of a set, of its displacements or shear strains
static void forces(const Pack *v, const int *out, int z, bool shear, int l, V3 *c) { const int nc = shear ? 2 : 3; for (int k = 0; k < 10; k++) { c[k] = V3(); if (k < (shear ? 6 : 10)) for (int a = 0; a < nc; a++) { const int i = out[(shear ? NX + 12 * z : 30 * z) + nc * k + a]; if (i >= 0) c[k][a] = v[i].v[l]; } } }
void flux_fint(const Model &m, const double *d, double *f, bool heat) {      // with the penalties, but for heat; four points at a time
  constexpr int L = Pack::W; struct Room { Wide W[L][3]; Spot S[L]; }; kept(m); std::vector<JointK> laws_; for (auto &j : m.joint) laws_.push_back(m.factors(j)); py::gil_scoped_release nogil;
  // the list of a group: forces on the displacements and on the shear strains of each set
  by_groups(m, [&](const Joint &j, const Joint::Group &g, size_t, std::vector<double> &list) { const int part = (heat ? 0 : 1) + (j.flux >= 0 ? 2 : 0); list.clear(); if (!part) return; static thread_local std::unique_ptr<Room> room; if (!room) room.reset(new Room); Room &Q = *room; const JointK &law = laws_[&j - m.joint.data()]; JointK k = law; const Set Z(m, j, g); std::shared_ptr<const Program> P; list.assign(5 * size_t(flux_size(j, g)), 0.0);
    for (size_t at = 0; at < g.pt.size(); at += L) { const int np = (int)std::min<size_t>(L, g.pt.size() - at); const Joint::Pt *p = &g.pt[at]; const Spot *spot[L];
      for (int l = 0; l < L; l++) { spot[l] = &Q.S[std::min(l, np - 1)]; if (l >= np) continue; Spot &S = Q.S[l]; Z.functions(m, j, g, p[l], Q.W[l]); load(m, j, Z, Q.W[l], m.sh[0].P.data(), d, S.F[0], 10); if (j.flux >= 0) laws(m, j, p[l], heat, S.C); m.law_at(j, law, p[l], k); numbers(Z, j, p[l], k, S.num); }
      if (!P) P = force_program(Z, JointNames(Z, Q.S[0], k, part), heat, false);
      const Pack *v = follow(*P, spot); for (int l = 0; l < np; l++) for (int z = 0; z < Z.sets; z++) if (z != Z.fixed) { V3 c[10]; Wide &W = Q.W[l][z]; W.local(); double *o = &list[5 * size_t(Z.off[z])]; forces(v, P->out.data(), z, false, l, c); W.add(c, p[l].w, o); if (Z.S[z]->thick) { forces(v, P->out.data(), z, true, l, c); W.add(c, p[l].w, o + 3 * W.nen, 2); } } } },
    [&](const Joint &j, const Joint::Group &g, const std::vector<double> &list) { if (list.empty()) return; const Set Z(m, j, g); for (int z = 0; z < Z.sets; z++) if (z != Z.fixed) { const Shell &S = *Z.S[z]; const auto &id = z == 2 ? g.ext : g.id[z]; const double *o = &list[5 * size_t(Z.off[z])]; double *fl = S.loc(f), *fy = S.shear(f); for (int i : id) for (int a = 0; a < 3; a++) fl[3 * i + a] += *o++; if (fy) for (int i : id) for (int a = 0; a < 2; a++) fy[2 * i + a] += *o++; } }); }

void flux_dfint(const Model &m, const double *d, const double *dP, const double *dw, double *f, bool heat) {
  using S = Rev<D1>; visit(m, [&](const Joint &j, const Joint::Group &g, const Joint::Pt &p, size_t) { static thread_local Wide W[3]; static thread_local double dR[3][10][MAXN]; static thread_local JointFields F, G; const Set Z(m, j, g); double C[2][3][36]; laws(m, j, p, heat, C);
    Z.functions(m, j, g, p, W); load(m, j, Z, W, m.sh[0].P.data(), d, F, 10);
    for (int z = 0; z < Z.sets; z++) { const Shell &Q = *Z.S[z]; W[z].turn(Q.loc(dw, 1), dR[z]); W[z].change(Q.P.data(), Q.loc(dP), dR[z], G.f[0][z]); const bool on = z != Z.fixed; W[z].change(on ? Q.loc(d) : nullptr, nullptr, dR[z], G.f[1][z]); W[z].change(on ? Q.shear(d) : nullptr, nullptr, dR[z], G.f[2][z], 2); }
    auto &tape = Tape<D1>::get(); tape.clear(); FluxIn<S> I; inputs<S, D1>(Z, false, heat, false, [&](int w, int z, int k, int a) { return D1(F.f[w][z][k][a], G.f[w][z][k][a]); }, [&](int s, int k, int i) { return D1(C[s][k][i]); }, [&](int i) { return D1(number(Z, j, p, i)); }, I); const auto &b = tape.back(energy(I, Z.L).i);
    for (int z = 0; z < Z.sets; z++) if (z != Z.fixed) for (int y = 0; y < (Z.S[z]->thick ? 2 : 1); y++) { V3 c[10]; const int nc = y ? 2 : 3; double *q = y ? Z.S[z]->shear(f) : Z.S[z]->loc(f); for (int k = 0; k < (y ? 6 : 10); k++) for (int a = 0; a < nc; a++) { const D1 &v = b[(y ? I.y[z][k][a] : I.x[z][k][a]).i]; c[k][a] = v.e; for (int i = 0; i < W[z].nen; i++) q[nc * W[z].id[i] + a] += p.w * dR[z][k][i] * v.v; } W[z].add(c, p.w, q, nc); } }); }

// Derivatives of a number of the kernel at a point, in one list: its value, those by the reference (30 for each set), by four fields (each as in the inputs), by chart tangents, arms, laws, and by A, D and H of both sides
enum { OX = 1, OF = OX + NX, OR = OF + 4 * NIN, OE = OR + 4, OC = OE + 2, OK = OC + 216, OUT = OK + 6 };
// adds w times these to the derivatives of the model. F[f]: the fields, fs[f]: their vectors, rows: of the fields that the number depends on; stress: the first field is that of the stresses, see held()
// where the derivatives go: value, by control points, weights, first field and its shear strains of each set, by the laws of the sides (those of sections that vary have a list of their own)
struct Sums { double *v, *P[3], *w[3], *d[3], *y[3], *C[2]; };
static void collect(const Set &Z, const Joint &j, const Joint::Pt &p, const Wide *W, const double *o, int rows, Adj &A, const Sums &to, size_t start, size_t n, int nf, const JointFields *F, const double *const *fs, double w) {
  double *at = &A.points[start + 11 * n]; at[8] += o[0]; *to.v += w * o[0];
  for (int z = 0; z < Z.sets; z++) { const Shell &Q = *Z.S[z]; const int s = Z.side[z]; double *gw = to.w[z]; V3 c[10];
    auto use = [&](const V3 *c, const V3 *v, const double *f, int nc) { for (int e = 0; e < 2; e++) for (int k = 0; k < rows; k++) at[2 * s + e] += w * dot(c[k], v[UP[e][k]]); W[z].weights(c, f, v, w, gw, nc, rows); };
    for (int k = 0; k < 10; k++) for (int a = 0; a < 3; a++) c[k][a] = k ? o[OX + 30 * z + 3 * k + a] : 0.0;
    W[z].add(c, w, to.P[z], 3, rows); use(c, F[0].f[0][z], Q.P.data(), 3);
    for (int f = 0; f < nf; f++) { if (!fs[f] || z == Z.fixed) continue; const double *q = o + OF + NIN * f; for (int k = 0; k < 10; k++) for (int a = 0; a < 3; a++) c[k][a] = q[30 * z + 3 * k + a]; if (!f) W[z].add(c, w, to.d[z], 3, rows); use(c, F[f].f[1][z], Q.loc(fs[f]), 3);
      if (Q.thick) { for (int k = 0; k < 10; k++) c[k] = k < 6 ? V3(q[NX + 12 * z + 2 * k], q[NX + 12 * z + 2 * k + 1], 0) : V3(); if (!f) W[z].add(c, w, to.y[z], 2, rows); use(c, F[f].f[2][z], Q.shear(fs[f]), 2); } } }
  for (int s = 0; s < 2; s++) { for (int a = 0; a < 2; a++) at[4 + 2 * s + a] += w * o[OR + 2 * s + a]; at[9 + s] += w * o[OE + s]; if (j.flux >= 0) for (int k = 0; k < 3; k++) for (int i = 0; i < 36; i++) { const double v = o[OC + 108 * s + 36 * k + i]; if (v == 0) continue; if (j.table[s].empty()) to.C[s][i] += k ? 0.0 : w * v; else A.flux[216 * n + 108 * s + 36 * k + i] += w * v; } } }

static void need_laws(const Model &m, Adj &A) { size_t n = 0; bool on = false; for (auto &j : m.joint) { for (auto &g : j.group) n += g.pt.size(); on = on || !j.table[0].empty() || !j.table[1].empty(); } if (on) A.flux.resize(216 * n, 0.0); }
// Derivatives of the number that a kind of joint_adjoint() names, places: see OUT
static std::shared_ptr<const Program> adjoint_program(const Set &Z, const JointNames &N, int kind, bool heat) {
  const bool stress = kind == 3; return program(N.key(32 + kind, stress, heat), [&](std::vector<int> &) { std::vector<Sym> out(OUT);
    // seed: the number of a displacement from its parts along d, a, b, c; read(f, bar): derivative of the highest coefficient with respect to the part f
    auto go = [&](auto seed, auto top, auto read) { const Sym o(0.0); using T = decltype(seed(o, o, o, o)); using S = Rev<T>; auto get = [&](int w, int z, int k, int a) { return w == 0 ? T(Lift<T>::of(N.field(0, 0, z, k, a))) : w < 3 ? seed(stress ? o : N.field(0, w, z, k, a), N.field(1, w, z, k, a), N.field(2, w, z, k, a), N.field(3, w, z, k, a)) : seed(N.field(0, w - 2, z, k, a), o, o, o); };
      if (N.parts & 2) { auto &tape = Tape<T>::get(); tape.clear(); auto I = std::make_unique<FluxIn<S>>(); inputs<S, T>(Z, stress, heat, true, get, [&](int s, int k, int i) { return Lift<T>::of(N.law(s, k, i)); }, [&](int i) { return Lift<T>::of(N.num(i)); }, *I); const S w = energy(*I, Z.L); const auto &b = tape.back(w.i); auto bar = [&](const S &q) { return q.i < 0 ? T(0.0) : b[q.i]; }; out[0] = top(w.v);
        for (int z = 0; z < Z.sets; z++) { for (int i = 0; i < 30; i++) { out[OX + 30 * z + i] = top(bar(I->X[z][i / 3][i % 3])); if (z != Z.fixed) for (int f = 0; f < 4; f++) out[OF + NIN * f + 30 * z + i] = read(f, bar((stress && !f ? I->u : I->x)[z][i / 3][i % 3])); }
          if (Z.S[z]->thick && z != Z.fixed) for (int i = 0; i < 12; i++) for (int f = 0; f < 4; f++) out[OF + NIN * f + NX + 12 * z + i] = read(f, bar((stress && !f ? I->yu : I->y)[z][i / 2][i % 2])); }
        for (int s = 0; s < 2; s++) { for (int a = 0; a < 2; a++) out[OR + 2 * s + a] = top(bar(I->r[s][a])); out[OE + s] = top(bar(I->e[s])); for (int i = 0; i < 108; i++) out[OC + 108 * s + i] = top(bar(I->C[s][i / 36][i / 6 % 6][i % 6])); } }
      if (N.parts & 1) { const bool thick = Z.thick; const Sides<T> q(get, 1); const auto p = N.point(); const auto k = N.law(); V<T> SG[4], Sg[4], Sj; T SK[6], Sz[2][2], Sr[2][2], Se[2], more[5], Sm[5]; using L = D<Sym>; std::unique_ptr<Sides<L>> state;
        if constexpr (std::is_same<T, D<D<L>>>::value) if (stress) { state.reset(new Sides<L>([&](int w, int z, int k, int a) { const Sym v = N.field(0, w, z, k, a); return w ? L(o, v) : L(v); }, 1)); L lin[5]; residual<L>(state->G, state->g, state->J, thick ? state->y : nullptr, p, k, lin); for (int i = 0; i < 5; i++) more[i] = T(D<L>(0.0), D<L>(lin[i].e)); }
        joint_gradient<T>(q.G, q.g, q.J, thick ? q.y : nullptr, p, held(k, stress), SG, Sg, Sj, Sz, SK, Sr, Se, static_cast<const double *>(nullptr), stress ? more : nullptr, Sm);
        auto put = [&](int f, int s, int k, int a, const Sym &v) { if (s != Z.fixed) out[OF + NIN * f + 30 * s + 3 * k + a] += v; }; auto puty = [&](int f, int s, int a, const Sym &v) { if (Z.L.thick[s] && s != Z.fixed) out[OF + NIN * f + NX + 12 * s + a] += v; }; Sym value(0.0);
        for (int s = 0; s < 2; s++) { for (int a = 0; a < 3; a++) { for (int b = 0; b < 2; b++) out[OX + 30 * s + 3 + 3 * b + a] += top(SG[2 * s + b][a]) + top(Sg[2 * s + b][a]); for (int f = stress; f < 4; f++) { put(f, s, 0, a, read(f, Sj[a]) * (s ? -1.0 : 1.0)); for (int b = 0; b < 2; b++) put(f, s, 1 + b, a, read(f, Sg[2 * s + b][a])); }
            value += read(1, Sj[a]) * N.field(1, 1, s, 0, a) * (s ? -1.0 : 1.0); for (int b = 0; b < 2; b++) value += read(1, Sg[2 * s + b][a]) * N.field(1, 1, s, 1 + b, a); }
          if (Z.L.thick[s]) for (int a = 0; a < 2; a++) { for (int f = stress; f < 4; f++) puty(f, s, a, read(f, Sz[s][a])); value += read(1, Sz[s][a]) * N.field(1, 2, s, 0, a); }
          for (int a = 0; a < 2; a++) out[OR + 2 * s + a] += top(Sr[s][a]); out[OE + s] += top(Se[s]); } out[0] += value; for (int i = 0; i < 6; i++) out[OK + i] = top(SK[i]);
        if constexpr (std::is_same<T, D<D<L>>>::value) if (stress) { V<Sym> f; for (int a = 0; a < 3; a++) { f[a] = Sm[2 + a].v.e.e; for (int s = 0; s < 2; s++) put(0, s, 0, a, f[a] * (s ? -1.0 : 1.0)); } if (k.single) return;      // forces of a and b together on the linear change of the angle and the jump
          const V<L> lj(f), mx[2] = {lj * k.arm[0], lj * (k.arm[1] * -1.0)}; V<L> Sh[4]; L Sw[2][2], rb[2]; const L(*y)[2] = thick ? state->y : nullptr; const auto A = angle<L>(state->g, y, p); angle_t<L>(state->g, y, p, A, L(Sm[0].v.e.e), L(Sm[1].v.e.e), Sh, Sw, mx, rb);
          for (int s = 0; s < 2; s++) { for (int b = 0; b < 2; b++) for (int a = 0; a < 3; a++) { put(0, s, 1 + b, a, Sh[2 * s + b][a].v); out[OX + 30 * s + 3 + 3 * b + a] += Sh[2 * s + b][a].e; } for (int a = 0; a < 2; a++) puty(0, s, a, Sw[s][a].v); out[OE + s] += dot(lj, A.m[s]).e * (s ? -1.0 : 1.0); } for (int a = 0; a < 2; a++) out[OR + a] += rb[a].e; } } };
    using D1S = D<Sym>; using D2S = D<D1S>; using D3S = D<D2S>; using Y = const Sym &; const Sym o(0.0); auto t1 = [](const D1S &c) { return c.e; }; auto t2 = [](const D2S &c) { return c.e.e; }; auto t3 = [](const D3S &c) { return c.e.e.e; };
    if (kind == 0) go([](Y u, Y a, Y, Y) { return D1S(u, a); }, t1, [o](int f, const D1S &b) { return f == 0 ? b.e : f == 1 ? b.v : o; });
    if (kind == 1) go([](Y u, Y a, Y b, Y) { return D2S(D1S(u, a), D1S(b)); }, t2, [o](int f, const D2S &b) { return f == 0 ? b.e.e : f == 1 ? b.e.v : f == 2 ? b.v.e : o; });
    if (kind == 2 || kind == 3) go([](Y u, Y a, Y b, Y) { return D3S(D2S(D1S(0.0, a), D1S(b)), D2S(D1S(u))); }, t3, [o](int f, const D3S &b) { return f == 0 ? b.v.e.e : f == 1 ? b.e.e.v : f == 2 ? b.e.v.e : o; });
    if (kind == 4) go([](Y u, Y a, Y b, Y c) { return D3S(D2S(D1S(u, a), D1S(b)), D2S(D1S(c))); }, t3, [](int f, const D3S &b) { return f == 0 ? b.e.e.e : f == 1 ? b.e.e.v : f == 2 ? b.e.v.e : b.v.e.e; });
    std::vector<int> r; for (const Sym &x : out) r.push_back(x.i); return r; }); }
void flux_adjoint(const Model &m, int kind, const double *d_, const double *a_, const double *b_, const double *c_, Adj &A, bool heat) {      // with the penalties, but for heat; four points at a time
  kept(m); need_laws(m, A); size_t n = 0; for (auto &j : m.joint) for (auto &g : j.group) n += g.pt.size(); const size_t start = A.points.size(), links = A.links.size(); A.points.resize(start + 11 * n, 0.0); if (!heat) A.links.resize(links + 6 * n, 0.0);
  constexpr int L = Pack::W; struct Room { Wide W[L][3]; Spot S[L]; }; const double *fs[4] = {d_, a_, b_, c_}; std::vector<JointK> laws_; for (auto &j : m.joint) laws_.push_back(m.factors(j)); py::gil_scoped_release nogil;
  // the list of a group: value, C and S of both sides, then for each set the derivatives by the control points, weights, displacements and shear strains
  by_groups(m, [&](const Joint &j, const Joint::Group &g, size_t n, std::vector<double> &list) { const int part = (heat ? 0 : 1) + (j.flux >= 0 ? 2 : 0), rows = j.flux < 0 ? 3 : 10, more = j.flux < 0 ? 6 : 15; list.clear(); if (!part) return; static thread_local std::unique_ptr<Room> room; if (!room) room.reset(new Room); Room &Q = *room; const JointK &law = laws_[&j - m.joint.data()]; JointK k = law; const Set Z(m, j, g); std::shared_ptr<const Program> P;
      list.assign(81 + 9 * size_t(flux_size(j, g)), 0.0); Sums to; to.v = &list[0]; for (int s = 0; s < 2; s++) to.C[s] = &list[1 + 40 * s]; for (int z = 0; z < Z.sets; z++) { const int c = z == 2 ? (int)g.ext.size() : (int)g.id[z].size(); to.P[z] = &list[81 + 9 * size_t(Z.off[z])]; to.w[z] = to.P[z] + 3 * c; to.d[z] = to.w[z] + c; to.y[z] = to.d[z] + 3 * c; }
      for (size_t at = 0; at < g.pt.size(); at += L) { const int np = (int)std::min<size_t>(L, g.pt.size() - at); const Joint::Pt *p = &g.pt[at]; const Spot *spot[L];
        for (int l = 0; l < L; l++) { spot[l] = &Q.S[std::min(l, np - 1)]; if (l >= np) continue; Spot &S = Q.S[l]; Z.functions(m, j, g, p[l], Q.W[l]); for (int f = 0; f < 4; f++) load(m, j, Z, Q.W[l], f ? nullptr : m.sh[0].P.data(), fs[f], S.F[f], more); if (j.flux >= 0) laws(m, j, p[l], heat, S.C); m.law_at(j, law, p[l], k); numbers(Z, j, p[l], k, S.num); }
        if (!P) P = adjoint_program(Z, JointNames(Z, Q.S[0], k, part), kind, heat);
        const Pack *v = follow(*P, spot); for (int l = 0; l < np; l++, n++) { double o[OUT]; for (int i = 0; i < OUT; i++) o[i] = P->out[i] < 0 ? 0.0 : v[P->out[i]].v[l]; const double w = p[l].w; for (int z = 0; z < Z.sets; z++) Q.W[l][z].local(); collect(Z, j, p[l], Q.W[l], o, rows, A, to, start, n, 4, Q.S[l].F, fs, w);
          if (part & 1) for (int s = 0; s < 2; s++) { const double *K = o + OK; for (int i = 0; i < 3; i++) A.links[links + 6 * n + 2 * i + s] = w * K[2 * i + s]; if (!j.law[s].empty()) continue;      // A = (C11 + C22) / 2, D = (C44 + C55) / 2, H = (S11 + S22) / 2
              double *C = to.C[s]; for (int i : {0, 7}) C[i] += 0.5 * w * K[s]; for (int i : {21, 28}) C[i] += 0.5 * w * K[2 + s]; for (int i : {0, 3}) C[36 + i] += 0.5 * w * K[4 + s]; } } } },
    [&](const Joint &j, const Joint::Group &g, const std::vector<double> &list) { if (list.empty()) return; const Set Z(m, j, g); const double *o = list.data(); A.v += *o++; for (int s = 0; s < 2; s++) { for (int i = 0; i < 36; i++) A.C[36 * j.patch[s] + i] += *o++; for (int i = 0; i < 4; i++) A.S[4 * j.patch[s] + i] += *o++; }
      for (int z = 0; z < Z.sets; z++) { const Shell &S = *Z.S[z]; const auto &id = z == 2 ? g.ext : g.id[z]; double *P = S.loc(A.P.data()), *w = S.loc(A.w.data(), 1), *d = S.loc(A.d.data()), *y = S.shear(A.d.data()); for (int i : id) for (int a = 0; a < 3; a++) P[3 * i + a] += *o++; for (int i : id) w[i] += *o++; for (int i : id) for (int a = 0; a < 3; a++) d[3 * i + a] += *o++; if (y) for (int i : id) for (int a = 0; a < 2; a++) y[2 * i + a] += *o++; else o += 2 * id.size(); } }); }

std::vector<double> flux_state(const Model &m, int joint, const double *d) {
  using S = Rev<double>; std::vector<double> r; const Joint *J = &m.joint.at(joint); if (J->flux < 0) return r; r.resize(5 * J->side.size()); size_t n = 0;
  visit(m, [&](const Joint &j, const Joint::Group &g, const Joint::Pt &p, size_t) { if (&j != J) return; static thread_local Wide W[3]; static thread_local JointFields F; const Set Z(m, j, g); Z.functions(m, j, g, p, W); load(m, j, Z, W, m.sh[0].P.data(), d, F, 10); double *o = &r[5 * n++];
    for (int heat = 0; heat < 2; heat++) { double C[2][3][36]; laws(m, j, p, heat, C); Tape<double>::get().clear(); FluxIn<S> I; inputs<S, double>(Z, false, heat, false, [&](int w, int z, int k, int a) { return F.f[w][z][k][a]; }, [&](int s, int k, int i) { return C[s][k][i]; }, [&](int i) { return number(Z, j, p, i); }, I);
      const FluxOut<S> O = flux(I, Z.L); const double sg = (j.flux ? 1 : -1) * (heat ? -m.warm : 1.0); for (int a = 0; a < 3; a++) o[a] += sg * O.f[a].v; o[3] -= sg * O.f[3].v; if (!heat) o[4] = work(O.f, O.o, Z.L.other > 1).v + 0.5 * O.k.v * O.o[5].v * O.o[5].v; } }); return r; }

// ---- energy-momentum scheme ---- The energy at a point depends on numbers that a rigid motion does not change: the products of the base vectors a_1, a_2 of side s with each other, and those of all other vectors v at the point (jump and
// derivatives of both sides) with a_1, a_2 and the normal t; besides on the shear strains. The change of a product over a step is exactly that of its linearisation at the mean state, D(p . q) = p~ . Dq + q~ . Dp, and that of the normal
// follows as in motion.hpp. The force is the mean gradient along the straight line between the two sets of numbers, by Gauss points, on these changes: its work is the change of the energy, and it has neither a resultant nor a moment about the
// mean state. The strains of the mean state itself never enter: between two states turned by the angle phi it is shorter by phi^2 / 8, which in stiff directions gives forces far above the true ones
template <class S> struct Products { static constexpr int MOST = 80; int n = 0, nv = 0, ne = 0, ny = 0; struct Vec { int set, k; } v[24]; Vec y[24]; int other; bool swept[MOST];      // v[0]: the jump, v[1], v[2]: base vectors
  S E[2][MOST]; V<S> V_[2][24], M[24], t[2], tm, r[3], up[2];                    // r: reciprocal vectors of the means of (a_1, a_2, t); up: those of a_1, a_2 at the end
  static int place(int i) { return i ? 3 * i - 3 : 3; }                          // of the products of a vector; the first three are those of the base vectors
  Products(const Set &Z, const Active &A) { const int s = Z.L.s; other = 1 - s; v[nv++] = {s, 0}; v[nv++] = {s, 1}; v[nv++] = {s, 2};
    for (int b = 0; b < A.nb; b++) { const Block &B = A.b[b]; if (B.shear) y[ny++] = {B.set, B.k}; else if (B.k && !(B.set == s && B.k < 3)) v[nv++] = {B.set, B.k}; } std::fill(swept, swept + MOST, true);
    for (int b = 0; b < A.nb; b++) { const Block &B = A.b[b]; if (B.k > 0 && !A.sweep[B.at]) { if (B.shear) { for (int i = 0; i < ny; i++) if (y[i].set == B.set && y[i].k == B.k) swept[3 * nv - 3 + 2 * i] = swept[3 * nv - 2 + 2 * i] = false; } else for (int i = 3; i < nv; i++) if (v[i].set == B.set && v[i].k == B.k) for (int c = 0; c < 3; c++) swept[place(i) + c] = false; } }
    ne = 3 * nv - 3 + 2 * ny; }
  // the vectors of the field x of I: displacements added to the reference, the jump without its value at rest with rigid arms; whole = false: of a change
  void vectors(const FluxIn<S> &I, const V<S> (*x)[10], bool whole, V<S> *o) const { const int s = 1 - other; o[0] = x[s][0] - x[other][0]; if (whole && I.arms) o[0] = o[0] - rest(I); for (int i = 1; i < nv; i++) { o[i] = x[v[i].set][v[i].k]; if (whole) o[i] = I.X[v[i].set][v[i].k] + o[i]; } }
  V<S> rest(const FluxIn<S> &I) const { const int s = 1 - other; return unit(cross(I.X[s][1], I.X[s][2])) * I.e[s] - unit(cross(I.X[other][1], I.X[other][2])) * I.e[other]; }
  void state(int i, const FluxIn<S> &I, const V<S> (*x)[10], const S (*z)[6][2]) { V<S> *w = V_[i]; S *e = E[i]; vectors(I, x, true, w); t[i] = unit(cross(w[1], w[2])); e[0] = dot(w[1], w[1]); e[1] = dot(w[2], w[2]); e[2] = dot(w[1], w[2]);
    for (int k = 0; k < nv; k++) if (!k || k > 2) { S *p = e + place(k); p[0] = dot(w[k], w[1]); p[1] = dot(w[k], w[2]); p[2] = dot(w[k], t[i]); } for (int k = 0; k < 2 * ny; k++) e[3 * nv - 3 + k] = z[y[k / 2].set][y[k / 2].k][k % 2]; }
  void means() { for (int k = 0; k < nv; k++) M[k] = (V_[0][k] + V_[1][k]) * 0.5; tm = (t[0] + t[1]) * 0.5; { const V<S> n = cross(M[2], tm); const S i = inv(dot(M[1], n)); r[0] = n * i; r[1] = cross(tm, M[1]) * i; r[2] = cross(M[1], M[2]) * i; }
    const V<S> n = cross(V_[1][2], t[1]); const S i = inv(dot(V_[1][1], n)); up[0] = n * i; up[1] = cross(t[1], V_[1][1]) * i; }
  // changes of the numbers for a field with the vectors a and the shear strains z
  void changes(const V<S> *a, const S (*z)[6][2], S *o) const { const V<S> dt = r[0] * dot(tm, a[1]) + r[1] * dot(tm, a[2]); o[0] = dot(M[1], a[1]) * 2.0; o[1] = dot(M[2], a[2]) * 2.0; o[2] = dot(M[1], a[2]) + dot(M[2], a[1]);
    for (int k = 0; k < nv; k++) if (!k || k > 2) { S *p = o + place(k); p[0] = dot(a[k], M[1]) + dot(M[k], a[1]); p[1] = dot(a[k], M[2]) + dot(M[k], a[2]); p[2] = dot(a[k], tm) - dot(M[k], dt); } for (int k = 0; k < 2 * ny; k++) o[3 * nv - 3 + k] = z[y[k / 2].set][y[k / 2].k][k % 2]; }
  // forces on the vectors for the derivatives W by the numbers
  void force(const S *W, V<S> *f) const { V<S> R; f[1] = M[1] * (W[0] * 2.0) + M[2] * W[2]; f[2] = M[2] * (W[1] * 2.0) + M[1] * W[2]; for (int k = 0; k < nv; k++) if (!k || k > 2) { const S *p = W + place(k); f[k] = M[1] * p[0] + M[2] * p[1] + tm * p[2]; f[1] += M[k] * p[0]; f[2] += M[k] * p[1]; R += M[k] * p[2]; }
    for (int a = 0; a < 2; a++) f[1 + a] = f[1 + a] - tm * dot(R, r[a]); } };
// displacements and shear strains with the numbers E, in a frame of their own: the energy does not depend on it
template <class S> static void restore(const Products<S> &P, const S *E, FluxIn<S> &I) { const S l = sqrt(E[0]), il = inv(l), b = E[2] * il, h = sqrt(E[1] - b * b), ih = inv(h); V<S> v[24]; v[1] = V<S>(l, S(0.0), S(0.0)); v[2] = V<S>(b, h, S(0.0)); const int s = 1 - P.other;
  for (int k = 0; k < P.nv; k++) if (!k || k > 2) { const S *p = E + P.place(k); const S a = p[0] * il; v[k] = V<S>(a, (p[1] - b * a) * ih, p[2]); }
  I.x[P.other][0] = V<S>(); I.x[s][0] = v[0]; if (I.arms) I.x[s][0] += P.rest(I); for (int k = 1; k < P.nv; k++) I.x[P.v[k].set][P.v[k].k] = v[k] - I.X[P.v[k].set][P.v[k].k]; for (int k = 0; k < 2 * P.ny; k++) I.y[P.y[k / 2].set][P.y[k / 2].k][k % 2] = E[3 * P.nv - 3 + k]; }
// Gauss points of the line between the two states, side by side
static const Pack ALONG = [] { Pack p; const double a = 0.069431844202973712, b = 0.33000947820757187; p[0] = a; p[1] = b; p[2] = 1 - b; p[3] = 1 - a; return p; }(), SHARE = [] { Pack p; p[0] = p[3] = 0.17392742256872693; p[1] = p[2] = 0.32607257743127307; return p; }();
static constexpr double WIDE = 0.1;
// one part of the line is enough for the steps of a motion; two where the metric changes so much that the energy would show it (error with the eighth power). few: 0 where two points are enough (fourth power)
template <class S> static int parts(const Products<S> &P, double (*num)(const S &), bool few = false) { double most = 0; const double A = num(P.E[1][0]), B = num(P.E[1][1]); for (int k = 0; k < 3; k++) most = std::max(most, std::abs(num(P.E[1][k]) - num(P.E[0][k])) / (k ? k > 1 ? std::sqrt(A * B) : B : A)); return most > WIDE ? 2 : few && most < 2e-3 ? 0 : 1; }
static double total(const Pack &a) { double s = 0; for (int i = 0; i < Pack::W; i++) s += a[i] * SHARE[i]; return s; }

struct States { JointFields F[2]; double C[2][3][36]; void load(const Model &m, const Joint &j, const Set &Z, const Wide *W, const Joint::Pt &p, const double *d0, const double *d1, bool heat, int n) { laws(m, j, p, heat, C); ::load(m, j, Z, W, m.sh[0].P.data(), d0, F[0], n); ::load(m, j, Z, W, nullptr, d1, F[1], n); } };
template <class S> static FluxIn<S> &room() { static thread_local FluxIn<S> I; I = FluxIn<S>(); return I; }
template <class S, class G> static void field(const Set &Z, G get, FluxIn<S> &I) { for (int z = 0; z < Z.sets; z++) { for (int k = 0; k < 10; k++) for (int a = 0; a < 3; a++) I.x[z][k][a] = get(1, z, k, a); if (Z.thick) for (int k = 0; k < 6; k++) for (int a = 0; a < 2; a++) I.y[z][k][a] = get(2, z, k, a); } }
// first derivatives of the energy by the numbers E, and with H the second ones [ne][ne]; I: the constants
static void by_products(const Set &Z, const Products<Pack> &P, const Pack *E, const FluxIn<Rev<Pack>> &I0, const Active &A, Pack *W, Pack *H) { using S = Rev<Pack>; auto &tape = Tape<Pack>::get(); tape.clear(); static thread_local FluxIn<S> I; I = I0; const int n = P.ne; const Products<S> Q(Z, A); S e[80]; for (int i = 0; i < n; i++) e[i] = S::input(E[i]);
  restore(Q, e, I); const S w = energy(I, Z.L); const auto &g = tape.back(w.i); for (int i = 0; i < n; i++) W[i] = g[e[i].i]; if (!H) return;
  static thread_local std::vector<int> cols, rows; cols.clear(); rows.resize(n); std::fill(H, H + n * n, Pack(0.0)); for (int i = 0; i < n; i++) { rows[i] = i; if (P.swept[i]) cols.push_back(i); } tape.use(w.i, cols, rows); constexpr int L = Tape<Pack>::N; const int nc = (int)cols.size();      // linear in the third derivatives, as in curvature()
  for (int c = 0, q = 0; c < nc; c += L, q++) { const int m = std::min(L, nc - c); second(tape, q, m); const auto &row = tape.pass[q].rows; const Pack *v = tape.value.data(); for (int k = 0; k < n; k++) if (row[k] >= 0) for (int l = 0; l < m; l++) H[n * k + cols[c + l]] = H[n * cols[c + l] + k] = v[L * row[k] + l]; } }

void flux_mean_fint(const Model &m, const double *d0, const double *d1, double *f, bool heat) { kept(m);
  // the Gauss points of all points of an element are lanes of one queue, so that points with few of them share a record: two are enough where the metric hardly changes, as in thin shells that bend
  constexpr int L = Pack::W; struct At { Wide W[3]; States S; Products<double> P; double G[Products<double>::MOST]; }; struct Lane { int at; double s, share; }; static thread_local std::vector<std::unique_ptr<At>> room_; static const double two = 0.21132486540518712;
  for (auto &j : m.joint) if (j.flux >= 0) for (auto &g : j.group) { const Set Z(m, j, g); const Active A(Z); const Products<Pack> Q(Z, A); const int np = (int)g.pt.size(); std::vector<Lane> todo;
    for (int l = 0; l < np; l++) { if ((int)room_.size() <= l) room_.emplace_back(new At{{}, {}, Products<double>(Z, A), {}}); At &a = *room_[l]; a.P = Products<double>(Z, A); Products<double> &P = a.P; std::fill(a.G, a.G + P.ne, 0.0); Z.functions(m, j, g, g.pt[l], a.W); a.S.load(m, j, Z, a.W, g.pt[l], d0, d1, heat, 10);
      static thread_local FluxIn<double> I; for (int z = 0; z < Z.sets; z++) for (int k = 0; k < 10; k++) I.X[z][k] = a.S.F[0].f[0][z][k]; I.arms = Z.arms; for (int s = 0; s < 2; s++) I.e[s] = j.arm[s]; for (int i = 0; i < 2; i++) { field(Z, [&](int w, int z, int k, int c) { return a.S.F[i].f[w][z][k][c]; }, I); P.state(i, I, I.x, I.y); } P.means();
      const int n = parts<double>(P, [](const double &a) { return a; }, true); if (!n) { todo.push_back({l, two, 0.5}); todo.push_back({l, 1 - two, 0.5}); } for (int q = 0; q < n; q++) for (int i = 0; i < L; i++) todo.push_back({l, (ALONG[i] + q) / n, SHARE[i] / n}); }
    for (size_t at = 0; at < todo.size(); at += L) { Lane q[L]; for (int l = 0; l < L; l++) { q[l] = todo[std::min(at + l, todo.size() - 1)]; if (at + l >= todo.size()) q[l].share = 0; } auto lanes = [&](auto f) { Pack r; for (int l = 0; l < L; l++) r[l] = f(l); return r; };
      static thread_local FluxIn<Rev<Pack>> K; inputs<Rev<Pack>, Pack>(Z, false, heat, false, [&](int w, int z, int k, int a) { return lanes([&](int l) { return room_[q[l].at]->S.F[0].f[w][z][k][a]; }); }, [&](int s, int k, int i) { return lanes([&](int l) { return room_[q[l].at]->S.C[s][k][i]; }); }, [&](int i) { return lanes([&](int l) { return number(Z, j, g.pt[q[l].at], i); }); }, K, true);
      Pack E[80], D[80]; for (int i = 0; i < Q.ne; i++) E[i] = lanes([&](int l) { const auto &e = room_[q[l].at]->P.E; return e[0][i] + q[l].s * (e[1][i] - e[0][i]); }); by_products(Z, Q, E, K, A, D, nullptr); for (int l = 0; l < L; l++) for (int i = 0; i < Q.ne; i++) room_[q[l].at]->G[i] += q[l].share * D[i][l]; }
    for (int l = 0; l < np; l++) { At &a = *room_[l]; const Products<double> &P = a.P; V3 q[24], c[2][3][10]; P.force(a.G, q); c[0][Z.L.s][0] = q[0]; c[0][P.other][0] = q[0] * -1.0; for (int k = 1; k < P.nv; k++) c[0][P.v[k].set][P.v[k].k] = q[k]; for (int k = 0; k < 2 * P.ny; k++) c[1][P.y[k / 2].set][P.y[k / 2].k][k % 2] = a.G[3 * P.nv - 3 + k]; spread(Z, a.W, c, g.pt[l].w, f); } } }

// derivative of the force with respect to the end of the step at four points, H[A.n][A.n]. fast: second derivatives of the energy in the middle of the line only, enough for Newton's method and four times cheaper
static void mean_matrix(const Set &Z, const Active &A, const Joint &j, bool heat, bool fast, const States *F, const Joint::Pt *const *p, Pack *H) {
  constexpr int L = Pack::W; auto lanes = [&](auto f) { Pack r; for (int l = 0; l < L; l++) r[l] = f(l); return r; }; static thread_local Products<Pack> P(Z, A); P = Products<Pack>(Z, A); auto &I = room<Pack>(); const int ne = P.ne, n = A.n;
  for (int z = 0; z < Z.sets; z++) for (int k = 0; k < 10; k++) for (int a = 0; a < 3; a++) I.X[z][k][a] = lanes([&](int l) { return F[l].F[0].f[0][z][k][a]; }); I.arms = Z.arms; for (int s = 0; s < 2; s++) I.e[s] = Pack(j.arm[s]);
  for (int i = 0; i < 2; i++) { field(Z, [&](int w, int z, int k, int a) { return lanes([&](int l) { return F[l].F[i].f[w][z][k][a]; }); }, I); P.state(i, I, I.x, I.y); } P.means();
  static thread_local std::vector<Pack> K, one, T; K.resize(ne * ne); one.resize(ne * ne); T.assign(ne * n, Pack(0.0)); Pack E[80], W[80], G[80];
  auto constants = [&](auto at) -> FluxIn<Rev<Pack>> & { auto &I = room<Rev<Pack>>(); inputs<Rev<Pack>, Pack>(Z, false, heat, false, [&](int w, int z, int k, int a) { return lanes([&](int l) { return F[at(l)].F[0].f[w][z][k][a]; }); }, [&](int s, int k, int i) { return lanes([&](int l) { return F[at(l)].C[s][k][i]; }); }, [&](int i) { return lanes([&](int l) { return number(Z, j, *p[at(l)], i); }); }, I, true); return I; };
  if (fast) { for (int i = 0; i < ne; i++) E[i] = (P.E[0][i] + P.E[1][i]) * 0.5; by_products(Z, P, E, constants([](int l) { return l; }), A, W, K.data()); for (Pack &x : K) x = x * 0.5; }
  else { std::fill(K.begin(), K.end(), Pack(0.0)); std::fill(W, W + ne, Pack(0.0)); for (int l = 0; l < L; l++) { static thread_local int lane; lane = l; const int np = parts<Pack>(P, [](const Pack &a) { return a[lane]; });
      for (int q = 0; q < np; q++) { const Pack s = (ALONG + Pack(q)) * (1.0 / np); for (int i = 0; i < ne; i++) E[i] = Pack(P.E[0][i][l]) + s * (P.E[1][i][l] - P.E[0][i][l]); by_products(Z, P, E, constants([l](int) { return l; }), A, G, one.data()); for (int i = 0; i < ne; i++) W[i][l] += total(G[i]) / np; for (int i = 0; i < ne * ne; i++) K[i][l] += total(one[i] * s) / np; } } }
  int at[24], aty[24]; for (int b = 0; b < A.nb; b++) { const Block &B = A.b[b]; if (B.shear) { for (int i = 0; i < P.ny; i++) if (P.y[i].set == B.set && P.y[i].k == B.k) aty[i] = B.at; } else for (int i = 0; i < P.nv; i++) if (P.v[i].set == B.set && P.v[i].k == B.k) at[i] = B.at; } const int minus = A.value[1][0];
  // changes of the numbers as sums over the displacements: at the means (row of the force), and at the end of the step
  struct Term { int e, col; Pack c; }; static thread_local std::vector<Term> B[2]; for (int e = 0; e < 2; e++) { auto &b = B[e]; b.clear(); const V<Pack> *v = e ? P.V_[1] : P.M, *r = e ? P.up : P.r, &t = e ? P.t[1] : P.tm; auto put = [&](int e, int k, const V<Pack> &c) { for (int a = 0; a < 3; a++) { b.push_back({e, at[k] + a, c[a]}); if (!k) b.push_back({e, minus + a, -c[a]}); } };
    put(0, 1, v[1] * 2.0); put(1, 2, v[2] * 2.0); put(2, 1, v[2]); put(2, 2, v[1]); for (int k = 0; k < P.nv; k++) if (!k || k > 2) { const int q = P.place(k); for (int a = 0; a < 2; a++) { put(q + a, k, v[1 + a]); put(q + a, 1 + a, v[k]); put(q + 2, 1 + a, t * -dot(v[k], r[a])); } put(q + 2, k, t); }
    for (int k = 0; k < 2 * P.ny; k++) b.push_back({3 * P.nv - 3 + k, aty[k / 2] + k % 2, Pack(1.0)}); }
  for (const Term &b : B[1]) for (int i = 0; i < ne; i++) T[n * i + b.col] += K[ne * b.e + i] * b.c;
  std::fill(H, H + n * n, Pack(0.0)); for (const Term &b : B[0]) { Pack *h = H + n * b.col; const Pack *q = &T[n * b.e], c = b.c; for (int i = 0; i < n; i++) h[i] += c * q[i]; }
  // the change of the means at fixed derivatives of the energy
  auto add = [&](int k, int l, int a, int b, const Pack &c) { H[n * (at[k] + a) + at[l] + b] += c; if (!k) H[n * (minus + a) + at[l] + b] -= c; if (!l) H[n * (at[k] + a) + minus + b] -= c; }; auto same = [&](int k, int l, const Pack &c) { for (int a = 0; a < 3; a++) add(k, l, a, a, c); };
  auto dyad = [&](int k, int l, const V<Pack> &x, const V<Pack> &y) { for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) add(k, l, a, b, x[a] * y[b]); }; V<Pack> R; same(1, 1, W[0]); same(2, 2, W[1]); same(1, 2, W[2] * 0.5); same(2, 1, W[2] * 0.5);
  for (int k = 0; k < P.nv; k++) if (!k || k > 2) { const Pack *w = W + P.place(k); R += P.M[k] * w[2]; for (int a = 0; a < 2; a++) { same(k, 1 + a, w[a] * 0.5); same(1 + a, k, w[a] * 0.5); dyad(k, 1 + a, P.up[a] * (w[2] * -0.5), P.t[1]); dyad(1 + a, k, P.tm * (w[2] * -0.5), P.r[a]); } }
  for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) { const V<Pack> &u = P.up[b]; dyad(1 + a, 1 + b, u * (dot(R, P.r[a]) * 0.5) - P.tm * (dot(P.r[a], u) * dot(R, P.r[2]) * 0.5), P.t[1]); dyad(1 + a, 1 + b, P.tm * (dot(R, P.r[b]) * 0.5), P.r[a]); } }

static void mean_block(const Model &m, const FluxTask &t, const Joint &j, const Joint::Group &g, Mats &K) { kept(m);
  constexpr int L = Pack::W; struct Room { Wide W[L][3]; States F[L]; }; static thread_local std::unique_ptr<Room> room; if (!room) room.reset(new Room); Room &Q = *room; const Set Z(m, j, g); const Active A(Z); const int N = flux_size(j, g), np = (int)g.pt.size(); static thread_local std::vector<Pack> H; H.resize(A.n * A.n); K.start(N); std::vector<int> place(A.n * A.n); for (size_t i = 0; i < place.size(); i++) place[i] = (int)i;
  static const int none[10] = {}; for (int at = 0; at < np; at += L) { const Joint::Pt *p[L]; double w[L]; Rows R; for (int l = 0; l < L; l++) { const bool on = at + l < np; p[l] = &g.pt[on ? at + l : at]; w[l] = on ? p[l]->w : 0.0; Z.functions(m, j, g, *p[l], Q.W[l]); Q.F[l].load(m, j, Z, Q.W[l], *p[l], t.mean, t.d1, t.heat, 10); for (int z = 0; z < Z.sets; z++) { R.nen[z] = Q.W[l][z].nen; R.R[l][z] = Q.W[l][z].R; R.lo[l][z] = Q.W[l][z].lo; R.hi[l][z] = Q.W[l][z].hi; if (z == Z.fixed) R.lo[l][z] = R.hi[l][z] = none; } }
    mean_matrix(Z, A, j, t.heat, t.fast, Q.F, p, H.data()); product(Z, A, H.data(), place.data(), R, R, w, N, false, K); } }

// derivatives of a . force: one record of  sum_g d/de W(E0 + s_g (E1 - E0) + e dE(a)),  dE(a) the changes of the numbers for the field a at the mean state
void flux_mean_adjoint(const Model &m, const double *d0, const double *d1, const double *a_, Adj &A, double *first, size_t start, bool heat) {
  need_laws(m, A); { size_t n = 0; for (auto &j : m.joint) for (auto &g : j.group) n += g.pt.size(); if (A.points.size() < start + 11 * n) A.points.resize(start + 11 * n, 0.0); }
  visit(m, [&](const Joint &j, const Joint::Group &g, const Joint::Pt &p, size_t n) { static thread_local Wide W[3]; static thread_local States S; static thread_local JointFields Fa; const Set Z(m, j, g); const Active Q(Z); using R = Rev<D1P>; auto &tape = Tape<D1P>::get(); tape.clear();
    Z.functions(m, j, g, p, W); S.load(m, j, Z, W, p, d0, d1, heat, 15); load(m, j, Z, W, nullptr, a_, Fa, 15); const JointFields *G[3] = {&S.F[0], &S.F[1], &Fa}; static thread_local FluxIn<R> I, J, X[2]; I = FluxIn<R>(); X[0] = X[1] = I; auto num = [](double a) { return D1P(Pack(a)); };
    inputs<R, D1P>(Z, false, heat, true, [&](int w, int z, int k, int a) { return num(S.F[0].f[w][z][k][a]); }, [&](int s, int k, int i) { return num(S.C[s][k][i]); }, [&](int i) { return num(number(Z, j, p, i)); }, I); for (int i = 0; i < 2; i++) field(Z, [&](int w, int z, int k, int a) { return R::input(num(G[1 + i]->f[w][z][k][a])); }, X[i]);
    static thread_local Products<R> P(Z, Q); P = Products<R>(Z, Q); P.state(0, I, I.x, I.y); P.state(1, I, X[0].x, X[0].y); P.means(); V<R> v[24]; R c[80], E[80]; P.vectors(I, X[1].x, false, v); P.changes(v, X[1].y, c); const R e(D1P(Pack(0.0), Pack(1.0)), -1); R w; const int np = parts<R>(P, [](const R &a) { return a.v.v[0]; });
    for (int q = 0; q < np; q++) { const R s(D1P((ALONG + Pack(q)) * (1.0 / np)), -1); for (int i = 0; i < P.ne; i++) E[i] = P.E[0][i] + (P.E[1][i] - P.E[0][i]) * s + c[i] * e; J = I; restore(P, E, J); w += energy(J, Z.L) * (1.0 / np); } const auto &b = tape.back(w.i); const auto top = [](const D1P &c) { return total(c.e); }; const double *no[1] = {d0}; Sums to; to.v = &A.v; for (int z = 0; z < Z.sets; z++) { const Shell &S = *Z.S[z]; to.P[z] = S.loc(A.P.data()); to.w[z] = S.loc(A.w.data(), 1); to.d[z] = S.loc(first); to.y[z] = S.shear(first); } for (int s = 0; s < 2; s++) to.C[s] = &A.C[36 * j.patch[s]]; double *at = &A.points[start + 11 * n]; static thread_local double o[OUT]; std::fill(o, o + OUT, 0.0); auto bar = [&](const R &q) { return q.i < 0 ? 0.0 : top(b[q.i]); }; o[0] = top(w.v);
    for (int z = 0; z < Z.sets; z++) { for (int i = 0; i < 30; i++) { o[OX + 30 * z + i] = bar(I.X[z][i / 3][i % 3]); o[OF + 30 * z + i] = bar(I.x[z][i / 3][i % 3]); } if (Z.S[z]->thick) for (int i = 0; i < 12; i++) o[OF + NX + 12 * z + i] = bar(I.y[z][i / 2][i % 2]); }
    for (int s = 0; s < 2; s++) { for (int a = 0; a < 2; a++) o[OR + 2 * s + a] = bar(I.r[s][a]); o[OE + s] = bar(I.e[s]); for (int i = 0; i < 108; i++) o[OC + 108 * s + i] = bar(I.C[s][i / 36][i / 6 % 6][i % 6]); }
    collect(Z, j, p, W, o, 10, A, to, start, n, 1, S.F, no, p.w);
    for (int i = 0; i < 2; i++) for (int z = 0; z < Z.sets; z++) if (z != Z.fixed) { const Shell &Q = *Z.S[z]; const double *f = i ? a_ : d1; const int s = Z.side[z]; double *gw = Q.loc(A.w.data(), 1); for (int y = 0; y < (Q.thick ? 2 : 1); y++) { const int nc = y ? 2 : 3; V3 c[10]; for (int k = 0; k < (y ? 6 : 10); k++) for (int a = 0; a < nc; a++) c[k][a] = top(b[(y ? X[i].y[z][k][a] : X[i].x[z][k][a]).i]);
      const V3 *v = G[1 + i]->f[1 + y][z]; const double *fz = y ? Q.shear(f) : Q.loc(f); if (!i) W[z].add(c, p.w, y ? Q.shear(A.d.data()) : Q.loc(A.d.data()), nc); for (int e = 0; e < 2; e++) for (int k = 0; k < 10; k++) at[2 * s + e] += p.w * dot(c[k], v[UP[e][k]]); W[z].weights(c, fz, v, p.w, gw, nc); } } }); }
