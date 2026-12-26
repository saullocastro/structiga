// Nitsche's term of the joints (flux.hpp): forces, matrices and derivatives. All come from one function of the inputs at a point and its tape.
#include "assemble.hpp"
#include "flux.hpp"

// functions of a side at a point with their derivatives up to the order 3 (n = 10) or 4 (n = 15)
struct Wide { int nen; const int *id; double R[15][MAXN]; const Shell *S; const double *E;
  static double binom(int n, int k) { static const double b[5][5] = {{1}, {1, 1}, {1, 2, 1}, {1, 3, 3, 1}, {1, 4, 6, 4, 1}}; return b[n][k]; }
  static int at(int a, int b) { static const int t[5][5] = {{0, 2, 4, 7, 11}, {1, 5, 9, 13, -1}, {3, 8, 14, -1, -1}, {6, 12, -1, -1, -1}, {10, -1, -1, -1, -1}}; return t[a][b]; }
  // derivative k of a product less the part a_k b_0
  template <class A, class B> static double rest(int k, A a, B b) { double s = 0; const int m = KU[k], n = KV[k]; for (int i = 0; i <= m; i++) for (int j = 0; j <= n; j++) if (i + j < m + n) s += binom(m, i) * binom(n, j) * a(at(i, j)) * b(at(m - i, n - j)); return s; }
  // derivatives of the functions of the span s by those of lower degree
  static void line(const Knots &U, int p, int s, double u, double N[5][16]) {
    double T[16][16]; T[0][0] = 1; auto up = [&](int d, const double *a, double *b, bool der) { for (int r = 0; r <= d; r++) { const int i = s - d + r; b[r] = 0; if (r > 0) { const double h = U[i + d] - U[i]; if (h > 0) b[r] += a[r - 1] * (der ? d : u - U[i]) / h; }
      if (r < d) { const double h = U[i + d + 1] - U[i + 1]; if (h > 0) b[r] += a[r] * (der ? -d : U[i + d + 1] - u) / h; } } };
    for (int d = 1; d <= p; d++) up(d, T[d - 1], T[d], false);
    for (int k = 0; k < 5; k++) { std::fill(N[k], N[k] + 16, 0.0); if (k > p) continue; double a[16], b[16]; std::copy(T[p - k], T[p - k] + p - k + 1, a); for (int d = p - k + 1; d <= p; d++) { up(d, a, b, true); std::copy(b, b + d + 1, a); } std::copy(a, a + p + 1, N[k]); } }
  int lo[15], hi[15];                                                     // outside of these the functions of a row are zero
  // side: 0 and 1, or 2 for the element from which the forces come
  void set(const Shell &s, const Joint::Group &g, int set, int side, const Joint::Pt &p, int n) { const std::vector<int> &ids = set == 2 ? g.ext : g.id[side]; S = &s; id = ids.data(); nen = (int)ids.size(); E = set == 2 ? nullptr : s.extraction(g.leaf[side]); double A[5][16], B[5][16];
    const int l = s.local ? s.local->leaf[g.leaf[side]].level : 0, a = set == 2 ? g.ea : p.a[side], b = set == 2 ? g.eb : p.b[side]; line(s.local ? s.local->U[l] : s.U, s.p, a + s.p, p.u[side].u, A); line(s.local ? s.local->W[l] : s.W, s.q, b + s.q, p.v[side].u, B); const int m = (s.p + 1) * (s.q + 1); double W[15] = {};
    for (int k = 0; k < n; k++) { double t[MAXN]; for (int i = 0, c = 0; i <= s.p; i++) for (int j = 0; j <= s.q; j++, c++) t[c] = A[KU[k]][i] * B[KV[k]][j];
      for (int f = 0; f < nen; f++) { double r = 0; if (E) for (int c = 0; c < m; c++) r += E[m * f + c] * t[c]; else r = t[f]; W[k] += R[k][f] = r * s.w[id[f]]; } }
    const double i = 1 / W[0]; for (int f = 0; f < nen; f++) for (int k = 0; k < n; k++) R[k][f] = (R[k][f] - rest(k, [&](int a) { return R[a][f]; }, [&](int b) { return W[b]; })) * i;
    for (int k = 0; k < n; k++) { lo[k] = 0; hi[k] = nen; while (lo[k] < hi[k] && R[k][lo[k]] == 0) lo[k]++; while (hi[k] > lo[k] && R[k][hi[k] - 1] == 0) hi[k]--; } }
  // f: nc numbers for each function, three displacements or two shear strains
  void field(const double *f, V3 *v, int n, int nc = 3) const { for (int k = 0; k < n; k++) { V3 s; if (f) for (int i = lo[k]; i < hi[k]; i++) for (int a = 0; a < nc; a++) s[a] += f[nc * id[i] + a] * R[k][i]; v[k] = s; } }
  void add(const V3 *c, double w, double *f, int nc = 3) const { if (f) for (int k = 0; k < 10; k++) for (int i = lo[k]; i < hi[k]; i++) for (int a = 0; a < nc; a++) f[nc * id[i] + a] += w * R[k][i] * c[k][a]; }
  // change of the functions with their weights: R_i (r_i - r), r_i = w'_i / w_i, r = sum R_i r_i
  void turn(const double *dw, double (*dR)[MAXN]) const { double r[10]; for (int k = 0; k < 10; k++) { r[k] = 0; for (int i = 0; i < nen; i++) r[k] += R[k][i] * dw[id[i]] / S->w[id[i]]; }
    for (int i = 0; i < nen; i++) for (int k = 0; k < 10; k++) dR[k][i] = R[k][i] * (dw[id[i]] / S->w[id[i]] - r[0]) - rest(k, [&](int a) { return R[a][i]; }, [&](int b) { return r[b]; }); }
  void change(const double *f, const double *df, const double (*dR)[MAXN], V3 *v, int nc = 3) const { for (int k = 0; k < 10; k++) { V3 s; for (int i = 0; i < nen; i++) for (int a = 0; a < nc; a++) s[a] += (df ? R[k][i] * df[nc * id[i] + a] : 0.0) + (f ? dR[k][i] * f[nc * id[i] + a] : 0.0); v[k] = s; } }
  // gradient with respect to the weights of sum_k c[k] . f_k
  void weights(const V3 *c, const double *f, const V3 *v, double w, double *gw, int nc = 3) const { if (!f) return; for (int i = 0; i < nen; i++) { double s = 0; for (int k = 0; k < 10; k++) for (int a = 0; a < nc; a++) s += c[k][a] * (R[k][i] * (f[nc * id[i] + a] - v[0][a]) - rest(k, [&](int b) { return R[b][i]; }, [&](int b) { return v[b][a]; })); gw[id[i]] += w * s / S->w[id[i]]; } }
};

int flux_size(const Joint &, const Joint::Group &g) { return (int)(g.id[0].size() + g.id[1].size() + g.ext.size()); }
void Model::joint_flux(int j, int side, const In &n, const In &back, double smooth, double kz, int other, const In &per, const IArr &ext) {
  Joint &J = joint.at(j); size_t c = 0; for (auto &g : J.group) c += g.pt.size();
  if (side >= 0 && (n.size() != c || back.size() != c || side > 1 || J.ground || J.single || (!per.empty() && per.size() != 2 * c) || (ext.size() && (size_t)ext.size() != 2 * c))) throw std::invalid_argument("joint: a flux needs a side and " + std::to_string(c) + " normals");
  J.flux = side; J.side = n; J.back = back; J.smooth = smooth; J.kz = kz; J.other = other; J.per = per; J.ext = ext.size() > 0; J.table[0].clear(); J.table[1].clear();
  for (auto &g : J.group) { g.ext.clear(); if (J.ext) { const int k = g.pt[0].k; g.ea = ext.at(k, 0); g.eb = ext.at(k, 1); sh[J.patch[side]].ids(g.ea, g.eb, g.ext); } }
  ready = false; }

template <class F> static void visit(const Model &m, F point) { size_t n = 0; for (auto &j : m.joint) for (auto &g : j.group) for (auto &p : g.pt) { if (j.flux >= 0) point(j, g, p, n); n++; } }

// What is constant along a joint, and the sets of functions in use
struct Set { FluxLaw L; int side[3], sets, off[3]; const Shell *S[3]; bool arms, thick;
  Set(const Model &m, const Joint &j, const Joint::Group &g) { L.s = j.flux; L.from = j.ext ? 2 : j.flux; sets = j.ext ? 3 : 2; L.smooth = j.smooth; L.other = j.other; side[0] = 0; side[1] = 1; side[2] = j.flux; arms = j.arm[0] != 0 || j.arm[1] != 0; thick = false;
    for (int z = 0; z < 3; z++) S[z] = &m.sh[j.patch[side[z]]]; for (int s = 0; s < 2; s++) { L.M[s] = &S[s]->mat; L.thick[s] = S[s]->thick; L.varies[s] = !j.table[s].empty(); thick = thick || L.thick[s]; }
    const double p = std::max(S[1 - L.s]->p, S[1 - L.s]->q); L.kz = j.other > 1 ? 4 * (p + 1) * (p + 1) : j.kz; off[0] = 0; off[1] = (int)g.id[0].size(); off[2] = off[1] + (int)g.id[1].size(); } };
// what: 0 reference, 1 displacement, 2 its shear strains, 3 and 4 the same for the stresses
struct Fields { V3 f[5][3][15]; };
static void laws(const Model &m, const Joint &j, const Joint::Pt &p, bool heat, double C[2][3][36]) { for (int s = 0; s < 2; s++) { const Material &M = m.sh[j.patch[s]].mat; Material T = M; for (int k = 0; k < 3; k++) { if (!j.table[s].empty()) unpack(&j.table[s][LAW * (3 * size_t(p.k) + k)], T);
    for (int i = 0; i < 36; i++) C[s][k][i] = k && j.table[s].empty() ? 0.0 : !heat ? T.C[i / 6][i % 6] : i < 6 ? T.heat[i] : 0.0; } } }
// Inputs as numbers S made from those of get(what, set, k, a) and law(side, k, i); num(f): number from a function of the lane. The displacements come first, so their places are known: x: 30 z + 3 k + a, y: 90 + 12 z + 2 k + a, without y and set 2 only the first 60
template <class S, class T, class G, class C, class N> INLINE void inputs(const Set &Z, const Joint &j, bool stress, bool heat, bool all, G get, C law, N num, FluxIn<S> &I, bool plain = false) {
  auto in = [plain](bool on, const T &a) { return on && !plain ? S::input(a) : S(a, -1); }; I.stress = stress; I.arms = Z.arms || all; I.heat = heat; const bool wide = Z.sets > 2 || Z.thick;
  for (int z = 0; z < (wide ? 3 : 2); z++) for (int k = 0; k < 10; k++) for (int a = 0; a < 3; a++) I.x[z][k][a] = in(true, z < Z.sets ? get(1, z, k, a) : T(0.0));
  if (wide) for (int z = 0; z < 3; z++) for (int k = 0; k < 6; k++) for (int a = 0; a < 2; a++) I.y[z][k][a] = in(true, z < Z.sets ? get(2, z, k, a) : T(0.0));
  for (int z = 0; z < Z.sets; z++) { for (int k = 0; k < 10; k++) for (int a = 0; a < 3; a++) { I.X[z][k][a] = in(all, get(0, z, k, a)); if (stress) I.u[z][k][a] = in(all, get(3, z, k, a)); }
    if (stress && Z.thick) for (int k = 0; k < 6; k++) for (int a = 0; a < 2; a++) I.yu[z][k][a] = in(all, get(4, z, k, a)); }
  for (int s = 0; s < 2; s++) { for (int a = 0; a < 2; a++) I.r[s][a] = in(all, num([&](const Joint::Pt &p) { return p.g.r[s][a]; })); I.e[s] = in(all, T(j.arm[s])); if (s == Z.L.s || Z.L.other) for (int k = 0; k < (Z.L.varies[s] ? 3 : 1); k++) for (int i = 0; i < (heat ? 6 : 36); i++) I.C[s][k][i / 6][i % 6] = in(all, law(s, k, i)); }
  const int s = Z.L.s; I.side = S(num([&](const Joint::Pt &p) { return j.side[p.k]; }), -1); I.back = S(num([&](const Joint::Pt &p) { return j.back[p.k]; }), -1); for (int a = 0; a < 2; a++) I.h[a] = S(num([&](const Joint::Pt &p) { return p.g.s[1 - s][a]; }), -1); }

// The inputs on which the second derivatives are not zero, in blocks of the components of one derivative of a field
struct Block { int set, k, nc, at; bool shear; };
struct Active { Block b[64]; int nb = 0, n = 0, place[NIN], col[NIN], nc = 0; bool sweep[NIN]; int value[2][3];      // value: the displacements of side s and of the other one
  Active(const Set &Z) { const int s = Z.L.s, f = Z.L.from; auto put = [&](int z, int from, int to, int swept, bool shear) { for (int k = from; k <= to; k++) { const int nc = shear ? 2 : 3; if (!shear && k == 0 && z < 2) for (int a = 0; a < 3; a++) value[z != s][a] = n + a; b[nb++] = {z, k, nc, n, shear}; for (int a = 0; a < nc; a++) { place[n] = shear ? NX + 12 * z + 2 * k + a : 30 * z + 3 * k + a; sweep[n] = k <= swept && !(k == 0 && !shear && z != s); if (sweep[n]) col[nc_()] = n; n++; } } };
    const int more = Z.arms ? 5 : 2, far = Z.arms || Z.L.other > 1; if (f == s) put(s, 0, 9, 5, false); else { put(s, 0, more, more, false); put(f, 1, 9, 5, false); } put(1 - s, 0, far ? 5 : 2, 5, false);
    if (Z.L.thick[s]) { put(f, 0, 5, 2, true); if (f != s) put(s, 0, 0, 0, true); } if (Z.L.thick[1 - s]) put(1 - s, 0, far ? 2 : 0, 2, true); }
  int nc_() { return nc++; } };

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

// K += w R' H Q at four points; R, Q: functions of the three sets, or their changes; w = 0 for a lane without a point. The rows of a function that are zero at an edge are left out. half: K is symmetric, and only one half is made, see mirror()
struct Rows { const double (*R[4][3])[MAXN]; const int *lo[4][3], *hi[4][3]; int nen[3]; };
struct Line { const double *r; int at, lane; };                           // functions that multiply row `at` of h at one of the points
template <int M> static INLINE void lines(const Line *b, const Line *e, const double (*h)[3][Pack::W], int a, int c, int i, double *q) { double s[M] = {}; for (; b < e; b++) { const double g = h[b->at + a][c][b->lane], *r = b->r + i; for (int k = 0; k < M; k++) s[k] += r[k] * g; } for (int k = 0; k < M; k++) q[k] += s[k]; }
FAST static void product(const Set &Z, const Active &A, const Pack *H, const Rows &R, const Rows &Q, const double *w, int N, bool half, Mats &K) {
  constexpr int M = 8, W = Pack::W; const int n = A.n; static thread_local std::vector<Line> line; static thread_local std::vector<int> start[3][2]; line.clear();
  // for each set and each eight functions, what is not zero there
  for (int z = 0; z < Z.sets; z++) for (int shear = 0; shear < 2; shear++) { start[z][shear].assign(1, (int)line.size()); for (int i = 0; i < R.nen[z]; i += M) { for (int t = 0; t < A.nb; t++) { const Block &B = A.b[t]; if (B.set == z && B.shear == (shear > 0)) for (int l = 0; l < W; l++) if (w[l] != 0 && R.lo[l][z][B.k] < i + M && R.hi[l][z][B.k] > i) line.push_back({R.R[l][z][B.k], B.at, l}); } start[z][shear].push_back((int)line.size()); } }
  double h[NIN][3][W];
  for (int z = 0; z < Z.sets; z++) for (int shear = 0; shear < (Z.S[z]->thick ? 2 : 1); shear++) for (int j = 0; j < Q.nen[z]; j++) { bool any = false; const int cc = shear ? 2 : 3, col = Z.off[z] + j; auto left = [&](const Block &B) { return half && B.shear == (shear > 0) && B.set < z; };
    for (int l = 0; l < A.nb; l++) { const Block &B = A.b[l]; if (B.set != z || B.shear != (shear > 0)) continue; double b[W], big = 0; for (int k = 0; k < W; k++) { b[k] = w[k] != 0 ? w[k] * Q.R[k][z][B.k][j] : 0.0; big += b[k] * b[k]; } if (big == 0) continue; if (!any) std::fill(&h[0][0][0], &h[0][0][0] + n * 3 * W, 0.0); any = true;
      for (int t = 0; t < A.nb; t++) { const Block &C = A.b[t]; if (left(C)) continue; for (int r = C.at; r < C.at + C.nc; r++) for (int c = 0; c < cc; c++) { const double *v = H[n * r + B.at + c].v; double *o = h[r][c]; for (int k = 0; k < W; k++) o[k] += v[k] * b[k]; } } }
    if (!any) continue;
    for (int y = 0; y < Z.sets; y++) for (int other = 0; other < (Z.S[y]->thick ? 2 : 1); other++) { const bool same = half && other == shear; if (same && y < z) continue; double *D = other ? (shear ? &K.y[4 * size_t(N) * col] : K.full ? &K.t[6 * size_t(N) * col] : nullptr) : shear ? &K.s[6 * size_t(N) * col] : &K.e[9 * size_t(N) * col]; if (!D) continue;
      const int nen = R.nen[y], *at = start[y][other].data(); for (int g = same && y == z ? j / M : 0; g * M < nen; g++) { const Line *b = line.data() + at[g], *e = line.data() + at[g + 1]; if (b == e) continue; const int i = g * M, left = nen - i;
        for (int a = 0; a < (other ? 2 : 3); a++) for (int c = 0; c < cc; c++) { double *q = D + (cc * a + c) * N + Z.off[y] + i; if (left >= M) lines<M>(b, e, h, a, c, i, q); else if (left == 4) lines<4>(b, e, h, a, c, i, q); else for (int k = 0; k < left; k++) lines<1>(b, e, h, a, c, i + k, q + k); } } } } }
static void mirror(int N, Mats &K, bool shear) { for (int j = 0; j < N; j++) for (int i = j + 1; i < N; i++) { for (int a = 0; a < 3; a++) for (int c = 0; c < 3; c++) K.e[(9 * size_t(i) + 3 * c + a) * N + j] = K.e[(9 * size_t(j) + 3 * a + c) * N + i]; if (shear) for (int a = 0; a < 2; a++) for (int c = 0; c < 2; c++) K.y[(4 * size_t(i) + 2 * c + a) * N + j] = K.y[(4 * size_t(j) + 2 * a + c) * N + i]; } }

static void load(const Model &m, const Joint &j, const Set &Z, const Wide *W, const double *P, const double *d, Fields &F, int n) { for (int z = 0; z < Z.sets; z++) { const Shell &S = *Z.S[z]; if (P) W[z].field(S.P.data(), F.f[0][z], n); W[z].field(S.loc(d), F.f[1][z], n); W[z].field(S.shear(d), F.f[2][z], n, 2); } }

static void mean_matrix(const Model &m, const Joint &j, const Set &Z, const Active &A, const Wide *W, const Joint::Pt &p, const double *d0, const double *d1, bool heat, double *H);
static void flux_block(const Model &m, const FluxTask &t, const Joint &j, const Joint::Group &g, Mats &K);
void flux_matrix(const Model &m, const FluxTask &t, const Joint &j, const Joint::Group &g, Mats &K) { flux_block(m, t, j, g, K); }

template <class T> struct Lift { static T of(const Pack &a) { return T(a); } }; template <class T> struct Lift<D<D<T>>> { static D<D<T>> of(const Pack &a) { return D<D<T>>(D<T>(a)); } };
using D1P = D<Pack>; using D2P = D<D1P>;
static void flux_block(const Model &m, const FluxTask &t, const Joint &j, const Joint::Group &g, Mats &K) {
  const bool heat = t.heat; const double *mean = t.mean;
  const Set Z(m, j, g); const Active A(Z); const int N = flux_size(j, g), n = A.n, W4 = Pack::W; const bool change = t.kind & 1; K.start(N);
  struct Room { Wide W[4][3]; Fields F[4], F1[4]; double dR[4][3][10][MAXN], C[4][2][3][36]; }; static thread_local std::unique_ptr<Room> room; if (!room) room.reset(new Room); Room &Q = *room; static thread_local std::vector<Pack> H, H1; H.resize(n * n); H1.resize(n * n);
  for (size_t at = 0; at < g.pt.size(); at += W4) { const Joint::Pt *p[4]; for (int l = 0; l < W4; l++) { p[l] = &g.pt[std::min(at + l, g.pt.size() - 1)]; if (at + l >= g.pt.size()) { for (int z = 0; z < 3; z++) Q.W[l][z] = Q.W[l - 1][z]; Q.F[l] = Q.F[l - 1]; if (change) { Q.F1[l] = Q.F1[l - 1]; } std::copy(&Q.C[l - 1][0][0][0], &Q.C[l - 1][0][0][0] + 216, &Q.C[l][0][0][0]); continue; }
      for (int z = 0; z < Z.sets; z++) Q.W[l][z].set(*Z.S[z], g, z, Z.side[z], *p[l], 10); load(m, j, Z, Q.W[l], m.sh[0].P.data(), t.d, Q.F[l], 10); laws(m, j, *p[l], heat, Q.C[l]);
      if (change) for (int z = 0; z < Z.sets; z++) { const Shell &S = *Z.S[z]; auto &dR = Q.dR[l][z]; Q.W[l][z].turn(S.loc(t.dw, 1), dR); Q.W[l][z].change(S.P.data(), S.loc(t.dP), dR, Q.F1[l].f[0][z]); Q.W[l][z].change(S.loc(t.d), S.loc(t.dd), dR, Q.F1[l].f[1][z]); Q.W[l][z].change(S.shear(t.d), S.shear(t.dd), dR, Q.F1[l].f[2][z], 2); } }
    auto lanes = [&](auto f) { Pack r; for (int l = 0; l < W4; l++) r.v[l] = f(l); return r; };
    auto val = [&](int w, int z, int k, int a) { return lanes([&](int l) { return Q.F[l].f[w][z][k][a]; }); }; auto der = [&](int w, int z, int k, int a) { return lanes([&](int l) { return Q.F1[l].f[w][z][k][a]; }); }; auto law = [&](int s, int k, int i) { return lanes([&](int l) { return Q.C[l][s][k][i]; }); };
    Rev<Pack> mix[12]; const Rev<Pack> *use = nullptr;
    auto run = [&](auto zero, auto get, auto H) { using T = decltype(zero); Tape<T>::get().clear(); static thread_local FluxIn<Rev<T>> I; I = FluxIn<Rev<T>>(); if constexpr (std::is_same<T, Pack>::value) I.mix = use; inputs<Rev<T>, T>(Z, j, t.stress, heat, false, get, [&](int s, int k, int i) { return Lift<T>::of(law(s, k, i)); }, [&](auto f) { return Lift<T>::of(lanes([&](int l) { return f(*p[l]); })); }, I); curvature<T>(Z, A, I, H); };
    static thread_local std::vector<Pack> h0; static thread_local std::vector<D1P> h1; static thread_local std::vector<D2P> h2; const Pack o(0.0);
    if (t.previous) {                                       // forces and openings, linear from the last iteration to this one
      for (int l = 0; l < W4; l++) load(m, j, Z, Q.W[l], nullptr, t.previous, Q.F1[l], 10);
      static thread_local FluxIn<Rev<D1P>> I; I = FluxIn<Rev<D1P>>(); inputs<Rev<D1P>, D1P>(Z, j, false, heat, false, [&](int w, int z, int k, int a) { if (w == 0) return D1P(val(0, z, k, a)); const Pack v = der(w, z, k, a); return D1P(v, val(w, z, k, a) - v); }, [&](int s, int k, int i) { return D1P(law(s, k, i)); }, [&](auto f) { return D1P(lanes([&](int l) { return f(*p[l]); })); }, I, true);
      const auto O = flux(I, Z.L); for (int i = 0; i < 6; i++) { mix[i].v = O.f[i].v.v + O.f[i].v.e; mix[6 + i].v = O.o[i].v.v + O.o[i].v.e; } use = mix; }
    if (t.kind == 0) { h0.resize(n * n); run(Pack(), val, h0.data()); }
    else if (t.kind == 1) { h1.resize(n * n); run(D1P(), [&](int w, int z, int k, int a) { return D1P(val(w, z, k, a), der(w, z, k, a)); }, h1.data()); }
    else if (t.kind == 2) { h1.resize(n * n); run(D1P(), [&](int w, int z, int k, int a) { return w == 0 ? D1P(val(0, z, k, a)) : (w > 2) == t.stress ? D1P(o, val(w > 2 ? w - 2 : w, z, k, a)) : D1P(); }, h1.data()); }
    else { h2.resize(n * n); run(D2P(), [&](int w, int z, int k, int a) { return w == 0 ? D2P(D1P(val(0, z, k, a), der(0, z, k, a)), D1P(0.0)) : (w > 2) == t.stress ? D2P(D1P(0.0), D1P(val(w > 2 ? w - 2 : w, z, k, a), der(w > 2 ? w - 2 : w, z, k, a))) : D2P(); }, h2.data()); }
    for (int i = 0; i < n * n && t.kind; i++) { H[i] = t.kind == 1 ? h1[i].v : t.kind == 2 ? h1[i].e : h2[i].e.v; if (change) H1[i] = t.kind == 1 ? h1[i].e : h2[i].e.e; } const Pack *now = t.kind ? H.data() : h0.data();
    static const int none[10] = {}; int all[3][10]; double w[4]; Rows R, T; for (int z = 0; z < Z.sets; z++) { R.nen[z] = T.nen[z] = Q.W[0][z].nen; std::fill(all[z], all[z] + 10, R.nen[z]); }
    for (int l = 0; l < W4; l++) { w[l] = at + l < g.pt.size() ? p[l]->w : 0.0; for (int z = 0; z < Z.sets; z++) { R.R[l][z] = Q.W[l][z].R; R.lo[l][z] = Q.W[l][z].lo; R.hi[l][z] = Q.W[l][z].hi; T.R[l][z] = Q.dR[l][z]; T.lo[l][z] = none; T.hi[l][z] = all[z]; } }
    if (mean) { static thread_local std::vector<double> one; one.resize(n * n); H.assign(now, now + n * n); for (int l = 0; l < W4; l++) if (w[l] != 0) { for (int i = 0; i < n * n; i++) one[i] = H[i].v[l]; mean_matrix(m, j, Z, A, Q.W[l], *p[l], mean, t.d1, heat, one.data()); for (int i = 0; i < n * n; i++) H[i].v[l] = one[i]; } now = H.data(); }
    if (change) { product(Z, A, H1.data(), R, R, w, N, !mean, K); product(Z, A, now, T, R, w, N, !mean, K); product(Z, A, now, R, T, w, N, !mean, K); } else product(Z, A, now, R, R, w, N, !mean, K); }
  if (!mean) mirror(N, K, Z.thick); }

// energy (or for grad = false only its value), its gradient by all displacements at a point
static double slope(const Set &Z, const Joint &j, const Joint::Pt &p, const Fields &F, const double (*C)[3][36], bool heat, V3 (*gx)[3][10]) {
  using S = Rev<double>; auto &tape = Tape<double>::get(); tape.clear(); static thread_local FluxIn<S> I; I = FluxIn<S>(); inputs<S, double>(Z, j, false, heat, false, [&](int w, int z, int k, int a) { return F.f[w][z][k][a]; }, [&](int s, int k, int i) { return C[s][k][i]; }, [&](auto f) { return f(p); }, I);
  const S w = energy(I, Z.L); const auto &b = tape.back(w.i); for (int z = 0; z < Z.sets; z++) for (int k = 0; k < 10; k++) { for (int a = 0; a < 3; a++) gx[0][z][k][a] = b[I.x[z][k][a].i]; gx[1][z][k] = V3(); if (Z.thick && k < 6) for (int a = 0; a < 2; a++) gx[1][z][k][a] = b[I.y[z][k][a].i]; } return w.v; }
static void spread(const Set &Z, const Wide *W, const V3 (*g)[3][10], double w, double *f) { for (int z = 0; z < Z.sets; z++) { W[z].add(g[0][z], w, Z.S[z]->loc(f)); W[z].add(g[1][z], w, Z.S[z]->shear(f), 2); } }
void flux_fint(const Model &m, const double *d, double *f, bool heat) {      // four points at a time
  constexpr int L = Pack::W; struct Room { Wide W[L][3]; Fields F[L]; double C[L][2][3][36]; }; static thread_local std::unique_ptr<Room> room; if (!room) room.reset(new Room); Room &Q = *room; using S = Rev<Pack>; auto &tape = Tape<Pack>::get();
  for (auto &j : m.joint) if (j.flux >= 0) for (auto &g : j.group) { const Set Z(m, j, g); for (size_t at = 0; at < g.pt.size(); at += L) { const int np = (int)std::min<size_t>(L, g.pt.size() - at); const Joint::Pt *p = &g.pt[at];
    for (int l = 0; l < np; l++) { for (int z = 0; z < Z.sets; z++) Q.W[l][z].set(*Z.S[z], g, z, Z.side[z], p[l], 10); load(m, j, Z, Q.W[l], m.sh[0].P.data(), d, Q.F[l], 10); laws(m, j, p[l], heat, Q.C[l]); }
    auto lanes = [&](auto q) { Pack r; for (int l = 0; l < L; l++) r.v[l] = q(std::min(l, np - 1)); return r; }; tape.clear(); static thread_local FluxIn<S> I; I = FluxIn<S>();
    inputs<S, Pack>(Z, j, false, heat, false, [&](int w, int z, int k, int a) { return lanes([&](int l) { return Q.F[l].f[w][z][k][a]; }); }, [&](int s, int k, int i) { return lanes([&](int l) { return Q.C[l][s][k][i]; }); }, [&](auto q) { return lanes([&](int l) { return q(p[l]); }); }, I);
    const auto &b = tape.back(energy(I, Z.L).i); for (int l = 0; l < np; l++) { V3 gx[2][3][10]; for (int z = 0; z < Z.sets; z++) for (int k = 0; k < 10; k++) { for (int a = 0; a < 3; a++) gx[0][z][k][a] = b[I.x[z][k][a].i].v[l]; if (Z.thick && k < 6) for (int a = 0; a < 2; a++) gx[1][z][k][a] = b[I.y[z][k][a].i].v[l]; } spread(Z, Q.W[l], gx, p[l].w, f); } } } }

void flux_dfint(const Model &m, const double *d, const double *dP, const double *dw, double *f, bool heat) {
  using S = Rev<D1>; visit(m, [&](const Joint &j, const Joint::Group &g, const Joint::Pt &p, size_t) { static thread_local Wide W[3]; static thread_local double dR[3][10][MAXN]; static thread_local Fields F, G; const Set Z(m, j, g); double C[2][3][36]; laws(m, j, p, heat, C);
    for (int z = 0; z < Z.sets; z++) W[z].set(*Z.S[z], g, z, Z.side[z], p, 10); load(m, j, Z, W, m.sh[0].P.data(), d, F, 10);
    for (int z = 0; z < Z.sets; z++) { const Shell &Q = *Z.S[z]; W[z].turn(Q.loc(dw, 1), dR[z]); W[z].change(Q.P.data(), Q.loc(dP), dR[z], G.f[0][z]); W[z].change(Q.loc(d), nullptr, dR[z], G.f[1][z]); W[z].change(Q.shear(d), nullptr, dR[z], G.f[2][z], 2); }
    auto &tape = Tape<D1>::get(); tape.clear(); FluxIn<S> I; inputs<S, D1>(Z, j, false, heat, false, [&](int w, int z, int k, int a) { return D1(F.f[w][z][k][a], G.f[w][z][k][a]); }, [&](int s, int k, int i) { return D1(C[s][k][i]); }, [&](auto q) { return D1(q(p)); }, I); const auto &b = tape.back(energy(I, Z.L).i);
    for (int z = 0; z < Z.sets; z++) for (int y = 0; y < (Z.S[z]->thick ? 2 : 1); y++) { V3 c[10]; const int nc = y ? 2 : 3; double *q = y ? Z.S[z]->shear(f) : Z.S[z]->loc(f); for (int k = 0; k < (y ? 6 : 10); k++) for (int a = 0; a < nc; a++) { const D1 &v = b[(y ? I.y[z][k][a] : I.x[z][k][a]).i]; c[k][a] = v.e; for (int i = 0; i < W[z].nen; i++) q[nc * W[z].id[i] + a] += p.w * dR[z][k][i] * v.v; } W[z].add(c, p.w, q, nc); } }); }

// derivatives with respect to the laws of a side at a point: to those of its patch, or for a section that varies to the list of the joint points
static void into_laws(Adj &A, const Joint &j, size_t n, int s, int k, int i, double v) { if (j.table[s].empty()) A.C[36 * j.patch[s] + i] += k ? 0.0 : v; else A.flux[216 * n + 108 * s + 36 * k + i] += v; }
// adds w times the derivatives of a number of the kernel to those of the model. top(b), read(f, b): see flux_adjoint; F[f]: the fields, fs[f]: their vectors, into[f]: vector for the derivatives with respect to them, or null
template <class T, class S, class Top, class Read> static void collect(const Set &Z, const Joint &j, const Joint::Pt &p, const Wide *W, const FluxIn<S> &I, const std::vector<T> &b, Adj &A, size_t start, size_t n, int nf, const Fields *F, const double *const *fs, double *const *into, bool stress, double w, Top top, Read read) {
  double *at = &A.points[start + 11 * n]; auto bar = [&](const S &q) { return q.i < 0 ? T(0.0) : b[q.i]; }; const int rows = 10;
  for (int z = 0; z < Z.sets; z++) { const Shell &Q = *Z.S[z]; const int s = Z.side[z]; double *gw = Q.loc(A.w.data(), 1); V3 c[10];
    auto use = [&](const V3 *c, const V3 *v, const double *f, int nc) { for (int e = 0; e < 2; e++) for (int k = 0; k < rows; k++) at[2 * s + e] += w * dot(c[k], v[UP[e][k]]); W[z].weights(c, f, v, w, gw, nc); };
    for (int k = 0; k < 10; k++) for (int a = 0; a < 3; a++) c[k][a] = k ? top(bar(I.X[z][k][a])) : 0.0;
    W[z].add(c, w, Q.loc(A.P.data())); use(c, F[0].f[0][z], Q.P.data(), 3);
    for (int f = 0; f < nf; f++) { if (!fs[f]) continue; const bool u = stress && !f; for (int k = 0; k < 10; k++) for (int a = 0; a < 3; a++) c[k][a] = read(f, bar((u ? I.u : I.x)[z][k][a])); W[z].add(c, w, into[f] ? Q.loc(into[f]) : nullptr); use(c, F[f].f[1][z], Q.loc(fs[f]), 3);
      if (Q.thick) { for (int k = 0; k < 10; k++) for (int a = 0; a < 3; a++) c[k][a] = k < 6 && a < 2 ? read(f, bar((u ? I.yu : I.y)[z][k][a])) : 0.0; W[z].add(c, w, into[f] ? Q.shear(into[f]) : nullptr, 2); use(c, F[f].f[2][z], Q.shear(fs[f]), 2); } } }
  for (int s = 0; s < 2; s++) { for (int a = 0; a < 2; a++) at[4 + 2 * s + a] += w * top(bar(I.r[s][a])); at[9 + s] += w * top(bar(I.e[s])); for (int k = 0; k < 3; k++) for (int i = 0; i < 36; i++) if (I.C[s][k][i / 6][i % 6].i >= 0) into_laws(A, j, n, s, k, i, w * top(bar(I.C[s][k][i / 6][i % 6]))); } }

static void need_laws(const Model &m, Adj &A) { size_t n = 0; bool on = false; for (auto &j : m.joint) { for (auto &g : j.group) n += g.pt.size(); on = on || !j.table[0].empty() || !j.table[1].empty(); } if (on) A.flux.resize(216 * n, 0.0); }
void flux_adjoint(const Model &m, int kind, const double *d_, const double *a_, const double *b_, const double *c_, Adj &A, size_t start, bool heat) {
  need_laws(m, A); { size_t n = 0; for (auto &j : m.joint) for (auto &g : j.group) n += g.pt.size(); if (A.points.size() < start + 11 * n) A.points.resize(start + 11 * n, 0.0); }
  visit(m, [&](const Joint &j, const Joint::Group &g, const Joint::Pt &p, size_t n) { static thread_local Wide W[3]; static thread_local Fields F[4]; const double *fs[4] = {d_, a_, b_, c_}; const Set Z(m, j, g); double C[2][3][36]; laws(m, j, p, heat, C); double *into[4] = {A.d.data(), nullptr, nullptr, nullptr};
    for (int z = 0; z < Z.sets; z++) W[z].set(*Z.S[z], g, z, Z.side[z], p, 15); for (int f = 0; f < 4; f++) load(m, j, Z, W, f ? nullptr : m.sh[0].P.data(), fs[f], F[f], 15);
    // seed: the number of a displacement from its parts along d, a, b, c; read(f, bar): derivative of the highest coefficient with respect to the part f
    auto go = [&](auto seed, auto top, auto read) { using T = decltype(seed(0., 0., 0., 0.)); using S = Rev<T>; auto &tape = Tape<T>::get(); tape.clear(); static thread_local FluxIn<S> I; I = FluxIn<S>(); const bool stress = kind == 3;
      auto get = [&](int w, int z, int k, int a) { return w == 0 ? T(F[0].f[0][z][k][a]) : w < 3 ? seed(stress ? 0.0 : F[0].f[w][z][k][a], F[1].f[w][z][k][a], F[2].f[w][z][k][a], F[3].f[w][z][k][a]) : seed(F[0].f[w - 2][z][k][a], 0., 0., 0.); };
      inputs<S, T>(Z, j, stress, heat, true, get, [&](int s, int k, int i) { return T(C[s][k][i]); }, [&](auto q) { return T(q(p)); }, I); const S w = energy(I, Z.L); const auto &b = tape.back(w.i); A.points[start + 11 * n + 8] += top(w.v); A.v += p.w * top(w.v);
      collect<T>(Z, j, p, W, I, b, A, start, n, 4, F, fs, into, stress, p.w, top, read); };
    auto t1 = [](const D1 &c) { return c.e; }; auto t2 = [](const D2 &c) { return c.e.e; }; auto t3 = [](const D3 &c) { return c.e.e.e; };
    if (kind == 0) go([](double u, double a, double, double) { return D1(u, a); }, t1, [](int f, const D1 &b) { return f == 0 ? b.e : f == 1 ? b.v : 0.0; });
    if (kind == 1) go([](double u, double a, double b, double) { return D2(D1(u, a), D1(b)); }, t2, [](int f, const D2 &b) { return f == 0 ? b.e.e : f == 1 ? b.e.v : f == 2 ? b.v.e : 0.0; });
    if (kind == 2 || kind == 3) go([](double u, double a, double b, double) { return D3(D2(D1(0.0, a), D1(b)), D2(u)); }, t3, [](int f, const D3 &b) { return f == 0 ? b.v.e.e : f == 1 ? b.e.e.v : f == 2 ? b.e.v.e : 0.0; });
    if (kind == 4) go([](double u, double a, double b, double c) { return D3(D2(D1(u, a), D1(b)), D2(c)); }, t3, [](int f, const D3 &b) { return f == 0 ? b.e.e.e : f == 1 ? b.e.e.v : f == 2 ? b.e.v.e : b.v.e.e; }); }); }

std::vector<double> flux_state(const Model &m, int joint, const double *d) {
  using S = Rev<double>; std::vector<double> r; const Joint *J = &m.joint.at(joint); if (J->flux < 0) return r; r.resize(5 * J->side.size()); size_t n = 0;
  visit(m, [&](const Joint &j, const Joint::Group &g, const Joint::Pt &p, size_t) { if (&j != J) return; static thread_local Wide W[3]; static thread_local Fields F; const Set Z(m, j, g); for (int z = 0; z < Z.sets; z++) W[z].set(*Z.S[z], g, z, Z.side[z], p, 10); load(m, j, Z, W, m.sh[0].P.data(), d, F, 10); double *o = &r[5 * n++];
    for (int heat = 0; heat < 2; heat++) { double C[2][3][36]; laws(m, j, p, heat, C); Tape<double>::get().clear(); FluxIn<S> I; inputs<S, double>(Z, j, false, heat, false, [&](int w, int z, int k, int a) { return F.f[w][z][k][a]; }, [&](int s, int k, int i) { return C[s][k][i]; }, [&](auto f) { return f(p); }, I);
      const FluxOut<S> O = flux(I, Z.L); const double sg = (j.flux ? 1 : -1) * (heat ? -m.warm : 1.0); for (int a = 0; a < 3; a++) o[a] += sg * O.f[a].v; o[3] -= sg * O.f[3].v; if (!heat) o[4] = work(O.f, O.o, Z.L.other > 1).v + 0.5 * O.k.v * O.o[5].v * O.o[5].v; } }); return r; }

// ---- energy-momentum scheme ---- The force of a step is that of the mean state plus a part G that makes its work equal to the change of the energy. G = sum_kl 2 dS_kl v_l on v_k, the change of all products S_kl = v_k . v_l of
// the vectors v at the point (jump and derivatives of both sides, times the sizes of the elements), taken at the mean state. The energy does not change in a rigid motion, so its force at the mean state has no resultant and no
// moment about it; the gradients of products of vectors have none either, and G . (step) = |dS|^2 > 0 unless the step is a rigid motion, for which nothing is missing
struct Turnless { int n = 0; struct Vec { int set, k, set2; double rho; } v[32]; std::vector<V3> V[2], M; std::vector<double> dS; double D2 = 0, all = 0;
  Turnless(const Set &Z, const Joint::Pt &p, const Fields *F) { const int s = Z.L.s, f = Z.L.from; auto put = [&](int z, int from, int to) { for (int k = from; k <= to; k++) { const double *h = p.g.s[Z.side[z]]; v[n++] = {z, k, -1, std::pow(h[0], KU[k]) * std::pow(h[1], KV[k])}; } };
    v[n++] = {s, 0, 1 - s, 1.0}; if (f != s) put(s, 1, 2); put(f, 1, 9); put(1 - s, 1, Z.arms || Z.L.other > 1 ? 5 : 2);      // the inputs of Active, no others
     for (int i = 0; i < 2; i++) for (int k = 0; k < n; k++) V[i].push_back(vec(F[i], k)); for (int k = 0; k < n; k++) M.push_back((V[0][k] + V[1][k]) * 0.5);
    dS.resize(n * n); for (int k = 0; k < n; k++) for (int l = 0; l < n; l++) { const double a = dot(V[1][k], V[1][l]), x = a - dot(V[0][k], V[0][l]); dS[n * k + l] = x; D2 += x * x; all += a * a; } }
  V3 vec(const Fields &F, int k, bool more = true) const { const Vec &q = v[k]; V3 r = F.f[1][q.set][q.k]; if (q.set2 >= 0) r = r - F.f[1][q.set2][0]; else if (more) r += F.f[0][q.set][q.k]; return r * q.rho; }
  V3 row(const std::vector<V3> &W, int k, double c) const { V3 r; for (int l = 0; l < n; l++) r += W[l] * (c * dS[n * k + l]); return r; }
  void give(int k, const V3 &c, V3 (*g)[3][10]) const { const Vec &q = v[k]; g[0][q.set][q.k] += c * q.rho; if (q.set2 >= 0) g[0][q.set2][0] += c * -q.rho; }
  bool moves() const { return D2 > 1e-26 * all; } };
static double along(const Set &Z, const V3 (*g)[3][10], const Fields *F) { double s = 0; for (int y = 0; y < 2; y++) for (int z = 0; z < Z.sets; z++) for (int k = 0; k < (y ? 6 : 10); k++) s += dot(g[y][z][k], F[1].f[1 + y][z][k] - F[0].f[1 + y][z][k]); return s; }
struct Step { Fields F[2], M; V3 gm[2][3][10], g1[2][3][10], g0[2][3][10]; double E = 0, c = 0; };
static Turnless step(const Set &Z, const Joint &j, const Joint::Pt &p, const double (*C)[3][36], bool heat, Step &S) { S.M = S.F[1]; for (int w = 1; w < 3; w++) for (int z = 0; z < Z.sets; z++) for (int k = 0; k < 15; k++) S.M.f[w][z][k] = (S.F[0].f[w][z][k] + S.F[1].f[w][z][k]) * 0.5;
  const double w0 = slope(Z, j, p, S.F[0], C, heat, S.g0), w1 = slope(Z, j, p, S.F[1], C, heat, S.g1); slope(Z, j, p, S.M, C, heat, S.gm); Turnless T(Z, p, S.F); S.E = w1 - w0 - along(Z, S.gm, S.F); S.c = T.moves() ? S.E / T.D2 : 0.0; return T; }
void flux_mean_fint(const Model &m, const double *d0, const double *d1, double *f, bool heat) {
  visit(m, [&](const Joint &j, const Joint::Group &g, const Joint::Pt &p, size_t) { static thread_local Wide W[3]; static thread_local Step S; const Set Z(m, j, g); double C[2][3][36]; laws(m, j, p, heat, C); for (int z = 0; z < Z.sets; z++) W[z].set(*Z.S[z], g, z, Z.side[z], p, 10); load(m, j, Z, W, m.sh[0].P.data(), d0, S.F[0], 10); load(m, j, Z, W, m.sh[0].P.data(), d1, S.F[1], 10);
    const Turnless T = step(Z, j, p, C, heat, S); if (S.c != 0) for (int k = 0; k < T.n; k++) T.give(k, T.row(T.M, k, 2 * S.c), S.gm); spread(Z, W, S.gm, p.w, f); }); }
// H: second derivatives at the mean state; becomes the derivative of the force with respect to the end of the step
static void mean_matrix(const Model &m, const Joint &j, const Set &Z, const Active &A, const Wide *W, const Joint::Pt &p, const double *d0, const double *d1, bool heat, double *H) {
  static thread_local Step S; double C[2][3][36]; laws(m, j, p, heat, C); load(m, j, Z, W, m.sh[0].P.data(), d0, S.F[0], 10); load(m, j, Z, W, m.sh[0].P.data(), d1, S.F[1], 10); const Turnless T = step(Z, j, p, C, heat, S); const int n = A.n; for (int i = 0; i < n * n; i++) H[i] *= 0.5; if (S.c == 0) return;
  int at[3][10]; std::fill(&at[0][0], &at[0][0] + 30, -1); for (int b = 0; b < A.nb; b++) if (!A.b[b].shear) at[A.b[b].set][A.b[b].k] = A.b[b].at;
  auto value = [&](const V3 (*g)[3][10], int b, int a) { return g[A.b[b].shear][A.b[b].set][A.b[b].k][a]; }; std::vector<double> G(n, 0.0), dc(n, 0.0), step(n, 0.0);
  for (int b = 0; b < A.nb; b++) for (int a = 0; a < A.b[b].nc; a++) { const Block &B = A.b[b]; step[B.at + a] = S.F[1].f[1 + B.shear][B.set][B.k][a] - S.F[0].f[1 + B.shear][B.set][B.k][a]; dc[B.at + a] = value(S.g1, b, a) - value(S.gm, b, a); }
  for (int k = 0; k < n; k++) for (int l = 0; l < n; l++) dc[k] -= H[n * k + l] * step[l];
  auto each = [&](int k, auto f) { const auto &q = T.v[k]; if (at[q.set][q.k] >= 0) f(at[q.set][q.k], q.rho); if (q.set2 >= 0) f(at[q.set2][0], -q.rho); };
  for (int k = 0; k < T.n; k++) { const V3 g = T.row(T.M, k, 2.0), d = T.row(T.V[1], k, 4 * S.c); each(k, [&](int i, double r) { for (int a = 0; a < 3; a++) { G[i + a] += r * g[a]; dc[i + a] -= r * d[a]; } }); }
  for (int k = 0; k < n; k++) for (int l = 0; l < n; l++) H[n * k + l] += G[k] * dc[l] / T.D2;
  double Q[3][3] = {}; for (int l = 0; l < T.n; l++) for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) Q[a][b] += T.M[l][a] * T.V[1][l][b];
  for (int k = 0; k < T.n; k++) for (int l = 0; l < T.n; l++) each(k, [&](int i, double r) { each(l, [&](int q, double t) { for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) H[n * (i + a) + q + b] += S.c * r * t * (2 * ((k == l ? Q[a][b] : 0.0) + T.M[l][a] * T.V[1][k][b]) + (a == b ? T.dS[T.n * k + l] : 0.0)); }); }); }

void flux_mean_adjoint(const Model &m, const double *d0, const double *d1, const double *a_, Adj &A, double *first, size_t start, bool heat) {
  need_laws(m, A); { size_t n = 0; for (auto &j : m.joint) for (auto &g : j.group) n += g.pt.size(); if (A.points.size() < start + 11 * n) A.points.resize(start + 11 * n, 0.0); }
  visit(m, [&](const Joint &j, const Joint::Group &g, const Joint::Pt &p, size_t n) { static thread_local Wide W[3]; static thread_local Step S; static thread_local Fields Fa, B[2]; const Set Z(m, j, g); double C[2][3][36]; laws(m, j, p, heat, C); const double *fs[2] = {d0, d1};
    for (int z = 0; z < Z.sets; z++) W[z].set(*Z.S[z], g, z, Z.side[z], p, 15); load(m, j, Z, W, m.sh[0].P.data(), d0, S.F[0], 15); load(m, j, Z, W, m.sh[0].P.data(), d1, S.F[1], 15); load(m, j, Z, W, nullptr, a_, Fa, 15); const Turnless T = step(Z, j, p, C, heat, S);
    std::vector<V3> av; double aG = 0; for (int k = 0; k < T.n; k++) { av.push_back(T.vec(Fa, k, false)); aG += dot(av[k], T.row(T.M, k, 2.0)); } const double beta = S.c != 0 ? aG / T.D2 : 0.0;
    double *at = &A.points[start + 11 * n]; V3 gX[2][3][10], gF[2][2][3][10], ga[2][3][10];      // derivatives by the reference, the two states and a
    // value: (a - beta step) . g(mean) + beta (w1 - w0)
    B[0] = S.M; for (int w = 1; w < 3; w++) for (int z = 0; z < Z.sets; z++) for (int k = 0; k < 15; k++) B[1].f[w][z][k] = Fa.f[w][z][k] - (S.F[1].f[w][z][k] - S.F[0].f[w][z][k]) * beta;
    { using R = Rev<D1>; auto &tape = Tape<D1>::get(); tape.clear(); static thread_local FluxIn<R> I; I = FluxIn<R>(); inputs<R, D1>(Z, j, false, heat, true, [&](int w, int z, int k, int a) { return w ? D1(B[0].f[w][z][k][a], B[1].f[w][z][k][a]) : D1(S.F[0].f[0][z][k][a]); }, [&](int s, int k, int i) { return D1(C[s][k][i]); }, [&](auto q) { return D1(q(p)); }, I);
      const R w = energy(I, Z.L); const auto &b = tape.back(w.i); const double *no[1] = {nullptr}; double *na[1] = {nullptr}; collect<D1>(Z, j, p, W, I, b, A, start, n, 1, S.F, no, na, false, p.w, [](const D1 &c) { return c.e; }, [](int, const D1 &) { return 0.0; });
      const double v = w.v.e + (S.c != 0 ? beta * (S.E + along(Z, S.gm, S.F)) : 0.0); at[8] += v; A.v += p.w * v;
      for (int y = 0; y < 2; y++) for (int z = 0; z < Z.sets; z++) for (int k = 0; k < (y ? 6 : 10); k++) for (int c = 0; c < (y ? 2 : 3); c++) { const int q = (y ? I.y[z][k][c] : I.x[z][k][c]).i; if (q < 0) continue; const D1 &v = b[q]; for (int i = 0; i < 2; i++) gF[i][y][z][k][c] += 0.5 * v.e + (i ? -beta : beta) * v.v; ga[y][z][k][c] += v.v; } }
    if (S.c != 0) for (int i = 0; i < 2; i++) { using R = Rev<double>; auto &tape = Tape<double>::get(); tape.clear(); static thread_local FluxIn<R> I; I = FluxIn<R>(); const double sg = i ? beta : -beta; inputs<R, double>(Z, j, false, heat, true, [&](int w, int z, int k, int a) { return S.F[i].f[w][z][k][a]; }, [&](int s, int k, int q) { return C[s][k][q]; }, [&](auto q) { return q(p); }, I);
      const auto &b = tape.back(energy(I, Z.L).i); const double *no[1] = {nullptr}; double *na[1] = {nullptr}; collect<double>(Z, j, p, W, I, b, A, start, n, 1, S.F, no, na, false, p.w, [&](double c) { return sg * c; }, [](int, double) { return 0.0; });
      for (int y = 0; y < 2; y++) for (int z = 0; z < Z.sets; z++) for (int k = 0; k < (y ? 6 : 10); k++) for (int c = 0; c < (y ? 2 : 3); c++) { const int q = (y ? I.y[z][k][c] : I.x[z][k][c]).i; if (q >= 0) gF[i][y][z][k][c] += sg * b[q]; } }
    if (S.c != 0) { const double E = S.E / T.D2; const int N = T.n; std::vector<double> Q(N * N); for (int k = 0; k < N; k++) for (int l = 0; l < N; l++) Q[N * k + l] = dot(av[k], T.M[l]) + dot(av[l], T.M[k]);      // E d(beta), beta = a . G / |dS|^2
      for (int k = 0; k < N; k++) { const V3 half = T.row(av, k, 1.0); T.give(k, T.row(T.M, k, 2 * E), ga); for (int i = 0; i < 2; i++) { V3 c = half; for (int l = 0; l < N; l++) c += T.V[i][l] * ((i ? 2 : -2) * (Q[N * k + l] - 2 * beta * T.dS[N * k + l])); c = c * E; T.give(k, c, gF[i]); if (T.v[k].set2 < 0) T.give(k, c, gX); } } }
    for (int z = 0; z < Z.sets; z++) { const Shell &Q = *Z.S[z]; const int s = Z.side[z]; double *gw = Q.loc(A.w.data(), 1); auto use = [&](const V3 *c, const V3 *v, const double *f, double *to, int nc) { W[z].add(c, p.w, to, nc); for (int e = 0; e < 2; e++) for (int k = 0; k < 10; k++) at[2 * s + e] += p.w * dot(c[k], v[UP[e][k]]); W[z].weights(c, f, v, p.w, gw, nc); };
      use(gX[0][z], S.F[0].f[0][z], Q.P.data(), Q.loc(A.P.data()), 3); double *to[2] = {first, A.d.data()};
      for (int i = 0; i < 2; i++) { use(gF[i][0][z], S.F[i].f[1][z], Q.loc(fs[i]), Q.loc(to[i]), 3); if (Q.thick) use(gF[i][1][z], S.F[i].f[2][z], Q.shear(fs[i]), Q.shear(to[i]), 2); }
      use(ga[0][z], Fa.f[1][z], Q.loc(a_), nullptr, 3); if (Q.thick) use(ga[1][z], Fa.f[2][z], Q.shear(a_), nullptr, 2); } }); }
