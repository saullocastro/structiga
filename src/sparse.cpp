// Direct solution of sparse equations with a symmetric pattern: A = L D U with unit triangles L and U, U = L' for symmetric matrices.
// Multifrontal: every group of columns (a front) is a dense block, and passes a dense update on to its parent in the elimination tree. Order: nested dissection (order.hpp).
// Threads take small fronts in the order of the tree, and tiles of the large ones. Each sum is made in an order that depends on the pattern only, so the results are equal to the last bit for any number of threads.
// There is no pivoting outside of the last front. The caller has to look at the residual (python/structiga/sparse.py does).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include "dense.hpp"
#include "order.hpp"

namespace py = pybind11;
using order::I; using order::L; using order::VI; using order::VL;

namespace {
using namespace dense;
constexpr I NB = 48, KC = 240, TR = 128, TC = 96;      // columns of a panel; depth; tile
struct Buf { std::unique_ptr<double[]> p; size_t n = 0; double *get(size_t m) { if (m > n) { p.reset(new double[m]); n = m; } return p.get(); } };

// a tile of C: rows i0 .. i1, columns j0 .. j1 (multiples of MR, NR); with `lower` only what touches the part on and below the diagonal, which starts at the row `diag` of the column 0
FAST void tile(I k, const double *A, const double *B, double *C, L ld, I i0, I i1, I j0, I j1, bool lower, I diag) {
  for (I j = j0; j < j1; j += NR) for (I i = i0; i < i1; i += MR) {
    if (lower && i + MR <= j + diag) continue;
    const I m = std::min(MR, i1 - i), n = std::min(NR, j1 - j);
    if (m == MR && n == NR) micro(k, A + L(i) * k, B + L(j) * k, C + i + j * ld, ld);
    else { double t[MR * NR] = {}; micro(k, A + L(i) * k, B + L(j) * k, t, MR); for (I b = 0; b < n; b++) for (I a = 0; a < m; a++) C[i + a + (j + b) * ld] += t[a + MR * b]; } } }
FAST void pack_a(I k, I m, const double *A, L ld, double *o) { for (I i = 0; i < m; i += MR) { const I r = std::min(MR, m - i); for (I l = 0; l < k; l++, o += MR) { const double *a = A + i + l * ld; for (I x = 0; x < r; x++) o[x] = a[x]; for (I x = r; x < MR; x++) o[x] = 0; } } }
FAST void pack_b(I k, I n, const double *Q, L ld, const double *d, double *o) { for (I j = 0; j < n; j += NR) { const I r = std::min(NR, n - j); for (I l = 0; l < k; l++, o += NR) { const double *q = Q + j + l * ld, f = d[l]; for (I x = 0; x < r; x++) o[x] = q[x] * f; for (I x = r; x < NR; x++) o[x] = 0; } } }
// rows of A times inv(U) for the unit upper triangle U = Q' (n columns)
FAST void right_solve(I m, I n, double *A, L ld, const double *Q, L lq) {
  for (I j = 1; j < n; j++) { double *c = A + j * ld; I i = 0;
    for (; i + 4 <= j; i += 4) { const double q0 = Q[j + i * lq], q1 = Q[j + (i + 1) * lq], q2 = Q[j + (i + 2) * lq], q3 = Q[j + (i + 3) * lq]; const double *a0 = A + i * ld, *a1 = a0 + ld, *a2 = a1 + ld, *a3 = a2 + ld; for (I r = 0; r < m; r++) c[r] -= a0[r] * q0 + a1[r] * q1 + a2[r] * q2 + a3[r] * q3; }
    for (; i < j; i++) { const double q = Q[j + i * lq]; const double *a = A + i * ld; for (I r = 0; r < m; r++) c[r] -= a[r] * q; } } }
FAST void scale(I m, I n, double *A, L ld, const double *d) { for (I j = 0; j < n; j++) { const double f = 1 / d[j]; double *c = A + j * ld; for (I r = 0; r < m; r++) c[r] *= f; } }
// y -= A x and x -= A' y for the solution, one right-hand side
FAST void down(I m, I n, const double *A, L ld, const double *x, double *y) { I j = 0;
  for (; j + 4 <= n; j += 4) { const double *a = A + j * ld, *b = a + ld, *c = b + ld, *d = c + ld, x0 = x[j], x1 = x[j + 1], x2 = x[j + 2], x3 = x[j + 3]; for (I i = 0; i < m; i++) y[i] -= a[i] * x0 + b[i] * x1 + c[i] * x2 + d[i] * x3; }
  for (; j < n; j++) { const double *a = A + j * ld, x0 = x[j]; for (I i = 0; i < m; i++) y[i] -= a[i] * x0; } }
FAST void up(I m, I n, const double *A, L ld, const double *y, double *x) {
  for (I j = 0; j < n; j++) { const double *a = A + j * ld; V4 s = {}, t = {}; I i = 0; for (; i + 8 <= m; i += 8) { s += *(const V4 *)(a + i) * *(const V4 *)(y + i); t += *(const V4 *)(a + i + 4) * *(const V4 *)(y + i + 4); } s += t; double r = s[0] + s[1] + s[2] + s[3]; for (; i < m; i++) r += a[i] * y[i]; x[j] -= r; } }

// Threads for the time of one call: loops over tiles from one of them, or a tree of tasks
class Team {
  std::vector<std::thread> T; std::mutex m; std::condition_variable go, end; const std::function<void(I)> *f = nullptr; std::atomic<I> next{0}; I n = 0, busy = 0; long round = 0; bool stop = false; std::exception_ptr err;
  void work() { for (I k; (k = next++) < n;) try { (*f)(k); } catch (...) { std::lock_guard<std::mutex> g(m); err = std::current_exception(); } }
public:
  const I size;
  explicit Team(I k) : size(std::max(1, k)) { for (I i = 1; i < size; i++) T.emplace_back([this] { long seen = 0; for (;;) { { std::unique_lock<std::mutex> g(m); go.wait(g, [&] { return stop || round != seen; }); if (stop) return; seen = round; } work(); { std::lock_guard<std::mutex> g(m); if (--busy == 0) end.notify_one(); } } }); }
  ~Team() { { std::lock_guard<std::mutex> g(m); stop = true; } go.notify_all(); for (auto &t : T) t.join(); }
  void loop(I k, const std::function<void(I)> &g) {
    if (size == 1 || k < 2) { for (I i = 0; i < k; i++) g(i); return; }
    { std::lock_guard<std::mutex> l(m); f = &g; n = k; next = 0; busy = size - 1; round++; err = nullptr; } go.notify_all(); work();
    std::unique_lock<std::mutex> l(m); end.wait(l, [&] { return busy == 0; }); if (err) std::rethrow_exception(err); } };

// ---- the pattern ----
struct Front { I first = 0, k = 0, parent = -1; L row = 0; I m = 0; std::vector<I> child; double work = 0; bool top = false; };      // columns first .. first + k - 1; rows below them: rows[row] ... (m - k of them)
struct Symbolic {
  I n; VL p; VI a, perm, inv; std::vector<Front> F; VI rows, rel; bool border; L entries = 0; double work = 0; std::vector<I> small, large; std::vector<std::vector<I>> groups;    // groups: subtrees of small fronts, each for one thread
  Symbolic(py::array_t<L, py::array::c_style | py::array::forcecast> p_, py::array_t<I, py::array::c_style | py::array::forcecast> a_, I last, I threads) : n((I)p_.size() - 1), p(p_.data(), p_.data() + p_.size()), a(a_.data(), a_.data() + a_.size()), border(last > 0) {
    py::gil_scoped_release nogil; if (n < 1 || last < 0 || last >= n) throw std::invalid_argument("size of the matrix"); build(last, threads); }

  void build(I last, I threads) {
    // columns with the same pattern are one node: the displacements of a control point
    std::vector<uint64_t> h(n, 0); for (I j = 0; j < n; j++) { uint64_t s = 0; for (L k = p[j]; k < p[j + 1]; k++) { uint64_t x = uint64_t(a[k]) + 0x9e3779b97f4a7c15ull; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull; s += x ^ (x >> 27); } h[j] = s; }
    VI node(n, -1), head; std::vector<VI> member; auto same = [&](I i, I j) { return h[i] == h[j] && p[i + 1] - p[i] == p[j + 1] - p[j] && std::equal(a.begin() + p[i], a.begin() + p[i + 1], a.begin() + p[j]); };
    const L dense = std::max<L>(600, L(20 * std::sqrt(double(n)))); VI late;                                       // full rows come last, else they connect everything
    for (I j = 0; j < n - last; j++) if (node[j] < 0) { if (p[j + 1] - p[j] > dense) { late.push_back(j); node[j] = -2; continue; }
      node[j] = (I)head.size(); head.push_back(j); member.push_back({j}); for (L k = p[j]; k < p[j + 1]; k++) { const I i = a[k]; if (i > j && i < n - last && node[i] == -1 && same(i, j)) node[i] = node[j], member.back().push_back(i); } }
    order::Graph g; g.n = (I)head.size(); g.p.push_back(0); VI seen(g.n, -1);
    for (I v = 0; v < g.n; v++) { g.w.push_back((I)member[v].size()); seen[v] = v; for (L k = p[head[v]]; k < p[head[v] + 1]; k++) { const I u = a[k] < n - last ? node[a[k]] : -1; if (u >= 0 && seen[u] != v) seen[u] = v, g.a.push_back(u); } g.p.push_back((L)g.a.size()); }
    g.e.assign(g.a.size(), 1); VI id(g.n), o(g.n); std::iota(id.begin(), id.end(), 0); if (g.n) order::dissect(g, g, id, o.data(), threads, 1);
    // nodes in the new order; the late columns are one more node each
    std::vector<VI> N; for (I v : o) N.push_back(member[v]); for (I j : late) N.push_back({j}); for (I j = n - last; j < n; j++) N.push_back({j});
    const I m = (I)N.size(); VI at(n); for (I v = 0; v < m; v++) for (I j : N[v]) at[j] = v;
    // elimination tree of the nodes and its postorder
    VI par(m, -1), anc(m, -1), post, first(m, -1), nxt(m, -1);
    for (I v = 0; v < m; v++) for (L k = p[N[v][0]]; k < p[N[v][0] + 1]; k++) for (I i = at[a[k]]; i < v && i >= 0;) { const I t = anc[i]; anc[i] = v; if (t < 0) { par[i] = v; break; } if (t == v) break; i = t; }
    if (border) for (I v = 0; v + 1 < m; v++) if (par[v] < 0) par[v] = m - 1;                                     // one tree, so that the border ends in its root
    for (I v = m - 1; v >= 0; v--) if (par[v] >= 0) nxt[v] = first[par[v]], first[par[v]] = v;
    { VI st; std::vector<char> open(m, 0); for (I r = 0; r < m; r++) if (par[r] < 0) { st.push_back(r); while (!st.empty()) { const I v = st.back(); if (!open[v]) { open[v] = 1; for (I c = first[v]; c >= 0; c = nxt[c]) st.push_back(c); } else { st.pop_back(); post.push_back(v); } } } }
    { VI q(m); for (I i = 0; i < m; i++) q[post[i]] = i; std::vector<VI> M(m); VI P(m); for (I i = 0; i < m; i++) { M[i] = std::move(N[post[i]]); P[i] = par[post[i]] < 0 ? -1 : q[par[post[i]]]; } N.swap(M); par.swap(P); for (I v = 0; v < m; v++) for (I j : N[v]) at[j] = v; }
    // patterns of the columns; a column joins the front of the one before it if nothing is added
    struct Sn { VI nodes, rows; I parent = -1; L k = 0, r = 0, zeros = 0; bool dead = false; }; std::vector<Sn> S; VI of(m), mark(m, -1); std::vector<VI> kids(m); VI w(m); for (I v = 0; v < m; v++) w[v] = (I)N[v].size();
    for (I v = 0; v < m; v++) { VI r; mark[v] = v; for (L k = p[N[v][0]]; k < p[N[v][0] + 1]; k++) { const I u = at[a[k]]; if (u > v && mark[u] != v) mark[u] = v, r.push_back(u); }
      for (I s : kids[v]) for (I u : S[s].rows) if (u > v && mark[u] != v) mark[u] = v, r.push_back(u);
      if (border && par[v] == m - 1 && mark[m - 1] != v) mark[m - 1] = v, r.push_back(m - 1);
      I s = -1; if (kids[v].size() == 1 && v > 0 && of[v - 1] == kids[v][0] && S[kids[v][0]].rows.size() == r.size() + 1) { s = kids[v][0]; S[s].nodes.push_back(v); S[s].rows.swap(r); }
      else { s = (I)S.size(); S.emplace_back(); S[s].nodes = {v}; S[s].rows.swap(r); for (I c : kids[v]) S[c].parent = s; }
      of[v] = s; if (par[v] >= 0) { auto &q = kids[par[v]]; q.push_back(s); } }
    // a small front joins its parent if few zeros are stored for that
    for (auto &s : S) { for (I v : s.nodes) s.k += w[v]; for (I v : s.rows) s.r += w[v]; }
    std::vector<VI> in(S.size()); for (size_t s = 0; s < S.size(); s++) if (S[s].parent >= 0) in[S[s].parent].push_back((I)s);
    for (size_t t = 0; t < S.size(); t++) { Sn &P = S[t]; VI keep; VI todo = in[t]; std::sort(todo.begin(), todo.end(), [&](I x, I y) { return S[x].r != S[y].r ? S[x].r > S[y].r : x < y; });
      for (I c : todo) { Sn &C = S[c]; const L k = C.k + P.k, zeros = C.zeros + P.zeros + C.k * (P.k + P.r - C.r); const double z = double(zeros) / double(k * (k + 1) / 2 + k * P.r);
        const L small = std::min(C.k, P.k); if (zeros == C.zeros + P.zeros || k <= 12 || (small <= 24 && z < 0.25) || (small <= 60 && z < 0.1) || z < 0.03) { C.nodes.insert(C.nodes.end(), P.nodes.begin(), P.nodes.end()); P.nodes.swap(C.nodes); P.k = k; P.zeros = zeros; C.dead = true; keep.insert(keep.end(), in[c].begin(), in[c].end()); VI().swap(C.rows); }
        else keep.push_back(c); }
      in[t].swap(keep); }
    // the final order: fronts in postorder
    VI seq; { VI st; std::vector<char> open(S.size(), 0); for (size_t r = 0; r < S.size(); r++) if (!S[r].dead && S[r].parent < 0) { st.push_back((I)r); while (!st.empty()) { const I v = st.back(); if (!open[v]) { open[v] = 1; for (I c : in[v]) st.push_back(c); } else { st.pop_back(); seq.push_back(v); } } } }
    perm.clear(); VI place(S.size()), start(m); for (size_t i = 0; i < seq.size(); i++) { Sn &s = S[seq[i]]; place[seq[i]] = (I)i; Front f; f.first = (I)perm.size(); f.k = (I)s.k; for (I v : s.nodes) { start[v] = (I)perm.size(); perm.insert(perm.end(), N[v].begin(), N[v].end()); } F.push_back(f); }
    inv.resize(n); for (I i = 0; i < n; i++) inv[perm[i]] = i;
    VI pos(n); for (size_t i = 0; i < seq.size(); i++) { Sn &s = S[seq[i]]; Front &f = F[i]; for (I c : in[seq[i]]) { f.child.push_back(place[c]); F[place[c]].parent = (I)i; } std::sort(f.child.begin(), f.child.end());
      f.row = (L)rows.size(); VI b; for (I v : s.rows) b.push_back(start[v]); std::vector<std::pair<I, I>> q; for (size_t j = 0; j < b.size(); j++) q.push_back({b[j], s.rows[j]}); std::sort(q.begin(), q.end()); for (auto &x : q) for (I j = 0; j < w[x.second]; j++) rows.push_back(x.first + j);
      f.m = f.k + I(rows.size() - f.row); entries += L(f.k) * f.m; const double m2 = f.m, r2 = f.m - f.k; f.work = (m2 * m2 * m2 - r2 * r2 * r2) / 3; work += f.work; f.top = f.work > 5e8; }
    for (auto &f : F) if (f.top && f.parent >= 0) F[f.parent].top = true;
    // where the rows of a front are in its parent
    rel.resize(rows.size()); for (size_t i = 0; i < F.size(); i++) { Front &f = F[i]; for (I j = 0; j < f.k; j++) pos[f.first + j] = j; for (I j = f.k; j < f.m; j++) pos[rows[f.row + j - f.k]] = j; for (I c : f.child) for (I j = 0; j < F[c].m - F[c].k; j++) rel[F[c].row + j] = pos[rows[F[c].row + j]]; }
    // subtrees for the threads: divided until each has at most 1/64 of the work of the small fronts. The number does not depend on the threads
    std::vector<double> sum(F.size()); double low = 0; for (size_t i = 0; i < F.size(); i++) { sum[i] = F[i].work + 1e3 * F[i].m; for (I c : F[i].child) if (!F[c].top) sum[i] += sum[c]; if (!F[i].top) low += F[i].work; }
    std::vector<I> group(F.size(), -1); for (I i = (I)F.size() - 1; i >= 0; i--) { if (F[i].top) continue; const I q = F[i].parent; if (q >= 0 && !F[q].top && group[q] >= 0) group[i] = group[q]; else if (sum[i] <= std::max(low / 64, 2e6)) { group[i] = (I)groups.size(); groups.emplace_back(); } if (group[i] >= 0) groups[group[i]].push_back(i); }
    for (auto &q : groups) std::reverse(q.begin(), q.end()); for (size_t i = 0; i < F.size(); i++) if (group[i] < 0) (F[i].top ? large : small).push_back((I)i); }

  // f(front, team or null) for all fronts, children first or parents first
  template <class G> void tree(Team &T, bool upwards, G f) const {
    const I ng = (I)groups.size(); auto one = [&](I g) { auto &q = groups[g]; if (upwards) for (I i : q) f(i, nullptr); else for (auto i = q.rbegin(); i != q.rend(); ++i) f(*i, nullptr); };
    // the small fronts above the groups: levels, of which each is a loop
    VI level(F.size(), 0); std::vector<VI> lev; for (I i : small) { I l = 0; for (I c : F[i].child) l = std::max(l, level[c]); level[i] = l + 1; if ((I)lev.size() <= l) lev.resize(l + 1); lev[l].push_back(i); }
    auto middle = [&](const VI &v) { T.loop((I)v.size(), [&](I k) { f(v[k], nullptr); }); };
    if (upwards) { T.loop(ng, one); for (auto &v : lev) middle(v); for (I i : large) f(i, &T); }
    else { for (auto i = large.rbegin(); i != large.rend(); ++i) f(*i, &T); for (auto v = lev.rbegin(); v != lev.rend(); ++v) middle(*v); T.loop(ng, one); } }
};

// ---- the numbers ----
// C (m x n, lower part only if wanted) -= A diag(d) B', over the columns 0 .. k of A and B
void subtract(Team *T, I m, I n, I k, const double *A, L la, const double *d, const double *B, L lb, double *C, L lc, bool lower, I diag = 0) {
  static thread_local Buf ba, bb; const I am = (m + MR - 1) / MR * MR, bn = (n + NR - 1) / NR * NR;
  if (m <= 0 || n <= 0) return;
  auto loop = [&](I c, const std::function<void(I)> &f) { if (T) T->loop(c, f); else for (I i = 0; i < c; i++) f(i); };
  for (I l = 0; l < k; l += KC) { const I kc = std::min(KC, k - l); double *a = ba.get(size_t(am) * std::min(KC, k)), *b = bb.get(size_t(bn) * std::min(KC, k)); const I na = (m + TR - 1) / TR, nb = (n + TC - 1) / TC;
    loop(na + nb, [&](I i) { if (i < na) pack_a(kc, std::min(TR, m - i * TR), A + i * TR + l * la, la, a + L(i) * TR * kc); else { i -= na; pack_b(kc, std::min(TC, n - i * TC), B + i * TC + l * lb, lb, d + l, b + L(i) * TC * kc); } });
    loop(na * nb, [&](I t) { const I i = t % na, j = t / na, i1 = std::min(m, (i + 1) * TR); if (lower && i1 <= j * TC + diag) return; tile(kc, a, b, C, lc, i * TR, i1, j * TC, std::min(n, (j + 1) * TC), lower, diag); }); } }

struct Numeric {
  std::shared_ptr<const Symbolic> S; bool sym; std::vector<std::unique_ptr<double[]>> P, Q; std::vector<double> d; VI piv; bool pivoted = false; L negative = 0; double smallest = 1e300;     // smallest: |pivot| / |entry of the matrix on the diagonal|
  const double *q(I i) const { return sym ? P[i].get() : Q[i].get(); }

  Numeric(std::shared_ptr<const Symbolic> S_, const double *A, const double *At, bool pivot, I threads) : S(S_), sym(!At), P(S->F.size()), Q(sym ? 0 : S->F.size()), d(S->n) {
    std::vector<std::unique_ptr<double[]>> U(S->F.size()); Team T(S->work < 3e6 ? 1 : threads); const I root = (I)S->F.size() - 1;
    S->tree(T, true, [&](I i, Team *t) { front(i, A, At, U, t, pivot && i == root); });
    pivoted = pivot; for (I j = 0; j < S->n; j++) if (d[j] < 0) negative++;
    for (I j = 0; j < S->n; j++) { const I c = S->perm[j]; const I *b = S->a.data() + S->p[c], *e = S->a.data() + S->p[c + 1], *x = std::lower_bound(b, e, c); const double o = x < e && *x == c ? std::fabs(A[x - S->a.data()]) : 0; if (o > 0) smallest = std::min(smallest, std::fabs(d[j]) / o); } }

  void front(I i, const double *A, const double *At, std::vector<std::unique_ptr<double[]>> &U, Team *T, bool pivot) {
    const Front &f = S->F[i]; const I k = f.k, m = f.m, r = m - k; const size_t size = size_t(m) * k;
    P[i].reset(new double[size]()); double *L0 = P[i].get(), *Q0 = L0; if (!sym) { Q[i].reset(new double[size]()); Q0 = Q[i].get(); } if (r) U[i].reset(new double[size_t(r) * r]()); double *u = U[i].get();
    static thread_local VI pos; if ((I)pos.size() < S->n) pos.resize(S->n); for (I j = 0; j < k; j++) pos[f.first + j] = j; for (I j = 0; j < r; j++) pos[S->rows[f.row + j]] = k + j;
    for (I j = 0; j < k; j++) { const I c = S->perm[f.first + j]; for (L e = S->p[c]; e < S->p[c + 1]; e++) { const I w = S->inv[S->a[e]]; if (w < f.first + j) continue; const size_t at = pos[w] + size_t(j) * m; L0[at] += A[e]; if (!sym) Q0[at] += At[e]; } }        // At: the entries of the rows
    for (I c : f.child) { const Front &g = S->F[c]; const I n = g.m - g.k; const I *to = S->rel.data() + g.row; const double *v = U[c].get();
      auto add = [&](I b) { for (I y = b * 64; y < std::min(n, (b + 1) * 64); y++) { const double *s = v + size_t(y) * n; const I ty = to[y];
          if (ty < k) { double *o = L0 + size_t(ty) * m; for (I x = y; x < n; x++) o[to[x]] += s[x]; }
          else { double *o = u + size_t(ty - k) * r - k; for (I x = sym ? y : I(std::lower_bound(to, to + n, k) - to); x < n; x++) o[to[x]] += s[x]; }
          if (!sym && ty < k) { double *o = Q0 + size_t(ty) * m; for (I x = y; x < n; x++) o[to[x]] += v[y + size_t(x) * n]; } } };
      const I nb = (n + 63) / 64; if (T) T->loop(nb, add); else for (I b = 0; b < nb; b++) add(b); U[c].reset(); }
    if (pivot) return lu(L0, Q0, k, f.first, T);
    double *D = d.data() + f.first;
    for (I a = 0; a < k; a += NB) { const I b = std::min(k, a + NB), w = b - a;
      for (I j = a; j < b; j++) { double *lj = L0 + size_t(j) * m, *qj = Q0 + size_t(j) * m; const double p = lj[j]; D[j] = p; if (p == 0 || !std::isfinite(p)) throw std::runtime_error("the pivot of the unknown " + std::to_string(S->perm[f.first + j]) + " is " + (p == 0 ? "zero" : "not finite"));
        const double g = 1 / p; lj[j] = qj[j] = 1; for (I x = j + 1; x < b; x++) { lj[x] *= g; if (!sym) qj[x] *= g; }
        for (I y = j + 1; y < b; y++) { double *o = L0 + size_t(y) * m, s = qj[y] * p; for (I x = y; x < b; x++) o[x] -= lj[x] * s; if (!sym) { double *z = Q0 + size_t(y) * m; s = lj[y] * p; for (I x = y + 1; x < b; x++) z[x] -= qj[x] * s; } } }
      const I rest = m - b, nc = (rest + 255) / 256; auto panel = [&](I c) { const I x = b + (c % nc) * 256, h = std::min(256, m - x); double *t = c < nc ? L0 : Q0; const double *o = c < nc ? Q0 : L0; right_solve(h, w, t + x + size_t(a) * m, m, o + a + size_t(a) * m, m); scale(h, w, t + x + size_t(a) * m, m, D + a); };
      if (nc) { const I c = sym ? nc : 2 * nc; if (T) T->loop(c, panel); else for (I x = 0; x < c; x++) panel(x); }
      const double *l = L0 + b + size_t(a) * m, *q = Q0 + b + size_t(a) * m;                                      // the columns of this front to the right; for the rows of an unsymmetric one the same with L and U changed
      subtract(T, m - b, k - b, w, l, m, D + a, q, m, L0 + b + size_t(b) * m, m, true); if (!sym) subtract(T, m - b, k - b, w, q, m, D + a, l, m, Q0 + b + size_t(b) * m, m, true); }
    if (r) subtract(T, r, r, k, L0 + k, m, D, Q0 + k, m, u, r, sym); }

  // the last front, with pivots from the whole column: A = P L U in the place of the lower part, U' in Q
  void lu(double *A, double *B, I n, I first, Team *T) {
    for (I j = 0; j < n; j++) for (I i = j + 1; i < n; i++) A[j + size_t(i) * n] = B[i + size_t(j) * n];
    piv.resize(n); std::vector<double> one(NB, 1.0); Buf t;
    for (I a = 0; a < n; a += NB) { const I b = std::min(n, a + NB), w = b - a;
      for (I j = a; j < b; j++) { double *c = A + size_t(j) * n; I p = j; for (I i = j + 1; i < n; i++) if (std::fabs(c[i]) > std::fabs(c[p])) p = i; piv[j] = p; if (c[p] == 0 || !std::isfinite(c[p])) throw std::runtime_error("the matrix is singular");
        if (p != j) for (I x = 0; x < n; x++) std::swap(A[j + size_t(x) * n], A[p + size_t(x) * n]);
        const double g = 1 / c[j]; for (I i = j + 1; i < n; i++) c[i] *= g; for (I y = j + 1; y < b; y++) down(n - j - 1, 1, c + j + 1, n, A + j + size_t(y) * n, A + j + 1 + size_t(y) * n); }
      for (I y = b; y < n; y++) { double *c = A + size_t(y) * n; for (I j = a; j < b; j++) down(b - j - 1, 1, A + j + 1 + size_t(j) * n, n, c + j, c + j + 1); }
      double *q = t.get(size_t(n - b) * w + 1); for (I y = b; y < n; y++) for (I j = a; j < b; j++) q[y - b + size_t(j - a) * (n - b)] = A[j + size_t(y) * n];
      subtract(T, n - b, n - b, w, A + b + size_t(a) * n, n, one.data(), q, n - b, A + b + size_t(b) * n, n, false); }
    for (I j = 0; j < n; j++) d[first + j] = A[j + size_t(j) * n]; }
  void root(double *y, I n, bool trans) const { const double *A = P.back().get();
    if (!trans) { for (I j = 0; j < n; j++) std::swap(y[j], y[piv[j]]); for (I j = 0; j < n; j++) down(n - j - 1, 1, A + j + 1 + size_t(j) * n, n, y + j, y + j + 1); for (I j = n - 1; j >= 0; j--) { y[j] /= A[j + size_t(j) * n]; down(j, 1, A + size_t(j) * n, n, y + j, y); } }
    else { for (I j = 0; j < n; j++) { up(j, 1, A + size_t(j) * n, n, y, y + j); y[j] /= A[j + size_t(j) * n]; } for (I j = n - 1; j >= 0; j--) up(n - j - 1, 1, A + j + 1 + size_t(j) * n, n, y + j + 1, y + j); for (I j = n - 1; j >= 0; j--) std::swap(y[j], y[piv[j]]); } }

  // columns of B, n x c, one after the other in memory; the solutions take their place
  void solve(double *B, I nc, bool trans, I threads) const {
    const I n = S->n, last = (I)S->F.size() - 1; Team T(S->entries * nc < 400000 ? 1 : threads); std::vector<double> X(size_t(n) * nc); for (I c = 0; c < nc; c++) for (I j = 0; j < n; j++) X[j + size_t(c) * n] = B[S->perm[j] + size_t(c) * n];
    std::vector<std::unique_ptr<double[]>> U(S->F.size()); auto lower = [&](I i) { return trans ? q(i) : P[i].get(); }; auto upper = [&](I i) { return trans ? P[i].get() : q(i); };
    S->tree(T, true, [&](I i, Team *t) { const Front &f = S->F[i]; const I k = f.k, m = f.m, r = m - k; const double *A = lower(i); if (r) U[i].reset(new double[size_t(r) * nc]());
      for (I ch : f.child) { const Front &g = S->F[ch]; const I h = g.m - g.k; const I *to = S->rel.data() + g.row; for (I c = 0; c < nc; c++) { double *x = X.data() + size_t(c) * n + f.first, *u = U[i].get() + size_t(c) * r - k; const double *v = U[ch].get() + size_t(c) * h; for (I j = 0; j < h; j++) if (to[j] < k) x[to[j]] += v[j]; else u[to[j]] += v[j]; } U[ch].reset(); }
      for (I c = 0; c < nc; c++) { double *x = X.data() + size_t(c) * n + f.first; if (pivoted && i == last) { root(x, k, trans); continue; }
        for (I a = 0; a < k; a += NB) { const I b = std::min(k, a + NB); for (I j = a; j < b; j++) down(b - j - 1, 1, A + j + 1 + size_t(j) * m, m, x + j, x + j + 1); down(k - b, b - a, A + b + size_t(a) * m, m, x + a, x + b); } }
      if (r) { const I parts = (r + 255) / 256; auto part = [&](I z) { const I c = z / parts, y = (z % parts) * 256; down(std::min(256, r - y), k, A + k + y, m, X.data() + size_t(c) * n + f.first, U[i].get() + size_t(c) * r + y); }; if (t) t->loop(parts * nc, part); else for (I z = 0; z < parts * nc; z++) part(z); } });
    S->tree(T, false, [&](I i, Team *t) { const Front &f = S->F[i]; const I k = f.k, m = f.m, r = m - k; const double *A = upper(i); if (pivoted && i == last) return; static thread_local Buf w; double *g = w.get(size_t(r) * nc + 1); const I *row = S->rows.data() + f.row;
      for (I c = 0; c < nc; c++) { double *x = X.data() + size_t(c) * n; for (I j = 0; j < k; j++) x[f.first + j] /= d[f.first + j]; for (I j = 0; j < r; j++) g[j + size_t(c) * r] = x[row[j]]; }
      if (r) { const I parts = (k + 63) / 64; auto part = [&](I z) { const I c = z / parts, y = (z % parts) * 64; up(r, std::min(64, k - y), A + k + size_t(y) * m, m, g + size_t(c) * r, X.data() + size_t(c) * n + f.first + y); }; if (t) t->loop(parts * nc, part); else for (I z = 0; z < parts * nc; z++) part(z); }
      for (I c = 0; c < nc; c++) { double *x = X.data() + size_t(c) * n + f.first; for (I a = (k - 1) / NB * NB; a >= 0; a -= NB) { const I b = std::min(k, a + NB); up(k - b, b - a, A + b + size_t(a) * m, m, x + b, x + a); for (I j = b - 1; j >= a; j--) up(b - j - 1, 1, A + j + 1 + size_t(j) * m, m, x + j + 1, x + j); } } });
    for (I c = 0; c < nc; c++) for (I j = 0; j < n; j++) B[S->perm[j] + size_t(c) * n] = X[j + size_t(c) * n]; }

  // Rows and columns `at` of the inverse, W (m x m), without the solution for whole vectors: E' inv(A) E = (inv(U') E)' inv(D) (inv(L) E), summed front by front. Only the fronts between the unknowns and the root take part,
  // each with the columns that reach it, so a zone of a few hundred unknowns costs less than the factorisation. X: rows of the transposed solution of the front
  void flexibility(const VI &at, double *W, I threads) const {
    if (pivoted) throw std::invalid_argument("the inverse of a part needs factors without pivots");
    const I nf = (I)S->F.size(), nw = (I)at.size(); Team T(threads); const std::vector<double> one(KC, 1.0); std::vector<VI> act(nf); std::vector<std::pair<I, I>> own(nw); for (I c = 0; c < nw; c++) own[c] = {S->inv[at[c]], c}; std::sort(own.begin(), own.end());
    VI begin(nf + 1); { I c = 0; for (I i = 0; i < nf; i++) { begin[i] = c; while (c < nw && own[c].first < S->F[i].first + S->F[i].k) c++; } begin[nf] = c; }
    VI order(nw); { for (I i = 0; i < nf; i++) for (I c = begin[i]; c < begin[i + 1]; c++) order[c] = own[c].second; }                 // columns in the order of the elimination: those of a subtree follow each other
    VI lo(nf), hi(nf); for (I i = 0; i < nf; i++) { lo[i] = begin[i]; hi[i] = begin[i + 1]; for (I c : S->F[i].child) if (hi[c] > lo[c]) lo[i] = std::min(lo[i], lo[c]); }
    std::vector<double> V(size_t(nw) * nw, 0.0); std::vector<std::unique_ptr<double[]>> U[2]; const int sides = sym ? 1 : 2; for (int z = 0; z < sides; z++) U[z].resize(nf);
    for (I i = 0; i < nf; i++) { const Front &f = S->F[i]; const I k = f.k, m = f.m, r = m - k, na = hi[i] - lo[i]; if (na <= 0) continue; std::unique_ptr<double[]> X[2];
      for (int z = 0; z < sides; z++) { const double *A = z ? q(i) : P[i].get(); X[z].reset(new double[size_t(na) * k]()); if (r) U[z][i].reset(new double[size_t(na) * r]()); double *x = X[z].get(), *u = U[z][i].get();
        for (I c = begin[i]; c < begin[i + 1]; c++) x[c - lo[i] + size_t(own[c].first - f.first) * na] = 1;
        for (I c : f.child) { const Front &g = S->F[c]; const I nc = hi[c] - lo[c], shift = lo[c] - lo[i]; if (nc <= 0) continue; const I *to = S->rel.data() + g.row; const double *v = U[z][c].get();
          T.loop((g.m - g.k + 31) / 32, [&](I b) { for (I j = b * 32; j < std::min(g.m - g.k, (b + 1) * 32); j++) { double *o = (to[j] < k ? x + size_t(to[j]) * na : u + size_t(to[j] - k) * na) + shift; const double *w = v + size_t(j) * nc; for (I y = 0; y < nc; y++) o[y] += w[y]; } }); U[z][c].reset(); }
        for (I a = 0; a < k; a += NB) { const I b = std::min(k, a + NB); T.loop((na + 255) / 256, [&](I c) { right_solve(std::min(256, na - c * 256), b - a, x + c * 256 + size_t(a) * na, na, A + a + size_t(a) * m, m); }); subtract(&T, na, k - b, b - a, x + size_t(a) * na, na, one.data(), A + b + size_t(a) * m, m, x + size_t(b) * na, na, false); }
        for (I a = 0; a < k && r; a += KC) subtract(&T, na, r, std::min(KC, k - a), x + size_t(a) * na, na, one.data(), A + k + size_t(a) * m, m, u, na, false); }
      std::vector<double> e(k); for (I j = 0; j < k; j++) e[j] = -1 / d[f.first + j];                                 // rows: of U, columns: of L
      subtract(&T, na, na, k, X[sides - 1].get(), na, e.data(), X[0].get(), na, V.data() + lo[i] + size_t(lo[i]) * nw, nw, sym); }
    for (I b = 0; b < nw; b++) for (I a = 0; a < nw; a++) { const double v = sym && a < b ? V[b + size_t(a) * nw] : V[a + size_t(b) * nw]; W[size_t(order[a]) * nw + order[b]] = v; } }
};
using Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;
// b - A x by rows, summed in twice the precision: products and sums with their rounding errors (Ogita, Rump and Oishi)
void residual(I n, const L *p, const I *a, const double *v, const double *x, const double *b, double *r) {
  auto high = [](double y) { const double c = 134217729.0 * y; return c - (c - y); };
  for (I i = 0; i < n; i++) { double s = b[i], e = 0; for (L k = p[i]; k < p[i + 1]; k++) { const double y = -v[k], z = x[a[k]], q = y * z, yh = high(y), yl = y - yh, zh = high(z), zl = z - zh, t = s + q, u = t - s; e += ((yh * zh - q) + yh * zl + yl * zh) + yl * zl + ((s - (t - u)) + (q - u)); s = t; } r[i] = s + e; } }

}  // namespace

// A matrix in columns with sorted rows: whether its pattern is symmetric with a complete diagonal, and then the largest entry and the largest difference to the transposed matrix, whose entries go to `t` if it is not null.
// One pass: the entries of row j are met in the order of the columns, so each row has a pointer to its next entry
static bool compare(I n, const L *p, const I *a, const double *x, double *t, double &most, double &apart) {
  VL next(p, p + n); most = apart = 0; for (I j = 0; j < n; j++) { bool diagonal = false; for (L k = p[j]; k < p[j + 1]; k++) { const I i = a[k]; const L q = next[i]++; if (q >= p[i + 1] || a[q] != j) return false; diagonal = diagonal || i == j; const double u = std::fabs(x[k]), v = std::fabs(x[k] - x[q]); most = u > most ? u : most; apart = v > apart ? v : apart; if (t) t[k] = x[q]; } if (!diagonal) return false; } return true; }

// The matrix with zeros where only the transposed one has an entry, and on the diagonal: columns P, rows A, entries X and those of the transposed matrix T, and the same two numbers. A, X and T have room for 2 p[n] + n entries
static void complete(I n, const L *p, const I *a, const double *x, L *P, I *A, double *X, double *T, double &most, double &apart) {
  VL q(n + 1, 0); std::unique_ptr<I[]> b(new I[p[n]]); std::unique_ptr<double[]> y(new double[p[n]]); for (L k = 0; k < p[n]; k++) q[a[k] + 1]++; for (I j = 0; j < n; j++) q[j + 1] += q[j]; { VL at(q.begin(), q.end() - 1); for (I j = 0; j < n; j++) for (L k = p[j]; k < p[j + 1]; k++) { const L o = at[a[k]]++; b[o] = j; y[o] = x[k]; } }
  L c = 0; P[0] = 0; most = apart = 0; for (I j = 0; j < n; j++) { L k = p[j], l = q[j]; const L ke = p[j + 1], le = q[j + 1]; bool diagonal = false; for (;;) { const I r = k < ke ? a[k] : n, w = l < le ? b[l] : n; I i = std::min(r, w); if (!diagonal && j <= i) { i = j; diagonal = true; } if (i == n) break;
      const double u = r == i ? x[k++] : 0.0, v = w == i ? y[l++] : 0.0; A[c] = i; X[c] = u; T[c++] = v; const double g = std::fabs(u), h = std::fabs(u - v); most = g > most ? g : most; apart = h > apart ? h : apart; } P[j + 1] = c; } }

void bind_sparse(py::module_ &m, int &(*threads)()) {
  // Z' K Z in rows for a matrix Z with at most one entry in each row and column, the entry z of the row i in the column to[i], or -1. Zeros are left out, as membrane and bending of a flat shell are not coupled: fewer entries and smaller factors
  m.def("sparse_select", [threads](py::array_t<L, py::array::c_style | py::array::forcecast> p_, py::array_t<I, py::array::c_style | py::array::forcecast> a_, Arr x_, py::array_t<I, py::array::c_style | py::array::forcecast> to_, Arr z_, I k) { const I n = (I)p_.size() - 1; if (n < 0 || p_.at(n) != a_.size() || a_.size() != x_.size() || to_.size() != n || z_.size() != n) throw std::invalid_argument("arrays of a sparse matrix that do not fit");
    const L *p = p_.data(); const I *a = a_.data(), *to = to_.data(); const double *x = x_.data(), *z = z_.data(); VI from(k, -1); for (I i = 0; i < n; i++) if (to[i] >= 0) { if (to[i] >= k || from[to[i]] >= 0) throw std::invalid_argument("not a selection"); from[to[i]] = i; } for (L e = 0; e < p[n]; e++) if (a[e] < 0 || a[e] >= n) throw std::invalid_argument("column outside of the matrix");
    py::array_t<I> P(k + 1); I *q = P.mutable_data(); q[0] = 0; const I part = 1024, parts = (k + part - 1) / part; const I size = threads(); std::unique_ptr<Team> T; { py::gil_scoped_release nogil; T.reset(new Team(p[n] < 100000 ? 1 : size)); T->loop(parts, [&](I b) { for (I r = b * part; r < std::min(k, (b + 1) * part); r++) { I c = 0; if (const I i = from[r]; i >= 0) for (L e = p[i]; e < p[i + 1]; e++) c += to[a[e]] >= 0 && x[e] != 0; q[r + 1] = c; } }); }
    for (I r = 0; r < k; r++) q[r + 1] += q[r]; py::array_t<I> A(q[k]); Arr X(q[k]); I *o = A.mutable_data(); double *y = X.mutable_data();
    { py::gil_scoped_release nogil; T->loop(parts, [&](I b) { for (I r = b * part; r < std::min(k, (b + 1) * part); r++) { I c = q[r]; if (const I i = from[r]; i >= 0) for (L e = p[i]; e < p[i + 1]; e++) if (const I j = to[a[e]]; j >= 0 && x[e] != 0) { o[c] = j; y[c++] = z[i] * x[e] * z[a[e]]; } } }); T.reset(); } return py::make_tuple(X, A, P); });
  m.def("sparse_complete", [](py::array_t<L, py::array::c_style | py::array::forcecast> p, py::array_t<I, py::array::c_style | py::array::forcecast> a, Arr x) { const I n = (I)p.size() - 1; if (n < 0 || p.at(n) != a.size() || a.size() != x.size()) throw std::invalid_argument("arrays of a sparse matrix that do not fit"); for (py::ssize_t k = 0; k < a.size(); k++) if (a.data()[k] < 0 || a.data()[k] >= n) throw std::invalid_argument("row outside of the matrix");
    const size_t room = 2 * a.size() + n; py::array_t<L> P(n + 1); py::array_t<I> A(room); Arr X(room), T(room); double most, apart; complete(n, p.data(), a.data(), x.data(), P.mutable_data(), A.mutable_data(), X.mutable_data(), T.mutable_data(), most, apart); return py::make_tuple(P, A, X, T, most, apart); });
  m.def("sparse_compare", [](py::array_t<L, py::array::c_style | py::array::forcecast> p, py::array_t<I, py::array::c_style | py::array::forcecast> a, Arr x, bool transposed) { const I n = (I)p.size() - 1; if (n < 0 || p.at(n) != a.size() || a.size() != x.size()) throw std::invalid_argument("arrays of a sparse matrix that do not fit"); for (py::ssize_t k = 0; k < a.size(); k++) if (a.data()[k] < 0 || a.data()[k] >= n) throw std::invalid_argument("row outside of the matrix");
    Arr t(transposed ? x.size() : 0); double most, apart; const bool same = compare(n, p.data(), a.data(), x.data(), transposed ? t.mutable_data() : nullptr, most, apart); return py::make_tuple(same, most, apart, t); });
  m.def("residual", [](py::array_t<L, py::array::c_style | py::array::forcecast> p, py::array_t<I, py::array::c_style | py::array::forcecast> a, Arr v, Arr x, Arr b) { const py::ssize_t n = p.size() - 1; if (n < 0 || x.size() != n || b.size() != n || a.size() != v.size() || p.data()[n] != a.size()) throw std::invalid_argument("residual: a square matrix by rows and two vectors are needed");
    for (py::ssize_t k = 0; k < a.size(); k++) if (a.data()[k] < 0 || a.data()[k] >= n) throw std::invalid_argument("residual: a column outside of the matrix"); py::array_t<double> r(n); residual((I)n, p.data(), a.data(), v.data(), x.data(), b.data(), r.mutable_data()); return r; });
  py::class_<Symbolic, std::shared_ptr<Symbolic>>(m, "SparsePattern")
    .def(py::init([threads](py::array_t<L, py::array::c_style | py::array::forcecast> p, py::array_t<I, py::array::c_style | py::array::forcecast> a, I last) { return std::make_shared<Symbolic>(p, a, last, threads()); }))
    .def_readonly("entries", &Symbolic::entries).def_readonly("work", &Symbolic::work).def_property_readonly("fronts", [](const Symbolic &s) { return s.F.size(); }).def_property_readonly("order", [](const Symbolic &s) { return py::array_t<I>(s.n, s.perm.data()); });
  py::class_<Numeric>(m, "SparseFactor")
    .def(py::init([threads](std::shared_ptr<Symbolic> s, Arr a, py::object t, bool pivot) { Arr b; if (!t.is_none()) b = t.cast<Arr>(); if ((size_t)a.size() != s->a.size() || (!t.is_none() && b.size() != a.size())) throw std::invalid_argument("the matrix does not have this pattern");
      const double *x = a.data(), *y = t.is_none() ? nullptr : b.data(); const I n = threads(); py::gil_scoped_release nogil; return std::make_unique<Numeric>(s, x, y, pivot, n); }))
    .def("solve", [threads](const Numeric &f, Arr b, bool trans) { if (b.ndim() != 2 || b.shape(1) != f.S->n) throw std::invalid_argument("size of the right-hand side"); py::array_t<double> x({b.shape(0), b.shape(1)}); std::copy(b.data(), b.data() + b.size(), x.mutable_data());   // rows of b: right-hand sides
      double *p = x.mutable_data(); const I c = (I)b.shape(0), n = threads(); { py::gil_scoped_release nogil; f.solve(p, c, trans, n); } return x; })
    .def("flexibility", [threads](const Numeric &f, py::array_t<I, py::array::c_style | py::array::forcecast> at) { VI a(at.data(), at.data() + at.size()); const size_t m = a.size(); std::vector<char> seen(f.S->n, 0); for (I i : a) { if (i < 0 || i >= f.S->n || seen[i]) throw std::invalid_argument("numbers of unknowns: each once, below the size of the matrix"); seen[i] = 1; }
      py::array_t<double> w({m, m}); double *p = w.mutable_data(); const I n = threads(); { py::gil_scoped_release nogil; f.flexibility(a, p, n); } return w; })
    .def_readonly("negative", &Numeric::negative).def_property_readonly("sign", [](const Numeric &f) { L c = 0; for (double x : f.d) c += x < 0; for (I j = 0; j < (I)f.piv.size(); j++) c += f.piv[j] != j; return c % 2 ? -1 : 1; }).def_readonly("smallest", &Numeric::smallest).def_property_readonly("pivots", [](const Numeric &f) { py::array_t<double> r(f.S->n); for (I j = 0; j < f.S->n; j++) r.mutable_data()[f.S->perm[j]] = f.d[j]; return r; });
}
