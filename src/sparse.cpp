// Direct solution of sparse equations with a symmetric pattern: A = L D U with unit triangles L and U, U = L' for symmetric matrices.
// Multifrontal: every group of columns (a front) is a dense block, and passes a dense update on to its parent in the elimination tree. Order: nested dissection (order.hpp).
// Threads take subtrees of small fronts, and tiles of the large ones as soon as what they need is there. Each tile takes its updates in the order of the columns, which depends on the pattern only, so the results are equal to the last bit for any number of threads.
// There is no pivoting outside of the last front. The caller has to look at the residual (python/structiga/sparse.py does).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include "dense.hpp"
#include "order.hpp"

namespace py = pybind11;
using order::I; using order::L; using order::VI; using order::VL;

namespace {
using namespace dense;
constexpr I NB = 48, KC = 240, TR = 128, TC = 96, TB = 144;      // columns of a panel; depth; tile; tile of a large front, a multiple of MR and NR
// Large blocks are kept for the next front and the next factorisation: new pages from the system took a fifth of the time with 8 threads. At most the size of the last factors is kept, and nothing when the pattern changes
class Store { std::multimap<size_t, double *> q; std::mutex m; size_t held = 0, cap = 0;
  void trim(size_t to) { while (held > to) { auto i = std::prev(q.end()); held -= i->first; std::free(i->second); q.erase(i); } }
public:
  static constexpr size_t LARGE = 1 << 16; static Store &one() { static Store &s = *new Store; return s; }
  double *get(size_t &n) { n = std::max<size_t>(n, 1); if (n >= LARGE) { std::lock_guard<std::mutex> g(m); auto i = q.lower_bound(n); if (i != q.end() && i->first <= n + n / 2) { double *p = i->second; n = i->first; held -= n; q.erase(i); return p; } }
    double *p = (double *)std::malloc(n * sizeof(double)); if (!p) throw std::bad_alloc(); return p; }
  void put(double *p, size_t n) { if (n >= LARGE) { std::lock_guard<std::mutex> g(m); if (held + n <= cap) { try { q.insert({n, p}); held += n; return; } catch (const std::bad_alloc &) {} } } std::free(p); }
  void limit(size_t n) { std::lock_guard<std::mutex> g(m); trim(cap = n); }
};
struct Free { size_t n = 0; void operator()(double *p) const { Store::one().put(p, n); } }; using Mem = std::unique_ptr<double[], Free>;
inline Mem space(size_t n) { double *p = Store::one().get(n); return Mem(p, Free{n}); }                      // not set to zero
inline Mem zeros(size_t n) { Mem m = space(n); std::memset(m.get(), 0, n * sizeof(double)); return m; }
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

// the same for W groups of four right-hand sides, which lie side by side: x[j] and y[i] are 4 W numbers. The numbers of A are read once for all of them
template <int W> INLINE void down_n(I m, I n, const double *A, L ld, const double *x, double *y) { I j = 0; constexpr int N = 4 * W; auto X = [&](I a, int w) { return *(const V4 *)(x + L(a) * N + 4 * w); };
  for (; j + 4 <= n; j += 4) { const double *a = A + j * ld, *b = a + ld, *c = b + ld, *d = c + ld; V4 x0[W], x1[W], x2[W], x3[W]; for (int w = 0; w < W; w++) { x0[w] = X(j, w); x1[w] = X(j + 1, w); x2[w] = X(j + 2, w); x3[w] = X(j + 3, w); }
    for (I i = 0; i < m; i++) for (int w = 0; w < W; w++) *(V4 *)(y + L(i) * N + 4 * w) -= x0[w] * a[i] + x1[w] * b[i] + x2[w] * c[i] + x3[w] * d[i]; }
  for (; j < n; j++) { const double *a = A + j * ld; for (I i = 0; i < m; i++) for (int w = 0; w < W; w++) *(V4 *)(y + L(i) * N + 4 * w) -= X(j, w) * a[i]; } }
template <int W, int K> INLINE void up_k(I m, const double *A, L ld, const double *y, double *x) { constexpr int N = 4 * W; V4 s[K][W] = {}; for (I i = 0; i < m; i++) for (int k = 0; k < K; k++) for (int w = 0; w < W; w++) s[k][w] += *(const V4 *)(y + L(i) * N + 4 * w) * A[i + k * ld]; for (int k = 0; k < K; k++) for (int w = 0; w < W; w++) *(V4 *)(x + k * N + 4 * w) -= s[k][w]; }
template <int W> INLINE void up_n(I m, I n, const double *A, L ld, const double *y, double *x) { I j = 0; for (; j + 4 <= n; j += 4) up_k<W, 4>(m, A + j * ld, ld, y, x + L(j) * 4 * W); for (; j < n; j++) up_k<W, 1>(m, A + j * ld, ld, y, x + L(j) * 4 * W); }
FAST void down4(I m, I n, const double *A, L ld, const double *x, double *y) { down_n<1>(m, n, A, ld, x, y); }
FAST void down8(I m, I n, const double *A, L ld, const double *x, double *y) { down_n<2>(m, n, A, ld, x, y); }
FAST void up4(I m, I n, const double *A, L ld, const double *y, double *x) { up_n<1>(m, n, A, ld, y, x); }
FAST void up8(I m, I n, const double *A, L ld, const double *y, double *x) { up_n<2>(m, n, A, ld, y, x); }
inline void sink(int w, I m, I n, const double *A, L ld, const double *x, double *y) { if (w == 1) down(m, n, A, ld, x, y); else if (w == 4) down4(m, n, A, ld, x, y); else down8(m, n, A, ld, x, y); }
inline void rise(int w, I m, I n, const double *A, L ld, const double *y, double *x) { if (w == 1) up(m, n, A, ld, y, x); else if (w == 4) up4(m, n, A, ld, y, x); else up8(m, n, A, ld, y, x); }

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

// Tasks that make other tasks. Those with the smallest number are taken first: with the fronts in postorder, memory stays near that of one thread
class Tasks {
  struct One { L key, turn; std::function<void()> f; bool operator<(const One &o) const { return key != o.key ? key > o.key : turn > o.turn; } };
  std::priority_queue<One> q; std::mutex m; std::condition_variable go; L turn = 0; I busy = 0, idle = 0; std::exception_ptr err;
  void work() { std::unique_lock<std::mutex> l(m); for (;;) {
      if (err || (q.empty() && !busy)) { go.notify_all(); return; } if (q.empty()) { idle++; go.wait(l); idle--; continue; }
      auto f = std::move(const_cast<One &>(q.top()).f); q.pop(); busy++; l.unlock(); std::exception_ptr e; try { f(); } catch (...) { e = std::current_exception(); } f = nullptr; l.lock(); busy--; if (e && !err) err = e; } }
public:
  void put(L key, std::function<void()> f) { std::lock_guard<std::mutex> g(m); q.push({key, turn++, std::move(f)}); if (idle) go.notify_one(); }
  void run(I threads) { std::vector<std::thread> T; for (I i = 1; i < threads; i++) T.emplace_back([this] { work(); }); work(); for (auto &t : T) t.join(); if (err) std::rethrow_exception(err); } };

// ---- the pattern ----
struct Front { I first = 0, k = 0, parent = -1; L row = 0; I m = 0; std::vector<I> child; double work = 0; bool top = false; I group = -1; };      // columns first .. first + k - 1; rows below them: rows[row] ... (m - k of them)
struct Symbolic {
  I n; VL p; VI a, perm, inv; std::vector<Front> F; VI rows, rel; bool border; L entries = 0; double work = 0; std::vector<std::vector<I>> groups;    // groups: subtrees of small fronts, each for one thread
  Symbolic(py::array_t<L, py::array::c_style | py::array::forcecast> p_, py::array_t<I, py::array::c_style | py::array::forcecast> a_, I last, I threads, const VI &given) : n((I)p_.size() - 1), p(p_.data(), p_.data() + p_.size()), a(a_.data(), a_.data() + a_.size()), border(last > 0) {
    py::gil_scoped_release nogil; if (n < 1 || last < 0 || last >= n) throw std::invalid_argument("size of the matrix"); if (!given.empty()) { VI seen(n, 0); if ((I)given.size() != n) throw std::invalid_argument("an order of all unknowns is needed"); for (I j : given) if (j < 0 || j >= n || seen[j]++) throw std::invalid_argument("an order of all unknowns is needed"); } Store::one().limit(0); build(last, threads, given); }

  void build(I last, I threads, const VI &given) {
    // columns with the same pattern are one node: the displacements of a control point
    std::vector<uint64_t> h(n, 0); for (I j = 0; j < n; j++) { uint64_t s = 0; for (L k = p[j]; k < p[j + 1]; k++) { uint64_t x = uint64_t(a[k]) + 0x9e3779b97f4a7c15ull; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull; s += x ^ (x >> 27); } h[j] = s; }
    VI node(n, -1), head; std::vector<VI> member; auto same = [&](I i, I j) { return h[i] == h[j] && p[i + 1] - p[i] == p[j + 1] - p[j] && std::equal(a.begin() + p[i], a.begin() + p[i + 1], a.begin() + p[j]); };
    const L dense = std::max<L>(600, L(20 * std::sqrt(double(n)))); VI late;                                       // full rows come last, else they connect everything
    for (I j = 0; j < n - last; j++) if (node[j] < 0) { if (p[j + 1] - p[j] > dense) { late.push_back(j); node[j] = -2; continue; }
      node[j] = (I)head.size(); head.push_back(j); member.push_back({j}); for (L k = p[j]; k < p[j + 1]; k++) { const I i = a[k]; if (i > j && i < n - last && node[i] == -1 && same(i, j)) node[i] = node[j], member.back().push_back(i); } }
    order::Graph g; g.n = (I)head.size(); g.p.push_back(0); VI seen(g.n, -1);
    for (I v = 0; v < g.n; v++) { g.w.push_back((I)member[v].size()); seen[v] = v; for (L k = p[head[v]]; k < p[head[v] + 1]; k++) { const I u = a[k] < n - last ? node[a[k]] : -1; if (u >= 0 && seen[u] != v) seen[u] = v, g.a.push_back(u); } g.p.push_back((L)g.a.size()); }
    VI id(g.n), o(g.n); std::iota(id.begin(), id.end(), 0);
    if (given.empty()) { order::closeness(g, threads); if (g.n) order::dissect(g, g, id, o.data(), threads, 1); } else { VI at(g.n, n); for (I k = 0; k < n; k++) if (const I v = node[given[k]]; v >= 0 && at[v] == n) at[v] = k; o = id; std::sort(o.begin(), o.end(), [&](I x, I y) { return at[x] < at[y]; }); }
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
      f.m = f.k + I(rows.size() - f.row); entries += L(f.k) * f.m; const double m2 = f.m, r2 = f.m - f.k; f.work = (m2 * m2 * m2 - r2 * r2 * r2) / 3; work += f.work; f.top = f.work > 3e7; }
    for (auto &f : F) if (f.top && f.parent >= 0) F[f.parent].top = true;
    // where the rows of a front are in its parent
    rel.resize(rows.size()); for (size_t i = 0; i < F.size(); i++) { Front &f = F[i]; for (I j = 0; j < f.k; j++) pos[f.first + j] = j; for (I j = f.k; j < f.m; j++) pos[rows[f.row + j - f.k]] = j; for (I c : f.child) for (I j = 0; j < F[c].m - F[c].k; j++) rel[F[c].row + j] = pos[rows[F[c].row + j]]; }
    // subtrees for the threads: divided until each has at most 1/64 of the work of the small fronts. The number does not depend on the threads
    std::vector<double> sum(F.size()); double low = 0; for (size_t i = 0; i < F.size(); i++) { sum[i] = F[i].work + 1e3 * F[i].m; for (I c : F[i].child) if (!F[c].top) sum[i] += sum[c]; if (!F[i].top) low += F[i].work; }
    std::vector<I> group(F.size(), -1); for (I i = (I)F.size() - 1; i >= 0; i--) { if (F[i].top) continue; const I q = F[i].parent; if (q >= 0 && !F[q].top && group[q] >= 0) group[i] = group[q]; else if (sum[i] <= std::max(low / 64, 2e6)) { group[i] = (I)groups.size(); groups.emplace_back(); } if (group[i] >= 0) groups[group[i]].push_back(i); }
    for (auto &q : groups) std::reverse(q.begin(), q.end()); for (size_t i = 0; i < F.size(); i++) F[i].group = group[i]; }

  // all fronts, children first (upwards) or parents first: f(front) for the small ones; large(front, tasks, end) makes tasks, of which the last one calls end. `skip`: a front that is left out
  template <class G, class H> void tree(I threads, bool upwards, I skip, G f, H large) const {
    const I nf = (I)F.size(); Tasks T; std::unique_ptr<std::atomic<I>[]> wait(new std::atomic<I>[nf]); auto key = [&](I i) { return L(upwards ? i : nf - i) << 24; };
    std::function<void(I)> ready, done;
    ready = [&](I i) { if (F[i].group >= 0) { const auto &q = groups[F[i].group]; T.put(key(upwards ? q.front() : i), [&, i] { const auto &g = groups[F[i].group]; if (upwards) for (I j : g) { if (j != skip) f(j); } else for (auto j = g.rbegin(); j != g.rend(); ++j) if (*j != skip) f(*j); if (upwards) done(g.back()); }); }
      else if (F[i].top) T.put(key(i), [&, i] { large(i, T, key(i), [&, i] { done(i); }); }); else T.put(key(i), [&, i] { f(i); done(i); }); };
    done = [&](I i) { if (upwards) { const I p = F[i].parent; if (p >= 0 && p != skip && --wait[p] == 0) ready(p); } else for (I c : F[i].child) ready(c); };
    if (upwards) { for (I i = 0; i < nf; i++) wait[i] = (I)F[i].child.size(); for (auto &g : groups) ready(g.back()); for (I i = 0; i < nf; i++) if (F[i].group < 0 && F[i].child.empty() && i != skip) ready(i); }
    else { for (I i = nf - 1; i >= 0; i--) if (F[i].parent < 0 && i != skip) ready(i); if (skip >= 0) { if (F[skip].group >= 0) ready(skip); else done(skip); } }
    T.run(threads); }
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
  std::shared_ptr<const Symbolic> S; bool sym; std::vector<Mem> P, Q; std::vector<double> d; VI piv; bool pivoted = false; L negative = 0; double smallest = 1e300;     // smallest: |pivot| / |entry of the matrix on the diagonal|
  const double *q(I i) const { return sym ? P[i].get() : Q[i].get(); }

  Numeric(std::shared_ptr<const Symbolic> S_, const double *A, const double *At, bool pivot, I threads) : S(S_), sym(!At), P(S->F.size()), Q(sym ? 0 : S->F.size()), d(S->n) {
    Store::one().limit(size_t(S->entries) * (sym ? 1 : 2));
    std::vector<Mem> U(S->F.size()); const I root = (I)S->F.size() - 1, k = S->work < 3e6 ? 1 : threads;
    S->tree(k, true, pivot ? root : -1, [&](I i) { front(i, A, At, U, nullptr, false); }, [&](I i, Tasks &T, L key, std::function<void()> end) { tiles(i, A, At, U, T, key, std::move(end)); });
    if (pivot) { Team T(k); front(root, A, At, U, &T, true); }
    pivoted = pivot; for (I j = 0; j < S->n; j++) if (d[j] < 0) negative++;
    for (I j = 0; j < S->n; j++) { const I c = S->perm[j]; const I *b = S->a.data() + S->p[c], *e = S->a.data() + S->p[c + 1], *x = std::lower_bound(b, e, c); const double o = x < e && *x == c ? std::fabs(A[x - S->a.data()]) : 0; if (o > 0) smallest = std::min(smallest, std::fabs(d[j]) / o); } }

  void front(I i, const double *A, const double *At, std::vector<Mem> &U, Team *T, bool pivot) {
    const Front &f = S->F[i]; const I k = f.k, m = f.m, r = m - k; room(i, U); double *L0 = P[i].get(), *Q0 = sym ? L0 : Q[i].get(), *u = U[i].get();
    const I nb = (m + TB - 1) / TB; auto part = [&](I b) { collect(i, A, At, U, b * TB, std::min(m, (b + 1) * TB)); }; if (T) T->loop(nb, part); else collect(i, A, At, U, 0, m); for (I c : f.child) U[c].reset();
    if (pivot) return lu(L0, Q0, k, f.first, T);
    eliminate(m, k, L0, Q0, m, f.first); if (r) subtract(nullptr, r, r, k, L0 + k, m, d.data() + f.first, Q0 + k, m, u, r, sym); }

  void room(I i, std::vector<Mem> &U) { const Front &f = S->F[i]; const size_t r = f.m - f.k; P[i] = space(size_t(f.m) * f.k); if (!sym) Q[i] = space(size_t(f.m) * f.k); if (r) U[i] = space(r * r); }

  // the columns lo .. hi - 1 of a front: the entries of the matrix, then what the children pass on, one after the other
  void collect(I i, const double *A, const double *At, const std::vector<Mem> &U, I lo, I hi) {
    const Front &f = S->F[i]; const I k = f.k, m = f.m, r = m - k; double *L0 = P[i].get(), *Q0 = sym ? nullptr : Q[i].get(), *u = U[i].get();
    for (I j = lo; j < hi; j++) { const I from = std::max(0, j - MR); if (j < k) for (double *o : {L0, Q0}) { if (o) std::memset(o + from + size_t(j) * m, 0, (m - from) * sizeof(double)); } else { const I z = sym ? std::max(0, from - k) : 0; std::memset(u + z + size_t(j - k) * r, 0, (r - z) * sizeof(double)); } }      // above the diagonal only what the tiles touch
    if (lo < k) { static thread_local VI pos; if ((I)pos.size() < S->n) pos.resize(S->n); for (I j = 0; j < k; j++) pos[f.first + j] = j; for (I j = 0; j < r; j++) pos[S->rows[f.row + j]] = k + j;
      for (I j = lo; j < std::min(k, hi); j++) { const I c = S->perm[f.first + j]; for (L e = S->p[c]; e < S->p[c + 1]; e++) { const I w = S->inv[S->a[e]]; if (w < f.first + j) continue; const size_t at = pos[w] + size_t(j) * m; L0[at] += A[e]; if (!sym) Q0[at] += At[e]; } } }        // At: the entries of the rows
    for (I c : f.child) { const Front &g = S->F[c]; const I n = g.m - g.k; const I *to = S->rel.data() + g.row; const double *v = U[c].get();
      for (I y = I(std::lower_bound(to, to + n, lo) - to); y < n && to[y] < hi; y++) { const double *s = v + size_t(y) * n; const I ty = to[y];
        if (ty < k) { double *o = L0 + size_t(ty) * m; for (I x = y; x < n; x++) o[to[x]] += s[x]; }
        else { double *o = u + size_t(ty - k) * r - k; for (I x = sym ? y : I(std::lower_bound(to, to + n, k) - to); x < n; x++) o[to[x]] += s[x]; }
        if (!sym && ty < k) { double *o = Q0 + size_t(ty) * m; for (I x = y; x < n; x++) o[to[x]] += v[y + size_t(x) * n]; } } } }

  // L D U of the first k columns of a front of m rows, whose first unknown is `first`
  void eliminate(I m, I k, double *L0, double *Q0, L ld, I first) {
    double *D = d.data() + first;
    for (I a = 0; a < k; a += NB) { const I b = std::min(k, a + NB), w = b - a;
      for (I j = a; j < b; j++) { double *lj = L0 + size_t(j) * ld, *qj = Q0 + size_t(j) * ld; const double p = lj[j]; D[j] = p; if (p == 0 || !std::isfinite(p)) throw std::runtime_error("the pivot of the unknown " + std::to_string(S->perm[first + j]) + " is " + (p == 0 ? "zero" : "not finite"));
        const double g = 1 / p; lj[j] = qj[j] = 1; for (I x = j + 1; x < b; x++) { lj[x] *= g; if (!sym) qj[x] *= g; }
        for (I y = j + 1; y < b; y++) { double *o = L0 + size_t(y) * ld, s = qj[y] * p; for (I x = y; x < b; x++) o[x] -= lj[x] * s; if (!sym) { double *z = Q0 + size_t(y) * ld; s = lj[y] * p; for (I x = y + 1; x < b; x++) z[x] -= qj[x] * s; } } }
      for (int z = 0; z < (sym ? 1 : 2); z++) for (I x = b; x < m; x += 256) { double *t = (z ? Q0 : L0) + x + size_t(a) * ld; const I h = std::min(256, m - x); right_solve(h, w, t, ld, (z ? L0 : Q0) + a + size_t(a) * ld, ld); scale(h, w, t, ld, D + a); }
      const double *l = L0 + b + size_t(a) * ld, *q = Q0 + b + size_t(a) * ld;                                      // the columns of this front to the right; for the rows of an unsymmetric one the same with L and U changed
      subtract(nullptr, m - b, k - b, w, l, ld, D + a, q, ld, L0 + b + size_t(b) * ld, ld, true); if (!sym) subtract(nullptr, m - b, k - b, w, q, ld, D + a, l, ld, Q0 + b + size_t(b) * ld, ld, true); } }

  // A large front in tiles (r, c), r >= c, of which the first nk columns are eliminated. A tile takes the updates of the columns 0, 1, 2 ... one after the other, as soon as the two tiles of each are ready; then it is solved with the tile on the
  // diagonal and packed for the updates that need it. Whoever finds a tile that can go on makes a task of it, so the next columns start before the updates of the last one are finished
  struct Tiled { I i, nk, nb; VI cut, step; std::vector<char> ready, busy; std::vector<std::unique_ptr<double[]>> pa[2], pb[2]; I left; std::mutex m; std::atomic<I> columns; std::function<void()> end; };
  void tiles(I i, const double *A, const double *At, std::vector<Mem> &U, Tasks &T, L key, std::function<void()> end) {
    const Front &f = S->F[i]; auto t = std::make_shared<Tiled>(); t->i = i; for (I x = 0; x < f.k; x += TB) t->cut.push_back(x); t->nk = (I)t->cut.size(); for (I x = f.k; x < f.m; x += TB) t->cut.push_back(x); t->nb = (I)t->cut.size(); t->cut.push_back(f.m);
    const size_t n2 = size_t(t->nb) * t->nb; t->step.assign(n2, 0); t->ready.assign(n2, 0); t->busy.assign(n2, 0); for (int z = 0; z < (sym ? 1 : 2); z++) { t->pa[z].resize(n2); t->pb[z].resize(n2); } t->left = t->nb * (t->nb + 1) / 2; t->columns = t->nb; t->end = std::move(end); room(i, U);
    for (I c = 0; c < t->nb; c++) T.put(key, [this, t, A, At, &U, &T, key, c] { collect(t->i, A, At, U, t->cut[c], t->cut[c + 1]); if (--t->columns == 0) { for (I q : S->F[t->i].child) U[q].reset(); advance(t, 0, 0, U, T, key); } }); }
  static bool can(const Tiled &t, I r, I c) { const I s = t.step[r + size_t(c) * t.nb]; auto ok = [&](I x, I y) { return t.ready[x + size_t(y) * t.nb]; }; return s < std::min(c, t.nk) ? ok(r, s) && ok(c, s) : s == c && c < t.nk && (r == c || ok(c, c)); }
  void advance(const std::shared_ptr<Tiled> &t, I r, I c, std::vector<Mem> &U, Tasks &T, L key) {
    const size_t at = r + size_t(c) * t->nb; bool last = false;
    auto look = [&](I x, I y) { char &b = t->busy[x + size_t(y) * t->nb]; if (!b && can(*t, x, y)) { b = 1; T.put(key + y, [this, t, x, y, &U, &T, key] { advance(t, x, y, U, T, key); }); } };
    { std::lock_guard<std::mutex> g(t->m); t->busy[at] = 1; }
    for (int turns = 0;; turns++) { { std::lock_guard<std::mutex> g(t->m); if (!can(*t, r, c)) { t->busy[at] = 0; break; } if (turns == 6) { t->busy[at] = 0; look(r, c); break; } }
      const I s = t->step[at]; const bool own = s == c; work(*t, r, c, s, U);
      std::lock_guard<std::mutex> g(t->m); t->step[at]++; if (own) { t->ready[at] = 1; for (I y = c + 1; y <= r; y++) look(r, y); for (I x = r; x < t->nb; x++) if (x != r || r == c) look(x, r == c ? c : r); } if (own || (c >= t->nk && s + 1 == t->nk)) last = --t->left == 0; }
    if (last) { for (auto *q : {&t->pa[0], &t->pa[1], &t->pb[0], &t->pb[1]}) q->clear(); t->end(); } }
  // one step of a tile: the update by the column s, or its own elimination
  void work(Tiled &t, I r, I c, I s, std::vector<Mem> &U) {
    const Front &f = S->F[t.i]; const I k = f.k, m = f.m, x = t.cut[r], h = t.cut[r + 1] - x, y = t.cut[c], w = t.cut[c + 1] - y; double *L0 = P[t.i].get(), *Q0 = sym ? L0 : Q[t.i].get(), *D = d.data() + f.first; auto id = [&](I a, I b) { return a + size_t(b) * t.nb; };
    if (s < c) { const I e = t.cut[s + 1] - t.cut[s]; const double *ar = t.pa[0][id(r, s)].get(), *bc = t.pb[0][id(c, s)].get();
      if (c < t.nk) { tile(e, ar, bc, L0 + x + size_t(y) * m, m, 0, h, 0, w, r == c, 0); if (!sym) tile(e, t.pa[1][id(r, s)].get(), t.pb[1][id(c, s)].get(), Q0 + x + size_t(y) * m, m, 0, h, 0, w, r == c, 0); }
      else { const size_t n = m - k; double *u = U[t.i].get(); tile(e, ar, bc, u + (x - k) + (y - k) * n, n, 0, h, 0, w, sym && r == c, 0); if (!sym && r != c) tile(e, t.pa[0][id(c, s)].get(), t.pb[0][id(r, s)].get(), u + (y - k) + (x - k) * n, n, 0, w, 0, h, false, 0); }
      return; }
    if (r == c) return eliminate(w, w, L0 + x + size_t(y) * m, Q0 + x + size_t(y) * m, m, f.first + y);
    for (int z = 0; z < (sym ? 1 : 2); z++) { double *o = (z ? Q0 : L0) + x + size_t(y) * m; solve_right(h, w, o, m, (z ? L0 : Q0) + y + size_t(y) * m, m); scale(h, w, o, m, D + y); }
    for (int z = 0; z < (sym ? 1 : 2); z++) { auto &a = t.pa[z][id(r, c)], &b = t.pb[z][id(r, c)]; a.reset(new double[size_t(h + MR - 1) / MR * MR * w]); b.reset(new double[size_t(h + NR - 1) / NR * NR * w]);      // b: of the other triangle, times D
      pack_a(w, h, (z ? Q0 : L0) + x + size_t(y) * m, m, a.get()); pack_b(w, h, (z ? L0 : Q0) + x + size_t(y) * m, m, D + y, b.get()); } }
  static void solve_right(I m, I n, double *A, L ld, const double *Q, L lq) {
    if (n <= 24) return right_solve(m, n, A, ld, Q, lq); static const std::vector<double> one(KC, 1.0); const I a = (n / 2 + NR - 1) / NR * NR;
    solve_right(m, a, A, ld, Q, lq); subtract(nullptr, m, n - a, a, A, ld, one.data(), Q + a, lq, A + a * ld, ld, false); solve_right(m, n - a, A + a * ld, ld, Q + a + a * lq, lq); }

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

  // columns of B, n x c, one after the other in memory; the solutions take their place. Up to eight go through the factors together: the time goes into reading the factors, which is done once for all of them
  void solve(double *B, I nc, bool trans, I threads) const { for (I c = 0; c < nc; c += 8) some(B + size_t(c) * S->n, std::min(8, nc - c), trans, threads); }
  void some(double *B, I nc, bool trans, I threads) const {
    const I n = S->n, last = (I)S->F.size() - 1, W = nc == 1 ? 1 : nc <= 4 ? 4 : 8, SOLVE = 8, ROWS = 512; const I team = S->entries * W < 400000 ? 1 : threads; std::vector<double> X_(size_t(n) * W, 0.0); double *X = X_.data();
    for (I j = 0; j < n; j++) for (I c = 0; c < nc; c++) X[size_t(j) * W + c] = B[S->perm[j] + size_t(c) * n];
    std::vector<Mem> U(S->F.size()); auto lower = [&](I i) { return trans ? q(i) : P[i].get(); }; auto upper = [&](I i) { return trans ? P[i].get() : q(i); };
    auto first = [&](I i) { const Front &f = S->F[i]; const I k = f.k, m = f.m, r = m - k; const double *A = lower(i); double *x = X + size_t(f.first) * W; if (r) U[i] = zeros(size_t(r) * W);
      for (I ch : f.child) { const Front &g = S->F[ch]; const I h = g.m - g.k; const I *to = S->rel.data() + g.row; const double *v = U[ch].get(); double *u = U[i].get(); for (I j = 0; j < h; j++) { double *o = to[j] < k ? x + size_t(to[j]) * W : u + size_t(to[j] - k) * W; for (I c = 0; c < W; c++) o[c] += v[size_t(j) * W + c]; } U[ch].reset(); }
      if (pivoted && i == last) { std::vector<double> y(k); for (I c = 0; c < nc; c++) { for (I j = 0; j < k; j++) y[j] = x[size_t(j) * W + c]; root(y.data(), k, trans); for (I j = 0; j < k; j++) x[size_t(j) * W + c] = y[j]; } return; }
      for (I a = 0; a < k; a += SOLVE) { const I b = std::min(k, a + SOLVE); for (I j = a; j < b; j++) sink(W, b - j - 1, 1, A + j + 1 + size_t(j) * m, m, x + size_t(j) * W, x + size_t(j + 1) * W); sink(W, k - b, b - a, A + b + size_t(a) * m, m, x + size_t(a) * W, x + size_t(b) * W); } };
    auto rest = [&](I i, I y) { const Front &f = S->F[i]; sink(W, std::min(ROWS, f.m - f.k - y), f.k, lower(i) + f.k + y, f.m, X + size_t(f.first) * W, U[i].get() + size_t(y) * W); };
    S->tree(team, true, -1, [&](I i) { first(i); for (I y = 0; y < S->F[i].m - S->F[i].k; y += ROWS) rest(i, y); },
      [&](I i, Tasks &T, L key, std::function<void()> end) { first(i); const I parts = (S->F[i].m - S->F[i].k + ROWS - 1) / ROWS; if (!parts) return end(); auto left = std::make_shared<std::atomic<I>>(parts); for (I z = 0; z < parts; z++) T.put(key, [&, i, z, left, end] { rest(i, z * ROWS); if (--*left == 0) end(); }); });
    // upwards the rows of U: first the unknowns that the parents have found, then the triangle
    const I COLS = 64; std::vector<Mem> G(S->F.size());
    auto take = [&](I i, double *g) { const Front &f = S->F[i]; const I k = f.k, r = f.m - k; double *x = X + size_t(f.first) * W; const I *row = S->rows.data() + f.row; for (I j = 0; j < k; j++) for (I c = 0; c < W; c++) x[size_t(j) * W + c] /= d[f.first + j]; for (I j = 0; j < r; j++) for (I c = 0; c < W; c++) g[size_t(j) * W + c] = X[size_t(row[j]) * W + c]; };
    auto part = [&](I i, I y, const double *g) { const Front &f = S->F[i]; rise(W, f.m - f.k, std::min(COLS, f.k - y), upper(i) + f.k + size_t(y) * f.m, f.m, g, X + size_t(f.first + y) * W); };
    auto close = [&](I i) { const Front &f = S->F[i]; const I k = f.k, m = f.m; const double *A = upper(i); double *x = X + size_t(f.first) * W; for (I a = (k - 1) / SOLVE * SOLVE; a >= 0; a -= SOLVE) { const I b = std::min(k, a + SOLVE); rise(W, k - b, b - a, A + b + size_t(a) * m, m, x + size_t(b) * W, x + size_t(a) * W); for (I j = b - 1; j >= a; j--) rise(W, b - j - 1, 1, A + j + 1 + size_t(j) * m, m, x + size_t(j + 1) * W, x + size_t(j) * W); } };
    S->tree(team, false, pivoted ? last : -1, [&](I i) { static thread_local Buf w; const Front &f = S->F[i]; double *g = w.get(size_t(f.m - f.k) * W + 1); take(i, g); if (f.m > f.k) for (I y = 0; y < f.k; y += COLS) part(i, y, g); close(i); },
      [&](I i, Tasks &T, L key, std::function<void()> end) { const Front &f = S->F[i]; G[i] = zeros(size_t(f.m - f.k) * W); take(i, G[i].get()); const I parts = (f.k + COLS - 1) / COLS; auto left = std::make_shared<std::atomic<I>>(parts); for (I z = 0; z < parts; z++) T.put(key, [&, i, z, left, end] { part(i, z * COLS, G[i].get()); if (--*left == 0) { close(i); G[i].reset(); end(); } }); });
    for (I j = 0; j < n; j++) for (I c = 0; c < nc; c++) B[S->perm[j] + size_t(c) * n] = X[size_t(j) * W + c]; }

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
// A V by rows for several vectors, which lie side by side in the rows of V
FAST void times(I lo, I hi, const L *p, const I *a, const double *x, I c, const double *V, double *R) {
  for (I i = lo; i < hi; i++) { double *r = R + size_t(i) * c; I w = 0; for (; w + 4 <= c; w += 4) { V4 s = {}; for (L k = p[i]; k < p[i + 1]; k++) s += *(const V4 *)(V + size_t(a[k]) * c + w) * x[k]; *(V4 *)(r + w) = s; } for (; w < c; w++) { double s = 0; for (L k = p[i]; k < p[i + 1]; k++) s += V[size_t(a[k]) * c + w] * x[k]; r[w] = s; } } }
// b - A x by rows, summed in twice the precision: products and sums with their rounding errors (Ogita, Rump and Oishi). A product that is fused with a sum would spoil the errors
AS_WRITTEN void residual(I lo, I hi, const L *p, const I *a, const double *v, const double *x, const double *b, double *r) {
#ifdef __clang__
#pragma clang fp contract(off)
#endif
  for (I i = lo; i < hi; i++) { double s = b[i], e = 0; for (L k = p[i]; k < p[i + 1]; k++) { const double y = -v[k], z = x[a[k]], q = y * z, cy = 134217729.0 * y, yh = cy - (cy - y), yl = y - yh, cz = 134217729.0 * z, zh = cz - (cz - z), zl = z - zh, t = s + q, u = t - s; e += ((yh * zh - q) + yh * zl + yl * zh) + yl * zl + ((s - (t - u)) + (q - u)); s = t; } r[i] = s + e; } }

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
  // Z' K Z in rows for any Z: row r of Z' K first, then times Z. Zeros are left out here too
  m.def("sparse_triple", [threads](py::array_t<L, py::array::c_style | py::array::forcecast> zp, py::array_t<I, py::array::c_style | py::array::forcecast> za, Arr zx, py::array_t<L, py::array::c_style | py::array::forcecast> kp, py::array_t<I, py::array::c_style | py::array::forcecast> ka, Arr kx, I m) {
    const I n = (I)kp.size() - 1; if (n < 0 || zp.size() != kp.size() || zp.at(n) != za.size() || za.size() != zx.size() || kp.at(n) != ka.size() || ka.size() != kx.size() || m < 0) throw std::invalid_argument("arrays of a sparse matrix that do not fit");
    const L *p = zp.data(), *q = kp.data(); const I *a = za.data(), *b = ka.data(); const double *x = zx.data(), *y = kx.data(); for (L e = 0; e < p[n]; e++) if (a[e] < 0 || a[e] >= m) throw std::invalid_argument("column outside of the matrix"); for (L e = 0; e < q[n]; e++) if (b[e] < 0 || b[e] >= n) throw std::invalid_argument("column outside of the matrix");
    const I part = 256, parts = (m + part - 1) / part, size = q[n] < 100000 ? 1 : threads(); std::vector<VI> C(parts); std::vector<std::vector<double>> X(parts); VI count(m, 0);
    { py::gil_scoped_release nogil; VL t(m + 1, 0); for (L e = 0; e < p[n]; e++) t[a[e] + 1]++; for (I r = 0; r < m; r++) t[r + 1] += t[r]; VI ti(p[n]); std::vector<double> tx(p[n]); { VL at(t.begin(), t.end() - 1); for (I i = 0; i < n; i++) for (L e = p[i]; e < p[i + 1]; e++) { const L o = at[a[e]]++; ti[o] = i; tx[o] = x[e]; } }
      struct Row { std::vector<double> v; std::vector<char> on; VI list; void size(I k) { v.assign(k, 0.0); on.assign(k, 0); } void add(I j, double z) { if (!on[j]) { on[j] = 1; list.push_back(j); } v[j] += z; } }; std::atomic<I> next{0};
      Team(size).loop(size, [&](I) { Row A, B; A.size(n); B.size(m); for (I c; (c = next++) < parts;) for (I r = c * part; r < std::min(m, (c + 1) * part); r++) {
          for (L e = t[r]; e < t[r + 1]; e++) for (L k = q[ti[e]]; k < q[ti[e] + 1]; k++) A.add(b[k], tx[e] * y[k]);
          for (I j : A.list) { const double w = A.v[j]; A.v[j] = 0; A.on[j] = 0; for (L e = p[j]; e < p[j + 1]; e++) B.add(a[e], w * x[e]); } A.list.clear();
          std::sort(B.list.begin(), B.list.end()); for (I j : B.list) { if (B.v[j] != 0) { C[c].push_back(j); X[c].push_back(B.v[j]); count[r]++; } B.v[j] = 0; B.on[j] = 0; } B.list.clear(); } }); }
    py::array_t<L> P(m + 1); L *o = P.mutable_data(); o[0] = 0; for (I r = 0; r < m; r++) o[r + 1] = o[r] + count[r]; py::array_t<I> R(o[m]); Arr V(o[m]); I *ri = R.mutable_data(); double *v = V.mutable_data();
    { py::gil_scoped_release nogil; Team(size).loop(parts, [&](I c) { std::copy(C[c].begin(), C[c].end(), ri + o[c * part]); std::copy(X[c].begin(), X[c].end(), v + o[c * part]); }); } return py::make_tuple(V, R, P); });
  m.def("sparse_complete", [](py::array_t<L, py::array::c_style | py::array::forcecast> p, py::array_t<I, py::array::c_style | py::array::forcecast> a, Arr x) { const I n = (I)p.size() - 1; if (n < 0 || p.at(n) != a.size() || a.size() != x.size()) throw std::invalid_argument("arrays of a sparse matrix that do not fit"); for (py::ssize_t k = 0; k < a.size(); k++) if (a.data()[k] < 0 || a.data()[k] >= n) throw std::invalid_argument("row outside of the matrix");
    const size_t room = 2 * a.size() + n; py::array_t<L> P(n + 1); py::array_t<I> A(room); Arr X(room), T(room); double most, apart; complete(n, p.data(), a.data(), x.data(), P.mutable_data(), A.mutable_data(), X.mutable_data(), T.mutable_data(), most, apart); return py::make_tuple(P, A, X, T, most, apart); });
  m.def("sparse_compare", [](py::array_t<L, py::array::c_style | py::array::forcecast> p, py::array_t<I, py::array::c_style | py::array::forcecast> a, Arr x, bool transposed) { const I n = (I)p.size() - 1; if (n < 0 || p.at(n) != a.size() || a.size() != x.size()) throw std::invalid_argument("arrays of a sparse matrix that do not fit"); for (py::ssize_t k = 0; k < a.size(); k++) if (a.data()[k] < 0 || a.data()[k] >= n) throw std::invalid_argument("row outside of the matrix");
    Arr t(transposed ? x.size() : 0); double most, apart; const bool same = compare(n, p.data(), a.data(), x.data(), transposed ? t.mutable_data() : nullptr, most, apart); return py::make_tuple(same, most, apart, t); });
  m.def("sparse_times", [threads](py::array_t<L, py::array::c_style | py::array::forcecast> p, py::array_t<I, py::array::c_style | py::array::forcecast> a, Arr x, Arr V) { const I n = (I)p.size() - 1; if (n < 0 || V.ndim() != 2 || V.shape(0) != n || a.size() != x.size() || p.data()[n] != a.size()) throw std::invalid_argument("sparse_times: a square matrix by rows and vectors in columns are needed");
    for (py::ssize_t k = 0; k < a.size(); k++) if (a.data()[k] < 0 || a.data()[k] >= n) throw std::invalid_argument("sparse_times: a column outside of the matrix"); const I c = (I)V.shape(1), part = 1024, size = threads(); Arr R({(py::ssize_t)n, (py::ssize_t)c}); const L *q = p.data(); const I *b = a.data(); const double *y = x.data(), *v = V.data(); double *r = R.mutable_data();
    { py::gil_scoped_release nogil; Team T(q[n] * c < 200000 ? 1 : size); T.loop((n + part - 1) / part, [&](I k) { times(k * part, std::min(n, (k + 1) * part), q, b, y, c, v, r); }); } return R; });
  // Q' W, or W - Q c, for the first k columns of Q; Q, W and c by rows. Pieces of 512 rows, whose shares are added in their order
  m.def("project", [threads](const py::array_t<double, py::array::c_style> &Q, I k, Arr W, py::object c_) { const bool dot = c_.is_none(); if (Q.ndim() != 2 || W.ndim() != 2 || Q.shape(0) != W.shape(0) || k < 0 || k > Q.shape(1)) throw std::invalid_argument("project: the sizes do not fit"); Arr c; if (!dot) { c = c_.cast<Arr>(); if (c.ndim() != 2 || c.shape(0) != k || c.shape(1) != W.shape(1)) throw std::invalid_argument("project: the sizes do not fit"); }
    const I n = (I)W.shape(0), p = (I)W.shape(1), ld = (I)Q.shape(1), part = 512, parts = (n + part - 1) / part, P = (p + 7) / 8 * 8, size = L(n) * k * p < 1000000 ? 1 : threads(); Arr R({(py::ssize_t)(dot ? k : n), (py::ssize_t)p}); double *r = R.mutable_data(); const double *q = Q.data(), *w = W.data(), *e = dot ? nullptr : c.data();
    { py::gil_scoped_release nogil; const size_t K = size_t(k) * P; std::vector<double> S(dot ? K * parts : K, 0.0); if (!dot) for (I a = 0; a < k; a++) for (I g = 0; g < p; g += 8) for (I x = g; x < std::min(p, g + 8); x++) S[size_t(g) * k + size_t(a) * 8 + x - g] = e[size_t(a) * p + x];
      Team(size).loop(parts, [&](I b) { static thread_local Buf t; double *y = t.get(part * 8); const I lo = b * part, m = std::min(n - lo, part); for (I g = 0; g < p; g += 8) { const I h = std::min(8, p - g); for (I i = 0; i < m; i++) for (I x = 0; x < 8; x++) y[8 * i + x] = x < h ? w[size_t(lo + i) * p + g + x] : 0;
          if (dot) down8(k, m, q + size_t(lo) * ld, ld, y, S.data() + K * b + size_t(g) * k); else { up8(k, m, q + size_t(lo) * ld, ld, S.data() + size_t(g) * k, y); for (I i = 0; i < m; i++) for (I x = 0; x < h; x++) r[size_t(lo + i) * p + g + x] = y[8 * i + x]; } } });
      if (dot) { std::fill(r, r + size_t(k) * p, 0.0); for (I b = 0; b < parts; b++) for (I g = 0; g < p; g += 8) for (I a = 0; a < k; a++) for (I x = g; x < std::min(p, g + 8); x++) r[size_t(a) * p + x] -= S[K * b + size_t(g) * k + size_t(a) * 8 + x - g]; } } return R; }, py::arg("Q").noconvert(), py::arg("k"), py::arg("W"), py::arg("c") = py::none());
  // E d for three matrices E whose entries are those of a symmetric matrix by rows, up or down at random: signs from a hash of the place, the same for an entry and its mirror
  m.def("random_signs", [](py::array_t<L, py::array::c_style | py::array::forcecast> p, py::array_t<I, py::array::c_style | py::array::forcecast> a, Arr x, Arr d) { const I n = (I)p.size() - 1; if (n < 0 || d.size() != n || a.size() != x.size() || p.at(n) != a.size()) throw std::invalid_argument("random_signs: a square matrix by rows and a vector are needed");
    const L *q = p.data(); const I *b = a.data(); const double *y = x.data(), *v = d.data(); for (L k = 0; k < q[n]; k++) if (b[k] < 0 || b[k] >= n) throw std::invalid_argument("random_signs: a column outside of the matrix"); Arr R({(py::ssize_t)n, (py::ssize_t)3}); double *r = R.mutable_data(); std::fill(r, r + 3 * size_t(n), 0.0); py::gil_scoped_release nogil;
    for (I i = 0; i < n; i++) for (L k = q[i]; k < q[i + 1]; k++) { const I j = b[k]; if (j < i) continue; uint64_t h = uint64_t(k) + 0x9e3779b97f4a7c15ull; h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull; h = (h ^ (h >> 27)) * 0x94d049bb133111ebull; h ^= h >> 31;
        for (int c = 0; c < 3; c++) { const double z = h >> c & 1 ? y[k] : -y[k]; r[3 * size_t(i) + c] += z * v[j]; if (i != j) r[3 * size_t(j) + c] += z * v[i]; } } return R; });
  m.def("residual", [threads](py::array_t<L, py::array::c_style | py::array::forcecast> p, py::array_t<I, py::array::c_style | py::array::forcecast> a, Arr v, Arr x, Arr b) { const py::ssize_t n = p.size() - 1; if (n < 0 || x.size() != n || b.size() != n || a.size() != v.size() || p.data()[n] != a.size()) throw std::invalid_argument("residual: a square matrix by rows and two vectors are needed");
    for (py::ssize_t k = 0; k < a.size(); k++) if (a.data()[k] < 0 || a.data()[k] >= n) throw std::invalid_argument("residual: a column outside of the matrix"); py::array_t<double> r(n); const L *q = p.data(); const I *c = a.data(), size = threads(); const double *y = v.data(), *z = x.data(), *w = b.data(); double *o = r.mutable_data();
    { py::gil_scoped_release nogil; Team T(q[n] < 200000 ? 1 : size); T.loop(I(n + 1023) / 1024, [&](I k) { residual(k * 1024, std::min((I)n, (k + 1) * 1024), q, c, y, z, w, o); }); } return r; });
  py::class_<Symbolic, std::shared_ptr<Symbolic>>(m, "SparsePattern")
    .def(py::init([threads](py::array_t<L, py::array::c_style | py::array::forcecast> p, py::array_t<I, py::array::c_style | py::array::forcecast> a, I last, const VI &order) { return std::make_shared<Symbolic>(p, a, last, threads(), order); }), py::arg("p"), py::arg("a"), py::arg("last"), py::arg("order") = VI())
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
