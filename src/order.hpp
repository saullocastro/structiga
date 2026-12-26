// Ordering for the sparse factorisation: nested dissection with a multilevel search of the separators, minimum degree in the small parts
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <future>
#include <numeric>
#include <queue>
#include <thread>
#include <vector>

namespace order {
using I = int; using L = int64_t; using VI = std::vector<I>; using VL = std::vector<L>;
struct Graph { I n = 0; VL p; VI a, w, e; };                           // neighbours a[p[i]] ... a[p[i + 1] - 1] of the node i, weights of nodes and edges

#ifndef TUNE
#define TUNE static constexpr
#endif
TUNE I LEAF = 150, COARSE = 80, PATIENCE = 50, TRIALS = 2, PASSES = 4, CYCLES = 2, AGAIN = 2000; TUNE double PART = 0.55;                            // nodes of a part that is not divided; nodes of the coarsest graph
struct Rng { uint64_t s; uint32_t operator()() { s = s * 6364136223846793005ull + 1442695040888963407ull; return uint32_t(s >> 33); } };       // the same numbers on every computer

// Sides of the nodes: 0, 1, or 2 for the separator. A move takes a node out of the separator and its neighbours on the other side into it
struct Cut { std::vector<char> side; L w[3] = {0, 0, 0};
  L most(L all) const { return std::max(L(double(all) * PART), all / 2 + 1); }
  double cost(L all) const { const L big = std::max(w[0], w[1]); return double(w[2]) + (big > most(all) ? 4.0 * double(big - most(all)) : 0.0) + 1e-3 * double(big - std::min(w[0], w[1])); } };

inline void weigh(const Graph &g, Cut &c) { c.w[0] = c.w[1] = c.w[2] = 0; for (I i = 0; i < g.n; i++) c.w[(int)c.side[i]] += g.w[i]; }

// Weights of the edges: how many neighbours both ends have in common. The graph of splines of the degree p joins control points that are p rows apart; only by this number the closest ones are known, which are to be merged first
inline void closeness(Graph &g, int threads) {
  g.e.assign(g.a.size(), 1); const I part = 512, parts = (g.n + part - 1) / part; std::atomic<I> next{0};
  auto work = [&] { std::vector<char> in(g.n, 0); for (I b; (b = next++) < parts;) for (I v = b * part; v < std::min(g.n, (b + 1) * part); v++) {
    for (L k = g.p[v]; k < g.p[v + 1]; k++) in[g.a[k]] = 1;
    for (L k = g.p[v]; k < g.p[v + 1]; k++) { const I *m = g.a.data() + g.p[g.a[k]], *e = g.a.data() + g.p[g.a[k] + 1]; I c = 1; for (; m != e; m++) c += in[*m]; g.e[k] = c; }
    for (L k = g.p[v]; k < g.p[v + 1]; k++) in[g.a[k]] = 0; } };
  std::vector<std::thread> T; for (int i = 1; i < std::min<int>(threads, parts); i++) T.emplace_back(work); work(); for (auto &t : T) t.join(); }

// Fiduccia and Mattheyses for separators of nodes. ex: weights of the neighbours on both sides, for the nodes of the separator; they are changed with each move and not summed again
inline void improve(const Graph &g, Cut &c, int passes, int patience = PATIENCE) {
  const L all = c.w[0] + c.w[1] + c.w[2]; std::vector<char> done(g.n, 0); VL ex[2] = {VL(g.n), VL(g.n)}; VI touched, more; std::vector<char> fresh(g.n, 0); std::vector<std::pair<I, char>> undo;
  auto count = [&](I v) { L s[3] = {0, 0, 0}; for (L k = g.p[v]; k < g.p[v + 1]; k++) s[(int)c.side[g.a[k]]] += g.w[g.a[k]]; ex[0][v] = s[0]; ex[1][v] = s[1]; };
  auto gain = [&](I v, int to) { return g.w[v] - ex[1 - to][v]; };
  struct Q { L gain; I v; char to; bool operator<(const Q &o) const { return gain != o.gain ? gain < o.gain : v != o.v ? v > o.v : to > o.to; } }; std::vector<Q> store;
  for (int pass = 0; pass < passes; pass++) {
    store.clear(); for (I i = 0; i < g.n; i++) if (c.side[i] == 2) { count(i); for (int t = 0; t < 2; t++) store.push_back({gain(i, t), i, (char)t}); } std::priority_queue<Q> q(std::less<Q>(), std::move(store));
    undo.clear(); touched.clear(); double best = c.cost(all); const double first = best; size_t keep = 0; int worse = 0; const L cap = std::max<L>(c.most(all), std::max(c.w[0], c.w[1]));
    while (!q.empty() && worse < patience) {
      const Q t = q.top(); q.pop(); if (c.side[t.v] != 2 || done[t.v]) continue; const int to = t.to, from = 1 - to;
      const L now = gain(t.v, to); if (now != t.gain) { if (now < t.gain) q.push({now, t.v, t.to}); continue; }      // an old entry; a larger gain has been pushed already
      if (c.w[to] + g.w[t.v] > cap) continue;
      done[t.v] = 1; touched.push_back(t.v); undo.push_back({t.v, 2}); c.side[t.v] = t.to; c.w[2] -= g.w[t.v]; c.w[to] += g.w[t.v];
      for (L k = g.p[t.v]; k < g.p[t.v + 1]; k++) { const I u = g.a[k]; if (c.side[u] == 2) ex[to][u] += g.w[t.v]; }      // their gain for the other side falls: seen when they are taken
      for (L k = g.p[t.v]; k < g.p[t.v + 1]; k++) { const I u = g.a[k]; if (c.side[u] != from) continue;
        undo.push_back({u, c.side[u]}); c.w[from] -= g.w[u]; c.w[2] += g.w[u]; c.side[u] = 2; count(u); if (!done[u]) { q.push({gain(u, from), u, (char)from}); if (!fresh[u]) fresh[u] = 1, more.push_back(u); }
        for (L m = g.p[u]; m < g.p[u + 1]; m++) { const I x = g.a[m]; if (c.side[x] == 2 && x != u) { ex[from][x] -= g.w[u]; if (!done[x] && !fresh[x]) fresh[x] = 1, more.push_back(x); } } }
      for (I x : more) { fresh[x] = 0; q.push({gain(x, to), x, t.to}); } more.clear();                                  // nodes left the other side, so these gain
      const double now_cost = c.cost(all); if (now_cost < best - 1e-9) { best = now_cost; keep = undo.size(); worse = 0; } else worse++; }
    while (undo.size() > keep) { auto [v, s] = undo.back(); undo.pop_back(); c.w[(int)c.side[v]] -= g.w[v]; c.w[(int)s] += g.w[v]; c.side[v] = s; }
    for (I v : touched) done[v] = 0;
    if (best > first - 1e-9) break; } }

inline Cut first_cut(const Graph &g, Rng &rng) {                       // the coarsest graph: grow one side from several nodes, keep the best
  const L all = std::accumulate(g.w.begin(), g.w.end(), L(0)); Cut best; double b = 1e300;
  for (int trial = 0; trial < TRIALS; trial++) {
    Cut c; c.side.assign(g.n, 1); VI q; std::vector<char> seen(g.n, 0); I s = rng() % g.n;
    for (int far = 0; far < 2; far++) { q.assign(1, s); std::fill(seen.begin(), seen.end(), 0); seen[s] = 1; for (size_t k = 0; k < q.size(); k++) for (L m = g.p[q[k]]; m < g.p[q[k] + 1]; m++) if (!seen[g.a[m]]) seen[g.a[m]] = 1, q.push_back(g.a[m]); s = q.back(); }     // from the border
    for (I i = 0; i < g.n; i++) if (!seen[i]) q.push_back(i);
    L w = 0; for (I v : q) { if (2 * w >= all) break; c.side[v] = 0; w += g.w[v]; }
    for (I i = 0; i < g.n; i++) if (c.side[i] == 1) for (L m = g.p[i]; m < g.p[i + 1]; m++) if (c.side[g.a[m]] == 0) { c.side[i] = 2; break; }
    weigh(g, c); improve(g, c, 6); if (c.cost(all) < b) { b = c.cost(all); best = c; } }
  return best; }

inline Cut separate(const Graph &g, Rng &rng, int depth = 0, int threads = 1) {
  if (g.n <= COARSE || depth > 40) return first_cut(g, rng);
  VI match(g.n, -1), to(g.n), perm(g.n); std::iota(perm.begin(), perm.end(), 0); for (I i = g.n - 1; i > 0; i--) std::swap(perm[i], perm[rng() % (i + 1)]);
  const L cap = 3 * std::accumulate(g.w.begin(), g.w.end(), L(0)) / (2 * COARSE) + 1; I m = 0;
  for (I v : perm) { if (match[v] >= 0) continue; I b = v; I e = 0; for (L k = g.p[v]; k < g.p[v + 1]; k++) { const I u = g.a[k]; if (match[u] < 0 && g.e[k] > e && g.w[u] + g.w[v] <= cap) e = g.e[k], b = u; } match[v] = b; match[b] = v; }
  VI a, b; for (I v = 0; v < g.n; v++) if (match[v] >= v) { to[v] = to[match[v]] = m++; a.push_back(v); b.push_back(match[v]); }
  if (m > g.n * 19 / 20) return first_cut(g, rng);
  Graph h; h.n = m; h.p.reserve(m + 1); h.p.push_back(0); h.w.resize(m); h.a.reserve(g.a.size() / 2); h.e.reserve(g.a.size() / 2); VL at(m, -1);
  for (I i = 0; i < m; i++) { const L start = (L)h.a.size(); h.w[i] = g.w[a[i]] + (b[i] != a[i] ? g.w[b[i]] : 0);
    for (int s = 0; s < (a[i] == b[i] ? 1 : 2); s++) { const I v = s ? b[i] : a[i]; for (L k = g.p[v]; k < g.p[v + 1]; k++) { const I u = to[g.a[k]]; if (u == i) continue; if (at[u] < start) { at[u] = (L)h.a.size(); h.a.push_back(u); h.e.push_back(g.e[k]); } else h.e[at[u]] += g.e[k]; } }
    h.p.push_back((L)h.a.size()); }
  // the search from the coarse graphs is cheap and depends on chance: the better one of two is taken
  const int cycles = h.n <= AGAIN ? CYCLES : 1; std::vector<Rng> seeds; for (I t = 0; t < cycles; t++) seeds.push_back(Rng{uint64_t(rng()) << 32 | rng()}); std::vector<std::future<Cut>> others;
  if (threads > 1) for (I t = 1; t < cycles; t++) others.push_back(std::async(std::launch::async, [&h, &seeds, depth, t] { return separate(h, seeds[t], depth + 1); }));
  Cut c = separate(h, seeds[0], depth + 1, threads > 1 && cycles == 1 ? threads : 1), f; const L all = std::accumulate(g.w.begin(), g.w.end(), L(0));
  for (I t = 1; t < cycles; t++) { Cut d = threads > 1 ? others[t - 1].get() : separate(h, seeds[t], depth + 1); if (d.cost(all) < c.cost(all)) c = std::move(d); }
  f.side.resize(g.n); for (I v = 0; v < g.n; v++) f.side[v] = c.side[to[v]];
  weigh(g, f); improve(g, f, PASSES); return f; }

// Minimum degree of the nodes `id` with the neighbours outside, which are eliminated later, counted
inline void small_part(const Graph &g, const VI &id, I *out) {
  const I n = (I)id.size(); VI all(id); for (I v : id) all.insert(all.end(), g.a.begin() + g.p[v], g.a.begin() + g.p[v + 1]);
  std::sort(all.begin() + n, all.end()); all.erase(std::unique(all.begin() + n, all.end()), all.end()); std::vector<std::pair<I, I>> place; for (I k = 0; k < (I)all.size(); k++) if (k < n || !std::binary_search(id.begin(), id.end(), all[k])) place.push_back({all[k], (I)place.size()});
  const I m = (I)place.size(), words = (m + 63) / 64; std::vector<uint64_t> B(size_t(n) * words, 0); VI w(m); for (auto &q : place) w[q.second] = g.w[q.first]; std::sort(place.begin(), place.end());
  auto find = [&](I v) { return std::lower_bound(place.begin(), place.end(), std::make_pair(v, I(0)))->second; }; auto set = [&](I i, I j) { B[size_t(i) * words + j / 64] |= uint64_t(1) << (j % 64); };
  for (I i = 0; i < n; i++) { set(i, i); for (L k = g.p[id[i]]; k < g.p[id[i] + 1]; k++) set(i, find(g.a[k])); }
  std::vector<L> deg(n); auto degree = [&](I i) { L s = 0; for (I k = 0; k < words; k++) for (uint64_t x = B[size_t(i) * words + k]; x; x &= x - 1) s += w[64 * k + __builtin_ctzll(x)]; return s; };
  for (I i = 0; i < n; i++) deg[i] = degree(i);
  for (I s = 0; s < n; s++) { I v = -1; for (I i = 0; i < n; i++) if (deg[i] >= 0 && (v < 0 || deg[i] < deg[v])) v = i;
    out[s] = id[v]; deg[v] = -1; uint64_t *b = &B[size_t(v) * words]; b[v / 64] &= ~(uint64_t(1) << (v % 64));
    for (I u = 0; u < n; u++) if (deg[u] >= 0 && (b[u / 64] >> (u % 64) & 1)) { uint64_t *c = &B[size_t(u) * words]; for (I k = 0; k < words; k++) c[k] |= b[k]; c[v / 64] &= ~(uint64_t(1) << (v % 64)); deg[u] = degree(u); } } }

// `id` sorted; h: the graph of these nodes alone; the new order of them goes to out. The parts are independent, so threads change nothing in the result
inline void dissect(const Graph &g, const Graph &h, const VI &id, I *out, int threads, uint64_t seed) {
  const I n = h.n; if (n <= LEAF) return small_part(g, id, out);
  Rng rng{seed}; const Cut c = separate(h, rng, 0, threads); VI part[3], to(n); for (I i = 0; i < n; i++) { to[i] = (I)part[(int)c.side[i]].size(); part[(int)c.side[i]].push_back(i); }
  if (part[0].empty() || part[1].empty()) { if (n <= 1024) return small_part(g, id, out); std::copy(id.begin(), id.end(), out); return; }        // everything is connected with everything
  auto sub = [&](int s, I *o, int t) { Graph q; VI ids; q.n = (I)part[s].size(); q.p.push_back(0); for (I v : part[s]) { ids.push_back(id[v]); q.w.push_back(h.w[v]); for (L k = h.p[v]; k < h.p[v + 1]; k++) if (c.side[h.a[k]] == s) q.a.push_back(to[h.a[k]]), q.e.push_back(h.e[k]); q.p.push_back((L)q.a.size()); }
    dissect(g, q, ids, o, t, seed * 2 + 1 + s); };
  const I n0 = (I)part[0].size(), n1 = (I)part[1].size();
  if (threads > 1) { auto f = std::async(std::launch::async, [&] { sub(0, out, threads / 2); }); sub(1, out + n0, threads - threads / 2); f.get(); } else sub(0, out, 1), sub(1, out + n0, 1);
  I *o = out + n0 + n1; for (I v : part[2]) *o++ = id[v]; }              // a separator is one dense block, its order does not matter
}  // namespace order
