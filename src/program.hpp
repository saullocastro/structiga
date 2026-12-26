// Lists of operations made once from a function of the kernel and then followed for four points at a time.
//
// The function is written for any numbers. With symbols (Sym) it leaves its operations in a graph in which equal ones are the same, constants are folded and what multiplies zero is gone; its derivatives, made by the tape of flux.hpp with
// symbols as numbers, are more operations of the same graph. What the results do not need is left out. The order depends on the graph alone, so the results do not depend on the threads or on the points seen before.
// Recording the numbers of each point instead took more than half of the time of a joint.
#pragma once
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include "dense.hpp"
#include "num.hpp"

namespace iga {
struct Program {
  enum Op { CON, INP, ADD, SUB, MUL, NEG, INV, ROOT, MAD, NMA, MSB, OPS };      // MAD: a b + c, NMA: c - a b, MSB: a b - c
  struct Ins { int to, a, b, c; }; struct Run { int op, from, end; };
  std::vector<Ins> ins; std::vector<Run> run; std::vector<std::pair<int, double>> con; std::vector<std::pair<int, int>> in; std::vector<int> out, more; int room = 0;      // in: place and number of an input; out: places of the results, -1: zero; more: for the use of the caller
};

struct Graph {
  struct Node { int op, a, b; double k; }; std::vector<Node> node;
  struct Hash { size_t operator()(const std::pair<uint64_t, uint64_t> &x) const { return (x.first * 0x9E3779B97F4A7C15ull ^ x.second) * 0xC2B2AE3D27D4EB4Full >> 7; } }; std::unordered_map<std::pair<uint64_t, uint64_t>, int, Hash> known;
  static Graph *&now() { static thread_local Graph *g = nullptr; return g; }
  int find(int op, int a, int b, double k = 0) { uint64_t u; std::memcpy(&u, &k, 8); const std::pair<uint64_t, uint64_t> key(uint64_t(op) << 32 | uint32_t(a), op == Program::CON ? u : uint32_t(b)); const auto r = known.emplace(key, (int)node.size()); if (r.second) node.push_back({op, a, b, k}); return r.first->second; }
  Graph() { node.reserve(1 << 14); constant(0.0); constant(1.0); }      // numbers 0 and 1
  int constant(double k) { return find(Program::CON, 0, 0, k == 0 ? 0.0 : k); }
  int input(int i) { return find(Program::INP, i, 0); }
  bool is(int a, int op) const { return node[a].op == op; }
  int neg(int a) { return is(a, Program::CON) ? constant(-node[a].k) : is(a, Program::NEG) ? node[a].a : is(a, Program::SUB) ? find(Program::SUB, node[a].b, node[a].a) : find(Program::NEG, a, 0); }
  int add(int a, int b) { if (a == 0) return b; if (b == 0) return a; if (is(a, Program::CON) && is(b, Program::CON)) return constant(node[a].k + node[b].k); if (is(b, Program::NEG)) return sub(a, node[b].a); if (is(a, Program::NEG)) return sub(b, node[a].a); return find(Program::ADD, std::min(a, b), std::max(a, b)); }
  int sub(int a, int b) { if (b == 0) return a; if (a == 0) return neg(b); if (a == b) return 0; if (is(a, Program::CON) && is(b, Program::CON)) return constant(node[a].k - node[b].k); if (is(b, Program::NEG)) return add(a, node[b].a); return find(Program::SUB, a, b); }
  int mul(int a, int b) { if (a > b) std::swap(a, b); if (a == 0) return 0; if (is(b, Program::CON)) std::swap(a, b);      // a: the constant, if there is one
    if (is(a, Program::CON)) { const double k = node[a].k; if (is(b, Program::CON)) return constant(k * node[b].k); if (k == 1) return b; if (k == -1) return neg(b); if (is(b, Program::MUL) && is(node[b].a, Program::CON)) return mul(constant(k * node[node[b].a].k), node[b].b); }
    if (is(a, Program::NEG)) return neg(mul(node[a].a, b)); if (is(b, Program::NEG)) return neg(mul(a, node[b].a));
    return is(a, Program::CON) ? find(Program::MUL, a, b) : find(Program::MUL, std::min(a, b), std::max(a, b)); }
  int inv(int a) { return is(a, Program::CON) ? constant(1 / node[a].k) : find(Program::INV, a, 0); }
  int root(int a) { return is(a, Program::CON) ? constant(std::sqrt(node[a].k)) : find(Program::ROOT, a, 0); }

  Program make(const std::vector<int> &result) const {
    Program P; const int n = (int)node.size(); std::vector<int> uses(n, 0); std::vector<Program::Ins> I(n); std::vector<int> op(n); std::vector<char> keep(n, 0), live(n, 0); const auto binary = [](int o) { return o >= Program::ADD && o <= Program::MUL; };
    for (int r : result) if (r) live[r] = keep[r] = 1;
    for (int k = n - 1; k >= 0; k--) if (live[k]) { const Node &x = node[k]; if (x.op < Program::ADD) continue; live[x.a] = 1; uses[x.a]++; if (binary(x.op)) { live[x.b] = 1; uses[x.b]++; } }
    // a product that only one sum needs becomes a part of it
    for (int k = 0; k < n; k++) { const Node &x = node[k]; op[k] = x.op; I[k] = {k, x.op < Program::ADD ? -1 : x.a, binary(x.op) ? x.b : -1, -1}; }
    for (int k = n - 1; k >= 0; k--) if (live[k] && (op[k] == Program::ADD || op[k] == Program::SUB)) { const int a = node[k].a, b = node[k].b; auto one = [&](int p) { return op[p] == Program::MUL && uses[p] == 1 && !keep[p]; };
        if (one(b)) { op[k] = op[k] == Program::ADD ? Program::MAD : Program::NMA; I[k] = {k, node[b].a, node[b].b, a}; live[b] = 0; } else if (one(a)) { op[k] = op[k] == Program::ADD ? Program::MAD : Program::MSB; I[k] = {k, node[a].a, node[a].b, b}; live[a] = 0; } }
    // operations of one kind that are ready follow each other: fewer changes of the loop
    std::fill(uses.begin(), uses.end(), 0); std::vector<int> wait(n, 0), place(n, -1); std::vector<std::vector<int>> next(n); std::vector<int> ready[Program::OPS]; auto args = [&](int k, auto f) { for (int a : {I[k].a, I[k].b, I[k].c}) if (a >= 0) f(a); };
    for (int k = 0; k < n; k++) if (live[k]) { args(k, [&](int a) { uses[a]++; if (op[a] >= Program::ADD) { wait[k]++; next[a].push_back(k); } }); if (op[k] == Program::CON) { place[k] = P.room++; P.con.push_back({place[k], node[k].k}); keep[k] = 1; } }
    for (int k = 0; k < n; k++) if (live[k]) { if (op[k] == Program::INP) { place[k] = P.room++; P.in.push_back({place[k], node[k].a}); } else if (op[k] >= Program::ADD && !wait[k]) ready[op[k]].push_back(k); }
    std::vector<int> free;
    for (;;) { int o = 0; for (int q = 0; q < Program::OPS; q++) if (ready[q].size() > ready[o].size()) o = q; if (ready[o].empty()) break; std::vector<int> list; list.swap(ready[o]); P.run.push_back({o, (int)P.ins.size(), (int)(P.ins.size() + list.size())});
      for (int k : list) { Program::Ins x = I[k]; if (x.a >= 0) x.a = place[x.a]; if (x.b >= 0) x.b = place[x.b]; if (x.c >= 0) x.c = place[x.c]; args(k, [&](int a) { if (--uses[a] == 0 && !keep[a]) free.push_back(place[a]); });
        if (free.empty()) place[k] = P.room++; else { place[k] = free.back(); free.pop_back(); } x.to = place[k]; P.ins.push_back(x); for (int q : next[k]) if (--wait[q] == 0) ready[op[q]].push_back(q); } }
    for (int r : result) P.out.push_back(r ? place[r] : -1); return P; }
};

struct Sym { int i; Sym(double a = 0) : i(a == 0 ? 0 : Graph::now()->constant(a)) {} static Sym of(int i) { Sym s; s.i = i; return s; } Sym &operator+=(const Sym &b) { i = Graph::now()->add(i, b.i); return *this; } Sym &operator-=(const Sym &b) { i = Graph::now()->sub(i, b.i); return *this; } };
inline Sym operator+(Sym a, const Sym &b) { return a += b; }
inline Sym operator-(Sym a, const Sym &b) { return a -= b; }
inline Sym operator-(const Sym &a) { return Sym::of(Graph::now()->neg(a.i)); }
inline Sym operator*(const Sym &a, const Sym &b) { return Sym::of(Graph::now()->mul(a.i, b.i)); }
inline Sym operator*(const Sym &a, double b) { return a * Sym(b); }
inline Sym operator/(const Sym &a, const Sym &b) { return a * Sym::of(Graph::now()->inv(b.i)); }
inline bool operator!=(const Sym &a, double) { return a.i != 0; }      // against zero only: numbers that are always zero are left out of the graph
// constants of a joint times numbers that carry derivatives
template <class T> inline D<T> operator*(const D<T> &a, const Sym &b) { return {a.v * b, a.e * b}; }
inline Sym inv(const Sym &a) { return Sym::of(Graph::now()->inv(a.i)); }
inline Sym sqrt(const Sym &a) { return Sym::of(Graph::now()->root(a.i)); }

// The programs made so far. key: all that the operations depend on; build(graph): the numbers of the results
template <class F> std::shared_ptr<const Program> program(const std::string &key, F build) {
  static std::mutex lock; static std::map<std::string, std::shared_ptr<const Program>> all; std::lock_guard<std::mutex> hold(lock); const auto at = all.find(key); if (at != all.end()) return at->second;
  struct Use { Graph g; Use() { Graph::now() = &g; } ~Use() { Graph::now() = nullptr; } } use; std::vector<int> more; const std::vector<int> out = build(more); auto P = std::make_shared<Program>(use.g.make(out)); P->more = more; if (all.size() >= 256) all.clear(); all[key] = P; return P; }
template <class T> struct Lift { static T of(const Sym &a) { return T(a); } }; template <class T> struct Lift<D<D<T>>> { static D<D<T>> of(const Sym &a) { return D<D<T>>(Lift<D<T>>::of(a)); } };
// Products and sums are rounded one by one, also where the processor could do both at once. The list joins only some products with their sums, so equal terms of two states would else differ by rounding, and the force without displacements would not be zero
#if defined(__GNUC__) && !defined(__clang__)
#define AS_WRITTEN __attribute__((optimize("fp-contract=off")))
#else
#define AS_WRITTEN
#endif
FAST AS_WRITTEN static void follow(const Program::Run *r, const Program::Run *end, const Program::Ins *I, double *v) {
#ifdef __clang__
#pragma clang fp contract(off)      // has to be the first thing in the function
#endif
  typedef double V4 __attribute__((vector_size(32), may_alias)); V4 *const u = (V4 *)v;
  for (; r < end; r++) { const Program::Ins *i = I + r->from, *e = I + r->end; switch (r->op) {
      case Program::ADD: for (; i < e; i++) u[i->to] = u[i->a] + u[i->b]; break; case Program::SUB: for (; i < e; i++) u[i->to] = u[i->a] - u[i->b]; break; case Program::MUL: for (; i < e; i++) u[i->to] = u[i->a] * u[i->b]; break;
      case Program::NEG: for (; i < e; i++) u[i->to] = -u[i->a]; break; case Program::INV: for (; i < e; i++) u[i->to] = 1.0 / u[i->a]; break; case Program::ROOT: for (; i < e; i++) for (int l = 0; l < 4; l++) v[4 * size_t(i->to) + l] = std::sqrt(v[4 * size_t(i->a) + l]); break;
      case Program::MAD: for (; i < e; i++) u[i->to] = u[i->a] * u[i->b] + u[i->c]; break; case Program::NMA: for (; i < e; i++) u[i->to] = u[i->c] - u[i->a] * u[i->b]; break; case Program::MSB: for (; i < e; i++) u[i->to] = u[i->a] * u[i->b] - u[i->c]; break; } } }
// the numbers of the program at four points with the inputs b[0] to b[3], four side by side; those of the results are at P.out
inline const double *follow(const Program &P, const double *const *b) { static thread_local std::vector<double> value; if (value.size() < 4 * size_t(P.room) + 4) value.resize(4 * size_t(P.room) + 4); double *v = value.data(); while (reinterpret_cast<uintptr_t>(v) % 32) v++;
  for (auto &c : P.con) for (int l = 0; l < 4; l++) v[4 * size_t(c.first) + l] = c.second; for (auto &i : P.in) for (int l = 0; l < 4; l++) v[4 * size_t(i.first) + l] = b[l][i.second]; follow(P.run.data(), P.run.data() + P.run.size(), P.ins.data(), v); return v; }
}  // namespace iga
