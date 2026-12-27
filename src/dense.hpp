// The inner loop of dense products, for the factorisation and for the matrices of the elements
#pragma once
#include <cstdint>
#include <vector>

// Functions for the instructions of the machine that they run on. "avx2" and not only "arch=haswell": the latter is true for this one family of processors alone, so all others, AMD as well, ran the slow version.
// "fma" is no choice: older versions of libgcc do not report it
#ifndef FAST
#if defined(__GNUC__) && !defined(__clang__) && defined(__linux__) && defined(__x86_64__)
#define FAST __attribute__((target_clones("arch=haswell", "avx2", "default")))
#else
#define FAST
#endif
#endif
// Products and sums are rounded one by one, also where the processor could do both at once. Clang needs a pragma as the first thing in the function as well
#if defined(__GNUC__) && !defined(__clang__)
#define AS_WRITTEN __attribute__((optimize("fp-contract=off")))
#else
#define AS_WRITTEN
#endif
#define INLINE inline __attribute__((always_inline))

namespace dense {
typedef double V4 __attribute__((vector_size(32), aligned(8), may_alias));
constexpr int MR = 8, NR = 6;                                          // rows and columns that the registers hold
// C -= A B, A in slices of MR rows, B in slices of NR columns
INLINE void micro(int k, const double *A, const double *B, double *C, int64_t ld) {
  V4 c[NR][2] = {}; for (int l = 0; l < k; l++, A += MR, B += NR) { const V4 a0 = *(const V4 *)A, a1 = *(const V4 *)(A + 4); for (int j = 0; j < NR; j++) { c[j][0] += a0 * B[j]; c[j][1] += a1 * B[j]; } }
  for (int j = 0; j < NR; j++) { *(V4 *)(C + j * ld) -= c[j][0]; *(V4 *)(C + j * ld + 4) -= c[j][1]; } }

// Matrices of the elements: K(i, j) = sum over the rows r of A_r(i) T_r(j) for blocks (a, b) of 3 x 3, collected from several points before the product is made
struct Batch {
  static constexpr int ROWS = 160; int n = 0, r = 0; bool sym = true; std::vector<double> A, T;       // n functions, r rows; A: slices of MR functions; T: -H R in slices of NR functions, for each block
  void start(int functions, bool symmetric) { n = functions; sym = symmetric; r = 0; const size_t a = size_t((n + MR - 1) / MR) * MR * ROWS, t = size_t((n + NR - 1) / NR) * NR * ROWS * 9; if (A.size() < a) A.resize(a); if (T.size() < t) T.resize(t); }
};
FAST static void rows_of_point(Batch &B, int nb, const double *H, int ld, const double *const *R) {      // R: nb derivatives of the functions, H: (3 nb) x (3 nb) numbers in rows of the length ld
  const int n = B.n, ns = (n + NR - 1) / NR;
  for (int k = 0; k < nb; k++, B.r++) {
    for (int i = 0; i < n; i += MR) { double *o = &B.A[size_t(i) * Batch::ROWS + size_t(B.r) * MR]; const int m = n - i < MR ? n - i : MR; for (int x = 0; x < m; x++) o[x] = R[k][i + x]; for (int x = m; x < MR; x++) o[x] = 0; }
    for (int a = 0; a < 3; a++) for (int b = B.sym ? a : 0; b < 3; b++) { double t[256 + NR]; const double *h = H + (3 * k + a) * ld + b;
        if (nb == 5) { const double *R0 = R[0], *R1 = R[1], *R2 = R[2], *R3 = R[3], *R4 = R[4], h0 = h[0], h1 = h[3], h2 = h[6], h3 = h[9], h4 = h[12]; for (int j = 0; j < n; j++) t[j] = -(R0[j] * h0 + R1[j] * h1 + R2[j] * h2 + R3[j] * h3 + R4[j] * h4); }
        else { for (int j = 0; j < n; j++) t[j] = 0; for (int l = 0; l < nb; l++) for (int j = 0; j < n; j++) t[j] -= R[l][j] * h[3 * l]; }
        for (int j = n; j < ns * NR; j++) t[j] = 0;
        double *o = &B.T[(size_t(3 * a + b) * ns * Batch::ROWS + B.r) * NR]; for (int s = 0; s < ns; s++, o += NR * Batch::ROWS) for (int x = 0; x < NR; x++) o[x] = t[NR * s + x]; } } }
// Ke, stored as [j][block][i], += the product. If it is symmetric, the blocks below the diagonal follow from those above
FAST static void product(Batch &B, double *Ke) {
  const int n = B.n, ns = (n + NR - 1) / NR; if (!B.r) return;
  for (int a = 0; a < 3; a++) for (int b = B.sym ? a : 0; b < 3; b++) for (int s = 0; s < ns; s++) { const double *t = &B.T[(size_t(3 * a + b) * ns + s) * Batch::ROWS * NR]; const int j = s * NR, w = n - j < NR ? n - j : NR;
        for (int i = 0; i < n; i += MR) { if (B.sym && a == b && i >= j + NR) break; const double *p = &B.A[size_t(i) * Batch::ROWS]; const int m = n - i < MR ? n - i : MR; double *C = Ke + size_t(j) * 9 * n + (3 * a + b) * n + i;
          if (m == MR && w == NR) micro(B.r, p, t, C, 9 * int64_t(n)); else { double q[MR * NR] = {}; micro(B.r, p, t, q, MR); for (int y = 0; y < w; y++) for (int x = 0; x < m; x++) C[x + int64_t(y) * 9 * n] += q[x + MR * y]; } } }
  B.r = 0; }
inline void mirror(const Batch &B, double *Ke) { if (!B.sym) return; const int n = B.n; for (int a = 0; a < 3; a++) for (int b = a + 1; b < 3; b++) for (int j = 0; j < n; j++) for (int i = 0; i <= j; i++) Ke[(size_t(j) * 9 + 3 * b + a) * n + i] = Ke[(size_t(i) * 9 + 3 * a + b) * n + j]; }
// sums over the functions i from lo[k] to hi[k]: v_k = sum R_k(i) u_i, and u_i += R_k(i) v_k
// (several rows at once: one alone would wait for each sum before it)
template <int K> INLINE void gather_rows(const double *const *R, int lo, int hi, const double (*u)[4], double (*v)[4]) { V4 s[K] = {}; for (int i = lo; i < hi; i++) { const V4 a = *(const V4 *)u[i]; for (int k = 0; k < K; k++) s[k] += a * R[k][i]; } for (int k = 0; k < K; k++) *(V4 *)v[k] = s[k]; }
template <int K> INLINE void scatter_rows(const double *const *R, int lo, int hi, const double (*v)[4], double (*u)[4]) { V4 c[K]; for (int k = 0; k < K; k++) c[k] = *(const V4 *)v[k]; for (int i = lo; i < hi; i++) { V4 a = *(const V4 *)u[i]; for (int k = 0; k < K; k++) a += c[k] * R[k][i]; *(V4 *)u[i] = a; } }
constexpr int least(const int *a, int n, int sign) { int r = a[0]; for (int i = 1; i < n; i++) if (sign * a[i] < sign * r) r = a[i]; return r; }
FAST static void gather(const double *const *R, const int *lo, const int *hi, int n, const double (*u)[4], double (*v)[4]) {
  for (; n >= 5; n -= 5, R += 5, lo += 5, hi += 5, v += 5) gather_rows<5>(R, least(lo, 5, 1), least(hi, 5, -1), u, v);
  for (; n >= 3; n -= 3, R += 3, lo += 3, hi += 3, v += 3) gather_rows<3>(R, least(lo, 3, 1), least(hi, 3, -1), u, v); for (; n > 0; n--, R++, lo++, hi++, v++) gather_rows<1>(R, *lo, *hi, u, v); }
FAST static void scatter(const double *const *R, const int *lo, const int *hi, int n, const double (*v)[4], double (*u)[4]) {
  for (; n >= 5; n -= 5, R += 5, lo += 5, hi += 5, v += 5) scatter_rows<5>(R, least(lo, 5, 1), least(hi, 5, -1), v, u);
  for (; n >= 3; n -= 3, R += 3, lo += 3, hi += 3, v += 3) scatter_rows<3>(R, least(lo, 3, 1), least(hi, 3, -1), v, u); for (; n > 0; n--, R++, lo++, hi++, v++) scatter_rows<1>(R, *lo, *hi, v, u); }
}  // namespace dense
