// Numbers that carry derivatives, and vectors of them
#pragma once
#include <cmath>
#include <type_traits>

namespace iga {

// a + e E with E^2 = 0. Nested, D<D<double>> has two independent directions and an exact mixed derivative, D<D<D<double>>> three.
template <class T> struct D {
  T v, e;
  D() : v(0.0), e(0.0) {}
  D(double a) : v(a), e(0.0) {}
  D(const T &a, const T &b) : v(a), e(b) {}
  template <class S, class = std::enable_if_t<!std::is_arithmetic<S>::value && std::is_constructible<T, S>::value>> explicit D(const S &a) : v(a), e(0.0) {}
  D &operator+=(const D &b) { v += b.v; e += b.e; return *this; }
  D &operator-=(const D &b) { v -= b.v; e -= b.e; return *this; }
};
template <class T> inline D<T> operator+(const D<T> &a, const D<T> &b) { return {a.v + b.v, a.e + b.e}; }
template <class T> inline D<T> operator-(const D<T> &a, const D<T> &b) { return {a.v - b.v, a.e - b.e}; }
template <class T> inline D<T> operator-(const D<T> &a) { return {-a.v, -a.e}; }
template <class T> inline D<T> operator*(const D<T> &a, const D<T> &b) { return {a.v * b.v, a.v * b.e + a.e * b.v}; }
template <class T> inline D<T> operator*(const D<T> &a, double b) { return {a.v * b, a.e * b}; }
template <class T> inline D<T> operator*(double b, const D<T> &a) { return a * b; }
inline double inv(double a) { return 1 / a; }
template <class T> inline D<T> inv(const D<T> &a) { const T i = inv(a.v); return {i, -(a.e * i * i)}; }
using std::sqrt;
template <class T> inline D<T> sqrt(const D<T> &a) { const T r = sqrt(a.v); return {r, a.e * inv(r) * 0.5}; }

// value and gradient with respect to N inputs
template <int N> struct Gr {
  double v, d[N];
  Gr(double a = 0) : v(a) { for (double &x : d) x = 0; }
  Gr &operator+=(const Gr &b) { v += b.v; for (int i = 0; i < N; i++) d[i] += b.d[i]; return *this; }
};
template <int N> inline Gr<N> operator+(Gr<N> a, const Gr<N> &b) { return a += b; }
template <int N> inline Gr<N> operator*(const Gr<N> &a, const Gr<N> &b) { Gr<N> r(a.v * b.v); for (int i = 0; i < N; i++) r.d[i] = a.v * b.d[i] + a.d[i] * b.v; return r; }
template <int N> inline Gr<N> operator*(Gr<N> a, double b) { a.v *= b; for (double &x : a.d) x *= b; return a; }
template <int N> inline Gr<N> operator-(const Gr<N> &a) { return a * -1.0; }
template <int N> inline Gr<N> operator-(const Gr<N> &a, const Gr<N> &b) { return a + (-b); }
template <int N> inline Gr<N> inv(const Gr<N> &a) { Gr<N> r(1 / a.v); for (int i = 0; i < N; i++) r.d[i] = -a.d[i] * r.v * r.v; return r; }
template <int N> inline Gr<N> sqrt(const Gr<N> &a) { Gr<N> r(std::sqrt(a.v)); for (int i = 0; i < N; i++) r.d[i] = 0.5 * a.d[i] / r.v; return r; }

template <class T> struct V {
  T x[3];
  V() : x{T(0.0), T(0.0), T(0.0)} {}
  V(const T &a, const T &b, const T &c) : x{a, b, c} {}
  template <class S, class = std::enable_if_t<!std::is_same<S, T>::value>> explicit V(const V<S> &o) : x{T(o.x[0]), T(o.x[1]), T(o.x[2])} {}
  T &operator[](int i) { return x[i]; }
  const T &operator[](int i) const { return x[i]; }
  V &operator+=(const V &b) { for (int i = 0; i < 3; i++) x[i] += b.x[i]; return *this; }
};
template <class T> inline V<T> operator+(const V<T> &a, const V<T> &b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
template <class T> inline V<T> operator-(const V<T> &a, const V<T> &b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
template <class T, class S> inline V<T> operator*(const V<T> &a, const S &s) { return {a[0] * s, a[1] * s, a[2] * s}; }
template <class T> inline T dot(const V<T> &a, const V<T> &b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
template <class T> inline V<T> cross(const V<T> &a, const V<T> &b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }

using V3 = V<double>;
}  // namespace iga
