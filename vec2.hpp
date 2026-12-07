#ifndef VEC2_HPP
#define VEC2_HPP
#include <immintrin.h>

namespace gath {
  struct Vec2 {
    Vec2() noexcept = default;
    Vec2(float x, float y) noexcept : _x(x), _y(y) {}
    float x() const noexcept { return _x; }
    float y() const noexcept { return _y; }
  private:
    float _x, _y;
  };
  inline Vec2 operator+(Vec2  a, Vec2  b) noexcept { return {a.x()+b.x(), a.y()+b.y()}; }
  inline Vec2 operator-(Vec2  a, Vec2  b) noexcept { return {a.x()-b.x(), a.y()-b.y()}; }
  inline Vec2 operator*(Vec2  a, Vec2  b) noexcept { return {a.x()*b.x(), a.y()*b.y()}; }
  inline Vec2 operator*(Vec2  a, float b) noexcept { return {a.x()*b, a.y()*b}; }
  inline Vec2 operator*(float a, Vec2  b) noexcept { return {b.x()*a, b.y()*a}; }

  inline Vec2 lerp(Vec2 a, Vec2 b, float c) noexcept { return {a.x()+(b.x()-a.x())*c, a.y()+(b.y()-a.y())*c}; }

  inline float dot(Vec2 a, Vec2 b) noexcept { return a.x()*b.x()+a.y()*b.y(); }

  inline Vec2 normalize(Vec2 a) noexcept {
    float b = dot(a, a);
    __m128 c = _mm_set_ss(b);
    __m128 d = _mm_cmpgt_ss(c, _mm_setzero_ps());
    c = _mm_rsqrt_ss(c);
    // newton
    c = _mm_and_ps(c, d);
    float e = _mm_cvtss_f32(c);
    return {a.x()*e, a.y()*e};
  }
}
#endif
