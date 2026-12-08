#ifndef VEC3_HPP
#define VEC3_HPP
#include <immintrin.h>

namespace gath {
  struct Vec3 {
    __m128 xmm;
    Vec3() noexcept = default;
    Vec3(__m128 xmm) noexcept : xmm(xmm) {}
    Vec3(float x, float y, float z) noexcept : xmm(_mm_set_ps(0.0f, z, y, x)) {}
    float x() const noexcept { return _mm_cvtss_f32(xmm); }
    float y() const noexcept { return _mm_cvtss_f32(_mm_shuffle_ps(xmm, xmm, _MM_SHUFFLE(0, 0, 0, 1))); }
    float z() const noexcept { return _mm_cvtss_f32(_mm_shuffle_ps(xmm, xmm, _MM_SHUFFLE(0, 0, 0, 2))); }
  };
  inline Vec3 operator+(Vec3  a, Vec3  b) noexcept { return _mm_add_ps(a.xmm, b.xmm); }
  inline Vec3 operator-(Vec3  a, Vec3  b) noexcept { return _mm_sub_ps(a.xmm, b.xmm); }
  inline Vec3 operator*(Vec3  a, Vec3  b) noexcept { return _mm_mul_ps(a.xmm, b.xmm); }
  inline Vec3 operator*(Vec3  a, float b) noexcept { return _mm_mul_ps(a.xmm, _mm_set1_ps(b)); }
  inline Vec3 operator*(float a, Vec3  b) noexcept { return _mm_mul_ps(_mm_set1_ps(a), b.xmm); }

  inline Vec3 lerp(Vec3 a, Vec3 b, float c) noexcept { return _mm_fmadd_ps(_mm_sub_ps(b.xmm, a.xmm), _mm_set1_ps(c), a.xmm); }

  inline float dot(Vec3 a, Vec3 b) noexcept {
    a.xmm = _mm_mul_ps(a.xmm, b.xmm);
    a.xmm = _mm_add_ss(a.xmm, _mm_shuffle_ps(a.xmm, a.xmm, _MM_SHUFFLE(3, 3, 3, 1)));
    a.xmm = _mm_add_ss(a.xmm, _mm_shuffle_ps(a.xmm, a.xmm, _MM_SHUFFLE(3, 3, 3, 2)));
    return _mm_cvtss_f32(a.xmm);
  }

  inline Vec3 cross(Vec3 a, Vec3 b) noexcept {
    __m128 c = _mm_mul_ps(a.xmm, _mm_shuffle_ps(b.xmm, b.xmm, _MM_SHUFFLE(3, 0, 2, 1)));
    __m128 d = _mm_mul_ps(b.xmm, _mm_shuffle_ps(a.xmm, a.xmm, _MM_SHUFFLE(3, 0, 2, 1)));
    c = _mm_sub_ps(c, d);
    return _mm_shuffle_ps(c, c, _MM_SHUFFLE(3, 0, 2, 1));
  }

  inline Vec3 normalize(Vec3 a) noexcept {
    __m128 b = _mm_mul_ps(a.xmm, a.xmm);
    __m128 c = _mm_add_ps(b, _mm_shuffle_ps(b, b, _MM_SHUFFLE(3, 0, 2, 1)));
    b = _mm_add_ps(c, _mm_shuffle_ps(b, b, _MM_SHUFFLE(3, 1, 0, 2)));
    c = _mm_cmpgt_ps(b, _mm_set1_ps(1e-12f));
    __m128 d = _mm_rsqrt_ps(b);
    __m128 e = _mm_mul_ps(_mm_set1_ps(0.5f), b);
    e = _mm_fnmadd_ps(_mm_mul_ps(e, d), d, _mm_set1_ps(1.5f));
    e = _mm_mul_ps(e, d);
    return _mm_and_ps(_mm_mul_ps(a.xmm, e), c);
  }
}
#endif
