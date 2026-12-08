#ifndef VEC4_HPP
#define VEC4_HPP
#include <immintrin.h>

namespace gath {
  struct Vec4 {
    __m128 xmm;
    Vec4() noexcept = default;
    Vec4(__m128 xmm) noexcept : xmm(xmm) {}
    Vec4(float x, float y, float z, float w) noexcept : xmm(_mm_set_ps(w, z, y, x)) {}
    float x() const noexcept { return _mm_cvtss_f32(xmm); }
    float y() const noexcept { return _mm_cvtss_f32(_mm_shuffle_ps(xmm, xmm, _MM_SHUFFLE(0, 0, 0, 1))); }
    float z() const noexcept { return _mm_cvtss_f32(_mm_shuffle_ps(xmm, xmm, _MM_SHUFFLE(0, 0, 0, 2))); }
    float w() const noexcept { return _mm_cvtss_f32(_mm_shuffle_ps(xmm, xmm, _MM_SHUFFLE(0, 0, 0, 3))); }
  };
  inline Vec4 operator+(Vec4  a, Vec4  b) noexcept { return _mm_add_ps(a.xmm, b.xmm); }
  inline Vec4 operator-(Vec4  a, Vec4  b) noexcept { return _mm_sub_ps(a.xmm, b.xmm); }
  inline Vec4 operator*(Vec4  a, Vec4  b) noexcept { return _mm_mul_ps(a.xmm, b.xmm); }
  inline Vec4 operator*(Vec4  a, float b) noexcept { return _mm_mul_ps(a.xmm, _mm_set1_ps(b)); }
  inline Vec4 operator*(float a, Vec4  b) noexcept { return _mm_mul_ps(_mm_set1_ps(a), b.xmm); }

  inline Vec4 lerp(Vec4 a, Vec4 b, float c) noexcept { return _mm_fmadd_ps(_mm_sub_ps(b.xmm, a.xmm), _mm_set1_ps(c), a.xmm); }

  inline float dot(Vec4 a, Vec4 b) noexcept {
    a.xmm = _mm_mul_ps(a.xmm, b.xmm);
    a.xmm = _mm_add_ps(a.xmm, _mm_shuffle_ps(a.xmm, a.xmm, _MM_SHUFFLE(0, 0, 3, 2)));
    a.xmm = _mm_add_ss(a.xmm, _mm_shuffle_ps(a.xmm, a.xmm, _MM_SHUFFLE(0, 0, 0, 1)));
    return _mm_cvtss_f32(a.xmm);
  }

  inline Vec4 normalize(Vec4 a) noexcept {
    __m128 b = _mm_mul_ps(a.xmm, a.xmm);
    b = _mm_add_ps(b, _mm_shuffle_ps(b, b, _MM_SHUFFLE(1, 0, 3, 2)));
    b = _mm_add_ps(b, _mm_shuffle_ps(b, b, _MM_SHUFFLE(0, 1, 0, 1)));
    __m128 c = _mm_cmpgt_ps(b, _mm_set1_ps(1e-12f));
    __m128 d = _mm_rsqrt_ps(b);
    __m128 e = _mm_mul_ps(_mm_set1_ps(0.5f), b);
    e = _mm_fnmadd_ps(_mm_mul_ps(e, d), d, _mm_set1_ps(1.5f));
    e = _mm_mul_ps(e, d);
    return _mm_and_ps(_mm_mul_ps(a.xmm, e), c);
  }
}
#endif
