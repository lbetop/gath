#ifndef PROJECTION_HPP
#define PROJECTION_HPP
#include <immintrin.h>
#include <cmath>
#include "mat4.hpp"

namespace gath {
  inline Mat4 ortho(float l, float r, float b, float t, float n, float f) noexcept {
    __m128 a = _mm_div_ps(_mm_set1_ps(1.0f), _mm_set_ps(1.0f, f-n, b-t, l-r));
    __m128 c = _mm_mul_ps(_mm_set1_ps(-2.0f), a);
    __m128 z = _mm_setzero_ps();
    return {
      _mm_blend_ps(z, c, 0b0001),
      _mm_blend_ps(z, c, 0b0010),
      _mm_blend_ps(z, c, 0b0100),
      _mm_mul_ps(_mm_set_ps(1.0f, -n-f, b+t, l+r), a)
    };
  }

  inline Mat4 frustum(float l, float r, float b, float t, float n, float f) noexcept {
    float two_n = 2.0f*n;
    __m128 a = _mm_div_ps(_mm_set1_ps(1.0f), _mm_set_ps(1.0f, n-f, t-b, r-l));
    __m128 c = _mm_mul_ps(_mm_set1_ps(two_n), a);
    __m128 z = _mm_setzero_ps();
    return {
      _mm_blend_ps(z, c, 0b0001),
      _mm_blend_ps(z, c, 0b0010),
      _mm_mul_ps(_mm_set_ps(-1.0f, n+f, b+t, l+r), a),
      _mm_blend_ps(z, _mm_mul_ps(c, _mm_set1_ps(f)), 0b0100)
    };
  }

  inline Mat4 perspective(float fov, float a_r, float n, float f) noexcept {
    float ct = 1.0f/std::tan(fov/2.0f), n_f = 1.0f/(n-f);
    return {
      _mm_set_ss(ct/a_r),
      _mm_set_ps(0.0f, 0.0f, ct, 0.0f),
      _mm_set_ps(-1.0f, (n+f)*n_f, 0.0f, 0.0f),
      _mm_set_ps(0.0f, 2.0f*n*f*n_f, 0.0f, 0.0f)
    };
  }
}
#endif
