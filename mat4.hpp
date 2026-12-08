#ifndef MAT4_HPP
#define MAT4_HPP
#include <immintrin.h>
#include <cmath>
#include "vec4.hpp"
#include "vec3.hpp"

namespace gath {
  struct alignas(64) Mat4 {
    Mat4() noexcept = default;
    Mat4(Vec4 a, Vec4 b, Vec4 c, Vec4 d) noexcept : cols{a, b, c, d} {}
    Vec4 operator[](int i) const noexcept { return cols[i]; }
    Vec4& operator[](int i) noexcept { return cols[i]; }

    alignas(64) static const Mat4 IDENTITY; 
    static Mat4 identity() noexcept { return IDENTITY; }

    static Mat4 translate(Vec3 a) noexcept {
      return {
        _mm_set_ss(1.0f),
        _mm_set_ps(0.0f, 0.0f, 1.0f, 0.0f),
        _mm_set_ps(0.0f, 1.0f, 0.0f, 0.0f),
        _mm_insert_ps(a.xmm, _mm_set_ss(1.0f), 0x30)
      };
    }
    static Mat4 translate(float x, float y, float z) noexcept {
      return {
        _mm_set_ss(1.0f),
        _mm_set_ps(0.0f, 0.0f, 1.0f, 0.0f),
        _mm_set_ps(0.0f, 1.0f, 0.0f, 0.0f),
        _mm_set_ps(1.0f, z, y, x)
      };
    }

    static Mat4 scale(Vec3 a) noexcept {
      return {
        _mm_insert_ps(a.xmm, a.xmm, 0x0E),
        _mm_insert_ps(a.xmm, a.xmm, 0x5D),
        _mm_insert_ps(a.xmm, a.xmm, 0xAB),
        _mm_set_ps(1.0f, 0.0f, 0.0f, 0.0f)
      };
    }
    static Mat4 scale(float x, float y, float z) noexcept {
      return {
        _mm_set_ss(x),
        _mm_set_ps(0.0f, 0.0f, y, 0.0f),
        _mm_set_ps(0.0f, z, 0.0f, 0.0f),
        _mm_set_ps(1.0f, 0.0f, 0.0f, 0.0f)
      };
    }

    // axis is a unit vector
    static Mat4 rotate(Vec3 axis, float rad) noexcept {
      float sn = std::sin(rad), cs = std::cos(rad);
      __m128 a = _mm_set1_ps(cs); 
      __m128 b = _mm_mul_ps(axis.xmm, _mm_sub_ps(_mm_set1_ps(1.0f), a));
      a = _mm_blend_ps(_mm_fmadd_ps(b, axis.xmm, a), _mm_setzero_ps(), 0b1000);
      __m128 c = _mm_mul_ps(_mm_shuffle_ps(axis.xmm, axis.xmm, _MM_SHUFFLE(0, 1, 0, 2)), _mm_set1_ps(sn));
      __m128 d = _mm_shuffle_ps(axis.xmm, axis.xmm, _MM_SHUFFLE(0, 0, 2, 1));
      __m128 e = _mm_fmadd_ps(b, d, c);
      e = _mm_shuffle_ps(e, e, _MM_SHUFFLE(0, 1, 0, 2));
      d = _mm_fmsub_ps(b, d, c);
      return {
        _mm_blend_ps(_mm_blend_ps(e, a, 0b0001), d, 0b0100),
        _mm_blend_ps(_mm_blend_ps(e, a, 0b0010), d, 0b0001),
        _mm_blend_ps(_mm_blend_ps(e, a, 0b0100), d, 0b0010),
        _mm_set_ps(1.0f, 0.0f, 0.0f, 0.0f)
      };
   }
  private:
    Vec4 cols[4];
  };
  inline Mat4 operator+(const Mat4& a, const Mat4& b) noexcept { return { a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3] }; }
  inline Mat4 operator-(const Mat4& a, const Mat4& b) noexcept { return { a[0]-b[0], a[1]-b[1], a[2]-b[2], a[3]-b[3] }; }
  inline Vec4 operator*(const Mat4& a, Vec4 b) noexcept {
    __m128 c = _mm_mul_ps(a[0].xmm, _mm_shuffle_ps(b.xmm, b.xmm, _MM_SHUFFLE(0, 0, 0, 0)));
    c = _mm_fmadd_ps(a[1].xmm, _mm_shuffle_ps(b.xmm, b.xmm, _MM_SHUFFLE(1, 1, 1, 1)), c);
    c = _mm_fmadd_ps(a[2].xmm, _mm_shuffle_ps(b.xmm, b.xmm, _MM_SHUFFLE(2, 2, 2, 2)), c);
    return _mm_fmadd_ps(a[3].xmm, _mm_shuffle_ps(b.xmm, b.xmm, _MM_SHUFFLE(3, 3, 3, 3)), c);
  }
  inline Mat4 operator*(const Mat4& a, const Mat4& b) noexcept { return { a*b[0], a*b[1], a*b[2], a*b[3] }; }
  inline Mat4 operator*(const Mat4& a, float b) noexcept {
    __m128 c = _mm_set1_ps(b);
    return {
      _mm_mul_ps(a[0].xmm, c),
      _mm_mul_ps(a[1].xmm, c),
      _mm_mul_ps(a[2].xmm, c),
      _mm_mul_ps(a[3].xmm, c)
    };
  }
  inline Mat4 operator*(float a, const Mat4& b) noexcept { return b*a; }

  alignas(64) const inline Mat4 Mat4::IDENTITY = {
    _mm_set_ss(1.0f),
    _mm_set_ps(0.0f, 0.0f, 1.0f, 0.0f),
    _mm_set_ps(0.0f, 1.0f, 0.0f, 0.0f),
    _mm_set_ps(1.0f, 0.0f, 0.0f, 0.0f)
  };

  inline Mat4 transpose(const Mat4& a) noexcept {
    __m128 a0 = a[0].xmm, a1 = a[1].xmm, a2 = a[2].xmm, a3 = a[3].xmm;
    _MM_TRANSPOSE4_PS(a0, a1, a2, a3);
    return { a0, a1, a2, a3 };
  }
}
#endif
