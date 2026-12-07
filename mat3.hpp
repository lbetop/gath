#ifndef MAT3_HPP
#define MAT3_HPP
#include <immintrin.h>
#include "vec3.hpp"
#include "vec2.hpp"

namespace gath {
  struct Mat3 {
    Mat3() noexcept = default;
    Mat3(Vec3 a, Vec3 b, Vec3 c) noexcept : cols{a, b, c} {}
    Vec3 operator[](int i) const noexcept { return cols[i]; }
    Vec3& operator[](int i) noexcept { return cols[i]; }

    static const Mat3 IDENTITY;
    static Mat3 identity() noexcept { return IDENTITY; }

    static Mat3 translate(float x, float y) noexcept {
      return {
        _mm_set_ss(1.0f),
        _mm_set_ps(0.0f, 0.0f, 1.0f, 0.0f),
        _mm_set_ps(0.0f, 1.0f, y, x)
      };
    }
    static Mat3 translate(Vec2 a) noexcept { return translate(a.x(), a.y()); }

    static Mat3 scale(float x, float y) noexcept {
      return {
        _mm_set_ss(x),
        _mm_set_ps(0.0f, 0.0f, y, 0.0f),
        _mm_set_ps(0.0f, 1.0f, 0.0f, 0.0f)
      };
    }
    static Mat3 scale(Vec2 a) noexcept { return scale(a.x(), a.y()); }

    static Mat3 scale(Vec3 a) noexcept {
      return {
        _mm_insert_ps(a.xmm, a.xmm, 0x0E),
        _mm_insert_ps(a.xmm, a.xmm, 0x5D),
        _mm_insert_ps(a.xmm, a.xmm, 0xAB)
      };
    }
    static Mat3 scale(float x, float y, float z) noexcept {
      return {
        _mm_set_ss(x),
        _mm_set_ps(0.0f, 0.0f, y, 0.0f),
        _mm_set_ps(0.0f, z, 0.0f, 0.0f)
      };
    }
  private:
    Vec3 cols[3];
  };
  inline Mat3 operator+(const Mat3& a, const Mat3& b) noexcept { return { a[0]+b[0], a[1]+b[1], a[2]+b[2] }; }
  inline Mat3 operator-(const Mat3& a, const Mat3& b) noexcept { return { a[0]-b[0], a[1]-b[1], a[2]-b[2] }; }
  inline Vec3 operator*(const Mat3& a, Vec3 b) noexcept {
    __m128 c = _mm_mul_ps(a[0].xmm, _mm_shuffle_ps(b.xmm, b.xmm, _MM_SHUFFLE(0, 0, 0, 0)));
    c = _mm_fmadd_ps(a[1].xmm, _mm_shuffle_ps(b.xmm, b.xmm, _MM_SHUFFLE(1, 1, 1, 1)), c);
    return _mm_fmadd_ps(a[2].xmm, _mm_shuffle_ps(b.xmm, b.xmm, _MM_SHUFFLE(2, 2, 2, 2)), c);
  }
  inline Mat3 operator*(const Mat3& a, const Mat3& b) noexcept { return { a*b[0], a*b[1], a*b[2] }; }
  inline Mat3 operator*(const Mat3& a, float b) noexcept {
    __m128 c = _mm_set1_ps(b);
    return {
      _mm_mul_ps(a[0].xmm, c),
      _mm_mul_ps(a[1].xmm, c),
      _mm_mul_ps(a[2].xmm, c),
    };
  }
  inline Mat3 operator*(float a, const Mat3& b) noexcept { return b*a; }

  const inline Mat3 Mat3::IDENTITY = {
    _mm_set_ss(1.0f),
    _mm_set_ps(0.0f, 0.0f, 1.0f, 0.0f),
    _mm_set_ps(0.0f, 1.0f, 0.0f, 0.0f)
  };

  inline Mat3 transpose(const Mat3& a) noexcept {
    __m128 b = _mm_unpacklo_ps(a[0].xmm, a[1].xmm);
    __m128 c = _mm_unpackhi_ps(a[0].xmm, a[1].xmm);
    return {
      _mm_movelh_ps(b, a[2].xmm),                         
      _mm_shuffle_ps(b, a[2].xmm, _MM_SHUFFLE(0, 1, 3, 2)),
      _mm_shuffle_ps(c, a[2].xmm, _MM_SHUFFLE(3, 2, 1, 0))
    };
  }
}
#endif
