// I use sse and avx here.
// May your grandmother's cpu has sse and your mother's cpu has avx.
// If they are Macs, they don't.
#ifndef GATH_HPP
#define GATH_HPP
#include <immintrin.h>
struct Vec4 {
  __m128 xmm;
  Vec4() noexcept = default;
  Vec4(__m128 xmm) noexcept : xmm(xmm) {}
  Vec4(float x, float y, float z, float w) noexcept : xmm(_mm_set_ps(w, z, y, x)) {}
  inline float x() const noexcept { return _mm_cvtss_f32(xmm); }
  inline float y() const noexcept {
    return _mm_cvtss_f32(_mm_shuffle_ps(xmm, xmm, _MM_SHUFFLE(0, 0, 0, 1)));
  }
  inline float z() const noexcept {
    return _mm_cvtss_f32(_mm_shuffle_ps(xmm, xmm, _MM_SHUFFLE(0, 0, 0, 2)));
  }
  inline float w() const noexcept {
    return _mm_cvtss_f32(_mm_shuffle_ps(xmm, xmm, _MM_SHUFFLE(0, 0, 0, 3)));
  }
};
inline Vec4 operator+(Vec4  a, Vec4  b) noexcept { return _mm_add_ps(a.xmm, b.xmm); }
inline Vec4 operator-(Vec4  a, Vec4  b) noexcept { return _mm_sub_ps(a.xmm, b.xmm); }
inline Vec4 operator*(Vec4  a, Vec4  b) noexcept { return _mm_mul_ps(a.xmm, b.xmm); }
inline Vec4 operator*(Vec4  a, float b) noexcept { return _mm_mul_ps(a.xmm, _mm_set1_ps(b)); }
inline Vec4 operator*(float a, Vec4  b) noexcept { return _mm_mul_ps(_mm_set1_ps(a), b.xmm); }

inline Vec4 lerp(Vec4 a, Vec4 b, float c) noexcept {
  return _mm_fmadd_ps(_mm_sub_ps(b.xmm, a.xmm), _mm_set1_ps(c), a.xmm);
}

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
  __m128 c = _mm_cmpgt_ps(b, _mm_setzero_ps());
  // newton
  b = _mm_mul_ps(a.xmm, _mm_rsqrt_ps(b));
  return _mm_and_ps(b, c);
}

struct Vec3 {
  __m128 xmm;
  Vec3() noexcept = default;
  Vec3(__m128 xmm) noexcept : xmm(xmm) {}
  Vec3(float x, float y, float z) noexcept : xmm(_mm_set_ps(0.0f, z, y, x)) {}
  inline float x() const noexcept { return _mm_cvtss_f32(xmm); }
  inline float y() const noexcept {
    return _mm_cvtss_f32(_mm_shuffle_ps(xmm, xmm, _MM_SHUFFLE(0, 0, 0, 1)));
  }
  inline float z() const noexcept {
    return _mm_cvtss_f32(_mm_shuffle_ps(xmm, xmm, _MM_SHUFFLE(0, 0, 0, 2)));
  }
};
inline Vec3 operator+(Vec3  a, Vec3  b) noexcept { return _mm_add_ps(a.xmm, b.xmm); }
inline Vec3 operator-(Vec3  a, Vec3  b) noexcept { return _mm_sub_ps(a.xmm, b.xmm); }
inline Vec3 operator*(Vec3  a, Vec3  b) noexcept { return _mm_mul_ps(a.xmm, b.xmm); }
inline Vec3 operator*(Vec3  a, float b) noexcept { return _mm_mul_ps(a.xmm, _mm_set1_ps(b)); }
inline Vec3 operator*(float a, Vec3  b) noexcept { return _mm_mul_ps(_mm_set1_ps(a), b.xmm); }

inline Vec3 lerp(Vec3 a, Vec3 b, float c) noexcept {
  return _mm_fmadd_ps(_mm_sub_ps(b.xmm, a.xmm), _mm_set1_ps(c), a.xmm);
}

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
  c = _mm_cmpgt_ps(b, _mm_setzero_ps());
  // newton
  b = _mm_mul_ps(a.xmm, _mm_rsqrt_ps(b));
  return _mm_and_ps(b, c);
}

struct Vec2 {
  Vec2() noexcept = default;
  Vec2(float x, float y) noexcept : _x(x), _y(y) {}
  inline float x() const noexcept { return _x; }
  inline float y() const noexcept { return _y; }
private:
  float _x, _y;
};
inline Vec2 operator+(Vec2  a, Vec2  b) noexcept { return {a.x()+b.x(), a.y()+b.y()}; }
inline Vec2 operator-(Vec2  a, Vec2  b) noexcept { return {a.x()-b.x(), a.y()-b.y()}; }
inline Vec2 operator*(Vec2  a, Vec2  b) noexcept { return {a.x()*b.x(), a.y()*b.y()}; }
inline Vec2 operator*(Vec2  a, float b) noexcept { return {a.x()*b, a.y()*b}; }
inline Vec2 operator*(float a, Vec2  b) noexcept { return {b.x()*a, b.y()*a}; }

inline Vec2 lerp(Vec2 a, Vec2 b, float c) noexcept { 
  return {a.x()+(b.x()-a.x())*c, a.y()+(b.y()-a.y())*c};
}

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

struct alignas(64) Mat4 {
  Mat4() noexcept = default;
  Mat4(Vec4 a, Vec4 b, Vec4 c, Vec4 d) noexcept : cols{a, b, c, d} {}
  inline Vec4 operator[](int i) const noexcept { return cols[i]; }
  inline Vec4& operator[](int i) noexcept { return cols[i]; }

  alignas(64) static const Mat4 IDENTITY; 
  static inline Mat4 identity() noexcept {
    return IDENTITY;
  }

  static inline Mat4 translate(Vec3 a) noexcept {
    return {
      _mm_set_ss(1.0f),
      _mm_set_ps(0.0f, 0.0f, 1.0f, 0.0f),
      _mm_set_ps(0.0f, 1.0f, 0.0f, 0.0f),
      _mm_insert_ps(a.xmm, _mm_set_ss(1.0f), 0x30)
    };
  }
  static inline Mat4 translate(float x, float y, float z) noexcept {
    return {
      _mm_set_ss(1.0f),
      _mm_set_ps(0.0f, 0.0f, 1.0f, 0.0f),
      _mm_set_ps(0.0f, 1.0f, 0.0f, 0.0f),
      _mm_set_ps(1.0f, z, y, x)
    };
  }

  static inline Mat4 scale(Vec3 a) noexcept {
    return {
      _mm_insert_ps(a.xmm, a.xmm, 0x0E),
      _mm_insert_ps(a.xmm, a.xmm, 0x5D),
      _mm_insert_ps(a.xmm, a.xmm, 0xAB),
      _mm_set_ps(1.0f, 0.0f, 0.0f, 0.0f)
    };
  }
  static inline Mat4 scale(float x, float y, float z) noexcept {
    return {
      _mm_set_ss(x),
      _mm_set_ps(0.0f, 0.0f, y, 0.0f),
      _mm_set_ps(0.0f, z, 0.0f, 0.0f),
      _mm_set_ps(1.0f, 0.0f, 0.0f, 0.0f)
    };
  }
private:
  Vec4 cols[4];
};
inline Mat4 operator+(const Mat4& a, const Mat4& b) noexcept {
  return { a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3] };
}
inline Mat4 operator-(const Mat4& a, const Mat4& b) noexcept {
  return { a[0]-b[0], a[1]-b[1], a[2]-b[2], a[3]-b[3] };
}
inline Vec4 operator*(const Mat4& a, Vec4 b) noexcept {
  __m128 c = _mm_mul_ps(a[0].xmm, _mm_shuffle_ps(b.xmm, b.xmm, _MM_SHUFFLE(0, 0, 0, 0)));
  c = _mm_fmadd_ps(a[1].xmm, _mm_shuffle_ps(b.xmm, b.xmm, _MM_SHUFFLE(1, 1, 1, 1)), c);
  c = _mm_fmadd_ps(a[2].xmm, _mm_shuffle_ps(b.xmm, b.xmm, _MM_SHUFFLE(2, 2, 2, 2)), c);
  return _mm_fmadd_ps(a[3].xmm, _mm_shuffle_ps(b.xmm, b.xmm, _MM_SHUFFLE(3, 3, 3, 3)), c);
}
inline Mat4 operator*(const Mat4& a, const Mat4& b) noexcept {
  return { a*b[0], a*b[1], a*b[2], a*b[3] };
}
inline Mat4 operator*(const Mat4& a, float b) noexcept {
  __m128 c = _mm_set1_ps(b);
  return {
    _mm_mul_ps(a[0].xmm, c),
    _mm_mul_ps(a[1].xmm, c),
    _mm_mul_ps(a[2].xmm, c),
    _mm_mul_ps(a[3].xmm, c)
  };
}
inline Mat4 operator*(float a, const Mat4& b) noexcept { return b * a; }

const inline Mat4 Mat4::IDENTITY = {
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

struct Mat3 {
  Mat3() noexcept = default;
  Mat3(Vec3 a, Vec3 b, Vec3 c) noexcept : cols{a, b, c} {}
  inline Vec3 operator[](int i) const noexcept { return cols[i]; }
  inline Vec3& operator[](int i) noexcept { return cols[i]; }

  static const Mat3 IDENTITY;
  static inline Mat3 identity() noexcept {
    return IDENTITY;
  }

  static inline Mat3 translate(float x, float y) noexcept {
    return {
      _mm_set_ss(1.0f),
      _mm_set_ps(0.0f, 0.0f, 1.0f, 0.0f),
      _mm_set_ps(0.0f, 1.0f, y, x)
    };
  }
  static inline Mat3 translate(Vec2 a) noexcept { return translate(a.x(), a.y()); }

  static inline Mat3 scale(float x, float y) noexcept {
    return {
      _mm_set_ss(x),
      _mm_set_ps(0.0f, 0.0f, y, 0.0f),
      _mm_set_ps(0.0f, 1.0f, 0.0f, 0.0f)
    };
  }
  static inline Mat3 scale(Vec2 a) noexcept { return scale(a.x(), a.y()); }

  static inline Mat3 scale(Vec3 a) noexcept {
    return {
      _mm_insert_ps(a.xmm, a.xmm, 0x0E),
      _mm_insert_ps(a.xmm, a.xmm, 0x5D),
      _mm_insert_ps(a.xmm, a.xmm, 0xAB)
    };
  }
  static inline Mat3 scale(float x, float y, float z) noexcept {
    return {
      _mm_set_ss(x),
      _mm_set_ps(0.0f, 0.0f, y, 0.0f),
      _mm_set_ps(0.0f, z, 0.0f, 0.0f)
    };
  }
private:
  Vec3 cols[3];
};
inline Mat3 operator+(const Mat3& a, const Mat3& b) noexcept {
  return { a[0]+b[0], a[1]+b[1], a[2]+b[2] };
}
inline Mat3 operator-(const Mat3& a, const Mat3& b) noexcept {
  return { a[0]-b[0], a[1]-b[1], a[2]-b[2] };
}
inline Vec3 operator*(const Mat3& a, Vec3 b) noexcept {
  __m128 c = _mm_mul_ps(a[0].xmm, _mm_shuffle_ps(b.xmm, b.xmm, _MM_SHUFFLE(0, 0, 0, 0)));
  c = _mm_fmadd_ps(a[1].xmm, _mm_shuffle_ps(b.xmm, b.xmm, _MM_SHUFFLE(1, 1, 1, 1)), c);
  return _mm_fmadd_ps(a[2].xmm, _mm_shuffle_ps(b.xmm, b.xmm, _MM_SHUFFLE(2, 2, 2, 2)), c);
}
inline Mat3 operator*(const Mat3& a, const Mat3& b) noexcept {
  return { a*b[0], a*b[1], a*b[2] };
}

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
#endif
