// src/kernels/cpu/q4s_avx2.cpp - the AVX2 + FMA + F16C tier of the Q4S (.strata S_K) expert rows of the CPU pool (q4s_cpu_kern.hpp).
//
// The only Q4S file compiled with -mavx2 -mfma -mf16c (/arch:AVX2 on MSVC, clang-cl and icx; cmake/backends/cpu.cmake), so it holds
// nothing but the two kernels (#795): internal linkage for every helper, no STL, no shared inline function (the superblock geometry
// comes in as arguments), no static initialiser.  q4s_cpu.cpp calls them only after cpu_avx2_ok().
//
// Arithmetic: q4_moe_cpu.cpp's scalar dot_row bit for bit (q4s_layout_cpu_test): the same per-superblock FMA chain in the same order
// and the same 0-ULP butterfly reduction; contraction is off for this file, so every multiply-add is the one written.
#include "q4s_cpu_kern.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu::q4s {

namespace {
#include "q4s_unpack.inl"

static inline __m128i _mm_loadh_epi64_compat(const uint8_t* lo, const uint8_t* hi) {
    return _mm_castpd_si128(_mm_loadh_pd(_mm_load_sd(reinterpret_cast<const double*>(lo)), reinterpret_cast<const double*>(hi)));
}
static inline void q4s_copy4(int32_t* d, const uint8_t* s) { *d = _mm_cvtsi128_si32(_mm_loadu_si32(s)); }

// 404-dani: one superblock's 256 codes as bytes in weight order (AVX2; the codes of the Compact build: 1, 3, 4, 7).
static inline void q4s_codes_avx2(int code, const uint8_t* pl, const strata::q4lite::cpu::Rdna23Tables& tab, const uint8_t* e8p,
                                  int8_t* q /* 264, 32-byte aligned */) {
    if (code == 1) {
        for (int k = 0; k < 52; ++k) {
            const uint64_t v = tab.s15_u64[pl[k]];   // 5 signed trits in the low 5 bytes; the next store writes over the rest
            _mm_storel_epi64(reinterpret_cast<__m128i*>(q + 5 * k), _mm_cvtsi64_si128(static_cast<long long>(v)));
        }
        return;
    }
    const __m256i bits = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
    if (code == 7) {
        const __m256i pick = _mm256_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3, 5, 5, 5, 5, 5, 5, 5, 5, 7, 7, 7, 7, 7, 7, 7, 7);
        for (int i = 0; i < 8; ++i) {
            const uint8_t* p = pl + 8 * i;
            const __m128i a = _mm_loadh_epi64_compat(e8p + 8 * p[0], e8p + 8 * p[2]);
            const __m128i b = _mm_loadh_epi64_compat(e8p + 8 * p[4], e8p + 8 * p[6]);
            const __m256i mag = _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1);
            const __m256i sg = _mm256_shuffle_epi8(_mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))), pick);
            const __m256i m = _mm256_cmpeq_epi8(_mm256_and_si256(sg, bits), bits);
            _mm256_store_si256(reinterpret_cast<__m256i*>(q + 32 * i), _mm256_sub_epi8(_mm256_xor_si256(mag, m), m));
        }
        return;
    }
    if (code == 4) {
        const __m256i lo = _mm256_set1_epi16(0x0F0F);
        for (int i = 0; i < 8; ++i) {
            const __m256i w = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + 16 * i)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(q + 32 * i), _mm256_and_si256(_mm256_or_si256(w, _mm256_slli_epi16(w, 4)), lo));
        }
        return;
    }
    // code 3: 2 low bits per weight, then one high bit per weight
    const __m256i pick = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i m1 = _mm256_set1_epi32(0x000F000F), m2 = _mm256_set1_epi32(0x03030303), four = _mm256_set1_epi8(4);
    for (int i = 0; i < 8; ++i) {
        __m256i w = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pl + 8 * i)));
        w = _mm256_and_si256(_mm256_or_si256(w, _mm256_slli_epi32(w, 12)), m1);
        w = _mm256_and_si256(_mm256_or_si256(w, _mm256_slli_epi32(w, 6)), m2);
        int32_t h4;
        q4s_copy4(&h4, pl + 64 + 4 * i);
        const __m256i hb = _mm256_shuffle_epi8(_mm256_set1_epi32(h4), pick);
        const __m256i h = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hb, bits), bits), four);
        _mm256_store_si256(reinterpret_cast<__m256i*>(q + 32 * i), _mm256_or_si256(w, h));
    }
}

// q[8 l + j] -> t[32 j + l]: the order avx2_transpose_vec gives the activations
static inline void q4s_transpose_codes_avx2(const int8_t* q, int8_t* t) {
    const __m256i pair = _mm256_setr_epi8(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15, 0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
    __m256i a[8], b[8], c[8];
    for (int i = 0; i < 8; ++i)
        a[i] = _mm256_shuffle_epi8(_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(q + 16 * i))),
                                                           _mm_load_si128(reinterpret_cast<const __m128i*>(q + 128 + 16 * i)), 1), pair);
    for (int i = 0; i < 4; ++i) {
        b[2 * i] = _mm256_unpacklo_epi16(a[2 * i], a[2 * i + 1]);
        b[2 * i + 1] = _mm256_unpackhi_epi16(a[2 * i], a[2 * i + 1]);
    }
    for (int i = 0; i < 2; ++i) {
        c[4 * i + 0] = _mm256_unpacklo_epi32(b[4 * i], b[4 * i + 2]);
        c[4 * i + 1] = _mm256_unpackhi_epi32(b[4 * i], b[4 * i + 2]);
        c[4 * i + 2] = _mm256_unpacklo_epi32(b[4 * i + 1], b[4 * i + 3]);
        c[4 * i + 3] = _mm256_unpackhi_epi32(b[4 * i + 1], b[4 * i + 3]);
    }
    for (int i = 0; i < 4; ++i) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(t + 64 * i), _mm256_unpacklo_epi64(c[i], c[4 + i]));
        _mm256_store_si256(reinterpret_cast<__m256i*>(t + 64 * i + 32), _mm256_unpackhi_epi64(c[i], c[4 + i]));
    }
}
}  // namespace

void avx2_transpose_vec(const float* src, int K, float* dst) {
    const int nsb = K >> 8;
    for (int sb = 0; sb < nsb; ++sb) {
        const float* s = src + sb * 256;
        float* d = dst + sb * 256;
        for (int b = 0; b < 4; ++b) {
            const float* p = s + b * 64;
            __m256 r0 = _mm256_loadu_ps(p + 0);
            __m256 r1 = _mm256_loadu_ps(p + 8);
            __m256 r2 = _mm256_loadu_ps(p + 16);
            __m256 r3 = _mm256_loadu_ps(p + 24);
            __m256 r4 = _mm256_loadu_ps(p + 32);
            __m256 r5 = _mm256_loadu_ps(p + 40);
            __m256 r6 = _mm256_loadu_ps(p + 48);
            __m256 r7 = _mm256_loadu_ps(p + 56);
            __m256 t0 = _mm256_unpacklo_ps(r0, r1);
            __m256 t1 = _mm256_unpackhi_ps(r0, r1);
            __m256 t2 = _mm256_unpacklo_ps(r2, r3);
            __m256 t3 = _mm256_unpackhi_ps(r2, r3);
            __m256 t4 = _mm256_unpacklo_ps(r4, r5);
            __m256 t5 = _mm256_unpackhi_ps(r4, r5);
            __m256 t6 = _mm256_unpacklo_ps(r6, r7);
            __m256 t7 = _mm256_unpackhi_ps(r6, r7);
            __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44);
            __m256 u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
            __m256 u2 = _mm256_shuffle_ps(t1, t3, 0x44);
            __m256 u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
            __m256 u4 = _mm256_shuffle_ps(t4, t6, 0x44);
            __m256 u5 = _mm256_shuffle_ps(t4, t6, 0xEE);
            __m256 u6 = _mm256_shuffle_ps(t5, t7, 0x44);
            __m256 u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
            _mm256_store_ps(d + 0 * 32 + b * 8, _mm256_permute2f128_ps(u0, u4, 0x20));
            _mm256_store_ps(d + 1 * 32 + b * 8, _mm256_permute2f128_ps(u1, u5, 0x20));
            _mm256_store_ps(d + 2 * 32 + b * 8, _mm256_permute2f128_ps(u2, u6, 0x20));
            _mm256_store_ps(d + 3 * 32 + b * 8, _mm256_permute2f128_ps(u3, u7, 0x20));
            _mm256_store_ps(d + 4 * 32 + b * 8, _mm256_permute2f128_ps(u0, u4, 0x31));
            _mm256_store_ps(d + 5 * 32 + b * 8, _mm256_permute2f128_ps(u1, u5, 0x31));
            _mm256_store_ps(d + 6 * 32 + b * 8, _mm256_permute2f128_ps(u2, u6, 0x31));
            _mm256_store_ps(d + 7 * 32 + b * 8, _mm256_permute2f128_ps(u3, u7, 0x31));
        }
    }
}

void avx2_fwht128(const float* x, float* y, int K) {
    const __m256 norm = _mm256_set1_ps(0.08838834764831845f);
    for (int b = 0; b < K / 128; ++b) {
        __m256 v[16];
        for (int i = 0; i < 16; ++i) {
            __m256 a = _mm256_loadu_ps(x + b * 128 + i * 8);
            __m256 lo = _mm256_moveldup_ps(a), hi = _mm256_movehdup_ps(a);                          // h = 1
            a = _mm256_blend_ps(_mm256_add_ps(lo, hi), _mm256_sub_ps(lo, hi), 0xAA);
            lo = _mm256_shuffle_ps(a, a, 0x44); hi = _mm256_shuffle_ps(a, a, 0xEE);                  // h = 2
            a = _mm256_blend_ps(_mm256_add_ps(lo, hi), _mm256_sub_ps(lo, hi), 0xCC);
            lo = _mm256_permute2f128_ps(a, a, 0x00); hi = _mm256_permute2f128_ps(a, a, 0x11);        // h = 4
            v[i] = _mm256_blend_ps(_mm256_add_ps(lo, hi), _mm256_sub_ps(lo, hi), 0xF0);
        }
        for (int h = 1; h < 16; h <<= 1)
            for (int i = 0; i < 16; i += 2 * h)
                for (int j = i; j < i + h; ++j) {
                    const __m256 a = v[j], c = v[j + h];
                    v[j] = _mm256_add_ps(a, c);
                    v[j + h] = _mm256_sub_ps(a, c);
                }
        for (int i = 0; i < 16; ++i) _mm256_storeu_ps(y + b * 128 + i * 8, _mm256_mul_ps(v[i], norm));
    }
}

void avx2_swiglu(const float* g, const float* u, const uint8_t* sxd, int n, float* out) {
    const __m256 one = _mm256_set1_ps(1.0f), sign = _mm256_set1_ps(-0.0f);
    alignas(32) float tg[8], tu[8], to[8];
    alignas(16) uint16_t th[8];
    for (int i = 0; i < n; i += 8) {
        const int m = n - i < 8 ? n - i : 8;
        __m256 gg, uu, d = one;
        if (m == 8) {
            gg = _mm256_loadu_ps(g + i); uu = _mm256_loadu_ps(u + i);
            if (sxd) d = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sxd + 2 * i)));
        } else {
            for (int k = 0; k < 8; ++k) {
                tg[k] = k < m ? g[i + k] : 0.0f; tu[k] = k < m ? u[i + k] : 0.0f;
                th[k] = sxd && k < m ? static_cast<uint16_t>(sxd[2 * (i + k)] | (sxd[2 * (i + k) + 1] << 8)) : 0x3C00;
            }
            gg = _mm256_load_ps(tg); uu = _mm256_load_ps(tu);
            if (sxd) d = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(th)));
        }
        // q4_expf(-g)
        const __m256 x = _mm256_xor_ps(gg, sign);
        const __m256 nn = _mm256_floor_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(1.44269504088896341f), _mm256_set1_ps(0.5f)));
        const __m256 mn = _mm256_xor_ps(nn, sign);
        __m256 r = _mm256_fmadd_ps(mn, _mm256_set1_ps(0.693359375f), x);
        r = _mm256_fmadd_ps(mn, _mm256_set1_ps(-2.12194440e-4f), r);
        __m256 y = _mm256_set1_ps(1.9875691500E-4f);
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.3981999507E-3f));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.3334519073E-3f));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.1665795894E-2f));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.6666665459E-1f));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(5.0000001201E-1f));
        y = _mm256_add_ps(_mm256_fmadd_ps(y, _mm256_mul_ps(r, r), r), one);
        const __m256i sc = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(nn), _mm256_set1_epi32(127)), 23);
        y = _mm256_mul_ps(y, _mm256_castsi256_ps(sc));
        y = _mm256_blendv_ps(y, _mm256_castsi256_ps(_mm256_set1_epi32(0x7F800000)), _mm256_cmp_ps(x, _mm256_set1_ps(88.7228f), _CMP_GT_OQ));
        y = _mm256_blendv_ps(y, _mm256_setzero_ps(), _mm256_cmp_ps(x, _mm256_set1_ps(-87.3365f), _CMP_LT_OQ));
        y = _mm256_blendv_ps(y, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
        __m256 o = _mm256_mul_ps(_mm256_div_ps(gg, _mm256_add_ps(one, y)), uu);
        if (sxd) o = _mm256_div_ps(o, d);
        if (m == 8) _mm256_storeu_ps(out + i, o);
        else { _mm256_store_ps(to, o); for (int k = 0; k < m; ++k) out[i + k] = to[k]; }
    }
}

void avx2_dot_rows(int code, int sbb, float half, const uint8_t* wbase, int r0, int r1, int nsb, const float* const* x_t_ptrs,
                   int nt, const strata::q4lite::cpu::Rdna23Tables& tab, const uint8_t* e8p, float* out_base, int out_stride,
                   int out_row_base) {
    const size_t row_bytes = static_cast<size_t>(nsb) * static_cast<size_t>(sbb);
    const bool has_half = (half != 0.0f);
    const __m256 vhalf = _mm256_set1_ps(half);

    alignas(32) int32_t qt[8][32];
    alignas(32) int8_t qb[288], tb[256];
    __m256 acc[16][4];

    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = wbase + static_cast<size_t>(r) * row_bytes;
        for (int t = 0; t < nt; ++t) {
            acc[t][0] = _mm256_setzero_ps();
            acc[t][1] = _mm256_setzero_ps();
            acc[t][2] = _mm256_setzero_ps();
            acc[t][3] = _mm256_setzero_ps();
        }
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
            const uint16_t dh = static_cast<uint16_t>(blk[0] | (blk[1] << 8));
            const float D = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(dh))));
            const __m256 eff[4] = {
                _mm256_set1_ps(D * tab.div255[blk[2]]),
                _mm256_set1_ps(D * tab.div255[blk[3]]),
                _mm256_set1_ps(D * tab.div255[blk[4]]),
                _mm256_set1_ps(D * tab.div255[blk[5]]),
            };
            __m256 qf[4][8];
            if (code == 1 || code == 7 || code == 3 || code == 4) {
                q4s_codes_avx2(code, blk + 6, tab, e8p, qb);
                q4s_transpose_codes_avx2(qb, tb);
                _mm_prefetch(reinterpret_cast<const char*>(blk + 768), _MM_HINT_T0);
                for (int j = 0; j < 8; ++j)
                    for (int g = 0; g < 4; ++g) {
                        __m256 v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(tb + 32 * j + 8 * g))));
                        if (has_half) v = _mm256_sub_ps(v, vhalf);
                        qf[g][j] = v;
                    }
            } else {
            q4s_unpack_sb_transposed(code, blk + 6, tab, e8p, qt);
            for (int g = 0; g < 4; ++g) {
                for (int j = 0; j < 8; ++j) {
                    __m256 v = _mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(&qt[j][g * 8])));
                    if (has_half) v = _mm256_sub_ps(v, vhalf);
                    qf[g][j] = v;
                }
            }
            }
            const int sb_off = sb * 256;
            for (int t = 0; t < nt; ++t) {
                const float* xt = x_t_ptrs[t] + sb_off;
                for (int g = 0; g < 4; ++g) {
                    __m256 s = _mm256_setzero_ps();
                    s = _mm256_fmadd_ps(qf[g][0], _mm256_load_ps(xt + 0 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][1], _mm256_load_ps(xt + 1 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][2], _mm256_load_ps(xt + 2 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][3], _mm256_load_ps(xt + 3 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][4], _mm256_load_ps(xt + 4 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][5], _mm256_load_ps(xt + 5 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][6], _mm256_load_ps(xt + 6 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][7], _mm256_load_ps(xt + 7 * 32 + g * 8), s);
                    acc[t][g] = _mm256_fmadd_ps(eff[g], s, acc[t][g]);
                }
            }
        }
        for (int t = 0; t < nt; ++t) {
            const __m256 v16_lo = _mm256_add_ps(acc[t][0], acc[t][2]);
            const __m256 v16_hi = _mm256_add_ps(acc[t][1], acc[t][3]);
            const __m256 v8 = _mm256_add_ps(v16_lo, v16_hi);
            const __m128 v4 = _mm_add_ps(_mm256_castps256_ps128(v8), _mm256_extractf128_ps(v8, 1));
            const __m128 v2 = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
            const __m128 v1 = _mm_add_ss(v2, _mm_shuffle_ps(v2, v2, 1));
            out_base[static_cast<size_t>(t) * out_stride + (r - out_row_base)] = _mm_cvtss_f32(v1);
        }
    }
}

}  // namespace strata::kernels::cpu::q4s
