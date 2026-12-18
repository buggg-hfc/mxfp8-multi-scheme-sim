/*
 * mxfp8_fast_kernel.c
 *
 * Bit-exact C99 + OpenMP acceleration kernels for:
 *   1. h100_tensor_fp8 (unified32 + FP22 E8M13)
 *   2. deepseek_v3_fp8 (128-tile intra FP22 + inter-tile IEEE-754 FP32)
 *   3. deepseek_v3_a5  (128-tile intra A5 3-stage FP32 + inter-tile IEEE-754 FP32)
 *   4. a5_mxfp8        (MXFP8 block32 + 3-stage intra/inter/C + FP32 RNE)
 *   5. a6_mxfp8        (E4M3 block32 + 8 groups of 4 + 4 sequential rounds + FP32 RNE)
 *   6. b200_mxfp8      (MXFP8 block32 + unified32 + FP32 RNE/RZ)
 *
 * Designed for GCC 5.4+ with:
 *   gcc -std=c99 -O3 -fno-fast-math -ffp-contract=off -fopenmp -shared -fPIC
 *
 * Any element whose exact intermediate shift exceeds 125 bits sets fallback[idx] = 1
 * so Python recomputes that exact coordinate with arbitrary-precision integers.
 */
#include <stdint.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__SIZEOF_INT128__)
__extension__ typedef __int128 i128_t;
__extension__ typedef unsigned __int128 u128_t;
#define HAS_INT128 1
#else
typedef int64_t i128_t;
typedef uint64_t u128_t;
#define HAS_INT128 0
#endif

#define ZERO_EXP (-10000)
#define FP22_FRAC_BITS 13
#define FP22_MIN_LSB (-139)
#define FP22_MAX_CARRIER 0x7F7FFC00U
#define FP32_FRAC_BITS 23
#define FP32_MIN_LSB (-149)
#define FP32_MAX_CARRIER 0x7F7FFFFFU

#if HAS_INT128
#define MAX_SAFE_BITS 125
#define I128_BITS 128
#else
#define MAX_SAFE_BITS 61
#define I128_BITS 64
#endif

static inline int bit_length_u64(uint64_t x) {
    return (x == 0ULL) ? 0 : (64 - __builtin_clzll(x));
}

static inline int ctz_u64(uint64_t x) {
    return (x == 0ULL) ? 0 : __builtin_ctzll(x);
}

#if HAS_INT128
static inline int bit_length_u128(u128_t x) {
    uint64_t hi = (uint64_t)(x >> 64);
    if (hi != 0ULL) {
        return 64 + bit_length_u64(hi);
    }
    return bit_length_u64((uint64_t)x);
}

static inline int ctz_u128(u128_t x) {
    if (x == (u128_t)0) {
        return 0;
    }
    uint64_t lo = (uint64_t)x;
    if (lo != 0ULL) {
        return __builtin_ctzll(lo);
    }
    return 64 + __builtin_ctzll((uint64_t)(x >> 64));
}
#else
static inline int bit_length_u128(u128_t x) {
    return bit_length_u64(x);
}

static inline int ctz_u128(u128_t x) {
    return ctz_u64(x);
}
#endif

static inline u128_t abs_i128(i128_t v) {
    return (v < (i128_t)0) ? (u128_t)(-v) : (u128_t)v;
}

static inline i128_t shl_i128(i128_t v, int shift) {
    if (v == (i128_t)0 || shift <= 0) {
        return v;
    }
    u128_t mag = abs_i128(v) << shift;
    return (v < (i128_t)0) ? -(i128_t)mag : (i128_t)mag;
}

static inline uint64_t right_rne_u64(uint64_t mag, int drop) {
    if (drop <= 0) {
        return mag;
    }
    if (drop >= 64) {
        return 0ULL;
    }
    uint64_t kept = mag >> drop;
    uint64_t half = 1ULL << (drop - 1);
    uint64_t lost = mag & ((1ULL << drop) - 1ULL);
    if (lost > half || (lost == half && (kept & 1ULL))) {
        kept += 1ULL;
    }
    return kept;
}

static inline u128_t right_rne_u128(u128_t mag, int drop) {
    if (drop <= 0) {
        return mag;
    }
    if (drop >= I128_BITS) {
        return (u128_t)0;
    }
    u128_t kept = mag >> drop;
    u128_t half = ((u128_t)1) << (drop - 1);
    u128_t lost = mag & ((((u128_t)1) << drop) - (u128_t)1);
    if (lost > half || (lost == half && (kept & (u128_t)1))) {
        kept += (u128_t)1;
    }
    return kept;
}

static inline int64_t shift_rz_i64(int64_t v, int shift) {
    if (v == 0) {
        return 0;
    }
    uint64_t mag = (v < 0) ? (uint64_t)(-v) : (uint64_t)v;
    uint64_t res;
    if (shift >= 0) {
        int s = (shift > 62) ? 62 : shift;
        res = mag << s;
    } else {
        int drop = -shift;
        res = (drop >= 63) ? 0ULL : (mag >> drop);
    }
    return (v < 0) ? -(int64_t)res : (int64_t)res;
}

static inline i128_t shift_rz_i128(i128_t v, int shift) {
    if (v == (i128_t)0) {
        return (i128_t)0;
    }
    u128_t mag = abs_i128(v);
    u128_t res;
    if (shift >= 0) {
        res = mag << shift;
    } else {
        int drop = -shift;
        res = (drop >= I128_BITS) ? (u128_t)0 : (mag >> drop);
    }
    return (v < (i128_t)0) ? -(i128_t)res : (i128_t)res;
}

static inline i128_t shift_rne_i128(i128_t v, int shift) {
    if (v == (i128_t)0) {
        return (i128_t)0;
    }
    u128_t mag = abs_i128(v);
    u128_t res;
    if (shift >= 0) {
        res = mag << shift;
    } else {
        res = right_rne_u128(mag, -shift);
    }
    return (v < (i128_t)0) ? -(i128_t)res : (i128_t)res;
}

static inline uint32_t pack_fp_i64(
    int64_t M,
    int lsb,
    int frac_bits,
    int min_lsb,
    uint32_t max_carrier,
    int rounding_rz,
    int *overflow
) {
    if (M == 0) {
        return 0U;
    }
    uint32_t sign = (M < 0) ? 0x80000000U : 0U;
    uint64_t mag = (M < 0) ? (uint64_t)(-M) : (uint64_t)M;
    int highest = bit_length_u64(mag) - 1;
    int actual_E = highest + lsb;
    int shift_low = 23 - frac_bits;
    uint64_t kept;
    if (actual_E < -126) {
        int drop = min_lsb - lsb;
        if (drop > 0) {
            if (rounding_rz) {
                kept = (drop >= 64) ? 0ULL : (mag >> drop);
            } else {
                kept = right_rne_u64(mag, drop);
            }
        } else {
            kept = mag << (-drop);
        }
        return sign | ((uint32_t)kept << shift_low);
    }
    int drop = highest - frac_bits;
    if (drop > 0) {
        if (rounding_rz) {
            kept = (drop >= 64) ? 0ULL : (mag >> drop);
        } else {
            kept = right_rne_u64(mag, drop);
        }
    } else {
        kept = mag << (-drop);
    }
    if (kept == (1ULL << (frac_bits + 1))) {
        kept >>= 1;
        actual_E += 1;
    }
    if (actual_E > 127) {
        if (!rounding_rz) {
            *overflow = 1;
            return sign | 0x7F800000U;
        }
        return sign | max_carrier;
    }
    return sign | ((uint32_t)(actual_E + 127) << 23)
           | ((uint32_t)(kept - (1ULL << frac_bits)) << shift_low);
}

static inline uint32_t pack_fp_i128(
    i128_t M,
    int lsb,
    int frac_bits,
    int min_lsb,
    uint32_t max_carrier,
    int rounding_rz,
    int *overflow
) {
    if (M == (i128_t)0) {
        return 0U;
    }
    uint32_t sign = (M < (i128_t)0) ? 0x80000000U : 0U;
    u128_t mag = abs_i128(M);
    int highest = bit_length_u128(mag) - 1;
    int actual_E = highest + lsb;
    int shift_low = 23 - frac_bits;
    u128_t kept;
    if (actual_E < -126) {
        int drop = min_lsb - lsb;
        if (drop > 0) {
            if (rounding_rz) {
                kept = (drop >= I128_BITS) ? (u128_t)0 : (mag >> drop);
            } else {
                kept = right_rne_u128(mag, drop);
            }
        } else {
            kept = mag << (-drop);
        }
        return sign | ((uint32_t)kept << shift_low);
    }
    int drop = highest - frac_bits;
    if (drop > 0) {
        if (rounding_rz) {
            kept = (drop >= I128_BITS) ? (u128_t)0 : (mag >> drop);
        } else {
            kept = right_rne_u128(mag, drop);
        }
    } else {
        kept = mag << (-drop);
    }
    if (kept == (((u128_t)1) << (frac_bits + 1))) {
        kept >>= 1;
        actual_E += 1;
    }
    if (actual_E > 127) {
        if (!rounding_rz) {
            *overflow = 1;
            return sign | 0x7F800000U;
        }
        return sign | max_carrier;
    }
    return sign | ((uint32_t)(actual_E + 127) << 23)
           | ((uint32_t)(kept - (((u128_t)1) << frac_bits)) << shift_low);
}

static inline void decode_c_fp22(uint32_t bits, int64_t *M, int *lsb, int *E) {
    int biased = (int)((bits >> 23) & 0xFFU);
    int64_t mag = (int64_t)((bits >> 10) & 0x1FFFU);
    if (biased != 0) {
        mag |= (1LL << FP22_FRAC_BITS);
    }
    *M = (bits & 0x80000000U) ? -mag : mag;
    *lsb = (biased == 0) ? FP22_MIN_LSB : (biased - 140);
    *E = (mag == 0) ? 0 : (bit_length_u64((uint64_t)mag) - 1 + (*lsb));
}

static inline void decode_c_fp32(uint32_t bits, int64_t *M, int *lsb, int *E) {
    int biased = (int)((bits >> 23) & 0xFFU);
    int64_t mag = (int64_t)(bits & 0x7FFFFFU);
    if (biased != 0) {
        mag |= (1LL << FP32_FRAC_BITS);
    }
    *M = (bits & 0x80000000U) ? -mag : mag;
    *lsb = (biased == 0) ? FP32_MIN_LSB : (biased - 150);
    *E = (mag == 0) ? 0 : (bit_length_u64((uint64_t)mag) - 1 + (*lsb));
}

static inline uint32_t add_exact_c_i128(
    i128_t partial,
    int p_lsb,
    uint32_t c_bits,
    int is_fp32,
    int rounding_rz,
    int *overflow,
    int *need_fallback
) {
    int64_t c_m;
    int c_lsb, c_E;
    int frac_bits, min_lsb;
    uint32_t max_carrier;
    if (is_fp32) {
        decode_c_fp32(c_bits, &c_m, &c_lsb, &c_E);
        frac_bits = FP32_FRAC_BITS;
        min_lsb = FP32_MIN_LSB;
        max_carrier = FP32_MAX_CARRIER;
    } else {
        decode_c_fp22(c_bits, &c_m, &c_lsb, &c_E);
        frac_bits = FP22_FRAC_BITS;
        min_lsb = FP22_MIN_LSB;
        max_carrier = FP22_MAX_CARRIER;
    }

    if (partial != (i128_t)0) {
        u128_t pmag = abs_i128(partial);
        int tz = ctz_u128(pmag);
        if (tz > 0) {
            pmag >>= tz;
            partial = (partial < (i128_t)0) ? -(i128_t)pmag : (i128_t)pmag;
            p_lsb += tz;
        }
    }
    if (c_m != 0) {
        uint64_t cmag = (c_m < 0) ? (uint64_t)(-c_m) : (uint64_t)c_m;
        int tz = ctz_u64(cmag);
        if (tz > 0) {
            cmag >>= tz;
            c_m = (c_m < 0) ? -(int64_t)cmag : (int64_t)cmag;
            c_lsb += tz;
        }
    }
    if (partial == (i128_t)0 && c_m == 0) {
        return 0U;
    }
    int grid;
    if (partial != (i128_t)0 && c_m != 0) {
        grid = (p_lsb < c_lsb) ? p_lsb : c_lsb;
    } else if (partial != (i128_t)0) {
        grid = p_lsb;
    } else {
        grid = c_lsb;
    }
    int p_shift = (partial != (i128_t)0) ? (p_lsb - grid) : 0;
    int c_shift = (c_m != 0) ? (c_lsb - grid) : 0;
    int p_width = (partial != (i128_t)0) ? (bit_length_u128(abs_i128(partial)) + p_shift) : 0;
    int c_width = (c_m != 0) ? (bit_length_u64((c_m < 0) ? (uint64_t)(-c_m) : (uint64_t)c_m) + c_shift) : 0;
    if (p_width > MAX_SAFE_BITS || c_width > MAX_SAFE_BITS) {
        *need_fallback = 1;
        return 0U;
    }
    i128_t total = shl_i128(partial, p_shift) + shl_i128((i128_t)c_m, c_shift);
    return pack_fp_i128(total, grid, frac_bits, min_lsb, max_carrier, rounding_rz, overflow);
}

static inline uint32_t unified32_fp22_block(
    const int8_t *am,
    const int8_t *ae,
    const int8_t *bm,
    const int8_t *be,
    const int64_t *au,
    const int64_t *bu,
    uint32_t bits,
    int P,
    int zero_in_align,
    int zero_in_c,
    int rounding_rz,
    int unit_exp_2x,
    int *overflow,
    int *need_fallback
) {
    if (P < 0) {
        i128_t partial = (i128_t)0;
        for (int k = 0; k < 32; ++k) {
            partial += (i128_t)au[k] * (i128_t)bu[k];
        }
        return add_exact_c_i128(partial, unit_exp_2x, bits, 0, rounding_rz, overflow, need_fallback);
    }

    int16_t prod[32];
    int16_t exps[32];
    int common_E = ZERO_EXP;
    for (int k = 0; k < 32; ++k) {
        int p = (int)am[k] * (int)bm[k];
        int e = (int)ae[k] + (int)be[k];
        prod[k] = (int16_t)p;
        exps[k] = (int16_t)e;
        if (zero_in_align || p != 0) {
            if (e > common_E) {
                common_E = e;
            }
        }
    }
    int64_t c_m;
    int c_lsb, c_E;
    decode_c_fp22(bits, &c_m, &c_lsb, &c_E);
    if (zero_in_c || c_m != 0) {
        if (c_E > common_E) {
            common_E = c_E;
        }
    }
    if (common_E == ZERO_EXP) {
        common_E = 0;
    }
    int grid = common_E - P;
    int64_t total = shift_rz_i64(c_m, c_lsb - grid);
    for (int k = 0; k < 32; ++k) {
        total += shift_rz_i64((int64_t)prod[k], (int)exps[k] - 6 - grid);
    }
    return pack_fp_i64(total, grid, FP22_FRAC_BITS, FP22_MIN_LSB, FP22_MAX_CARRIER, rounding_rz, overflow);
}

/* ============================================================================
 * 1. H100 Tensor FP8 (unified32 + FP22)
 * ============================================================================ */
int sim_h100_c(
    const int8_t *a_m,
    const int8_t *a_e,
    const int8_t *b_m_T,
    const int8_t *b_e_T,
    const int64_t *a_u,
    const int64_t *b_u_T,
    int64_t M,
    int64_t N,
    int64_t K,
    int P,
    int zero_in_align,
    int zero_in_c,
    int rounding_rz,
    int unit_exp_2x,
    int num_threads,
    uint32_t *out_bits,
    uint8_t *fallback
) {
    int64_t num_blocks = K / 32;
    int64_t total_out = M * N;
    int overflow = 0;
#ifdef _OPENMP
    int nthreads = (num_threads > 0) ? num_threads : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(nthreads) reduction(|:overflow)
#endif
    for (int64_t idx = 0; idx < total_out; ++idx) {
        int64_t m = idx / N;
        int64_t n = idx - m * N;
        const int8_t *am_row = a_m + m * K;
        const int8_t *ae_row = a_e + m * K;
        const int8_t *bm_row = b_m_T + n * K;
        const int8_t *be_row = b_e_T + n * K;
        const int64_t *au_row = (P < 0) ? (a_u + m * K) : NULL;
        const int64_t *bu_row = (P < 0) ? (b_u_T + n * K) : NULL;
        uint32_t bits = 0U;
        int fb = 0;
        int ov = 0;
        for (int64_t blk = 0; blk < num_blocks; ++blk) {
            int64_t off = blk * 32;
            bits = unified32_fp22_block(
                am_row + off, ae_row + off, bm_row + off, be_row + off,
                (P < 0) ? (au_row + off) : NULL, (P < 0) ? (bu_row + off) : NULL,
                bits, P, zero_in_align, zero_in_c, rounding_rz, unit_exp_2x, &ov, &fb
            );
            if (fb || ov) {
                break;
            }
        }
        out_bits[idx] = bits;
        fallback[idx] = (uint8_t)fb;
        if (ov) {
            overflow = 1;
        }
    }
    return overflow ? -1 : 0;
}

/* ============================================================================
 * 2. DeepSeek-V3 Tile FP8 (tile_k intra FP22 + inter-tile IEEE-754 FP32)
 * ============================================================================ */
int sim_deepseek_v3_c(
    const int8_t *a_m,
    const int8_t *a_e,
    const int8_t *b_m_T,
    const int8_t *b_e_T,
    const int64_t *a_u,
    const int64_t *b_u_T,
    const float *sa_f32,
    const float *sb_f32_T,
    int64_t M_out,
    int64_t N_out,
    int64_t K_pad,
    int64_t a_block_m,
    int64_t b_block_n,
    int64_t tile_k,
    int P,
    int zero_in_align,
    int zero_in_c,
    int rounding_rz,
    int unit_exp_2x,
    int num_threads,
    float *out_fp32,
    uint8_t *fallback
) {
    int64_t num_k_tiles = K_pad / tile_k;
    int64_t sub_blocks = tile_k / 32;
    int64_t total_out = M_out * N_out;
    int overflow = 0;
#ifdef _OPENMP
    int nthreads = (num_threads > 0) ? num_threads : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(nthreads) reduction(|:overflow)
#endif
    for (int64_t idx = 0; idx < total_out; ++idx) {
        int64_t m = idx / N_out;
        int64_t n = idx - m * N_out;
        const int8_t *am_row = a_m + m * K_pad;
        const int8_t *ae_row = a_e + m * K_pad;
        const int8_t *bm_row = b_m_T + n * K_pad;
        const int8_t *be_row = b_e_T + n * K_pad;
        const int64_t *au_row = (P < 0) ? (a_u + m * K_pad) : NULL;
        const int64_t *bu_row = (P < 0) ? (b_u_T + n * K_pad) : NULL;
        const float *sa_row = sa_f32 + (m / a_block_m) * num_k_tiles;
        const float *sb_row = sb_f32_T + (n / b_block_n) * num_k_tiles;

        float acc = 0.0f;
        int fb = 0;
        int ov = 0;
        for (int64_t t = 0; t < num_k_tiles; ++t) {
            int64_t tile_off = t * tile_k;
            uint32_t c_tile_bits = 0U;
            for (int64_t sub = 0; sub < sub_blocks; ++sub) {
                int64_t off = tile_off + sub * 32;
                c_tile_bits = unified32_fp22_block(
                    am_row + off, ae_row + off, bm_row + off, be_row + off,
                    (P < 0) ? (au_row + off) : NULL, (P < 0) ? (bu_row + off) : NULL,
                    c_tile_bits, P, zero_in_align, zero_in_c, rounding_rz, unit_exp_2x, &ov, &fb
                );
                if (fb || ov) {
                    break;
                }
            }
            if (fb || ov) {
                break;
            }
            float c_tile;
            memcpy(&c_tile, &c_tile_bits, sizeof(float));
            float tile_scale = sa_row[t] * sb_row[t];
            float scaled_tile = c_tile * tile_scale;
            acc = acc + scaled_tile;
        }
        out_fp32[idx] = acc;
        fallback[idx] = (uint8_t)fb;
        if (ov) {
            overflow = 1;
        }
    }
    return overflow ? -1 : 0;
}

/* ============================================================================
 * 3. A5 MXFP8 (3-stage intra-16 -> inter-2 -> add C -> FP32 RNE)
 * ============================================================================ */
static inline void a5_group_step1(
    const int8_t *am,
    const int8_t *ae,
    const int8_t *bm,
    const int8_t *be,
    const int64_t *au,
    const int64_t *bu,
    int scale_e,
    int intra_f,
    int zero_intra,
    int unit_exp_2x,
    i128_t *out_M,
    int *out_lsb,
    int *out_emax,
    int *out_has_nz
) {
    int16_t p7_signed[16];
    int16_t exps[16];
    int e_max = ZERO_EXP;
    int has_nz = 0;
    for (int k = 0; k < 16; ++k) {
        int p6 = (int)am[k] * (int)bm[k];
        int mag = (p6 < 0) ? -p6 : p6;
        if (mag != 0) {
            has_nz = 1;
        }
        int e = (int)ae[k] + (int)be[k] + scale_e;
        int high = (mag >= 128) ? 1 : 0;
        int p7 = high ? mag : (mag << 1);
        e += high;
        p7_signed[k] = (int16_t)((p6 < 0) ? -p7 : p7);
        exps[k] = (int16_t)e;
        if (zero_intra || mag != 0) {
            if (e > e_max) {
                e_max = e;
            }
        }
    }
    if (e_max == ZERO_EXP) {
        e_max = 0;
    }
    *out_emax = e_max;
    *out_has_nz = has_nz;

    if (intra_f < 0) {
        i128_t exact_m = (i128_t)0;
        for (int k = 0; k < 16; ++k) {
            exact_m += (i128_t)au[k] * (i128_t)bu[k];
        }
        *out_M = exact_m;
        *out_lsb = scale_e + unit_exp_2x;
        return;
    }

    int64_t total = 0;
    for (int k = 0; k < 16; ++k) {
        total += shift_rz_i64((int64_t)p7_signed[k], (int)exps[k] - 7 - e_max + intra_f);
    }
    *out_M = (i128_t)total;
    *out_lsb = e_max - intra_f;
}

static inline uint32_t a5_block32_step(
    const int8_t *am,
    const int8_t *ae,
    const int8_t *bm,
    const int8_t *be,
    const int64_t *au,
    const int64_t *bu,
    int scale_e,
    uint32_t bits,
    int all_exact,
    int need_units,
    int intra_f,
    int inter_f,
    int c_align_f,
    int group_align_norm,
    int c_rounding,
    int c_base_offset,
    int zero_intra,
    int zero_group,
    int bypass_c_zero,
    int zero_in_c,
    int unit_exp_2x,
    int *ov,
    int *fb
) {
    if (all_exact) {
        i128_t partial = (i128_t)0;
        for (int k = 0; k < 32; ++k) {
            partial += (i128_t)au[k] * (i128_t)bu[k];
        }
        if (bypass_c_zero && partial == (i128_t)0) {
            return bits;
        }
        return add_exact_c_i128(partial, scale_e + unit_exp_2x, bits, 1, 0, ov, fb);
    }

    if (intra_f >= 0 && inter_f >= 0 && c_align_f >= 0 && c_rounding == 0 && c_base_offset == 0) {
        /* Native 64-bit fast path for standard bounded A5 (e.g. I18_G23_C23) */
        int64_t m0 = 0, m1 = 0;
        int e0 = ZERO_EXP, e1 = ZERO_EXP;
        int nz0 = 0, nz1 = 0;
        int16_t p7s[16], exps[16];
        for (int k = 0; k < 16; ++k) {
            int p6 = (int)am[k] * (int)bm[k];
            int mag = (p6 < 0) ? -p6 : p6;
            if (mag != 0) nz0 = 1;
            int e = (int)ae[k] + (int)be[k] + scale_e;
            int high = (mag >= 128) ? 1 : 0;
            int p7 = high ? mag : (mag << 1);
            e += high;
            p7s[k] = (int16_t)((p6 < 0) ? -p7 : p7);
            exps[k] = (int16_t)e;
            if ((zero_intra || mag != 0) && e > e0) e0 = e;
        }
        if (e0 == ZERO_EXP) e0 = 0;
        for (int k = 0; k < 16; ++k) {
            m0 += shift_rz_i64((int64_t)p7s[k], (int)exps[k] - 7 - e0 + intra_f);
        }
        for (int k = 0; k < 16; ++k) {
            int p6 = (int)am[16 + k] * (int)bm[16 + k];
            int mag = (p6 < 0) ? -p6 : p6;
            if (mag != 0) nz1 = 1;
            int e = (int)ae[16 + k] + (int)be[16 + k] + scale_e;
            int high = (mag >= 128) ? 1 : 0;
            int p7 = high ? mag : (mag << 1);
            e += high;
            p7s[k] = (int16_t)((p6 < 0) ? -p7 : p7);
            exps[k] = (int16_t)e;
            if ((zero_intra || mag != 0) && e > e1) e1 = e;
        }
        if (e1 == ZERO_EXP) e1 = 0;
        for (int k = 0; k < 16; ++k) {
            m1 += shift_rz_i64((int64_t)p7s[k], (int)exps[k] - 7 - e1 + intra_f);
        }

        int lsb0 = e0 - intra_f;
        int lsb1 = e1 - intra_f;
        int base0 = e0, base1 = e1;
        if (group_align_norm) {
            if (m0 != 0) base0 = lsb0 + bit_length_u64((m0 < 0) ? (uint64_t)(-m0) : (uint64_t)m0) - 1 - 4;
            if (m1 != 0) base1 = lsb1 + bit_length_u64((m1 < 0) ? (uint64_t)(-m1) : (uint64_t)m1) - 1 - 4;
        }
        int has_exp0 = nz0 || zero_intra;
        int has_exp1 = nz1 || zero_intra;
        int E_max = ZERO_EXP;
        if ((m0 != 0 || (zero_group && has_exp0)) && base0 > E_max) E_max = base0;
        if ((m1 != 0 || (zero_group && has_exp1)) && base1 > E_max) E_max = base1;
        if (E_max == ZERO_EXP) E_max = 0;

        int target_lsb = E_max - inter_f;
        int64_t partial_m = shift_rz_i64(m0, lsb0 - target_lsb) + shift_rz_i64(m1, lsb1 - target_lsb);
        if (bypass_c_zero && partial_m == 0) {
            return bits;
        }
        int64_t c_m;
        int c_lsb, c_E;
        decode_c_fp32(bits, &c_m, &c_lsb, &c_E);
        int c_base = (c_m != 0) ? c_E : 0;
        int common_E = ZERO_EXP;
        if (partial_m != 0) common_E = E_max;
        if ((c_m != 0 || zero_in_c) && c_base > common_E) common_E = c_base;
        if (common_E == ZERO_EXP) common_E = 0;
        int grid = common_E - c_align_f;
        int p_shift = target_lsb - grid;
        int c_shift = c_lsb - grid;
        int p_w = (partial_m != 0) ? (bit_length_u64((partial_m < 0) ? (uint64_t)(-partial_m) : (uint64_t)partial_m) + (p_shift > 0 ? p_shift : 0)) : 0;
        int c_w = (c_m != 0) ? (bit_length_u64((c_m < 0) ? (uint64_t)(-c_m) : (uint64_t)c_m) + (c_shift > 0 ? c_shift : 0)) : 0;
        if (p_w <= 60 && c_w <= 60) {
            int64_t ap = shift_rz_i64(partial_m, p_shift);
            int64_t ac = shift_rz_i64(c_m, c_shift);
            return pack_fp_i64(ap + ac, grid, FP32_FRAC_BITS, FP32_MIN_LSB, FP32_MAX_CARRIER, 0, ov);
        }
        if (p_w <= MAX_SAFE_BITS && c_w <= MAX_SAFE_BITS) {
            i128_t ap = shift_rz_i128((i128_t)partial_m, p_shift);
            i128_t ac = shift_rz_i128((i128_t)c_m, c_shift);
            return pack_fp_i128(ap + ac, grid, FP32_FRAC_BITS, FP32_MIN_LSB, FP32_MAX_CARRIER, 0, ov);
        }
        *fb = 1;
        return 0U;
    }

    /* General A5 path (handles exact stages / align_then_rne / single_rne / custom c_base_offset) */
    /* Step 1: two 16-element groups */
    i128_t M0, M1;
    int lsb0, lsb1, e0, e1, nz0, nz1;
    a5_group_step1(
        am, ae, bm, be,
        need_units ? au : NULL, need_units ? bu : NULL,
        scale_e, intra_f, zero_intra, unit_exp_2x, &M0, &lsb0, &e0, &nz0
    );
    a5_group_step1(
        am + 16, ae + 16, bm + 16, be + 16,
        need_units ? (au + 16) : NULL, need_units ? (bu + 16) : NULL,
        scale_e, intra_f, zero_intra, unit_exp_2x, &M1, &lsb1, &e1, &nz1
    );

    /* Step 2: combine two groups */
    int base0 = e0;
    int base1 = e1;
    if (group_align_norm) {
        if (M0 != (i128_t)0) {
            base0 = lsb0 + bit_length_u128(abs_i128(M0)) - 1 - 4;
        }
        if (M1 != (i128_t)0) {
            base1 = lsb1 + bit_length_u128(abs_i128(M1)) - 1 - 4;
        }
    }
    int has_exp0 = nz0 || zero_intra;
    int has_exp1 = nz1 || zero_intra;
    int E_max = ZERO_EXP;
    if (M0 != (i128_t)0 || (zero_group && has_exp0)) {
        if (base0 > E_max) {
            E_max = base0;
        }
    }
    if (M1 != (i128_t)0 || (zero_group && has_exp1)) {
        if (base1 > E_max) {
            E_max = base1;
        }
    }
    if (E_max == ZERO_EXP) {
        E_max = 0;
    }

    i128_t partial_M;
    int partial_lsb;
    if (inter_f < 0) {
        if (M0 != (i128_t)0) {
            u128_t mag = abs_i128(M0);
            int tz = ctz_u128(mag);
            if (tz > 0) {
                mag >>= tz;
                M0 = (M0 < (i128_t)0) ? -(i128_t)mag : (i128_t)mag;
                lsb0 += tz;
            }
        }
        if (M1 != (i128_t)0) {
            u128_t mag = abs_i128(M1);
            int tz = ctz_u128(mag);
            if (tz > 0) {
                mag >>= tz;
                M1 = (M1 < (i128_t)0) ? -(i128_t)mag : (i128_t)mag;
                lsb1 += tz;
            }
        }
        if (M0 == (i128_t)0 && M1 == (i128_t)0) {
            partial_M = (i128_t)0;
            partial_lsb = 0;
        } else {
            int grid;
            if (M0 != (i128_t)0 && M1 != (i128_t)0) {
                grid = (lsb0 < lsb1) ? lsb0 : lsb1;
            } else if (M0 != (i128_t)0) {
                grid = lsb0;
            } else {
                grid = lsb1;
            }
            int s0 = (M0 != (i128_t)0) ? (lsb0 - grid) : 0;
            int s1 = (M1 != (i128_t)0) ? (lsb1 - grid) : 0;
            int w0 = (M0 != (i128_t)0) ? (bit_length_u128(abs_i128(M0)) + s0) : 0;
            int w1 = (M1 != (i128_t)0) ? (bit_length_u128(abs_i128(M1)) + s1) : 0;
            if (w0 > MAX_SAFE_BITS || w1 > MAX_SAFE_BITS) {
                *fb = 1;
                return 0U;
            }
            partial_M = shl_i128(M0, s0) + shl_i128(M1, s1);
            partial_lsb = grid;
        }
    } else {
        int target_lsb = E_max - inter_f;
        int s0 = lsb0 - target_lsb;
        int s1 = lsb1 - target_lsb;
        int w0 = (M0 != (i128_t)0) ? (bit_length_u128(abs_i128(M0)) + (s0 > 0 ? s0 : 0)) : 0;
        int w1 = (M1 != (i128_t)0) ? (bit_length_u128(abs_i128(M1)) + (s1 > 0 ? s1 : 0)) : 0;
        if (w0 > MAX_SAFE_BITS || w1 > MAX_SAFE_BITS) {
            *fb = 1;
            return 0U;
        }
        partial_M = shift_rz_i128(M0, s0) + shift_rz_i128(M1, s1);
        partial_lsb = target_lsb;
    }

    /* Step 3: add aligned old C -> FP32 RNE */
    if (bypass_c_zero && partial_M == (i128_t)0) {
        return bits;
    }
    if (c_rounding == 2 || c_align_f < 0) {
        return add_exact_c_i128(partial_M, partial_lsb, bits, 1, 0, ov, fb);
    }

    int64_t c_m;
    int c_lsb, c_E;
    decode_c_fp32(bits, &c_m, &c_lsb, &c_E);
    int c_base = 0;
    if (c_m != 0) {
        c_base = c_E + c_base_offset;
    }
    int common_E = ZERO_EXP;
    if (partial_M != (i128_t)0) {
        common_E = E_max;
    }
    if (c_m != 0 || zero_in_c) {
        if (c_base > common_E) {
            common_E = c_base;
        }
    }
    if (common_E == ZERO_EXP) {
        common_E = 0;
    }
    int grid = common_E - c_align_f;
    int p_shift = partial_lsb - grid;
    int c_shift = c_lsb - grid;
    int p_w = (partial_M != (i128_t)0) ? (bit_length_u128(abs_i128(partial_M)) + (p_shift > 0 ? p_shift : 0)) : 0;
    int c_w = (c_m != 0) ? (bit_length_u64((c_m < 0) ? (uint64_t)(-c_m) : (uint64_t)c_m) + (c_shift > 0 ? c_shift : 0)) : 0;
    if (p_w > MAX_SAFE_BITS || c_w > MAX_SAFE_BITS) {
        *fb = 1;
        return 0U;
    }
    i128_t ap, ac;
    if (c_rounding == 0) {
        ap = shift_rz_i128(partial_M, p_shift);
        ac = shift_rz_i128((i128_t)c_m, c_shift);
    } else {
        ap = shift_rne_i128(partial_M, p_shift);
        ac = shift_rne_i128((i128_t)c_m, c_shift);
    }
    return pack_fp_i128(ap + ac, grid, FP32_FRAC_BITS, FP32_MIN_LSB, FP32_MAX_CARRIER, 0, ov);
}

int sim_a5_c(
    const int8_t *a_m,
    const int8_t *a_e,
    const int8_t *b_m_T,
    const int8_t *b_e_T,
    const int64_t *a_u,
    const int64_t *b_u_T,
    const int16_t *a_sc_e,
    const int16_t *b_sc_e_T,
    int64_t M,
    int64_t N,
    int64_t K,
    int intra_f,
    int inter_f,
    int c_align_f,
    int group_align_norm,
    int c_rounding,
    int c_base_offset,
    int zero_intra,
    int zero_group,
    int bypass_c_zero,
    int zero_in_c,
    int unit_exp_2x,
    int num_threads,
    uint32_t *out_bits,
    uint8_t *fallback
) {
    int64_t num_blocks = K / 32;
    int64_t total_out = M * N;
    int all_exact = (intra_f < 0 && inter_f < 0 && (c_align_f < 0 || c_rounding == 2));
    int need_units = (intra_f < 0);
    int overflow = 0;
#ifdef _OPENMP
    int nthreads = (num_threads > 0) ? num_threads : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(nthreads) reduction(|:overflow)
#else
    (void)num_threads;
#endif
    for (int64_t idx = 0; idx < total_out; ++idx) {
        int64_t m = idx / N;
        int64_t n = idx - m * N;
        const int8_t *am_row = a_m + m * K;
        const int8_t *ae_row = a_e + m * K;
        const int8_t *bm_row = b_m_T + n * K;
        const int8_t *be_row = b_e_T + n * K;
        const int64_t *au_row = need_units ? (a_u + m * K) : NULL;
        const int64_t *bu_row = need_units ? (b_u_T + n * K) : NULL;
        const int16_t *asc_row = a_sc_e + m * num_blocks;
        const int16_t *bsc_row = b_sc_e_T + n * num_blocks;

        uint32_t bits = 0U;
        int fb = 0;
        int ov = 0;
        for (int64_t blk = 0; blk < num_blocks; ++blk) {
            int64_t off = blk * 32;
            int scale_e = (int)asc_row[blk] + (int)bsc_row[blk];
            bits = a5_block32_step(
                am_row + off, ae_row + off, bm_row + off, be_row + off,
                need_units ? (au_row + off) : NULL, need_units ? (bu_row + off) : NULL,
                scale_e, bits, all_exact, need_units,
                intra_f, inter_f, c_align_f, group_align_norm, c_rounding, c_base_offset,
                zero_intra, zero_group, bypass_c_zero, zero_in_c, unit_exp_2x,
                &ov, &fb
            );
            if (fb || ov) {
                break;
            }
        }
        /* Match A5 reference normalization of -0.0 -> +0.0 */
        if ((bits & 0x7FFFFFFFU) == 0U) {
            bits = 0U;
        }
        out_bits[idx] = bits;
        fallback[idx] = (uint8_t)fb;
        if (ov) {
            overflow = 1;
        }
    }
    return overflow ? -1 : 0;
}

/* ============================================================================
 * 3b. DeepSeek-V3 Tile FP8 on A5 (tile_k intra A5 FP32 + inter-tile IEEE-754 FP32)
 * ============================================================================ */
int sim_deepseek_v3_a5_c(
    const int8_t *a_m,
    const int8_t *a_e,
    const int8_t *b_m_T,
    const int8_t *b_e_T,
    const int64_t *a_u,
    const int64_t *b_u_T,
    const float *sa_f32,
    const float *sb_f32_T,
    int64_t M_out,
    int64_t N_out,
    int64_t K_pad,
    int64_t a_block_m,
    int64_t b_block_n,
    int64_t tile_k,
    int intra_f,
    int inter_f,
    int c_align_f,
    int group_align_norm,
    int c_rounding,
    int c_base_offset,
    int zero_intra,
    int zero_group,
    int bypass_c_zero,
    int zero_in_c,
    int unit_exp_2x,
    int num_threads,
    float *out_fp32,
    uint8_t *fallback
) {
    int64_t num_k_tiles = K_pad / tile_k;
    int64_t sub_blocks = tile_k / 32;
    int64_t total_out = M_out * N_out;
    int all_exact = (intra_f < 0 && inter_f < 0 && (c_align_f < 0 || c_rounding == 2));
    int need_units = (intra_f < 0);
    int overflow = 0;
#ifdef _OPENMP
    int nthreads = (num_threads > 0) ? num_threads : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(nthreads) reduction(|:overflow)
#else
    (void)num_threads;
#endif
    for (int64_t idx = 0; idx < total_out; ++idx) {
        int64_t m = idx / N_out;
        int64_t n = idx - m * N_out;
        const int8_t *am_row = a_m + m * K_pad;
        const int8_t *ae_row = a_e + m * K_pad;
        const int8_t *bm_row = b_m_T + n * K_pad;
        const int8_t *be_row = b_e_T + n * K_pad;
        const int64_t *au_row = need_units ? (a_u + m * K_pad) : NULL;
        const int64_t *bu_row = need_units ? (b_u_T + n * K_pad) : NULL;
        const float *sa_row = sa_f32 + (m / a_block_m) * num_k_tiles;
        const float *sb_row = sb_f32_T + (n / b_block_n) * num_k_tiles;

        float acc = 0.0f;
        int fb = 0;
        int ov = 0;
        for (int64_t t = 0; t < num_k_tiles; ++t) {
            int64_t tile_off = t * tile_k;
            uint32_t c_tile_bits = 0U;
            for (int64_t sub = 0; sub < sub_blocks; ++sub) {
                int64_t off = tile_off + sub * 32;
                c_tile_bits = a5_block32_step(
                    am_row + off, ae_row + off, bm_row + off, be_row + off,
                    need_units ? (au_row + off) : NULL, need_units ? (bu_row + off) : NULL,
                    0, c_tile_bits, all_exact, need_units,
                    intra_f, inter_f, c_align_f, group_align_norm, c_rounding, c_base_offset,
                    zero_intra, zero_group, bypass_c_zero, zero_in_c, unit_exp_2x,
                    &ov, &fb
                );
                if (fb || ov) {
                    break;
                }
            }
            if (fb || ov) {
                break;
            }
            if ((c_tile_bits & 0x7FFFFFFFU) == 0U) {
                c_tile_bits = 0U;
            }
            float c_tile;
            memcpy(&c_tile, &c_tile_bits, sizeof(float));
            float tile_scale = sa_row[t] * sb_row[t];
            float scaled_tile = c_tile * tile_scale;
            acc = acc + scaled_tile;
        }
        out_fp32[idx] = acc;
        fallback[idx] = (uint8_t)fb;
        if (ov) {
            overflow = 1;
        }
    }
    return overflow ? -1 : 0;
}

/* ============================================================================
 * 4. B200 MXFP8 (unified32 + FP32 RNE/RZ)
 * ============================================================================ */
int sim_b200_c(
    const int8_t *a_m,
    const int8_t *a_e,
    const int8_t *b_m_T,
    const int8_t *b_e_T,
    const int64_t *a_u,
    const int64_t *b_u_T,
    const int16_t *a_sc_e,
    const int16_t *b_sc_e_T,
    int64_t M,
    int64_t N,
    int64_t K,
    int P,
    int zero_in_align,
    int zero_in_c,
    int rounding_rz,
    int unit_exp_2x,
    int num_threads,
    uint32_t *out_bits,
    uint8_t *fallback
) {
    int64_t num_blocks = K / 32;
    int64_t total_out = M * N;
    int overflow = 0;
#ifdef _OPENMP
    int nthreads = (num_threads > 0) ? num_threads : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(nthreads) reduction(|:overflow)
#endif
    for (int64_t idx = 0; idx < total_out; ++idx) {
        int64_t m = idx / N;
        int64_t n = idx - m * N;
        const int8_t *am_row = a_m + m * K;
        const int8_t *ae_row = a_e + m * K;
        const int8_t *bm_row = b_m_T + n * K;
        const int8_t *be_row = b_e_T + n * K;
        const int64_t *au_row = (P < 0) ? (a_u + m * K) : NULL;
        const int64_t *bu_row = (P < 0) ? (b_u_T + n * K) : NULL;
        const int16_t *asc_row = a_sc_e + m * num_blocks;
        const int16_t *bsc_row = b_sc_e_T + n * num_blocks;

        uint32_t bits = 0U;
        int fb = 0;
        int ov = 0;
        for (int64_t blk = 0; blk < num_blocks; ++blk) {
            int64_t off = blk * 32;
            int scale_e = (int)asc_row[blk] + (int)bsc_row[blk];
            if (P < 0) {
                i128_t partial = (i128_t)0;
                for (int k = 0; k < 32; ++k) {
                    partial += (i128_t)au_row[off + k] * (i128_t)bu_row[off + k];
                }
                bits = add_exact_c_i128(partial, scale_e + unit_exp_2x, bits, 1, rounding_rz, &ov, &fb);
                if (fb || ov) {
                    break;
                }
                continue;
            }
            int16_t prod[32];
            int16_t exps[32];
            int common_E = ZERO_EXP;
            for (int k = 0; k < 32; ++k) {
                int p = (int)am_row[off + k] * (int)bm_row[off + k];
                int e = (int)ae_row[off + k] + (int)be_row[off + k] + scale_e;
                prod[k] = (int16_t)p;
                exps[k] = (int16_t)e;
                if (zero_in_align || p != 0) {
                    if (e > common_E) {
                        common_E = e;
                    }
                }
            }
            int64_t c_m;
            int c_lsb, c_E;
            decode_c_fp32(bits, &c_m, &c_lsb, &c_E);
            if (zero_in_c || c_m != 0) {
                if (c_E > common_E) {
                    common_E = c_E;
                }
            }
            if (common_E == ZERO_EXP) {
                common_E = 0;
            }
            int grid = common_E - P;
            int64_t total = shift_rz_i64(c_m, c_lsb - grid);
            for (int k = 0; k < 32; ++k) {
                total += shift_rz_i64((int64_t)prod[k], (int)exps[k] - 6 - grid);
            }
            bits = pack_fp_i64(total, grid, FP32_FRAC_BITS, FP32_MIN_LSB, FP32_MAX_CARRIER, rounding_rz, &ov);
            if (ov) {
                break;
            }
        }
        out_bits[idx] = bits;
        fallback[idx] = (uint8_t)fb;
        if (ov) {
            overflow = 1;
        }
    }
    return overflow ? -1 : 0;
}

/* A6 uses raw S2P6 products and four sequential (two groups + prior) rounds.
 * Even at P40 the S7 accumulator fits in int64. For exact stages se-24 is
 * a common LSB for all E4M3 products, including normalized subnormals. */
static inline uint32_t a6_block32_step(
    const int8_t *am, const int8_t *ae, const int8_t *bm, const int8_t *be,
    int se, uint32_t bits, int intra_f, int inter_f, int c_f, int c_rounding,
    int zero_group, int bypass, int zero_c, int *ov, int *fb
) {
    const int exact_lsb = se - 24;
    int64_t acc = 0;
    int acc_e = 0, acc_lsb = exact_lsb;
    for (int r = 0; r < 4; ++r) {
        int common = (r && (acc || zero_group)) ? acc_e : ZERO_EXP;
        int64_t groups[2] = {0, 0};
        int lsb[2];
        for (int g = 0; g < 2; ++g) {
            int p[4], e[4], ge = ZERO_EXP;
            for (int j = 0; j < 4; ++j) {
                int k = 8*r + 4*g + j;
                p[j] = am[k] * bm[k];
                e[j] = ae[k] + be[k] + se;
                if ((p[j] || zero_group) && e[j] > ge) ge = e[j];
            }
            if (ge == ZERO_EXP) ge = 0;
            lsb[g] = intra_f < 0 ? exact_lsb : ge - intra_f;
            for (int j = 0; j < 4; ++j)
                groups[g] += shift_rz_i64(p[j], e[j] - 6 - lsb[g]);
            if ((groups[g] || zero_group) && ge > common) common = ge;
        }
        if (common == ZERO_EXP) common = 0;
        int grid = inter_f < 0 ? exact_lsb : common - inter_f;
        acc = shift_rz_i64(acc, acc_lsb - grid)
            + shift_rz_i64(groups[0], lsb[0] - grid)
            + shift_rz_i64(groups[1], lsb[1] - grid);
        acc_lsb = grid;
        acc_e = common;
    }
    if (bypass && !acc) return bits;
    if (c_f < 0 || c_rounding == 2)
        return add_exact_c_i128(acc, acc_lsb, bits, 1, 0, ov, fb);

    int64_t cm;
    int ce, clsb;
    decode_c_fp32(bits, &cm, &clsb, &ce);
    int common = (acc || zero_c) ? acc_e : ZERO_EXP;
    if ((cm || zero_c) && ce > common) common = ce;
    if (common == ZERO_EXP) common = 0;
    int grid = common - c_f;
    int64_t ap = c_rounding ? (int64_t)shift_rne_i128(acc, acc_lsb - grid)
                            : shift_rz_i64(acc, acc_lsb - grid);
    int64_t ac = c_rounding ? (int64_t)shift_rne_i128(cm, clsb - grid)
                            : shift_rz_i64(cm, clsb - grid);
    return pack_fp_i64(ap + ac, grid, FP32_FRAC_BITS, FP32_MIN_LSB, FP32_MAX_CARRIER, 0, ov);
}

int sim_a6_c(
    const int8_t *a_m, const int8_t *a_e, const int8_t *b_m_T, const int8_t *b_e_T,
    const int16_t *a_sc_e, const int16_t *b_sc_e_T,
    int64_t M, int64_t N, int64_t K, int intra_f, int inter_f, int c_f,
    int c_rounding, int zero_group, int bypass, int zero_c, int num_threads,
    uint32_t *out_bits, uint8_t *fallback
) {
    int64_t blocks = K / 32;
    int overflow = 0;
#ifdef _OPENMP
    int nthreads = (num_threads > 0) ? num_threads : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(nthreads) reduction(|:overflow)
#else
    (void)num_threads;
#endif
    for (int64_t idx = 0; idx < M*N; ++idx) {
        int64_t m = idx / N, n = idx % N;
        uint32_t bits = 0;
        int ov = 0, fb = 0;
        for (int64_t blk = 0; blk < blocks; ++blk) {
            int64_t i = m*K + blk*32, j = n*K + blk*32;
            int se = a_sc_e[m*blocks+blk] + b_sc_e_T[n*blocks+blk];
            bits = a6_block32_step(a_m+i, a_e+i, b_m_T+j, b_e_T+j, se, bits,
                intra_f, inter_f, c_f, c_rounding, zero_group, bypass, zero_c, &ov, &fb);
            if (ov || fb) break;
        }
        out_bits[idx] = bits;
        fallback[idx] = (uint8_t)fb;
        overflow |= ov;
    }
    return overflow ? -1 : 0;
}
