"""Fused triangle attention for Apple-Silicon GPUs (MPS), via torch.mps.compile_shader.

Drop-in for boltz.model.layers.triangular_attention.primitives._attention(q, k, v, [mask_bias, tri_bias]):

    out[b,i,h,q,:] = softmax_k( (q.k + mask_bias[b,i,0,0,k]) + tri_bias[b,0,h,q,k] ) @ v

Flash-attention style: one threadgroup per (query block, b*i*h); K/V streamed in key blocks through
threadgroup memory; QK^T and PV with simdgroup 8x8 matrix ops; online softmax with fp32 statistics and
fp32 accumulation; bias values read straight from device memory into the score fragments (tri_bias is
shared by every i, so it stays cache-resident). The J x J score matrix is never materialized.

See README section in the report / bench_tri_attn_metal.py for measured timings.
"""
from __future__ import annotations

import torch

D_HEAD = 32

_SRC = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define LOG2E 1.4426950408889634f
#define NEG_BIG (-1.0e30f)

// P (int64 params):
//  0 J, 1 H, 2 tri row stride (padded J), 3 mask row stride per (b*I+i) (padded J)
//  4..8   q strides (b,i,h,j)   [d stride must be 1]
//  8..11  k strides (b,i,h,j)
//  12..15 v strides (b,i,h,j)
//  16..19 out strides (b,i,h,j)
//  20 I
// tri bias: contiguous [B, H, J, TJ] (TJ = padded row stride, multiple of 4)
// mask    : contiguous [B, I, MJ]
template <typename T, typename MT, int NSG, int BK, int RT, bool KT>
kernel void tri_attn(
    device const T* q [[buffer(0)]],
    device const T* k [[buffer(1)]],
    device const T* v [[buffer(2)]],
    device const T* mb [[buffer(3)]],
    device const T* tb [[buffer(4)]],
    device T* out [[buffer(5)]],
    constant long* P [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort tid [[thread_index_in_threadgroup]])
{
    constexpr int D = 32;
    constexpr int NT = NSG * 32;
    constexpr int BQ = NSG * 8 * RT;          // query rows per threadgroup
    constexpr int PAD = 16 / sizeof(MT);
    constexpr int LD = D + PAD;               // row-major [row][d] tiles
    constexpr int LDT = BK + PAD;             // transposed K tile [d][key]
    constexpr int NKT = BK / 8;
    constexpr int KSZ = KT ? D * LDT : BK * LD;
    constexpr int KVSZ = KSZ + BK * LD;
    constexpr int SMEM = (BQ * LD > KVSZ) ? BQ * LD : KVSZ;

    threadgroup MT smem[SMEM];
    threadgroup MT* Ks = smem;
    threadgroup MT* Vs = smem + KSZ;

    const int J = (int)P[0];
    const int H = (int)P[1];
    const int TJ = (int)P[2];
    const int MJ = (int)P[3];
    const int I = (int)P[20];
    const int ih = tgp.y;
    const int i = ih / H;
    const int h = ih - i * H;
    const int b = tgp.z;
    const int q0 = tgp.x * BQ;

    device const T* qp = q + b * P[4] + i * P[5] + h * P[6];
    device const T* kp = k + b * P[8] + i * P[9] + h * P[10];
    device const T* vp = v + b * P[12] + i * P[13] + h * P[14];
    device T* op = out + b * P[16] + i * P[17] + h * P[18];
    device const T* mp = mb + ((long)b * I + i) * MJ;
    device const T* tp = tb + ((long)b * H + h) * (long)J * TJ;
    const int sqj = (int)P[7], skj = (int)P[11], svj = (int)P[15], soj = (int)P[19];

    // ---- stage Q tile (vec4 loads; d is contiguous) ----
    for (int e = tid; e < BQ * D / 4; e += NT) {
        int r = e / (D / 4), c = (e % (D / 4)) * 4;
        int qr = q0 + r;
        vec<T, 4> x = qr < J ? *(device const vec<T, 4>*)(qp + qr * sqj + c) : vec<T, 4>(0);
        #pragma unroll
        for (int u = 0; u < 4; ++u) smem[r * LD + c + u] = MT(x[u]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // simdgroup matrix fragment layout (verified): lane holds (fm, fn) and (fm, fn+1)
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;

    simdgroup_matrix<MT, 8, 8> Qf[RT][4];
    simdgroup_float8x8 O[RT][4];
    float m_i[RT], l_i[RT];
    device const T* trow[RT];
    int row[RT];
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            simdgroup_load(Qf[rt][c], smem + (sg * 8 * RT + rt * 8) * LD + c * 8, LD);
            O[rt][c] = simdgroup_float8x8(0.0f);
        }
        m_i[rt] = NEG_BIG;
        l_i[rt] = 0.0f;
        row[rt] = q0 + sg * 8 * RT + rt * 8 + fm;
        trow[rt] = tp + min(row[rt], J - 1) * TJ + fn;
    }

    for (int k0 = 0; k0 < J; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = tid; e < BK * D / 4; e += NT) {
            int r = e / (D / 4), c = (e % (D / 4)) * 4;
            int kr = k0 + r;
            bool ok = kr < J;
            vec<T, 4> xk = ok ? *(device const vec<T, 4>*)(kp + kr * skj + c) : vec<T, 4>(0);
            vec<T, 4> xv = ok ? *(device const vec<T, 4>*)(vp + kr * svj + c) : vec<T, 4>(0);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (KT) Ks[(c + u) * LDT + r] = MT(xk[u]);
                else    Ks[r * LD + c + u] = MT(xk[u]);
                Vs[r * LD + c + u] = MT(xv[u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // mask bias for this lane's columns (identical for every query row); padded so always in-bounds
        vec<T, 2> mcol[NKT];
        #pragma unroll
        for (int kt = 0; kt < NKT; ++kt)
            mcol[kt] = *(device const vec<T, 2>*)(mp + k0 + kt * 8 + fn);
        const bool full = (k0 + BK) <= J;

        #pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            simdgroup_float8x8 S[NKT];
            #pragma unroll
            for (int kt = 0; kt < NKT; ++kt) {
                S[kt] = simdgroup_float8x8(0.0f);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    simdgroup_matrix<MT, 8, 8> Kt;
                    if (KT) simdgroup_load(Kt, Ks + c * 8 * LDT + kt * 8, LDT);
                    else    simdgroup_load(Kt, Ks + kt * 8 * LD + c * 8, LD, ulong2(0, 0), true);
#ifndef NO_QK
                    simdgroup_multiply_accumulate(S[kt], Qf[rt][c], Kt, S[kt]);
#endif
                }
            }
            float rmax = NEG_BIG;
            #pragma unroll
            for (int kt = 0; kt < NKT; ++kt) {
                thread auto& e = S[kt].thread_elements();
                // padded tri bias row: always in-bounds for col < round_up(J, BK)
#ifndef NO_BIAS
                vec<T, 2> tv = *(device const vec<T, 2>*)(trow[rt] + k0 + kt * 8);
#else
                vec<T, 2> tv = vec<T, 2>(0);
#endif
                #pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    // same association order as the reference: (qk + mask) + tri
                    float s = ((e[jj] + float(mcol[kt][jj])) + float(tv[jj])) * LOG2E;
                    if (!full && (k0 + kt * 8 + fn + jj) >= J) s = NEG_BIG;
                    e[jj] = s;
                    rmax = max(rmax, s);
                }
            }
            rmax = max(rmax, simd_shuffle_xor(rmax, 1));
            rmax = max(rmax, simd_shuffle_xor(rmax, 8));
            float m_new = max(m_i[rt], rmax);
            float fac = exp2(m_i[rt] - m_new);
            float rsum = 0.0f;
            simdgroup_matrix<MT, 8, 8> Pm[NKT];
            #pragma unroll
            for (int kt = 0; kt < NKT; ++kt) {
                thread auto& e = S[kt].thread_elements();
                thread auto& pe = Pm[kt].thread_elements();
                #pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
#ifndef NO_EXP
                    float p = exp2(e[jj] - m_new);
#else
                    float p = e[jj] - m_new;
#endif
                    rsum += p;
                    pe[jj] = MT(p);
                }
            }
            rsum += simd_shuffle_xor(rsum, 1);
            rsum += simd_shuffle_xor(rsum, 8);
            l_i[rt] = l_i[rt] * fac + rsum;
            m_i[rt] = m_new;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                thread auto& oe = O[rt][c].thread_elements();
                oe[0] *= fac;
                oe[1] *= fac;
            }
            #pragma unroll
            for (int kt = 0; kt < NKT; ++kt) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    simdgroup_matrix<MT, 8, 8> Vt;
                    simdgroup_load(Vt, Vs + kt * 8 * LD + c * 8, LD);
#ifndef NO_PV
                    simdgroup_multiply_accumulate(O[rt][c], Pm[kt], Vt, O[rt][c]);
#endif
                }
            }
        }
    }

    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        if (row[rt] < J) {
            float inv = 1.0f / l_i[rt];
            device T* orow = op + row[rt] * soj + fn;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                thread auto& oe = O[rt][c].thread_elements();
                *(device vec<T, 2>*)(orow + c * 8) = vec<T, 2>(T(oe[0] * inv), T(oe[1] * inv));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// v3: no threadgroup memory, no barriers. Every simdgroup owns 8 query rows and pulls its K/V
// fragments straight from device memory (L1/L2 absorb the redundancy between simdgroups).
// DEVLOAD: full key blocks use simdgroup_load from device; otherwise (and always for the tail
// block) fragments are assembled per lane with clamped row indices (clamped keys are masked out).
// ---------------------------------------------------------------------------------------------
template <typename T, typename MT>
inline void frag_rows(thread simdgroup_matrix<MT, 8, 8>& m, device const T* base, int stride,
                      int r0, int c0, int J, short fm, short fn) {
    // element (r, c) = base[min(r0 + r, J-1) * stride + c0 + c]
    thread auto& e = m.thread_elements();
    vec<T, 2> x = *(device const vec<T, 2>*)(base + min(r0 + fm, J - 1) * stride + c0 + fn);
    e[0] = MT(x[0]);
    e[1] = MT(x[1]);
}
template <typename T, typename MT>
inline void frag_rows_t(thread simdgroup_matrix<MT, 8, 8>& m, device const T* base, int stride,
                        int r0, int c0, int J, short fm, short fn) {
    // transposed: element (c, r) = base[min(r0 + r, J-1) * stride + c0 + c]  (r = key, c = d)
    thread auto& e = m.thread_elements();
    e[0] = MT(base[min(r0 + fn, J - 1) * stride + c0 + fm]);
    e[1] = MT(base[min(r0 + fn + 1, J - 1) * stride + c0 + fm]);
}

template <typename T, typename MT, int NSG, int BK, bool DEVLOAD>
kernel void tri_attn_direct(
    device const T* q [[buffer(0)]],
    device const T* k [[buffer(1)]],
    device const T* v [[buffer(2)]],
    device const T* mb [[buffer(3)]],
    device const T* tb [[buffer(4)]],
    device T* out [[buffer(5)]],
    constant long* P [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort tid [[thread_index_in_threadgroup]])
{
    constexpr int NKT = BK / 8;
    constexpr int BQ = NSG * 8;
    const int J = (int)P[0];
    const int H = (int)P[1];
    const int TJ = (int)P[2];
    const int MJ = (int)P[3];
    const int I = (int)P[20];
    const int ih = tgp.y;
    const int i = ih / H;
    const int h = ih - i * H;
    const int b = tgp.z;
    const int r0 = tgp.x * BQ + sg * 8;
    if (r0 >= J) return;   // whole simdgroup idle (uniform per simdgroup; no barriers used)

    device const T* qp = q + b * P[4] + i * P[5] + h * P[6];
    device const T* kp = k + b * P[8] + i * P[9] + h * P[10];
    device const T* vp = v + b * P[12] + i * P[13] + h * P[14];
    device T* op = out + b * P[16] + i * P[17] + h * P[18];
    device const T* mp = mb + ((long)b * I + i) * MJ;
    device const T* tp = tb + ((long)b * H + h) * (long)J * TJ;
    const int sqj = (int)P[7], skj = (int)P[11], svj = (int)P[15], soj = (int)P[19];

    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;

    simdgroup_matrix<MT, 8, 8> Qf[4];
    simdgroup_float8x8 O[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        frag_rows(Qf[c], qp, sqj, r0, c * 8, J, fm, fn);
        O[c] = simdgroup_float8x8(0.0f);
    }
    float m_i = NEG_BIG, l_i = 0.0f;
    const int row = r0 + fm;
    device const T* trow = tp + min(row, J - 1) * TJ + fn;

    for (int k0 = 0; k0 < J; k0 += BK) {
        const bool full = (k0 + BK) <= J;
        vec<T, 2> mcol[NKT];
        vec<T, 2> tv[NKT];
#pragma unroll
        for (int kt = 0; kt < NKT; ++kt) {
            mcol[kt] = *(device const vec<T, 2>*)(mp + k0 + kt * 8 + fn);
#ifndef NO_BIAS
            tv[kt] = *(device const vec<T, 2>*)(trow + k0 + kt * 8);
#else
            tv[kt] = vec<T, 2>(0);
#endif
        }
        simdgroup_float8x8 S[NKT];
#pragma unroll
        for (int kt = 0; kt < NKT; ++kt) {
            S[kt] = simdgroup_float8x8(0.0f);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                simdgroup_matrix<MT, 8, 8> Kt;
                if constexpr (DEVLOAD && is_same<T, MT>::value) {
                    if (full) simdgroup_load(Kt, kp + (k0 + kt * 8) * skj + c * 8, skj, ulong2(0, 0), true);
                    else frag_rows_t(Kt, kp, skj, k0 + kt * 8, c * 8, J, fm, fn);
                } else {
                    frag_rows_t(Kt, kp, skj, k0 + kt * 8, c * 8, J, fm, fn);
                }
                simdgroup_multiply_accumulate(S[kt], Qf[c], Kt, S[kt]);
            }
        }
        float rmax = NEG_BIG;
#pragma unroll
        for (int kt = 0; kt < NKT; ++kt) {
            thread auto& e = S[kt].thread_elements();
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                float s = ((e[jj] + float(mcol[kt][jj])) + float(tv[kt][jj])) * LOG2E;
                if (!full && (k0 + kt * 8 + fn + jj) >= J) s = NEG_BIG;
                e[jj] = s;
                rmax = max(rmax, s);
            }
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, 1));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8));
        const float m_new = max(m_i, rmax);
        const float fac = exp2(m_i - m_new);
        float rsum = 0.0f;
        simdgroup_matrix<MT, 8, 8> Pm[NKT];
#pragma unroll
        for (int kt = 0; kt < NKT; ++kt) {
            thread auto& e = S[kt].thread_elements();
            thread auto& pe = Pm[kt].thread_elements();
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                float p = exp2(e[jj] - m_new);
                rsum += p;
                pe[jj] = MT(p);
            }
        }
        rsum += simd_shuffle_xor(rsum, 1);
        rsum += simd_shuffle_xor(rsum, 8);
        l_i = l_i * fac + rsum;
        m_i = m_new;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            thread auto& oe = O[c].thread_elements();
            oe[0] *= fac;
            oe[1] *= fac;
        }
#pragma unroll
        for (int kt = 0; kt < NKT; ++kt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                simdgroup_matrix<MT, 8, 8> Vt;
                if constexpr (DEVLOAD && is_same<T, MT>::value) {
                    if (full) simdgroup_load(Vt, vp + (k0 + kt * 8) * svj + c * 8, svj);
                    else frag_rows(Vt, vp, svj, k0 + kt * 8, c * 8, J, fm, fn);
                } else {
                    frag_rows(Vt, vp, svj, k0 + kt * 8, c * 8, J, fm, fn);
                }
                simdgroup_multiply_accumulate(O[c], Pm[kt], Vt, O[c]);
            }
        }
    }

    if (row < J) {
        const float inv = 1.0f / l_i;
        device T* orow = op + row * soj + fn;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            thread auto& oe = O[c].thread_elements();
            *(device vec<T, 2>*)(orow + c * 8) = vec<T, 2>(T(oe[0] * inv), T(oe[1] * inv));
        }
    }
}

#define INSTD(NAME, T, MT, NSG, BK, DL) \
template [[host_name(NAME)]] kernel void tri_attn_direct<T, MT, NSG, BK, DL>( \
    device const T*, device const T*, device const T*, device const T*, device const T*, device T*, \
    constant long*, uint3, ushort, ushort, ushort);

#define INSTD_ALL(TN, T, MTN, MT) \
INSTD("td_" TN "_" MTN "_4_8_0", T, MT, 4, 8, false) \
INSTD("td_" TN "_" MTN "_4_16_0", T, MT, 4, 16, false) \
INSTD("td_" TN "_" MTN "_4_16_1", T, MT, 4, 16, true) \
INSTD("td_" TN "_" MTN "_4_32_0", T, MT, 4, 32, false) \
INSTD("td_" TN "_" MTN "_4_32_1", T, MT, 4, 32, true) \
INSTD("td_" TN "_" MTN "_2_16_1", T, MT, 2, 16, true) \
INSTD("td_" TN "_" MTN "_1_16_1", T, MT, 1, 16, true) \
INSTD("td_" TN "_" MTN "_8_16_1", T, MT, 8, 16, true) \
INSTD("td_" TN "_" MTN "_4_8_1", T, MT, 4, 8, true) \
INSTD("td_" TN "_" MTN "_2_32_1", T, MT, 2, 32, true) \
INSTD("td_" TN "_" MTN "_8_32_1", T, MT, 8, 32, true)

INSTD_ALL("f32", float, "f32", float)
INSTD_ALL("bf16", bfloat, "f32", float)
INSTD_ALL("bf16", bfloat, "bf16", bfloat)
INSTD_ALL("f16", half, "f32", float)
INSTD_ALL("f16", half, "f16", half)

// ---------------------------------------------------------------------------------------------
// v4: v2 (threadgroup-staged K/V, K stored transposed) + software pipelining: the next key block's
// K/V (and this lane's tri-bias / mask values) are fetched into registers before the current block
// is computed, so global-memory latency overlaps the matrix work. DB=true double-buffers the
// threadgroup tiles (one barrier per key block instead of two).
// ---------------------------------------------------------------------------------------------
template <typename T, typename MT, int NSG, int BK, bool DB>
kernel void tri_attn_pf(
    device const T* q [[buffer(0)]],
    device const T* k [[buffer(1)]],
    device const T* v [[buffer(2)]],
    device const T* mb [[buffer(3)]],
    device const T* tb [[buffer(4)]],
    device T* out [[buffer(5)]],
    constant long* P [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort tid [[thread_index_in_threadgroup]])
{
    constexpr int D = 32;
    constexpr int NT = NSG * 32;
    constexpr int BQ = NSG * 8;
    constexpr int PAD = 16 / sizeof(MT);
    constexpr int LD = D + PAD;               // V tile [key][d]
    constexpr int LDT = BK + PAD;             // K tile transposed [d][key]
    constexpr int NKT = BK / 8;
    constexpr int KSZ = D * LDT;
    constexpr int KVSZ = KSZ + BK * LD;
    constexpr int NBUF = DB ? 2 : 1;
    constexpr int SMEM = (BQ * LD > NBUF * KVSZ) ? BQ * LD : NBUF * KVSZ;
    constexpr int NV4 = BK * D / 4;           // vec4 per tile
    constexpr int NPT = (NV4 + NT - 1) / NT;  // vec4 per thread per tile

    threadgroup MT smem[SMEM];

    const int J = (int)P[0];
    const int H = (int)P[1];
    const int TJ = (int)P[2];
    const int MJ = (int)P[3];
    const int I = (int)P[20];
    const int ih = tgp.y;
    const int i = ih / H;
    const int h = ih - i * H;
    const int b = tgp.z;
    const int q0 = tgp.x * BQ;

    device const T* qp = q + b * P[4] + i * P[5] + h * P[6];
    device const T* kp = k + b * P[8] + i * P[9] + h * P[10];
    device const T* vp = v + b * P[12] + i * P[13] + h * P[14];
    device T* op = out + b * P[16] + i * P[17] + h * P[18];
    device const T* mp = mb + ((long)b * I + i) * MJ;
    device const T* tp = tb + ((long)b * H + h) * (long)J * TJ;
    const int sqj = (int)P[7], skj = (int)P[11], svj = (int)P[15], soj = (int)P[19];

    for (int e = tid; e < BQ * D / 4; e += NT) {
        int r = e / (D / 4), c = (e % (D / 4)) * 4;
        int qr = min(q0 + r, J - 1);
        vec<T, 4> x = *(device const vec<T, 4>*)(qp + qr * sqj + c);
#pragma unroll
        for (int u = 0; u < 4; ++u) smem[r * LD + c + u] = MT(x[u]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;

    simdgroup_matrix<MT, 8, 8> Qf[4];
    simdgroup_float8x8 O[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        simdgroup_load(Qf[c], smem + (sg * 8) * LD + c * 8, LD);
        O[c] = simdgroup_float8x8(0.0f);
    }
    float m_i = NEG_BIG, l_i = 0.0f;
    const int row = q0 + sg * 8 + fm;
    device const T* trow = tp + min(row, J - 1) * TJ + fn;

    // register prefetch buffers
    vec<T, 4> xk[NPT], xv[NPT];
    vec<T, 2> tv[NKT], mc[NKT];
    auto fetch = [&](int kb) {
#pragma unroll
        for (int n = 0; n < NPT; ++n) {
            int e = tid + n * NT;
            if (NV4 % NT == 0 || e < NV4) {
                int r = e / (D / 4), c = (e % (D / 4)) * 4;
                int kr = min(kb + r, J - 1);       // clamped rows are masked out below
                xk[n] = *(device const vec<T, 4>*)(kp + kr * skj + c);
                xv[n] = *(device const vec<T, 4>*)(vp + kr * svj + c);
            }
        }
#pragma unroll
        for (int kt = 0; kt < NKT; ++kt) {
            tv[kt] = *(device const vec<T, 2>*)(trow + kb + kt * 8);
            mc[kt] = *(device const vec<T, 2>*)(mp + kb + kt * 8 + fn);
        }
    };
    auto stash = [&](threadgroup MT* buf) {
#ifdef NO_STASH
        return;
#endif
        threadgroup MT* Ks = buf;
        threadgroup MT* Vs = buf + KSZ;
#pragma unroll
        for (int n = 0; n < NPT; ++n) {
            int e = tid + n * NT;
            if (NV4 % NT == 0 || e < NV4) {
                int r = e / (D / 4), c = (e % (D / 4)) * 4;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    Ks[(c + u) * LDT + r] = MT(xk[n][u]);
                    Vs[r * LD + c + u] = MT(xv[n][u]);
                }
            }
        }
    };

    fetch(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);   // Q staging area is reused
    stash(smem);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int it = 0;
    for (int k0 = 0; k0 < J; k0 += BK, ++it) {
        threadgroup MT* buf = smem + (DB ? (it & 1) * KVSZ : 0);
        threadgroup MT* Ks = buf;
        threadgroup MT* Vs = buf + KSZ;
        // bias values for this block were prefetched; copy before the next fetch overwrites them
        float bsum[NKT][2];
        const bool full = (k0 + BK) <= J;
#pragma unroll
        for (int kt = 0; kt < NKT; ++kt) {
            bsum[kt][0] = float(mc[kt][0]); bsum[kt][1] = float(mc[kt][1]);
        }
        vec<T, 2> tcur[NKT];
#pragma unroll
        for (int kt = 0; kt < NKT; ++kt) tcur[kt] = tv[kt];
        const bool more = (k0 + BK) < J;
#ifndef NO_FETCH
        if (more) fetch(k0 + BK);
#endif

        simdgroup_float8x8 S[NKT];
#pragma unroll
        for (int kt = 0; kt < NKT; ++kt) {
            S[kt] = simdgroup_float8x8(0.0f);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#ifdef NO_FRAGLOAD
                simdgroup_matrix<MT, 8, 8> Kt = Qf[(c + kt) & 3];
#else
                simdgroup_matrix<MT, 8, 8> Kt;
                simdgroup_load(Kt, Ks + c * 8 * LDT + kt * 8, LDT);
#endif
#ifdef HALF_MMA
                if (c < 2)
#endif
#ifndef NO_MMA
                simdgroup_multiply_accumulate(S[kt], Qf[c], Kt, S[kt]);
#else
                { thread auto& se = S[kt].thread_elements(); thread auto& ke = Kt.thread_elements(); se[0] += float(ke[0]); se[1] += float(ke[1]); }
#endif
            }
        }
        float rmax = NEG_BIG;
#pragma unroll
        for (int kt = 0; kt < NKT; ++kt) {
            thread auto& e = S[kt].thread_elements();
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                float s = ((e[jj] + bsum[kt][jj]) + float(tcur[kt][jj])) * LOG2E;
                if (!full && (k0 + kt * 8 + fn + jj) >= J) s = NEG_BIG;
                e[jj] = s;
                rmax = max(rmax, s);
            }
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, 1));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8));
        const float m_new = max(m_i, rmax);
        const float fac = exp2(m_i - m_new);
        float rsum = 0.0f;
        simdgroup_matrix<MT, 8, 8> Pm[NKT];
#pragma unroll
        for (int kt = 0; kt < NKT; ++kt) {
            thread auto& e = S[kt].thread_elements();
            thread auto& pe = Pm[kt].thread_elements();
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
#ifdef NO_EXP
                float p = e[jj] - m_new;
#else
                float p = exp2(e[jj] - m_new);
#endif
                rsum += p;
                pe[jj] = MT(p);
            }
        }
        rsum += simd_shuffle_xor(rsum, 1);
        rsum += simd_shuffle_xor(rsum, 8);
        l_i = l_i * fac + rsum;
        m_i = m_new;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            thread auto& oe = O[c].thread_elements();
            oe[0] *= fac;
            oe[1] *= fac;
        }
#pragma unroll
        for (int kt = 0; kt < NKT; ++kt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#ifdef NO_FRAGLOAD
                simdgroup_matrix<MT, 8, 8> Vt = Qf[(c + kt + 1) & 3];
#else
                simdgroup_matrix<MT, 8, 8> Vt;
                simdgroup_load(Vt, Vs + kt * 8 * LD + c * 8, LD);
#endif
#ifdef HALF_MMA
                if (c < 2)
#endif
#ifndef NO_MMA
                simdgroup_multiply_accumulate(O[c], Pm[kt], Vt, O[c]);
#else
                { thread auto& oe = O[c].thread_elements(); thread auto& pe = Pm[kt].thread_elements(); thread auto& ve = Vt.thread_elements(); oe[0] += float(pe[0]*ve[0]); oe[1] += float(pe[1]*ve[1]); }
#endif
            }
        }
        if (DB) {
            if (more) stash(smem + ((it + 1) & 1) * KVSZ);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (more) stash(smem);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (row < J) {
        const float inv = 1.0f / l_i;
        device T* orow = op + row * soj + fn;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            thread auto& oe = O[c].thread_elements();
            *(device vec<T, 2>*)(orow + c * 8) = vec<T, 2>(T(oe[0] * inv), T(oe[1] * inv));
        }
    }
}

#define INSTP(NAME, T, MT, NSG, BK, DB) \
template [[host_name(NAME)]] kernel void tri_attn_pf<T, MT, NSG, BK, DB>( \
    device const T*, device const T*, device const T*, device const T*, device const T*, device T*, \
    constant long*, uint3, ushort, ushort, ushort);

#define INSTP_ALL(TN, T, MTN, MT) \
INSTP("tp_" TN "_" MTN "_4_16_0", T, MT, 4, 16, false) \
INSTP("tp_" TN "_" MTN "_4_16_1", T, MT, 4, 16, true) \
INSTP("tp_" TN "_" MTN "_2_16_0", T, MT, 2, 16, false) \
INSTP("tp_" TN "_" MTN "_2_16_1", T, MT, 2, 16, true) \
INSTP("tp_" TN "_" MTN "_8_16_1", T, MT, 8, 16, true) \
INSTP("tp_" TN "_" MTN "_4_32_1", T, MT, 4, 32, true) \
INSTP("tp_" TN "_" MTN "_4_8_1", T, MT, 4, 8, true) \
INSTP("tp_" TN "_" MTN "_8_8_1", T, MT, 8, 8, true)

INSTP_ALL("f32", float, "f32", float)
INSTP_ALL("bf16", bfloat, "f32", float)
INSTP_ALL("bf16", bfloat, "bf16", bfloat)
INSTP_ALL("f16", half, "f32", float)
INSTP_ALL("f16", half, "f16", half)

#define INST(NAME, T, MT, NSG, BK, RT, KT) \
template [[host_name(NAME)]] kernel void tri_attn<T, MT, NSG, BK, RT, KT>( \
    device const T*, device const T*, device const T*, device const T*, device const T*, device T*, \
    constant long*, uint3, ushort, ushort, ushort);

#define INST_ALL(TN, T, MTN, MT) \
INST("ta_" TN "_" MTN "_4_32_1_0", T, MT, 4, 32, 1, false) \
INST("ta_" TN "_" MTN "_4_32_1_1", T, MT, 4, 32, 1, true) \
INST("ta_" TN "_" MTN "_8_32_1_0", T, MT, 8, 32, 1, false) \
INST("ta_" TN "_" MTN "_8_32_1_1", T, MT, 8, 32, 1, true) \
INST("ta_" TN "_" MTN "_4_32_2_0", T, MT, 4, 32, 2, false) \
INST("ta_" TN "_" MTN "_4_32_2_1", T, MT, 4, 32, 2, true) \
INST("ta_" TN "_" MTN "_8_32_2_1", T, MT, 8, 32, 2, true) \
INST("ta_" TN "_" MTN "_4_64_1_1", T, MT, 4, 64, 1, true) \
INST("ta_" TN "_" MTN "_8_64_1_1", T, MT, 8, 64, 1, true) \
INST("ta_" TN "_" MTN "_2_32_2_1", T, MT, 2, 32, 2, true) \
INST("ta_" TN "_" MTN "_4_16_1_1", T, MT, 4, 16, 1, true) \
INST("ta_" TN "_" MTN "_8_16_1_1", T, MT, 8, 16, 1, true) \
INST("ta_" TN "_" MTN "_4_16_1_0", T, MT, 4, 16, 1, false) \
INST("ta_" TN "_" MTN "_2_16_1_1", T, MT, 2, 16, 1, true) \
INST("ta_" TN "_" MTN "_16_16_1_1", T, MT, 16, 16, 1, true) \
INST("ta_" TN "_" MTN "_4_16_2_1", T, MT, 4, 16, 2, true) \
INST("ta_" TN "_" MTN "_2_16_2_1", T, MT, 2, 16, 2, true) \
INST("ta_" TN "_" MTN "_4_8_1_1", T, MT, 4, 8, 1, true) \
INST("ta_" TN "_" MTN "_8_8_1_1", T, MT, 8, 8, 1, true) \
INST("ta_" TN "_" MTN "_4_8_2_1", T, MT, 4, 8, 2, true)

INST_ALL("f32", float, "f32", float)
INST_ALL("bf16", bfloat, "f32", float)
INST_ALL("bf16", bfloat, "bf16", bfloat)
INST_ALL("f16", half, "f32", float)
INST_ALL("f16", half, "f16", half)
"""

_LIB = {}


def _lib(defines=""):
    if defines not in _LIB:
        _LIB[defines] = torch.mps.compile_shader(defines + _SRC)
    return _LIB[defines]


_DT = {torch.float32: "f32", torch.bfloat16: "bf16", torch.float16: "f16"}

# default config per input dtype: (matrix dtype, NSG, BK, RT, K-transposed-in-smem)
DEFAULT_CFG = {
    torch.float32: ("f32", 8, 32, 1, 1),
    torch.bfloat16: ("bf16", 8, 32, 1, 1),
    torch.float16: ("f16", 8, 32, 1, 1),
}


def _round_up(x, m):
    return (x + m - 1) // m * m


def _qkv_ok(t):
    # kernel needs a unit-stride, 16-byte-aligned head dim (vec4 loads)
    st = t.stride()
    return st[-1] == 1 and all(s % 4 == 0 for s in st[:-1]) and t.storage_offset() % 4 == 0


def tri_attention_fused(q, k, v, mask_bias, tri_bias, cfg=None, out_layout="jh", _defines=""):
    """Drop-in for _attention(q, k, v, [mask_bias, tri_bias]).

    q, k, v  : [B, I, H, J, D] with D == 32, any strides with unit stride on D (else copied).
    mask_bias: broadcastable to [B, I, 1, 1, J].
    tri_bias : broadcastable to [B, 1, H, J, J].
    Returns [B, I, H, J, D] in q.dtype (fp32 / fp16 / bf16; accumulation always fp32).

    out_layout="jh" (default) returns a [B,I,H,J,D] view of a contiguous [B,I,J,H,D] buffer, which is
    exactly the layout Attention.forward wants next (it immediately does o.transpose(-2, -3)).
    out_layout="hj" returns a contiguous [B,I,H,J,D] tensor like the reference.
    """
    B, I, H, J, D = q.shape
    assert D == D_HEAD, f"kernel is specialised for D={D_HEAD}"
    assert q.device.type == "mps"
    dt = q.dtype
    cfg = cfg or DEFAULT_CFG[dt]
    direct = cfg[0] in ("td", "tp")
    if direct:
        _, mt, nsg, bk, dl = cfg
        rt, kt = 1, dl
    else:
        mt, nsg, bk, rt, kt = cfg
    q, k, v = (t if (t.dtype == dt and _qkv_ok(t)) else t.to(dt).contiguous() for t in (q, k, v))

    # Bias operands: tiny (B*I*J and B*H*J*J), re-laid out with a padded key stride so the kernel can
    # do aligned 2-wide loads without bounds checks (padding is never used for valid columns).
    Jp = _round_up(J, max(bk, 8))
    tb = torch.empty((B, H, J, Jp), device=q.device, dtype=dt)
    tb[..., :J] = tri_bias.expand(B, 1, H, J, J)[:, 0]
    mb = torch.empty((B, I, Jp), device=q.device, dtype=dt)
    mb[..., :J] = mask_bias.expand(B, I, 1, 1, J)[:, :, 0, 0]
    if Jp > J:
        tb[..., J:] = 0
        mb[..., J:] = 0

    if out_layout == "jh":
        out = torch.empty((B, I, J, H, D), device=q.device, dtype=dt).transpose(-2, -3)
    else:
        out = torch.empty((B, I, H, J, D), device=q.device, dtype=dt)
    if direct:
        name = f"{cfg[0]}_{_DT[dt]}_{mt}_{nsg}_{bk}_{int(dl)}"
    else:
        name = f"ta_{_DT[dt]}_{mt}_{nsg}_{bk}_{rt}_{int(kt)}"
    s4 = lambda t: list(t.stride()[:4])
    P = [J, H, Jp, Jp] + s4(q) + s4(k) + s4(v) + s4(out) + [I]
    bq = nsg * 8 * rt
    nqb = (J + bq - 1) // bq
    fn = getattr(_lib(_defines), name)
    fn(q, k, v, mb, tb, out, P, threads=(nqb * nsg * 32, I * H, B), group_size=(nsg * 32, 1, 1))
    return out
