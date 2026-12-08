"""Fused triangle attention for Apple-Silicon GPUs (MPS), via torch.mps.compile_shader.

Drop-in for boltz.model.layers.triangular_attention.primitives._attention(q, k, v, [mask_bias, tri_bias]):

    out[b,i,h,q,:] = softmax_k( q.k + mask_bias[b,i,0,0,k] + tri_bias[b,0,h,q,k] ) @ v

Flash-attention style: one threadgroup per (b, i*H+h, query block); K/V streamed in blocks through
threadgroup memory; QK^T and PV with simdgroup 8x8 matrix ops; online softmax with fp32 statistics
and fp32 accumulation; biases read directly from device memory (tri_bias is shared by every i, so it
stays cache-resident). The J x J score matrix is never materialized.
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
//  0 J, 1 H,
//  2..6   q strides (b,i,h,j,d)
//  7..11  k strides
//  12..16 v strides
//  17..19 mask strides (b,i,k)
//  20..23 tri strides (b,h,q,k)
//  24..28 out strides (b,i,h,j,d)
template <typename T, typename MT, int NSG, int BK, int RT>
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
    constexpr int BQ = NSG * 8 * RT;          // query rows per threadgroup (RT row tiles per simdgroup)
    constexpr int PAD = 16 / sizeof(MT);
    constexpr int LD = D + PAD;
    constexpr int NKT = BK / 8;

    threadgroup MT Qs[BQ * LD];
    threadgroup MT Ks[BK * LD];
    threadgroup MT Vs[BK * LD];

    const int J = (int)P[0];
    const int H = (int)P[1];
    const int ih = tgp.y;
    const int i = ih / H;
    const int h = ih - i * H;
    const int b = tgp.z;
    const int q0 = tgp.x * BQ;

    device const T* qp = q + b * P[2] + i * P[3] + h * P[4];
    device const T* kp = k + b * P[7] + i * P[8] + h * P[9];
    device const T* vp = v + b * P[12] + i * P[13] + h * P[14];
    device const T* mp = mb + b * P[17] + i * P[18];
    device const T* tp = tb + b * P[20] + h * P[21];
    device T* op = out + b * P[24] + i * P[25] + h * P[26];
    const long sqj = P[5], sqd = P[6];
    const long skj = P[10], skd = P[11];
    const long svj = P[15], svd = P[16];
    const long smk = P[19];
    const long stq = P[22], stk = P[23];
    const long soj = P[27], sod = P[28];

    // ---- stage Q tile ----
    for (int e = tid; e < BQ * D; e += NT) {
        int r = e / D, c = e % D;
        int qr = q0 + r;
        Qs[r * LD + c] = qr < J ? MT(qp[qr * sqj + c * sqd]) : MT(0);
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
    for (int rt = 0; rt < RT; ++rt) {
        for (int c = 0; c < 4; ++c) {
            simdgroup_load(Qf[rt][c], Qs + (sg * 8 * RT + rt * 8) * LD + c * 8, LD);
            O[rt][c] = simdgroup_float8x8(0.0f);
        }
        m_i[rt] = NEG_BIG;
        l_i[rt] = 0.0f;
        row[rt] = q0 + sg * 8 * RT + rt * 8 + fm;
        trow[rt] = tp + min(row[rt], J - 1) * stq;
    }

    for (int k0 = 0; k0 < J; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifndef NO_KVLOAD
        for (int e = tid; e < BK * D; e += NT) {
            int r = e / D, c = e % D;
            int kr = k0 + r;
            bool ok = kr < J;
            Ks[r * LD + c] = ok ? MT(kp[kr * skj + c * skd]) : MT(0);
            Vs[r * LD + c] = ok ? MT(vp[kr * svj + c * svd]) : MT(0);
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // mask bias for this lane's columns (same for every query row)
        float mcol[NKT][2];
        bool cok[NKT][2];
        for (int kt = 0; kt < NKT; ++kt)
            for (int jj = 0; jj < 2; ++jj) {
                int col = k0 + kt * 8 + fn + jj;
                cok[kt][jj] = col < J;
                mcol[kt][jj] = col < J ? float(mp[col * smk]) : 0.0f;
            }

        for (int rt = 0; rt < RT; ++rt) {
            simdgroup_float8x8 S[NKT];
            for (int kt = 0; kt < NKT; ++kt) {
                S[kt] = simdgroup_float8x8(0.0f);
                for (int c = 0; c < 4; ++c) {
                    simdgroup_matrix<MT, 8, 8> Kt;
                    simdgroup_load(Kt, Ks + kt * 8 * LD + c * 8, LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(S[kt], Qf[rt][c], Kt, S[kt]);
                }
            }
            float rmax = NEG_BIG;
            for (int kt = 0; kt < NKT; ++kt) {
                thread auto& e = S[kt].thread_elements();
                for (int jj = 0; jj < 2; ++jj) {
                    int col = k0 + kt * 8 + fn + jj;
                    float s;
                    if (cok[kt][jj]) {
                        // same association order as the reference: (qk + mask) + tri
#ifndef NO_BIAS
                        s = (e[jj] + mcol[kt][jj]) + float(trow[rt][col * stk]);
#else
                        s = e[jj];
#endif
                        s *= LOG2E;
                    } else {
                        s = NEG_BIG;
                    }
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
            for (int kt = 0; kt < NKT; ++kt) {
                thread auto& e = S[kt].thread_elements();
                thread auto& pe = Pm[kt].thread_elements();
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
            for (int c = 0; c < 4; ++c) {
                thread auto& oe = O[rt][c].thread_elements();
                oe[0] *= fac;
                oe[1] *= fac;
            }
#ifndef NO_PV
            for (int kt = 0; kt < NKT; ++kt) {
                for (int c = 0; c < 4; ++c) {
                    simdgroup_matrix<MT, 8, 8> Vt;
                    simdgroup_load(Vt, Vs + kt * 8 * LD + c * 8, LD);
                    simdgroup_multiply_accumulate(O[rt][c], Pm[kt], Vt, O[rt][c]);
                }
            }
#endif
        }
    }

    for (int rt = 0; rt < RT; ++rt) {
        if (row[rt] < J) {
            float inv = 1.0f / l_i[rt];
            device T* orow = op + row[rt] * soj;
            for (int c = 0; c < 4; ++c) {
                thread auto& oe = O[rt][c].thread_elements();
                orow[(c * 8 + fn) * sod] = T(oe[0] * inv);
                orow[(c * 8 + fn + 1) * sod] = T(oe[1] * inv);
            }
        }
    }
}

#define INST(NAME, T, MT, NSG, BK, RT) \
template [[host_name(NAME)]] kernel void tri_attn<T, MT, NSG, BK, RT>( \
    device const T*, device const T*, device const T*, device const T*, device const T*, device T*, \
    constant long*, uint3, ushort, ushort, ushort);

INST("ta_f32_f32_4_32_1", float, float, 4, 32, 1)
INST("ta_f32_f32_4_64_1", float, float, 4, 64, 1)
INST("ta_f32_f32_2_32_1", float, float, 2, 32, 1)
INST("ta_f32_f32_4_32_2", float, float, 4, 32, 2)
INST("ta_f32_f32_2_32_2", float, float, 2, 32, 2)
INST("ta_f32_f32_8_32_1", float, float, 8, 32, 1)
INST("ta_bf16_f32_4_32_1", bfloat, float, 4, 32, 1)
INST("ta_bf16_bf16_4_32_1", bfloat, bfloat, 4, 32, 1)
INST("ta_f16_f32_4_32_1", half, float, 4, 32, 1)
INST("ta_f16_f16_4_32_1", half, half, 4, 32, 1)
"""

_LIB = {}


def _lib(defines=""):
    if defines not in _LIB:
        _LIB[defines] = torch.mps.compile_shader(defines + _SRC)
    return _LIB[defines]


_DT = {torch.float32: "f32", torch.bfloat16: "bf16", torch.float16: "f16"}

# default config per input dtype: (matrix dtype, NSG, BK, RT)
DEFAULT_CFG = {
    torch.float32: ("f32", 4, 32, 1),
    torch.bfloat16: ("bf16", 4, 32, 1),
    torch.float16: ("f16", 4, 32, 1),
}


def tri_attention_fused(q, k, v, mask_bias, tri_bias, cfg=None, out_layout="jh", _defines=""):
    """q,k,v: [B,I,H,J,D] (any strides); mask_bias: broadcastable to [B,I,1,1,J];
    tri_bias: broadcastable to [B,1,H,J,J]. Returns [B,I,H,J,D] in q.dtype.

    out_layout="jh" (default) returns a [B,I,H,J,D] view of a contiguous [B,I,J,H,D] buffer,
    which is exactly what Attention.forward wants next (it does o.transpose(-2,-3)).
    out_layout="hj" returns a contiguous [B,I,H,J,D] tensor like the reference.
    """
    B, I, H, J, D = q.shape
    assert D == D_HEAD, f"kernel is specialised for D={D_HEAD}"
    dt = q.dtype
    k = k.to(dt)
    v = v.to(dt)
    mb = mask_bias.to(dt).expand(B, I, 1, 1, J)
    tb = tri_bias.to(dt).expand(B, 1, H, J, J)
    if out_layout == "jh":
        out = torch.empty((B, I, J, H, D), device=q.device, dtype=dt).transpose(-2, -3)
    else:
        out = torch.empty((B, I, H, J, D), device=q.device, dtype=dt)
    mt, nsg, bk, rt = cfg or DEFAULT_CFG[dt]
    name = f"ta_{_DT[dt]}_{mt}_{nsg}_{bk}_{rt}"
    s = lambda t: list(t.stride())
    P = [J, H] + s(q) + s(k) + s(v)
    msb = mb.stride()
    P += [msb[0], msb[1], msb[4]]
    tsb = tb.stride()
    P += [tsb[0], tsb[2], tsb[3], tsb[4]]
    P += s(out)
    bq = nsg * 8 * rt
    nqb = (J + bq - 1) // bq
    fn = getattr(_lib(_defines), name)
    fn(q, k, v, mb, tb, out, P, threads=(nqb * nsg * 32, I * H, B), group_size=(nsg * 32, 1, 1))
    return out
