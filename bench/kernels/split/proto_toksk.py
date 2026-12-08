"""Prototype: split-K token attention (each simdgroup: 8 queries x 1/NSG of the keys, device-direct K/V loads,
no barriers in the loop, one threadgroup combine) vs mps_kernel.token_attention."""
import sys, time, torch
from boltz.model.layers.triangular_attention import mps_kernel as K
SRC = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#define NEG_BIG (-1.0e30f)
template <typename T, int D, int NSG>
kernel void tok_sk(device const T* q [[buffer(0)]], device const T* k [[buffer(1)]], device const T* v [[buffer(2)]],
                   device const float* mb [[buffer(3)]], device const float* tb [[buffer(4)]], device T* out [[buffer(5)]],
                   constant long* P [[buffer(6)]], device const T* g [[buffer(7)]],
                   uint3 tgp [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int NC = D / 8;
    const int J = (int)P[0], H = (int)P[1], TJ = (int)P[2];
    const int h = tgp.y, b = tgp.z, r0 = tgp.x * 8;
    device const T* qp = q + b * P[4] + h * P[6];
    device const T* kp = k + b * P[8] + h * P[10];
    device const T* vp = v + b * P[12] + h * P[14];
    device T* op = out + b * P[16] + h * P[18];
    device const T* gp = g + b * P[20] + h * P[22];
    const long sqj = P[7], skj = P[11], svj = P[15], soj = P[19], sgj = P[23];
    device const float* mp = mb + (long)b * TJ;
    device const float* tp = tb + ((long)b * H + h) * (long)J * TJ;
    threadgroup T qs[8 * D];
    threadgroup float red[NSG][8][D + 1];
    threadgroup float2 ml[NSG][8];
    for (int e = tid; e < 8 * D; e += NSG * 32) {
        const int r = e / D, c = e - r * D;
        qs[e] = qp[min(r0 + r, J - 1) * sqj + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_matrix<T, 8, 8> Qf[NC];
    simdgroup_float8x8 O[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { simdgroup_load(Qf[c], qs + c * 8, D); O[c] = simdgroup_float8x8(0.0f); }
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    device const float* trow = tp + min(r0 + fm, J - 1) * (long)TJ;
    float m_i = NEG_BIG, l_i = 0.0f;
    for (int kb = sg * 8; kb < J; kb += NSG * 8) {
        const int ks = min(kb, J - 8);
        simdgroup_float8x8 S = simdgroup_float8x8(0.0f);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            simdgroup_matrix<T, 8, 8> Kt;
            simdgroup_load(Kt, kp + ks * skj + c * 8, skj, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S, Qf[c], Kt, S);
        }
        thread auto& e = S.thread_elements();
        float rmax = NEG_BIG;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int key = ks + fn + jj;
            float s = fma(e[jj], LOG2E, mp[key]) + trow[key];
            if (key < kb) s = NEG_BIG;
            e[jj] = s; rmax = max(rmax, s);
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, 1));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8));
        const float m_new = max(m_i, rmax);
        const float fac = exp2(m_i - m_new);
        simdgroup_matrix<T, 8, 8> Pm;
        thread auto& pe = Pm.thread_elements();
        float rsum = 0.0f;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) { const float p = exp2(e[jj] - m_new); rsum += p; pe[jj] = T(p); }
        rsum += simd_shuffle_xor(rsum, 1);
        rsum += simd_shuffle_xor(rsum, 8);
        l_i = l_i * fac + rsum; m_i = m_new;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            thread auto& oe = O[c].thread_elements(); oe[0] *= fac; oe[1] *= fac;
            simdgroup_matrix<T, 8, 8> Vt;
            simdgroup_load(Vt, vp + ks * svj + c * 8, svj);
            simdgroup_multiply_accumulate(O[c], Pm, Vt, O[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) simdgroup_store(O[c], &red[sg][0][c * 8], D + 1);
    if ((lane % 2) == 0 && (qid & 2) == 0) ml[sg][fm] = float2(m_i, l_i);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e2 = tid; e2 < 8 * D; e2 += NSG * 32) {
        const int r = e2 / D, c = e2 - r * D, row = r0 + r;
        if (row >= J) continue;
        float M = NEG_BIG;
        for (int s2 = 0; s2 < NSG; ++s2) M = max(M, ml[s2][r].x);
        float L = 0.0f, o = 0.0f;
        for (int s2 = 0; s2 < NSG; ++s2) { const float w = exp2(ml[s2][r].x - M); L += w * ml[s2][r].y; o += w * red[s2][r][c]; }
        o /= L;
        o /= 1.0f + exp(-float(gp[row * sgj + c]));
        op[row * soj + c] = T(o);
    }
}
template [[host_name("tok_sk_f32_4")]] kernel void tok_sk<float, 48, 4>(device const float*, device const float*, device const float*, device const float*, device const float*, device float*, constant long*, device const float*, uint3, ushort, ushort, ushort);
template [[host_name("tok_sk_f16_4")]] kernel void tok_sk<half, 48, 4>(device const half*, device const half*, device const half*, device const float*, device const float*, device half*, constant long*, device const half*, uint3, ushort, ushort, ushort);
template [[host_name("tok_sk_f32_8")]] kernel void tok_sk<float, 48, 8>(device const float*, device const float*, device const float*, device const float*, device const float*, device float*, constant long*, device const float*, uint3, ushort, ushort, ushort);
template [[host_name("tok_sk_f16_8")]] kernel void tok_sk<half, 48, 8>(device const half*, device const half*, device const half*, device const float*, device const float*, device half*, constant long*, device const half*, uint3, ushort, ushort, ushort);
template [[host_name("tok_sk_f16_2")]] kernel void tok_sk<half, 48, 2>(device const half*, device const half*, device const half*, device const float*, device const float*, device half*, constant long*, device const half*, uint3, ushort, ushort, ushort);
"""
lib = torch.mps.compile_shader(SRC)
def sk(q, k, v, g, mb, tb, nsg=4):
    B, N, H, D = q.shape
    out = torch.empty((B, N, H, D), device=q.device, dtype=q.dtype)
    s4 = lambda t: [t.stride(0), 0, t.stride(2), t.stride(1)]
    P = [N, H, tb.shape[-1], 1] + s4(q) + s4(k) + s4(v) + s4(out) + s4(g)
    dt = "f32" if q.dtype == torch.float32 else "f16"
    getattr(lib, f"tok_sk_{dt}_{nsg}")(q, k, v, mb, tb, out, P, g, threads=((N + 7) // 8 * nsg * 32, H, B), group_size=(nsg * 32, 1, 1))
    return out
def t(fn, reps=300):
    for _ in range(10): fn()
    torch.mps.synchronize(); t0 = time.perf_counter()
    for _ in range(reps): fn()
    torch.mps.synchronize(); return (time.perf_counter() - t0) / reps * 1e6
torch.manual_seed(0)
for N in (274, 150, 61):
    for dt in (torch.float32, torch.float16):
        x = torch.randn(1, N, 4, 16, 48, device="mps", dtype=dt) * 0.5
        mask = torch.zeros(1, N, device="mps"); mask[0, -3:] = -1e9
        tb, mb = K.prep_token_bias(torch.randn(1, 1, 16, N, N, device="mps"), mask)
        args = (x[:, :, 0], x[:, :, 1], x[:, :, 2], x[:, :, 3], mb, tb[0])
        ref = K.token_attention(*args)
        # fp64 CPU reference
        qd, kd, vd, gd = [a.cpu().double() for a in args[:4]]
        sc = torch.einsum("bihd,bjhd->bhij", qd, kd) + (tb[0, :, :, :, :N].cpu().double() + mb[:, None, :, :N].cpu().double()) / K._LOG2E
        o = torch.einsum("bhij,bjhd->bihd", sc.softmax(-1), vd) * torch.sigmoid(gd)
        r = [f"N={N} {str(dt)[6:]}: ref {t(lambda: K.token_attention(*args)):6.1f} us err {(ref.cpu().double()-o).abs().max().item():.1e}"]
        for nsg in ((2, 4, 8) if dt == torch.float16 else (4, 8)):
            y = sk(*args, nsg=nsg)
            r.append(f"sk{nsg} {t(lambda: sk(*args, nsg=nsg)):6.1f} us err {(y.cpu().double()-o).abs().max().item():.1e}")
        print(" | ".join(r), flush=True)
