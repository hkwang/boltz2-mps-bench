"""Prototype: barrier-free triangle attention core (each simdgroup: 8 queries, all keys, K/V fragments loaded
straight from device memory) vs mps_kernel.tri_attention_gated_split. Gated, split hi/lo fp16 output."""
import sys, time, torch
from boltz.model.layers.triangular_attention import mps_kernel as K
SRC = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#define NEG_BIG (-1.0e30f)
// P: 0 J, 1 H, 2 TJ, 3 I, 4..7 q strides (b,i,h,j), 8..11 k, 12..15 v, 16..19 out(hi/lo, half), 20..23 g, 24 write lo
template <typename T, typename MT, int D, int NSG, int KT>
kernel void tri_nb(device const T* q [[buffer(0)]], device const T* k [[buffer(1)]], device const T* v [[buffer(2)]],
                   device const float* mb [[buffer(3)]], device const float* tb [[buffer(4)]], device half* out [[buffer(5)]],
                   constant long* P [[buffer(6)]], device const T* g [[buffer(7)]], device half* olo [[buffer(8)]],
                   uint3 tgp [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int NC = D / 8;
    const int J = (int)P[0], H = (int)P[1], TJ = (int)P[2], I = (int)P[3];
    const int ih = tgp.y, i = ih / H, h = ih - i * H, b = tgp.z;
    const int r0 = tgp.x * 8 * NSG + sg * 8;
    device const T* qp = q + b * P[4] + i * P[5] + h * P[6];
    device const T* kp = k + b * P[8] + i * P[9] + h * P[10];
    device const T* vp = v + b * P[12] + i * P[13] + h * P[14];
    const long sqj = P[7], skj = P[11], svj = P[15];
    device const float* mp = mb + ((long)b * I + i) * TJ;
    device const float* tp = tb + ((long)b * H + h) * (long)J * TJ;
    threadgroup MT qs[NSG][8 * D];
    for (int e = lane; e < 8 * D; e += 32) {
        const int r = e / D, c = e - r * D;
        qs[sg][e] = MT(qp[min(r0 + r, J - 1) * sqj + c]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_matrix<MT, 8, 8> Qf[NC];
    simdgroup_float8x8 O[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { simdgroup_load(Qf[c], qs[sg] + c * 8, D); O[c] = simdgroup_float8x8(0.0f); }
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    device const float* trow = tp + min(r0 + fm, J - 1) * (long)TJ;
    float m_i = NEG_BIG, l_i = 0.0f;
    for (int kb = 0; kb < J; kb += 8 * KT) {
        simdgroup_float8x8 S[KT];
        int ks[KT];
#pragma unroll
        for (int t = 0; t < KT; ++t) {
            ks[t] = min(kb + t * 8, J - 8);
            S[t] = simdgroup_float8x8(0.0f);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                simdgroup_matrix<MT, 8, 8> Kt;
                simdgroup_load(Kt, kp + ks[t] * skj + c * 8, skj, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S[t], Qf[c], Kt, S[t]);
            }
        }
        float rmax = NEG_BIG;
#pragma unroll
        for (int t = 0; t < KT; ++t) {
            thread auto& e = S[t].thread_elements();
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int key = ks[t] + fn + jj;
                float s = fma(e[jj], LOG2E, mp[key]) + trow[key];
                if (key < kb + t * 8) s = NEG_BIG;
                e[jj] = s; rmax = max(rmax, s);
            }
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, 1));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8));
        const float m_new = max(m_i, rmax);
        const float fac = exp2(m_i - m_new);
        float rsum = 0.0f;
        simdgroup_matrix<MT, 8, 8> Pm[KT];
#pragma unroll
        for (int t = 0; t < KT; ++t) {
            thread auto& e = S[t].thread_elements();
            thread auto& pe = Pm[t].thread_elements();
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) { const float p = exp2(e[jj] - m_new); rsum += p; pe[jj] = MT(p); }
        }
        rsum += simd_shuffle_xor(rsum, 1);
        rsum += simd_shuffle_xor(rsum, 8);
        l_i = l_i * fac + rsum; m_i = m_new;
#pragma unroll
        for (int c = 0; c < NC; ++c) { thread auto& oe = O[c].thread_elements(); oe[0] *= fac; oe[1] *= fac; }
#pragma unroll
        for (int t = 0; t < KT; ++t)
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                simdgroup_matrix<MT, 8, 8> Vt;
                simdgroup_load(Vt, vp + ks[t] * svj + c * 8, svj);
                simdgroup_multiply_accumulate(O[c], Pm[t], Vt, O[c]);
            }
    }
    const int row = r0 + fm;
    if (row < J) {
        const float inv = 1.0f / l_i;
        const long ob = b * P[16] + i * P[17] + h * P[18] + row * P[19] + fn;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            thread auto& oe = O[c].thread_elements();
            device const T* gp = g + b * P[20] + i * P[21] + h * P[22] + row * P[23] + fn + c * 8;
            const float o0 = oe[0] * inv / (1.0f + exp(-float(gp[0]))), o1 = oe[1] * inv / (1.0f + exp(-float(gp[1])));
            const half h0 = half(o0), h1 = half(o1);
            *(device half2*)(out + ob + c * 8) = half2(h0, h1);
            if (P[24]) *(device half2*)(olo + ob + c * 8) = half2(half(o0 - float(h0)), half(o1 - float(h1)));
        }
    }
}
#define I(TN, T, MTN, MT, NSG, KT) template [[host_name("nb_" TN "_" MTN "_" #NSG "_" #KT)]] kernel void tri_nb<T, MT, 32, NSG, KT>(device const T*, device const T*, device const T*, device const float*, device const float*, device half*, constant long*, device const T*, device half*, uint3, ushort, ushort, ushort);
I("f16", half, "f16", half, 4, 1) I("f16", half, "f16", half, 4, 2) I("f16", half, "f16", half, 2, 2) I("f16", half, "f16", half, 8, 2)
I("f32", float, "f32", float, 4, 1) I("f32", float, "f32", float, 4, 2) I("f32", float, "f32", float, 2, 2)
"""
lib = torch.mps.compile_shader(SRC)
def nb(q, k, v, g, mb, tb, name, nsg, transpose_out=False, write_lo=True):
    B, I_, H, J, D = q.shape
    hi = torch.empty((B, I_, J, H, D), device=q.device, dtype=torch.float16); lo = torch.empty_like(hi)
    hv = (hi.transpose(1, 2) if transpose_out else hi).transpose(-2, -3)
    s4 = lambda t: list(t.stride()[:4])
    P = [J, H, tb.shape[-1], I_] + s4(q) + s4(k) + s4(v) + s4(hv) + s4(g) + [int(write_lo)]
    getattr(lib, name)(q, k, v, mb, tb, hi, P, g, lo, threads=((J + 8 * nsg - 1) // (8 * nsg) * nsg * 32, I_ * H, B), group_size=(nsg * 32, 1, 1))
    return hi, lo
def t(fn, reps=30):
    for _ in range(3): fn()
    torch.mps.synchronize(); t0 = time.perf_counter()
    for _ in range(reps): fn()
    torch.mps.synchronize(); return (time.perf_counter() - t0) / reps * 1e3
torch.manual_seed(0)
for N in (274, 101):
    for dt in (torch.float16, torch.float32):
        y = torch.randn(1, N, N, 4 * 128, device="mps", dtype=dt)
        q, k, v, g = (y[..., i * 128:(i + 1) * 128].unflatten(-1, (4, 32)).transpose(-2, -3) for i in range(4))
        mask = (torch.rand(1, N, N, device="mps") > 0.05).float()
        mbias = 1e9 * (mask[..., :, None, None, :] - 1)
        tbias = torch.randn(1, 1, 4, N, N, device="mps")
        Jp = K.key_pad(N)
        mbx = mbias.expand(1, N, 1, 1, N)
        mb = K._prep_bias(mbx, 1, 1, N, N, Jp, (mbx.stride(0), 0, mbx.stride(1), mbx.stride(4)), q.device)
        tbx = tbias.expand(1, 1, 4, N, N)
        tb = K._prep_bias(tbx, 1, 4, N, N, Jp, (tbx.stride(0), tbx.stride(2), tbx.stride(3), tbx.stride(4)), q.device)
        ref = K.tri_attention_gated_split(q, k, v, g, mbias, None, tri_bias_prepped=tb, half_mt="f32")
        refv = ref[0].float() + ref[1].float()
        res = [f"N={N} {str(dt)[6:]}: cur {t(lambda: K.tri_attention_gated_split(q, k, v, g, mbias, None, tri_bias_prepped=tb, half_mt='f32')):.2f}"]
        tn = "f16" if dt == torch.float16 else "f32"
        for mt, nsg, kt in (("f16", 4, 1), ("f16", 4, 2), ("f16", 2, 2), ("f16", 8, 2), ("f32", 4, 1), ("f32", 4, 2), ("f32", 2, 2)):
            if mt != tn: continue
            name = f"nb_{tn}_{mt}_{nsg}_{kt}"
            h_, l_ = nb(q, k, v, g, mb, tb, name, nsg)
            err = ((h_.float() + l_.float()).view_as(refv) - refv).abs().max().item()
            res.append(f"{nsg}x{kt} {t(lambda: nb(q, k, v, g, mb, tb, name, nsg)):.2f} (d {err:.1e})")
        print(" | ".join(res), flush=True)
