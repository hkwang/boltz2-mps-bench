"""Atom windowed attention: stock einsum path vs SDPA vs fused Metal kernel (fp32). Shapes from l0092/pdl1."""
import time, torch, torch.nn.functional as F
def t(fn, reps=200):
    for _ in range(5): fn()
    torch.mps.synchronize(); t0 = time.perf_counter()
    for _ in range(reps): fn()
    torch.mps.synchronize(); return (time.perf_counter() - t0) / reps * 1e3
def stock(q, k, v, bias, mask, inf=1e6):
    attn = torch.einsum("bihd,bjhd->bhij", q, k)
    attn = attn / (32 ** 0.5) + bias
    attn = attn + (1 - mask[:, None, None]) * -inf
    attn = attn.softmax(dim=-1)
    return torch.einsum("bhij,bjhd->bihd", attn, v)
def sdpa(q, k, v, bias, mask, inf=1e6):
    m = bias + (1 - mask[:, None, None]) * -inf
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=m, scale=32 ** -0.5).transpose(1, 2)
for NW in (31, 62):
    q = torch.randn(NW, 32, 4, 32, device="mps"); k = torch.randn(NW, 128, 4, 32, device="mps"); v = torch.randn_like(k)
    bias = torch.randn(NW, 32, 128, 4, device="mps").permute(0, 3, 1, 2)
    mask = (torch.rand(NW, 128, device="mps") > 0.1).float()
    r = stock(q, k, v, bias, mask); s = sdpa(q, k, v, bias, mask)
    print(NW, f"stock {t(lambda: stock(q, k, v, bias, mask)) * 1e3:.0f} us  sdpa {t(lambda: sdpa(q, k, v, bias, mask)) * 1e3:.0f} us  maxdiff {(r - s).abs().max().item():.1e}")

SRC = r"""
#include <metal_stdlib>
using namespace metal;
// one thread per (query, head, window); online softmax over keys; D = 32
// P: 0 Q,1 J,2 H, 3..5 q(b,i,h) 6..8 k(b,j,h) 9..11 v 12..15 bias(b,h,i,j) 16..17 mask(b,j) 18..20 g(b,i,h), 21 gate
kernel void atom_attn(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]],
                      device const float* bias [[buffer(3)]], device const float* mask [[buffer(4)]], device const float* g [[buffer(5)]],
                      device float* out [[buffer(6)]], constant long* P [[buffer(7)]], constant float& inf [[buffer(8)]],
                      uint3 gid [[thread_position_in_grid]]) {
    const int Q = (int)P[0], J = (int)P[1], H = (int)P[2];
    const int i = gid.x, h = gid.y, b = gid.z;
    if (i >= Q) return;
    float4 qr[8], o[8];
    device const float4* qp = (device const float4*)(q + b * P[3] + i * P[4] + h * P[5]);
    for (int c = 0; c < 8; ++c) { qr[c] = qp[c]; o[c] = 0.0f; }
    device const float* kb = k + b * P[6] + h * P[8];
    device const float* vb = v + b * P[9] + h * P[11];
    device const float* bb = bias + b * P[12] + h * P[13] + i * P[14];
    device const float* mb = mask + b * P[16];
    const float scale = sqrt(32.0f);
    float m = -INFINITY, l = 0.0f;
    for (int j = 0; j < J; ++j) {
        device const float4* kp = (device const float4*)(kb + j * P[7]);
        float4 acc = qr[0] * kp[0];
        for (int c = 1; c < 8; ++c) acc = fma(qr[c], kp[c], acc);
        float s = (acc.x + acc.y) + (acc.z + acc.w);
        s = s / scale + bb[j * P[15]];
        s = s + (1.0f - mb[j * P[17]]) * -inf;
        const float mn = max(m, s);
        const float f = exp(m - mn), p = exp(s - mn);
        l = l * f + p; m = mn;
        device const float4* vp = (device const float4*)(vb + j * P[10]);
        for (int c = 0; c < 8; ++c) o[c] = fma(o[c], f, p * vp[c]);
    }
    const float il = 1.0f / l;
    device float4* op = (device float4*)(out + ((long)(b * Q + i) * H + h) * 32);
    device const float4* gp = (device const float4*)(g + b * P[18] + i * P[19] + h * P[20]);
    for (int c = 0; c < 8; ++c) op[c] = P[21] ? gp[c] * (o[c] * il) : o[c] * il;
}
"""
lib = torch.mps.compile_shader(SRC)
def fused(q, k, v, bias, mask, g=None, inf=1e6):
    B, Q, H, D = q.shape; J = k.shape[1]
    out = torch.empty((B, Q, H, D), device=q.device)
    gg = g if g is not None else q
    P = [Q, J, H, *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *bias.stride(), *mask.stride(), *gg.stride()[:3], int(g is not None)]
    lib.atom_attn(q, k, v, bias, mask, gg, out, P, inf, threads=(32, H, B), group_size=(32, 1, 1))
    return out
for NW in (31, 62):
    q = torch.randn(NW, 32, 4, 32, device="mps"); k = torch.randn(NW, 128, 4, 32, device="mps"); v = torch.randn_like(k)
    bias = torch.randn(NW, 32, 128, 4, device="mps").permute(0, 3, 1, 2)
    mask = (torch.rand(NW, 128, device="mps") > 0.1).float()
    g = torch.rand(NW, 32, 4, 32, device="mps")
    r = stock(q, k, v, bias, mask); f = fused(q, k, v, bias, mask)
    rg = g * r; fg = fused(q, k, v, bias, mask, g)
    print(NW, f"fused {t(lambda: fused(q, k, v, bias, mask)) * 1e3:.0f} us gated {t(lambda: fused(q, k, v, bias, mask, g)) * 1e3:.0f} us  stock+gate {t(lambda: g * stock(q, k, v, bias, mask)) * 1e3:.0f} us  maxdiff {(r - f).abs().max().item():.1e} {(rg - fg).abs().max().item():.1e}")

SRC2 = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
// threadgroup per (window b, head h); simdgroup sg owns queries 8*sg..8*sg+7; J % 32 == 0, J <= 128, Q % 8 == 0, D = 32
kernel void atom_attn_mma(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]],
                      device const float* bias [[buffer(3)]], device const float* mask [[buffer(4)]], device const float* g [[buffer(5)]],
                      device float* out [[buffer(6)]], constant long* P [[buffer(7)]], constant float& inf [[buffer(8)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const int Q = (int)P[0], J = (int)P[1], H = (int)P[2];
    const int h = tg.y, b = tg.z, i0 = tg.x * 32 + sg * 8;
    if (i0 >= Q) return;
    threadgroup float S[4][8 * 128];
    threadgroup float* Ss = S[sg];
    device const float* qb = q + b * P[3] + i0 * P[4] + h * P[5];
    device const float* kb = k + b * P[6] + h * P[8];
    device const float* vb = v + b * P[9] + h * P[11];
    simdgroup_float8x8 Qf[4];
    for (int c = 0; c < 4; ++c) simdgroup_load(Qf[c], qb + c * 8, P[4]);
    for (int t = 0; t < J / 8; ++t) {
        simdgroup_float8x8 acc(0.0f);
        for (int c = 0; c < 4; ++c) {
            simdgroup_float8x8 Kt;
            simdgroup_load(Kt, kb + t * 8 * P[7] + c * 8, P[7], ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, Qf[c], Kt, acc);
        }
        simdgroup_store(acc, Ss + t * 8, 128);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = sqrt(32.0f);
    device const float* mb = mask + b * P[16];
    float mterm[4];
    for (int u = 0; u < 4; ++u) { const int j = lane + 32 * u; mterm[u] = j < J ? (1.0f - mb[j * P[17]]) * -inf : 0.0f; }
    for (int r = 0; r < 8; ++r) {
        device const float* br = bias + b * P[12] + h * P[13] + (i0 + r) * P[14];
        float s[4], mx = -INFINITY;
        for (int u = 0; u < 4; ++u) {
            const int j = lane + 32 * u;
            s[u] = j < J ? (Ss[r * 128 + j] / scale + br[j * P[15]]) + mterm[u] : -INFINITY;
            mx = max(mx, s[u]);
        }
        mx = simd_max(mx);
        float sum = 0.0f;
        for (int u = 0; u < 4; ++u) { s[u] = exp(s[u] - mx); sum += s[u]; }
        const float il = 1.0f / simd_sum(sum);
        for (int u = 0; u < 4; ++u) { const int j = lane + 32 * u; if (j < J) Ss[r * 128 + j] = s[u] * il; }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 O[4];
    for (int c = 0; c < 4; ++c) O[c] = simdgroup_float8x8(0.0f);
    for (int t = 0; t < J / 8; ++t) {
        simdgroup_float8x8 Pf;
        simdgroup_load(Pf, Ss + t * 8, 128);
        for (int c = 0; c < 4; ++c) {
            simdgroup_float8x8 Vt;
            simdgroup_load(Vt, vb + t * 8 * P[10] + c * 8, P[10]);
            simdgroup_multiply_accumulate(O[c], Pf, Vt, O[c]);
        }
    }
    // stage O through threadgroup memory to apply gate and write (b, i, h, d)
    for (int c = 0; c < 4; ++c) simdgroup_store(O[c], Ss + c * 8, 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = lane; e < 8 * 32; e += 32) {
        const int r = e / 32, d = e % 32;
        float o = Ss[r * 32 + d];
        if (P[21]) o = g[b * P[18] + (i0 + r) * P[19] + h * P[20] + d] * o;
        out[((long)(b * Q + i0 + r) * H + h) * 32 + d] = o;
    }
}
"""
lib2 = torch.mps.compile_shader(SRC2)
def fused2(q, k, v, bias, mask, g=None, inf=1e6):
    B, Q, H, D = q.shape; J = k.shape[1]
    out = torch.empty((B, Q, H, D), device=q.device)
    gg = g if g is not None else q
    P = [Q, J, H, *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *bias.stride(), *mask.stride(), *gg.stride()[:3], int(g is not None)]
    lib2.atom_attn_mma(q, k, v, bias, mask, gg, out, P, inf, threads=((Q + 31) // 32 * 128, H, B), group_size=(128, 1, 1))
    return out
for NW in (31, 62):
    q = torch.randn(NW, 32, 4, 32, device="mps"); k = torch.randn(NW, 128, 4, 32, device="mps"); v = torch.randn_like(k)
    bias = torch.randn(NW, 32, 128, 4, device="mps").permute(0, 3, 1, 2)
    mask = (torch.rand(NW, 128, device="mps") > 0.1).float()
    g = torch.rand(NW, 32, 4, 32, device="mps")
    rg = g * stock(q, k, v, bias, mask); fg = fused2(q, k, v, bias, mask, g)
    print(NW, f"mma gated {t(lambda: fused2(q, k, v, bias, mask, g)) * 1e3:.0f} us  stock+gate {t(lambda: g * stock(q, k, v, bias, mask)) * 1e3:.0f} us  maxdiff {(rg - fg).abs().max().item():.1e}")
