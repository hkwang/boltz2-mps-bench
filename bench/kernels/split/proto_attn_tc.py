"""Prototype: triangle attention core with MPP tensor ops (fp16 operands, fp32 softmax/accumulation)."""
import time, torch, math
SRC = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal; using namespace mpp::tensor_ops; using ext2 = dextents<int32_t, 2>;
#define BQ 64
#define BK 64
#define DH 32
// q,k,v,g: half, [B,I,H,J,D] with element strides P[4..7] (b,i,h,j) for q,k,v,g resp. at P[4..19]; D stride 1
// tb: fp32 [B,H,J,TJ] x log2e; mb: fp32 [B,I,TJ] x log2e. out: half [.., D] strides P[20..23]
// P: 0 J, 1 H, 2 TJ, 3 I
kernel void attn_tc(device half* q [[buffer(0)]], device half* k [[buffer(1)]], device half* v [[buffer(2)]],
                    device const float* mb [[buffer(3)]], device const float* tb [[buffer(4)]],
                    device half* out [[buffer(5)]], constant long* P [[buffer(6)]], device half* g [[buffer(7)]],
                    uint3 tgp [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float S[BQ][BK + 1];
    threadgroup half Pm[BQ * BK];
    threadgroup float fac_s[BQ], l_s[BQ], m_s[BQ];
    const int J = (int)P[0], H = (int)P[1], TJ = (int)P[2], I = (int)P[3];
    const int ih = tgp.y, i = ih / H, h = ih - i * H, b = tgp.z, q0 = tgp.x * BQ;
    device half* qp = q + b * P[4] + i * P[5] + h * P[6];
    device half* kp = k + b * P[8] + i * P[9] + h * P[10];
    device half* vp = v + b * P[12] + i * P[13] + h * P[14];
    const int sqj = (int)P[7], skj = (int)P[11], svj = (int)P[15];
    auto tQ = tensor<device half, ext2, tensor_inline>(qp, ext2(DH, J), array<int32_t, 2>{1, sqj});
    auto tK = tensor<device half, ext2, tensor_inline>(kp, ext2(DH, J), array<int32_t, 2>{1, skj});
    auto tV = tensor<device half, ext2, tensor_inline>(vp, ext2(DH, J), array<int32_t, 2>{1, svj});
    auto tP = tensor<threadgroup half, ext2, tensor_inline>(Pm, ext2(BK, BQ));
    constexpr auto dS = matmul2d_descriptor(BQ, BK, DH, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(BQ, DH, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroups<4>> opS;
    matmul2d<dO, execution_simdgroups<4>> opO;
    auto qs = tQ.slice(0, q0);
    auto cO = opO.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint16_t e = 0; e < cO.get_capacity(); ++e) if (cO.is_valid_element(e)) cO[e] = 0.0f;
    if (tid < BQ) { m_s[tid] = -1.0e30f; l_s[tid] = 0.0f; }
    device const float* mrow = mb + ((long)b * I + i) * TJ;
    device const float* trow = tb + ((long)b * H + h) * (long)J * TJ;
    const int r = tid >> 1, half_ = tid & 1;
    for (int k0 = 0; k0 < J; k0 += BK) {
        auto ks = tK.slice(0, k0);
        auto cS = opS.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
        opS.run(qs, ks, cS);
        for (uint16_t e = 0; e < cS.get_capacity(); ++e) {
            if (cS.is_valid_element(e)) {
                auto idx = cS.get_multidimensional_index(e);
                const int n = idx[0], m = idx[1];
                const int kk = k0 + n, qq = min(q0 + m, J - 1);
                S[m][n] = kk < J ? fma(cS[e], 1.4426950408889634f, mrow[kk]) + trow[(long)qq * TJ + kk] : -1.0e30f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // online softmax: 2 threads per row, 32 columns each
        float mx = -1.0e30f;
        for (int c = half_ * 32; c < half_ * 32 + 32; ++c) mx = max(mx, S[r][c]);
        mx = max(mx, simd_shuffle_xor(mx, 1));
        const float m_old = m_s[r], m_new = max(m_old, mx), f = exp2(m_old - m_new);
        float sum = 0.0f;
        for (int c = half_ * 32; c < half_ * 32 + 32; ++c) { float p = exp2(S[r][c] - m_new); sum += p; Pm[r * BK + c] = half(p); }
        sum += simd_shuffle_xor(sum, 1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (half_ == 0) { l_s[r] = l_s[r] * f + sum; m_s[r] = m_new; fac_s[r] = f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t e = 0; e < cO.get_capacity(); ++e) {
            if (cO.is_valid_element(e)) { auto idx = cO.get_multidimensional_index(e); cO[e] *= fac_s[idx[1]]; }
        }
        auto vs = tV.slice(0, k0);
        opO.run(tP, vs, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device half* op_ = out + b * P[20] + i * P[21] + h * P[22];
    device half* gp = g + b * P[16] + i * P[17] + h * P[18];
    for (uint16_t e = 0; e < cO.get_capacity(); ++e) {
        if (cO.is_valid_element(e)) {
            auto idx = cO.get_multidimensional_index(e);
            const int d = idx[0], m = idx[1], qq = q0 + m;
            if (qq < J) {
                float o = cO[e] / l_s[m];
                o /= 1.0f + exp(-float(gp[(long)qq * P[19] + d]));
                op_[(long)qq * P[23] + d] = half(o);
            }
        }
    }
}
"""
lib = torch.mps.compile_shader(SRC)
from boltz.model.layers.triangular_attention import mps_kernel as K
def run(q, k, v, g, mb, tb):
    B, I, H, J, D = q.shape
    Jp = (J + 63) // 64 * 64
    tbx = tb.expand(B, 1, H, J, J)
    tbp = K._prep_bias(tbx, B, H, J, J, Jp, (tbx.stride(0), tbx.stride(2), tbx.stride(3), tbx.stride(4)), q.device)
    mbx = mb.expand(B, I, 1, 1, J)
    mbp = K._prep_bias(mbx, B, 1, I, J, Jp, (mbx.stride(0), 0, mbx.stride(1), mbx.stride(4)), q.device)
    out = torch.empty((B, I, J, H, D), device=q.device, dtype=torch.float16).transpose(-2, -3)
    s4 = lambda t: list(t.stride()[:4])
    Pp = [J, H, Jp, I] + s4(q) + s4(k) + s4(v) + s4(g) + s4(out)
    lib.attn_tc(q, k, v, mbp, tbp, out, Pp, g, threads=(((J + 63) // 64) * 128, I * H, B), group_size=(128, 1, 1))
    return out
def timeit(f, n=20):
    for _ in range(3): f()
    torch.mps.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.mps.synchronize(); return (time.perf_counter() - t) / n * 1e3
torch.manual_seed(0)
for N in (274, 70):
    y = torch.randn(1, N, N, 4 * 128, device="mps") * 0.5
    q, k, v, g = (y[..., i * 128:(i + 1) * 128].unflatten(-1, (4, 32)).transpose(-2, -3) for i in range(4))
    q = q / math.sqrt(32)
    tb = torch.randn(1, 1, 4, N, N, device="mps"); mb = 1e9 * ((torch.rand(1, N, 1, 1, N, device="mps") > 0.1).float() - 1)
    ref = K.tri_attention_fused(q, k, v, mb, tb) * torch.sigmoid(g)
    yh = y.half(); qh, kh, vh, gh = (yh[..., i * 128:(i + 1) * 128].unflatten(-1, (4, 32)).transpose(-2, -3) for i in range(4))
    qh = (q).half()
    o = run(qh, kh, vh, gh, mb, tb)
    print(N, "max rel err", ((o.float() - ref).abs().max() / ref.abs().max()).item(),
          "| ms fp32 kernel", round(timeit(lambda: K.tri_attention_fused(q, k, v, mb, tb)), 3),
          "tc", round(timeit(lambda: run(qh, kh, vh, gh, mb, tb)), 3))
