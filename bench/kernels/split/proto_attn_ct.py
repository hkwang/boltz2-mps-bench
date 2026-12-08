"""Prototype: triangle attention core, MPP tensor ops with everything in cooperative tensors (per-simdgroup scope).

S = Q K^T (fp16 operands, fp32 accumulate) -> biases + online softmax on the cooperative tensor (reduce_rows) ->
P (half destination tensor) -> left-input cooperative tensor -> O += P V. No threadgroup memory except the per-row
rescale factor hand-off between the two ops' row layouts.
usage: proto_attn_ct.py [BQ] [BK] [NSG]
"""
import math, sys, time, torch

BQ = int(sys.argv[1]) if len(sys.argv) > 1 else 16
BK = int(sys.argv[2]) if len(sys.argv) > 2 else 32
NSG = int(sys.argv[3]) if len(sys.argv) > 3 else 4
SRC = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal; using namespace mpp::tensor_ops;
using ext2 = dextents<int32_t, 2>; using ext1 = dextents<int32_t, 1>;
#define DH 32
#define BLOAD BLOADV
#define ABL ABLV
// q,k,v,g: half [B,I,H,J,D] element strides P[4..7], P[8..11], P[12..15], P[16..19] (b,i,h,j); out P[20..23]
// tb: fp32 [B,H,J,TJ] x log2e; mb: fp32 [B,I,TJ] x log2e. P: 0 J, 1 H, 2 TJ, 3 I
kernel void attn_ct(device half* q [[buffer(0)]], device half* k [[buffer(1)]], device half* v [[buffer(2)]],
                    device const float* mb [[buffer(3)]], device const float* tb [[buffer(4)]],
                    device half* out [[buffer(5)]], constant long* P [[buffer(6)]], device half* g [[buffer(7)]],
                    uint3 tgp [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float xfer[NSG][BQ];
    const int J = (int)P[0], H = (int)P[1], TJ = (int)P[2], I = (int)P[3];
    const int ih = tgp.y, i = ih / H, h = ih - i * H, b = tgp.z;
    const int q0 = (tgp.x * NSG + sg) * BQ;
    if (q0 >= J) return;   // whole simdgroup idle (per-simdgroup scope: allowed)
    device half* qp = q + b * P[4] + i * P[5] + h * P[6];
    device half* kp = k + b * P[8] + i * P[9] + h * P[10];
    device half* vp = v + b * P[12] + i * P[13] + h * P[14];
    auto tQ = tensor<device half, ext2, tensor_inline>(qp, ext2(DH, J), array<int32_t, 2>{1, (int)P[7]});
    auto tK = tensor<device half, ext2, tensor_inline>(kp, ext2(DH, J), array<int32_t, 2>{1, (int)P[11]});
    auto tV = tensor<device half, ext2, tensor_inline>(vp, ext2(DH, J), array<int32_t, 2>{1, (int)P[15]});
    constexpr auto dS = matmul2d_descriptor(BQ, BK, DH, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(BQ, DH, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;
    auto qs = tQ.slice(0, q0);
    auto ks0 = tK.slice(0, 0);
    auto vs0 = tV.slice(0, 0);
    using PinT = decltype(opO.template get_left_input_cooperative_tensor<half, half, float>());
    auto cO = opO.template get_destination_cooperative_tensor<PinT, decltype(vs0), float>();
    #pragma unroll
    for (uint16_t e = 0; e < cO.get_capacity(); ++e) if (cO.is_valid_element(e)) cO[e] = 0.0f;
    auto mI = opS.template get_row_reduction_destination_cooperative_tensor<decltype(qs), decltype(ks0), float>();
    auto lI = opS.template get_row_reduction_destination_cooperative_tensor<decltype(qs), decltype(ks0), float>();
    #pragma unroll
    for (uint16_t e = 0; e < mI.get_capacity(); ++e) if (mI.is_valid_element(e)) { mI[e] = -1.0e30f; lI[e] = 0.0f; }
    device const float* mrow = mb + ((long)b * I + i) * TJ;
    device const float* trow = tb + ((long)b * H + h) * (long)J * TJ;
    threadgroup float* xf = xfer[sg];
    for (int k0 = 0; k0 < J; k0 += BK) {
        auto ks = tK.slice(0, k0);
        auto cS = opS.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
        opS.run(qs, ks, cS);
#if BLOAD
        auto cB = opS.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
        cB.load(tensor<device float, ext2, tensor_inline>((device float*)trow + (long)q0 * TJ + k0,
                                                          ext2(TJ - k0, J - q0), array<int32_t, 2>{1, TJ}));
#endif
#if BLOAD == 2
        auto cM = opS.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
        cM.load(tensor<device float, ext2, tensor_inline>((device float*)mrow + k0, ext2(TJ - k0, J - q0),
                                                          array<int32_t, 2>{1, 0}));
#endif
        #pragma unroll
        for (uint16_t e = 0; e < cS.get_capacity(); ++e) {
            if (cS.is_valid_element(e)) {
                auto idx = cS.get_multidimensional_index(e);
                const int kk = k0 + idx[0];
#if BLOAD == 2
                cS[e] = fma(cS[e], 1.4426950408889634f, cM[e]) + cB[e];
#elif BLOAD
                cS[e] = kk < J ? fma(cS[e], 1.4426950408889634f, mrow[kk]) + cB[e] : -1.0e30f;
#else
                const int qq = min(q0 + idx[1], J - 1);
                cS[e] = kk < J ? fma(cS[e], 1.4426950408889634f, mrow[kk]) + trow[(long)qq * TJ + kk] : -1.0e30f;
#endif
            }
        }
        auto rmax = opS.template get_row_reduction_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
        reduce_rows(cS, rmax, reduction_operation::max, -1.0e30f);
        auto fac = opS.template get_row_reduction_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
        #pragma unroll
        for (uint16_t e = 0; e < rmax.get_capacity(); ++e) {
            if (rmax.is_valid_element(e)) {
                const float mn = max(mI[e], rmax[e]);
                fac[e] = exp2(mI[e] - mn);
                mI[e] = mn;
            }
        }
        auto cP = opS.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), half>();
        if (cP.get_capacity() != cS.get_capacity()) return;
        #pragma unroll
        for (uint16_t e = 0; e < cS.get_capacity(); ++e) {
            if (cS.is_valid_element(e)) {
                const float p = exp2(cS[e] - *mI.map_iterator(cS.get_iterator(e)));
                cS[e] = p;
                cP[e] = half(p);
            }
        }
        auto rsum = opS.template get_row_reduction_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
        reduce_rows(cS, rsum, reduction_operation::sum, 0.0f);
        #pragma unroll
        for (uint16_t e = 0; e < lI.get_capacity(); ++e) if (lI.is_valid_element(e)) lI[e] = lI[e] * fac[e] + rsum[e];
        // hand the per-row factor to the O layout via threadgroup memory
#if ABL != 1
        fac.store(tensor<threadgroup float, ext1, tensor_inline>(xf, ext1(BQ)));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t e = 0; e < cO.get_capacity(); ++e) {
            if (cO.is_valid_element(e)) cO[e] *= xf[cO.get_multidimensional_index(e)[1]];
        }
#endif
        auto pin = opO.template get_left_input_cooperative_tensor<half, half, float>(cP);
        auto vs = tV.slice(0, k0);
#if ABL != 2
        opO.run(pin, vs, cO);
#endif
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    lI.store(tensor<threadgroup float, ext1, tensor_inline>(xf, ext1(BQ)));
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device half* op_ = out + b * P[20] + i * P[21] + h * P[22];
    device half* gp = g + b * P[16] + i * P[17] + h * P[18];
    #pragma unroll
    for (uint16_t e = 0; e < cO.get_capacity(); ++e) {
        if (cO.is_valid_element(e)) {
            auto idx = cO.get_multidimensional_index(e);
            const int d = idx[0], m = idx[1], qq = q0 + m;
            if (qq < J) {
                float o = cO[e] / xf[m];
                o /= 1.0f + exp(-float(gp[(long)qq * P[19] + d]));
                op_[(long)qq * P[23] + d] = half(o);
            }
        }
    }
}
""".replace("BQ)", f"{BQ})").replace("(BQ,", f"({BQ},").replace("* BQ", f"* {BQ}").replace("[BQ]", f"[{BQ}]") \
   .replace("BK, DH", f"{BK}, DH").replace("DH, BK", f"DH, {BK}").replace("+= BK", f"+= {BK}").replace("NSG", str(NSG)).replace("BLOADV", sys.argv[4] if len(sys.argv) > 4 else "1").replace("ABLV", sys.argv[5] if len(sys.argv) > 5 else "0")
lib = torch.mps.compile_shader(SRC)
from boltz.model.layers.triangular_attention import mps_kernel as K


def run(q, k, v, g, mb, tb):
    B, I, H, J, D = q.shape
    Jp = (J + 63) // 64 * 64
    tbx = tb.expand(B, 1, H, J, J)
    tbp = K._prep_bias(tbx, B, H, J, J, Jp, (tbx.stride(0), tbx.stride(2), tbx.stride(3), tbx.stride(4)), q.device)
    mbx = mb.expand(B, I, 1, 1, J)
    mbp = K._prep_bias(mbx, B, 1, I, J, Jp, (mbx.stride(0), 0, mbx.stride(1), mbx.stride(4)), q.device)
    mbp[..., J:] = -1.0e30
    out = torch.empty((B, I, J, H, D), device=q.device, dtype=torch.float16).transpose(-2, -3)
    s4 = lambda t: list(t.stride()[:4])
    Pp = [J, H, Jp, I] + s4(q) + s4(k) + s4(v) + s4(g) + s4(out)
    per = BQ * NSG
    lib.attn_ct(q, k, v, mbp, tbp, out, Pp, g, threads=(((J + per - 1) // per) * NSG * 32, I * H, B),
                group_size=(NSG * 32, 1, 1))
    return out, (mbp, tbp, Pp)


def timeit(f, n=20):
    for _ in range(3): f()
    torch.mps.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.mps.synchronize(); return (time.perf_counter() - t) / n * 1e3


torch.manual_seed(0)
for N in (274, 70, 37):
    y = torch.randn(1, N, N, 4 * 128, device="mps") * 0.5
    q, k, v, g = (y[..., i * 128:(i + 1) * 128].unflatten(-1, (4, 32)).transpose(-2, -3) for i in range(4))
    q = q / math.sqrt(32)
    tb = torch.randn(1, 1, 4, N, N, device="mps"); mb = 1e9 * ((torch.rand(1, N, 1, 1, N, device="mps") > 0.1).float() - 1)
    ref = K.tri_attention_fused(q, k, v, mb, tb) * torch.sigmoid(g)
    yh = y.half(); qh, kh, vh, gh = (yh[..., i * 128:(i + 1) * 128].unflatten(-1, (4, 32)).transpose(-2, -3) for i in range(4))
    qh = q.half()
    o, (mbp, tbp, Pp) = run(qh, kh, vh, gh, mb, tb)
    B, I, H, J, D = qh.shape; per = BQ * NSG
    out = o
    core = lambda: lib.attn_ct(qh, kh, vh, mbp, tbp, out, Pp, gh, threads=(((J + per - 1) // per) * NSG * 32, I * H, B),
                               group_size=(NSG * 32, 1, 1))
    # current production core: fp16 inputs, fp32 simdgroup matrices, gated
    gs = lambda: K.tri_attention_gated_split(qh, kh, vh, gh, mb, tb, half_mt="f32")
    try:
        gs(); tgs = round(timeit(gs), 3)
    except Exception as e:  # noqa: BLE001
        tgs = f"n/a ({type(e).__name__})"
    print(f"BQ={BQ} BK={BK} NSG={NSG} N={N} max rel err {((o.float() - ref).abs().max() / ref.abs().max()).item():.2e}",
          "| ms fp32 kernel", round(timeit(lambda: K.tri_attention_fused(q, k, v, mb, tb)), 3),
          "gsplit f16in", tgs, "ct core", round(timeit(core), 3))
