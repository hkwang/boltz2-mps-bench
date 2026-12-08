"""Prototype: fp32-accurate GEMM from 3 fp16 tensor-op products (hi*hi + hi*lo + lo*hi), fp32 accumulate."""
import sys, time, torch
SRC = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
using ext2 = dextents<int32_t, 2>;
inline tensor<device half, ext2, tensor_inline> mat(device half* p, int inner, int outer) {
    return tensor<device half, ext2, tensor_inline>(p, ext2(inner, outer)); }

// split fp32 -> hi, lo (fp16), elementwise
kernel void split16(device const float* x [[buffer(0)]], device half* hi [[buffer(1)]], device half* lo [[buffer(2)]],
                    constant long& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return; float v = x[i]; half h = half(v); hi[i] = h; lo[i] = half(v - float(h)); }

template <int BM, int BN, int TERMS>
kernel void gemm_split(device half* Xh [[buffer(0)]], device half* Xl [[buffer(1)]],
                       device half* Wh [[buffer(2)]], device half* Wl [[buffer(3)]],
                       device float* Y [[buffer(4)]], device const float* bias [[buffer(5)]],
                       constant long* P [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    const int M = (int)P[0], N = (int)P[1], K = (int)P[2];
    auto tXh = mat(Xh, K, M); auto tXl = mat(Xl, K, M); auto tWh = mat(Wh, K, N); auto tWl = mat(Wl, K, N);
    constexpr auto d = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                                           matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    const int m0 = tgid.y * BM, n0 = tgid.x * BN;
    auto xh = tXh.slice(0, m0); auto xl = tXl.slice(0, m0); auto wh = tWh.slice(0, n0); auto wl = tWl.slice(0, n0);
    auto c = op.template get_destination_cooperative_tensor<decltype(xh), decltype(wh), float>();
#pragma unroll
    for (uint16_t i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = 0.0f;
    if (TERMS >= 3) { op.run(xl, wh, c); op.run(xh, wl, c); }
    op.run(xh, wh, c);
    const bool hb = P[3] != 0;
#pragma unroll
    for (uint16_t i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            auto idx = c.get_multidimensional_index(i);
            const int n = n0 + idx[0], m = m0 + idx[1];
            if (n < N && m < M) Y[(long)m * N + n] = c[i] + (hb ? bias[n] : 0.0f);
        }
    }
}
template [[host_name("gs3_64_64")]] kernel void gemm_split<64, 64, 3>(device half*, device half*, device half*, device half*, device float*, device const float*, constant long*, uint2);
template [[host_name("gs3_64_32")]] kernel void gemm_split<64, 32, 3>(device half*, device half*, device half*, device half*, device float*, device const float*, constant long*, uint2);
template [[host_name("gs3_32_64")]] kernel void gemm_split<32, 64, 3>(device half*, device half*, device half*, device half*, device float*, device const float*, constant long*, uint2);
template [[host_name("gs3_128_64")]] kernel void gemm_split<128, 64, 3>(device half*, device half*, device half*, device half*, device float*, device const float*, constant long*, uint2);
template [[host_name("gs1_64_64")]] kernel void gemm_split<64, 64, 1>(device half*, device half*, device half*, device half*, device float*, device const float*, constant long*, uint2);
"""
lib = torch.mps.compile_shader(SRC)
def split(x):
    hi = torch.empty(x.shape, device=x.device, dtype=torch.float16); lo = torch.empty_like(hi)
    lib.split16(x, hi, lo, x.numel(), threads=(x.numel(), 1, 1), group_size=(256, 1, 1)); return hi, lo
def linear_split(x, w_split, bias=None, cfg="gs3_64_64"):
    bm, bn = int(cfg.split("_")[1]), int(cfg.split("_")[2])
    M, K = x.shape; N = w_split[0].shape[0]; xh, xl = split(x)
    y = torch.empty((M, N), device=x.device, dtype=torch.float32)
    getattr(lib, cfg)(xh, xl, w_split[0], w_split[1], y, bias if bias is not None else y, [M, N, K, int(bias is not None)],
                      threads=(((N + bn - 1) // bn) * 128, (M + bm - 1) // bm, 1), group_size=(128, 1, 1))
    return y
if __name__ == "__main__" and "time" not in sys.argv:
    torch.manual_seed(0)
    for M, K, N in [(274 * 274, 128, 512), (274 * 274, 512, 128), (274 * 274, 128, 256), (1000, 128, 128), (77, 128, 512)]:
        x = torch.randn(M, K, device="mps") * 2; w = torch.randn(N, K, device="mps") * K ** -0.5; b = torch.randn(N, device="mps")
        ref = (x.cpu().double() @ w.cpu().double().T + b.cpu().double())
        f32 = (x @ w.T + b).cpu().double()
        ws = split(w)
        out = {}
        for cfg in ["gs3_64_64", "gs3_64_32", "gs3_32_64", "gs3_128_64", "gs1_64_64"]:
            y = linear_split(x, ws, b, cfg).cpu().double()
            out[cfg] = ((y - ref).abs().max() / ref.abs().max()).item()
        e32 = ((f32 - ref).abs().max() / ref.abs().max()).item()
        print(f"M={M} K={K} N={N}: fp32 err {e32:.2e} | " + "  ".join(f"{k} {v:.2e}" for k, v in out.items()))


def timing():
    def bench(f, reps=20):
        for _ in range(3): f()
        torch.mps.synchronize(); t = time.perf_counter()
        for _ in range(reps): f()
        torch.mps.synchronize(); return (time.perf_counter() - t) / reps * 1e3
    for M, K, N in [(274 * 274, 128, 512), (274 * 274, 512, 128), (274 * 274, 128, 256), (274 * 274, 128, 128)]:
        x = torch.randn(M, K, device="mps"); w = torch.randn(N, K, device="mps"); ws = split(w)
        xh, xl = split(x); x16 = x.half(); w16 = w.half()
        row = [f"fp32 {bench(lambda: x @ w.T):.3f}", f"fp16 {bench(lambda: x16 @ w16.T):.3f}", f"split-only {bench(lambda: split(x)):.3f}"]
        for cfg in ["gs3_64_64", "gs3_64_32", "gs3_32_64", "gs3_128_64"]:
            row.append(f"{cfg} {bench(lambda: linear_split(x, ws, None, cfg)):.3f}")
        print(f"M={M} K={K} N={N} (ms): " + "  ".join(row))
if "time" in sys.argv: timing()
