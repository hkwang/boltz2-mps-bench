"""fp16 token-layer GEMMs: MPS F.linear vs MPP tensor-op kernels (scalar vs cooperative-tensor store epilogue)."""
import sys, time, torch, torch.nn.functional as F
from boltz.model.layers import mps_gemm as G
HDR = G._SRC.split("// P: 0 M, 1 N, 2 K, 3 a row stride")[0]
SRC = HDR + r"""
template <int BM, int BN, int NSG, int MODE>
kernel void g16(device half* X [[buffer(0)]], device half* W [[buffer(1)]], device half* Y [[buffer(2)]],
                constant long* P [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    const int M = (int)P[0], N = (int)P[1], K = (int)P[2];
    auto tX = mat(X, K, M); auto tW = mat(W, K, N);
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    const int m0 = tgid.y * BM, n0 = tgid.x * BN;
    auto mX = tX.slice(0, m0); auto mW = tW.slice(0, n0);
    auto c = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    op.run(mX, mW, c);
    if (MODE == 0) {
#pragma unroll
        for (uint16_t i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) {
            auto idx = c.get_multidimensional_index(i); const int n = n0 + idx[0], m = m0 + idx[1];
            if (n < N && m < M) Y[(long)m * N + n] = half(c[i]);
        }
    } else {
        auto h = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), half>();
#pragma unroll
        for (uint16_t i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) h[i] = half(c[i]);
        h.store(mat(Y, N, M).slice(n0, m0));
    }
}
#define I(BM, BN, NSG) \
template [[host_name("s_" #BM "_" #BN "_" #NSG)]] kernel void g16<BM, BN, NSG, 0>(device half*, device half*, device half*, constant long*, uint2); \
template [[host_name("t_" #BM "_" #BN "_" #NSG)]] kernel void g16<BM, BN, NSG, 1>(device half*, device half*, device half*, constant long*, uint2);
I(64, 64, 4) I(32, 64, 4) I(64, 32, 4) I(32, 32, 4) I(64, 128, 4) I(32, 128, 4) I(16, 64, 2) I(32, 64, 2)
"""
lib = torch.mps.compile_shader(SRC)
def t(fn, reps=200):
    for _ in range(10): fn()
    torch.mps.synchronize(); t0 = time.perf_counter()
    for _ in range(reps): fn()
    torch.mps.synchronize(); return (time.perf_counter() - t0) / reps * 1e6
M = int(sys.argv[1]) if len(sys.argv) > 1 else 274
h = dict(device="mps", dtype=torch.float16)
for K, N, name in ((768, 3072, "qkvg"), (768, 768, "o"), (768, 4608, "h"), (1536, 768, "out")):
    x = torch.randn(M, K, **h); w = torch.randn(N, K, **h) * 0.03
    ref = F.linear(x, w); base = t(lambda: F.linear(x, w))
    res = [f"{name:5s} K={K} N={N}: F.linear {base:6.1f}"]
    for mode in ("s", "t"):
        for bm, bn, nsg in ((64, 64, 4), (32, 64, 4), (64, 32, 4), (32, 32, 4), (64, 128, 4), (32, 128, 4), (16, 64, 2), (32, 64, 2)):
            y = torch.empty(M, N, **h)
            fn = getattr(lib, f"{mode}_{bm}_{bn}_{nsg}")
            call = lambda: fn(x, w, y, [M, N, K], threads=(((N + bn - 1) // bn) * 32 * nsg, (M + bm - 1) // bm, 1), group_size=(32 * nsg, 1, 1))
            us = t(call); err = (y.float() - ref.float()).abs().max().item()
            res.append(f"{mode}{bm}x{bn}/{nsg} {us:6.1f}" + ("" if err < 0.05 else f"(ERR {err:.2f})"))
    print(" | ".join(res), flush=True)
