"""Prototype: gemm epilogue via cooperative_tensor.store / load vs per-element stores."""
import time, torch
from boltz.model.layers import mps_split_gemm as S
HDR = S._SRC.split("kernel void split16")[0]
SRC = HDR + r"""
template <int BM, int BN, int MODE>
kernel void g(device half* Xh [[buffer(0)]], device half* Wh [[buffer(1)]], device float* Y [[buffer(2)]],
              device float* Rz [[buffer(3)]], constant long* P [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    const int M = (int)P[0], N = (int)P[1], K = (int)P[2];
    auto tXh = mat(Xh, K, M); auto tWh = mat(Wh, K, N);
    constexpr auto d = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                                           matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    const int m0 = tgid.y * BM, n0 = tgid.x * BN;
    auto xh = tXh.slice(0, m0); auto wh = tWh.slice(0, n0);
    auto c = op.template get_destination_cooperative_tensor<decltype(xh), decltype(wh), float>();
#pragma unroll
    for (uint16_t i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = 0.0f;
    op.run(xh, wh, c);
    if (MODE == 0) {
#pragma unroll
      for (uint16_t i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) {
        auto idx = c.get_multidimensional_index(i); const int n = n0 + idx[0], m = m0 + idx[1];
        if (n < N && m < M) Y[(long)m * N + n] = P[5] ? Rz[(long)m * N + n] + c[i] : c[i];
      }
    } else {
      auto tY = tensor<device float, ext2, tensor_inline>(Y, ext2(N, M));
      auto y = tY.slice(n0, m0);
      if (P[5]) {
        auto tR = tensor<device float, ext2, tensor_inline>(Rz, ext2(N, M));
        auto r = op.template get_destination_cooperative_tensor<decltype(xh), decltype(wh), float>();
        r.load(tR.slice(n0, m0));
#pragma unroll
        for (uint16_t i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] += r[i];
      }
      c.store(y);
    }
}
template [[host_name("g0")]] kernel void g<64, 64, 0>(device half*, device half*, device float*, device float*, constant long*, uint2);
template [[host_name("g1")]] kernel void g<64, 64, 1>(device half*, device half*, device float*, device float*, constant long*, uint2);
template [[host_name("g1_32")]] kernel void g<32, 64, 1>(device half*, device half*, device float*, device float*, constant long*, uint2);
template [[host_name("g1_128")]] kernel void g<64, 128, 1>(device half*, device half*, device float*, device float*, constant long*, uint2);
"""
lib = torch.mps.compile_shader(SRC)
def timeit(f, n=20):
    for _ in range(3): f()
    torch.mps.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.mps.synchronize(); return (time.perf_counter() - t) / n * 1e3
for M, N in ((274 * 274 - 3, 516), (274 * 274, 128)):
    K = 128
    x = torch.randn(M, K, device="mps").half(); w = torch.randn(N, K, device="mps").half()
    rz = torch.randn(M, N, device="mps")
    ref = x.float() @ w.float().T
    for res in (0, 1):
        for name, bm, bn in (("g0", 64, 64), ("g1", 64, 64), ("g1_32", 32, 64), ("g1_128", 64, 128)):
            y = torch.empty(M, N, device="mps")
            P = torch.tensor([M, N, K, 0, 0, res, 0, 0], dtype=torch.int64, device="mps")
            call = lambda: getattr(lib, name)(x, w, y, rz, P, threads=(((N + bn - 1) // bn) * 128, (M + bm - 1) // bm), group_size=(128, 1))
            t = timeit(call)
            err = (y - (ref + (rz if res else 0))).abs().max().item()
            print(f"M={M} N={N} res={res} {name:7s} {t:.3f} ms  {M*N*4*(1+res)/t/1e6:.0f} GB/s  err {err:.1e}", flush=True)
