import torch, time, itertools
HDR = r'''
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
template <int BM, int BN, int NSG, bool RELAX, typename TO>
kernel void mm_nt(device half* A [[buffer(0)]], device half* W [[buffer(1)]], device TO* C [[buffer(2)]],
                  constant long* P [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]])
{
    const int M = (int)P[0], N = (int)P[1], K = (int)P[2];
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(K, M));
    auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(K, N));
    auto tC = tensor<device TO, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, RELAX,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto mA = tA.slice(0, tgid.y * BM);
    auto mW = tW.slice(0, tgid.x * BN);
    auto mC = tC.slice(tgid.x * BN, tgid.y * BM);
    op.run(mA, mW, mC);
}
'''
cfgs = [(bm, bn, nsg, rl, to) for bm, bn in ((32, 32), (64, 32), (32, 64), (64, 64), (128, 64), (64, 128), (128, 128)) for nsg in (4, 8) for rl in (0, 1) for to in ("half",)]
inst = "".join(f'template [[host_name("mm_{bm}_{bn}_{nsg}_{rl}_{to}")]] kernel void mm_nt<{bm},{bn},{nsg},{"true" if rl else "false"},{to}>(device half*, device half*, device {to}*, constant long*, uint2);\n' for bm, bn, nsg, rl, to in cfgs)
lib = torch.mps.compile_shader(HDR + inst)
def bench(fn, reps=50):
    for _ in range(5): fn()
    torch.mps.synchronize(); t = time.perf_counter()
    for _ in range(reps): fn()
    torch.mps.synchronize(); return (time.perf_counter() - t) / reps
for M, K, N in ((274, 768, 3072), (135, 768, 3072), (274, 1536, 768), (274, 768, 73728)):
    A = torch.randn(M, K, device="mps", dtype=torch.half); W = torch.randn(N, K, device="mps", dtype=torch.half)
    ref = torch.nn.functional.linear(A, W)
    base = bench(lambda: torch.nn.functional.linear(A, W))
    res = []
    for bm, bn, nsg, rl, to in cfgs:
        C = torch.empty(M, N, device="mps", dtype=torch.half)
        f = getattr(lib, f"mm_{bm}_{bn}_{nsg}_{rl}_{to}")
        run = lambda: f(A, W, C, [M, N, K], threads=(((N + bn - 1) // bn) * 32 * nsg, (M + bm - 1) // bm, 1), group_size=(32 * nsg, 1, 1))
        try:
            run(); err = (C.float() - ref.float()).abs().max().item(); dt = bench(run)
        except Exception as e:
            print("fail", bm, bn, nsg, rl, e); continue
        res.append((dt, bm, bn, nsg, rl, err))
    res.sort()
    print(f"M={M} K={K} N={N}: torch linear {base*1e6:.1f} us ({2*M*K*N/base/1e12:.1f} TF)")
    for dt, bm, bn, nsg, rl, err in res[:5]:
        print(f"   {bm}x{bn} sg{nsg} relax{rl}: {dt*1e6:.1f} us ({2*M*K*N/dt/1e12:.1f} TF) err {err:.2e}")
