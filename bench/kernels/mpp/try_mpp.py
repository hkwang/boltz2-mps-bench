import torch, time
SRC = r'''
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// C[M,N] (row-major, fp32) = A[M,K] (half, row-major) * W[N,K]^T (half, row-major)
// tensor extents are (inner, outer): A is (K, M), W is (K, N), C is (N, M)
kernel void mm_nt(device half* A [[buffer(0)]], device half* W [[buffer(1)]], device float* C [[buffer(2)]],
                  constant long* P [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]])
{
    const int M = (int)P[0], N = (int)P[1], K = (int)P[2];
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(K, M));
    auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(K, N));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, tgid.y * 64);
    auto mW = tW.slice(0, tgid.x * 32);
    auto mC = tC.slice(tgid.x * 32, tgid.y * 64);
    op.run(mA, mW, mC);
}
'''
lib = torch.mps.compile_shader(SRC)
print("compiled OK")
for M, K, N in ((274, 768, 3072), (135, 768, 3072), (4096, 768, 3072)):
    A = torch.randn(M, K, device="mps", dtype=torch.half); W = torch.randn(N, K, device="mps", dtype=torch.half)
    C = torch.zeros(M, N, device="mps")
    P = torch.tensor([M, N, K], dtype=torch.int32, device="mps")
    run = lambda: lib.mm_nt(A, W, C, [M, N, K], threads=(((N + 31) // 32) * 128, (M + 63) // 64, 1), group_size=(128, 1, 1))
    C.zero_(); run(); ref = A.float() @ W.float().t()
    print(M, K, N, "max|d|", (C - ref).abs().max().item())
    for _ in range(5): C.zero_(); run()
    torch.mps.synchronize(); t = time.perf_counter()
    for _ in range(50): run()
    torch.mps.synchronize(); dt = (time.perf_counter() - t) / 50
    print(f"  mpp {dt*1e6:.1f} us {2*M*K*N/dt/1e12:.1f} TF")
