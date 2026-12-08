"""Probe MPP matmul2d transpose-flag semantics with split operands."""
import torch
SRC = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal; using namespace mpp::tensor_ops; using ext2 = dextents<int32_t, 2>;
template <bool TL, bool TR>
kernel void mm(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device float* C [[buffer(2)]],
               constant long* P [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
    const int M = (int)P[0], N = (int)P[1], K = (int)P[2];
    // A logical [M,K]: !TL stored [M][K] (extents K,M); TL stored [K][M] (extents M,K)
    auto tA = tensor<device half, ext2, tensor_inline>(A, TL ? ext2(M, K) : ext2(K, M));
    // B logical [N,K] when TR (stored [N][K], extents K,N); !TR stored [K][N] (extents N,K)
    auto tB = tensor<device half, ext2, tensor_inline>(B, TR ? ext2(K, N) : ext2(N, K));
    constexpr auto d = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), TL, TR, false,
                                           matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    const int m0 = tg.y * 64, n0 = tg.x * 64;
    auto a = TL ? tA.slice(m0, 0) : tA.slice(0, m0);
    auto b = TR ? tB.slice(0, n0) : tB.slice(n0, 0);
    auto c = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    for (uint16_t i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = 0.0f;
    op.run(a, b, c);
    for (uint16_t i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) {
        auto idx = c.get_multidimensional_index(i); int n = n0 + idx[0], m = m0 + idx[1];
        if (n < N && m < M) C[m * N + n] = c[i]; }
}
template [[host_name("mm_ff")]] kernel void mm<false,false>(device half*, device half*, device float*, constant long*, uint2);
template [[host_name("mm_ft")]] kernel void mm<false,true>(device half*, device half*, device float*, constant long*, uint2);
template [[host_name("mm_tf")]] kernel void mm<true,false>(device half*, device half*, device float*, constant long*, uint2);
template [[host_name("mm_tt")]] kernel void mm<true,true>(device half*, device half*, device float*, constant long*, uint2);
"""
lib = torch.mps.compile_shader(SRC)
M, N, K = 150, 90, 70
A = torch.randn(M, K, device="mps").half(); B = torch.randn(N, K, device="mps").half()
ref = (A.float() @ B.float().T)
for tl in (False, True):
    for tr in (False, True):
        a = A.T.contiguous() if tl else A
        b = B if tr else B.T.contiguous()
        C = torch.zeros(M, N, device="mps")
        getattr(lib, f"mm_{'t' if tl else 'f'}{'t' if tr else 'f'}")(a, b, C, [M, N, K],
            threads=(((N + 63) // 64) * 128, (M + 63) // 64, 1), group_size=(128, 1, 1))
        print(tl, tr, (C - ref).abs().max().item())
