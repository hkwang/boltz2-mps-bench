#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define LOG2E 1.4426950408889634f
#define NEG_BIG (-1.0e30f)

// same P layout as tri_attn_pf
template <typename T, typename PT, int NSG, int BQS, int BK, bool PTG>
kernel void tri_attn_mpp(
    device const T* q [[buffer(0)]],
    device const T* k [[buffer(1)]],
    device const T* v [[buffer(2)]],
    device const T* mb [[buffer(3)]],
    device const T* tb [[buffer(4)]],
    device T* out [[buffer(5)]],
    constant long* P [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr int D = 32;
    threadgroup T Pts[PTG ? NSG * BQS * BK : 1];
    const int J = (int)P[0];
    const int H = (int)P[1];
    const int TJ = (int)P[2];
    const int MJ = (int)P[3];
    const int I = (int)P[20];
    const int ih = tgp.y;
    const int i = ih / H;
    const int h = ih - i * H;
    const int b = tgp.z;
    const int q0 = (tgp.x * NSG + sg) * BQS;
    if (q0 >= J) return;

    device const T* qp = q + b * P[4] + i * P[5] + h * P[6];
    device const T* kp = k + b * P[8] + i * P[9] + h * P[10];
    device const T* vp = v + b * P[12] + i * P[13] + h * P[14];
    device T* op = out + b * P[16] + i * P[17] + h * P[18];
    device const T* mp = mb + ((long)b * I + i) * MJ;
    device const T* tp = tb + ((long)b * H + h) * (long)J * TJ;
    const int sqj = (int)P[7], skj = (int)P[11], svj = (int)P[15], soj = (int)P[19];

    using TT = tensor<device T, dextents<int32_t, 2>, tensor_inline>;
    const int qrows = min(BQS, J - q0);
    TT tQ((device T*)(qp + q0 * sqj), dextents<int32_t, 2>(D, qrows), array<int32_t, 2>{1, sqj});

    constexpr auto d1 = matmul2d_descriptor(BQS, BK, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d2 = matmul2d_descriptor(BQS, D, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d1, execution_simdgroup> op1;
    matmul2d<d2, execution_simdgroup> op2;

    auto qT = op1.template get_left_input_cooperative_tensor<T, T, float>();
    qT.load(tQ);

    TT tK0((device T*)kp, dextents<int32_t, 2>(D, BK), array<int32_t, 2>{1, skj});
    TT tV0((device T*)vp, dextents<int32_t, 2>(D, BK), array<int32_t, 2>{1, svj});
    auto cS = op1.template get_destination_cooperative_tensor<decltype(qT), TT, float>();
    auto mrun = op1.template get_row_reduction_destination_cooperative_tensor<decltype(qT), TT, float>();
    auto lrun = op1.template get_row_reduction_destination_cooperative_tensor<decltype(qT), TT, float>();
    auto rtmp = op1.template get_row_reduction_destination_cooperative_tensor<decltype(qT), TT, float>();
#pragma unroll
    for (uint16_t e = 0; e < mrun.get_capacity(); ++e) { mrun[e] = NEG_BIG; lrun[e] = 0.0f; }

    // O destination (left operand is P as cooperative float tensor)
    using TGT = tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline>;
    TGT tP(Pts + (PTG ? sg * BQS * BK : 0), dextents<int32_t, 2>(BK, BQS));
    using PCT = conditional_t<PTG, TGT, decltype(op2.template get_left_input_cooperative_tensor<PT, T, float>())>;
    auto cO = op2.template get_destination_cooperative_tensor<PCT, TT, float>();
#pragma unroll
    for (uint16_t e = 0; e < cO.get_capacity(); ++e) cO[e] = 0.0f;

    // element coordinates are invariant across key blocks: compute once
    constexpr int CAP = BQS * BK / 32;
    short ecol[CAP];
    int eoff[CAP];
#pragma unroll
    for (uint16_t e = 0; e < CAP; ++e) {
        auto idx = cS.get_multidimensional_index(e);
        ecol[e] = idx[0];
        eoff[e] = min(q0 + (int)idx[1], J - 1) * TJ + idx[0];
    }
    for (int k0 = 0; k0 < J; k0 += BK) {
        const int krows = min(BK, J - k0);
        TT tK((device T*)(kp + k0 * skj), dextents<int32_t, 2>(D, krows), array<int32_t, 2>{1, skj});
        TT tV((device T*)(vp + k0 * svj), dextents<int32_t, 2>(D, krows), array<int32_t, 2>{1, svj});
        op1.run(qT, tK, cS);
#pragma unroll
        for (uint16_t e = 0; e < CAP; ++e) {
            int col = k0 + ecol[e];
            float s = ((cS[e] + float(mp[col])) + float(tp[eoff[e] + k0])) * LOG2E;
            if (col >= J) s = NEG_BIG;
            cS[e] = s;
        }
        reduce_rows(cS, rtmp, reduction_operation::max, NEG_BIG);
#pragma unroll
        for (uint16_t e = 0; e < rtmp.get_capacity(); ++e) {
            float mn = max(mrun[e], rtmp[e]);
            rtmp[e] = exp2(mrun[e] - mn);   // rescale factor
            mrun[e] = mn;
        }
        for (auto it = cS.begin(); it != cS.end(); it++) {
            if (!it.is_valid_element()) continue;
            auto mit = mrun.map_iterator(it);
            *it = exp2(*it - *mit);
        }
        for (auto it = cO.begin(); it != cO.end(); it++) {
            if (!it.is_valid_element()) continue;
            auto fit = rtmp.map_iterator(it);
            *it *= *fit;
        }
        auto rs = op1.template get_row_reduction_destination_cooperative_tensor<decltype(qT), TT, float>();
        reduce_rows(cS, rs, reduction_operation::sum, 0.0f);
#pragma unroll
        for (uint16_t e = 0; e < lrun.get_capacity(); ++e) lrun[e] = lrun[e] * rtmp[e] + rs[e];
        if constexpr (PTG) {
            for (auto it = cS.begin(); it != cS.end(); it++) {
                if (!it.is_valid_element()) continue;
                auto idx = it.get_multidimensional_index();
                Pts[sg * BQS * BK + idx[1] * BK + idx[0]] = T(*it);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            op2.run(tP, tV, cO);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            auto pT = op2.template get_left_input_cooperative_tensor<PT, T, float>(cS);
            op2.run(pT, tV, cO);
        }
    }

    for (auto it = cO.begin(); it != cO.end(); it++) {
        if (!it.is_valid_element()) continue;
        auto idx = it.get_multidimensional_index();
        int row = q0 + idx[1];
        if (row < J) {
            auto lit = lrun.map_iterator(it);
            op[row * soj + idx[0]] = T(*it / *lit);
        }
    }
}

#define INSTM(NAME, T, PT, NSG, BQS, BK, PTG) \
template [[host_name(NAME)]] kernel void tri_attn_mpp<T, PT, NSG, BQS, BK, PTG>( \
    device const T*, device const T*, device const T*, device const T*, device const T*, device T*, \
    constant long*, uint3, ushort, ushort);

INSTM("tm_f32_4_16_32_0", float, float, 4, 16, 32, false)
INSTM("tm_f32_4_16_32_1", float, float, 4, 16, 32, true)
INSTM("tm_f32_4_32_32_0", float, float, 4, 32, 32, false)
INSTM("tm_f32_4_32_32_1", float, float, 4, 32, 32, true)
INSTM("tm_f32_4_16_64_0", float, float, 4, 16, 64, false)
INSTM("tm_f32_4_16_64_1", float, float, 4, 16, 64, true)
INSTM("tm_f32_4_32_64_0", float, float, 4, 32, 64, false)
INSTM("tm_f32_4_32_64_1", float, float, 4, 32, 64, true)
INSTM("tm_f32_2_32_32_0", float, float, 2, 32, 32, false)
INSTM("tm_f32_2_32_32_1", float, float, 2, 32, 32, true)
INSTM("tm_f32_4_16_16_0", float, float, 4, 16, 16, false)
INSTM("tm_f32_4_16_16_1", float, float, 4, 16, 16, true)
INSTM("tm_f32_8_16_32_0", float, float, 8, 16, 32, false)
INSTM("tm_f32_8_16_32_1", float, float, 8, 16, 32, true)
INSTM("tm_f32_1_32_32_0", float, float, 1, 32, 32, false)
INSTM("tm_f32_1_32_32_1", float, float, 1, 32, 32, true)
INSTM("tm_f32_4_64_32_0", float, float, 4, 64, 32, false)
INSTM("tm_f32_4_64_32_1", float, float, 4, 64, 32, true)
INSTM("tm_bf16_4_16_32_0", bfloat, float, 4, 16, 32, false)
INSTM("tm_bf16_4_16_32_1", bfloat, float, 4, 16, 32, true)
INSTM("tm_bf16_4_32_32_0", bfloat, float, 4, 32, 32, false)
INSTM("tm_bf16_4_32_32_1", bfloat, float, 4, 32, 32, true)
INSTM("tm_bf16_4_16_64_0", bfloat, float, 4, 16, 64, false)
INSTM("tm_bf16_4_16_64_1", bfloat, float, 4, 16, 64, true)
INSTM("tm_bf16_4_32_64_0", bfloat, float, 4, 32, 64, false)
INSTM("tm_bf16_4_32_64_1", bfloat, float, 4, 32, 64, true)
INSTM("tm_bf16_2_32_32_0", bfloat, float, 2, 32, 32, false)
INSTM("tm_bf16_2_32_32_1", bfloat, float, 2, 32, 32, true)
INSTM("tm_bf16_4_16_16_0", bfloat, float, 4, 16, 16, false)
INSTM("tm_bf16_4_16_16_1", bfloat, float, 4, 16, 16, true)
INSTM("tm_bf16_8_16_32_0", bfloat, float, 8, 16, 32, false)
INSTM("tm_bf16_8_16_32_1", bfloat, float, 8, 16, 32, true)
INSTM("tm_bf16_1_32_32_0", bfloat, float, 1, 32, 32, false)
INSTM("tm_bf16_1_32_32_1", bfloat, float, 1, 32, 32, true)
INSTM("tm_bf16_4_64_32_0", bfloat, float, 4, 64, 32, false)
INSTM("tm_bf16_4_64_32_1", bfloat, float, 4, 64, 32, true)
INSTM("tm_f16_4_16_32_0", half, float, 4, 16, 32, false)
INSTM("tm_f16_4_16_32_1", half, float, 4, 16, 32, true)
INSTM("tm_f16_4_32_32_0", half, float, 4, 32, 32, false)
INSTM("tm_f16_4_32_32_1", half, float, 4, 32, 32, true)
INSTM("tm_f16_4_16_64_0", half, float, 4, 16, 64, false)
INSTM("tm_f16_4_16_64_1", half, float, 4, 16, 64, true)
INSTM("tm_f16_4_32_64_0", half, float, 4, 32, 64, false)
INSTM("tm_f16_4_32_64_1", half, float, 4, 32, 64, true)
INSTM("tm_f16_2_32_32_0", half, float, 2, 32, 32, false)
INSTM("tm_f16_2_32_32_1", half, float, 2, 32, 32, true)
INSTM("tm_f16_4_16_16_0", half, float, 4, 16, 16, false)
INSTM("tm_f16_4_16_16_1", half, float, 4, 16, 16, true)
INSTM("tm_f16_8_16_32_0", half, float, 8, 16, 32, false)
INSTM("tm_f16_8_16_32_1", half, float, 8, 16, 32, true)
INSTM("tm_f16_1_32_32_0", half, float, 1, 32, 32, false)
INSTM("tm_f16_1_32_32_1", half, float, 1, 32, 32, true)
INSTM("tm_f16_4_64_32_0", half, float, 4, 64, 32, false)
INSTM("tm_f16_4_64_32_1", half, float, 4, 64, 32, true)
