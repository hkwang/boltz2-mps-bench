"""tri_contract: store epilogue + tile sweep vs current (bitwise check). usage: sweep_contract.py <terms> <N...>"""
import sys, time, torch
from boltz.model.layers import mps_split_gemm as S
src = S._SRC
prelude = src[: src.index("kernel void")]
K = r"""
template <bool TL, bool TR, int BI, int BJ, int SG, bool ST>
kernel void tc(device half* Gh [[buffer(0)]], device half* Gl [[buffer(1)]],
               device float* C [[buffer(2)]], constant long* P [[buffer(3)]],
               uint3 tgid [[threadgroup_position_in_grid]]) {
    const int N = (int)P[0], D = (int)P[1];
    const long NN = (long)N * N;
    device half* ah = Gh + tgid.z * NN; device half* al = Gl + tgid.z * NN;
    device half* bh = Gh + (D + tgid.z) * NN; device half* bl = Gl + (D + tgid.z) * NN;
    auto tAh = mat(ah, N, N); auto tAl = mat(al, N, N); auto tBh = mat(bh, N, N); auto tBl = mat(bl, N, N);
    constexpr auto d = matmul2d_descriptor(BI, BJ, static_cast<int>(dynamic_extent), TL, TR, false,
                                           matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<SG>> op;
    const int i0 = tgid.y * BI, j0 = tgid.x * BJ;
    auto a_h = TL ? tAh.slice(i0, 0) : tAh.slice(0, i0); auto a_l = TL ? tAl.slice(i0, 0) : tAl.slice(0, i0);
    auto b_h = TR ? tBh.slice(0, j0) : tBh.slice(j0, 0); auto b_l = TR ? tBl.slice(0, j0) : tBl.slice(j0, 0);
    auto c = op.template get_destination_cooperative_tensor<decltype(a_h), decltype(b_h), float>();
#pragma unroll
    for (uint16_t i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = 0.0f;
    if (P[7]) { op.run(a_l, b_h, c); op.run(a_h, b_l, c); } op.run(a_h, b_h, c);
    device float* out = C + tgid.z * NN;
    if (ST) { c.store(tensor<device float, ext2, tensor_inline>(out, ext2(N, N)).slice(j0, i0)); return; }
#pragma unroll
    for (uint16_t i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            auto idx = c.get_multidimensional_index(i);
            const int j = j0 + idx[0], ii = i0 + idx[1];
            if (j < N && ii < N) out[(long)ii * N + j] = c[i];
        }
    }
}
"""
CF = [(64, 64, 4, 0), (64, 64, 4, 1), (32, 128, 4, 1), (128, 32, 4, 1), (64, 128, 4, 1), (128, 64, 4, 1), (128, 128, 8, 1), (64, 128, 8, 1), (128, 64, 8, 1), (32, 64, 4, 1), (64, 32, 4, 1)]
inst = ""
for tl, tr, nm in ((0, 1, "out"), (1, 0, "in")):
    for a, b, c, st in CF:
        inst += f'template [[host_name("tc_{nm}_{a}_{b}_{c}_{st}")]] kernel void tc<{"true" if tl else "false"}, {"true" if tr else "false"}, {a}, {b}, {c}, {"true" if st else "false"}>(device half*, device half*, device float*, constant long*, uint3);\n'
lib = torch.mps.compile_shader(prelude + K + inst)
terms = int(sys.argv[1]); Ns = [int(x) for x in sys.argv[2:]] or [274, 124]
def timeit(fn, reps=20):
    for _ in range(3): fn()
    torch.mps.synchronize(); t0 = time.perf_counter()
    for _ in range(reps): fn()
    torch.mps.synchronize(); return (time.perf_counter() - t0) / reps * 1e3
for N in Ns:
    D = 128
    gh = torch.randn(2 * D, N * N, device="mps", dtype=torch.float16); gl = gh * 1e-3
    P = [N, D] + [0] * 5 + [int(terms == 3)]
    for nm in ("out", "in"):
        res, outs = [], {}
        for a, b, c, st in CF:
            y = torch.zeros(D, N * N, device="mps")
            f = lambda: getattr(lib, f"tc_{nm}_{a}_{b}_{c}_{st}")(gh, gl, y, P, threads=(((N + b - 1) // b) * 32 * c, (N + a - 1) // a, D), group_size=(32 * c, 1, 1))
            f(); torch.mps.synchronize(); outs[(a, b, c, st)] = y.clone()
            res.append(((a, b, c, st), timeit(f)))
        base = outs[(64, 64, 4, 0)]
        eq = {k: torch.equal(base, v) for k, v in outs.items()}
        r = dict(res); res.sort(key=lambda x: x[1])
        print(f"N={N} terms={terms} {nm}: cur {r[(64, 64, 4, 0)]:.3f} store64 {r[(64, 64, 4, 1)]:.3f} | best " + " ".join(f"{a}x{b}/{c}{'s' if st else ''}={v:.3f}{'' if eq[(a, b, c, st)] else '(!=)'}" for (a, b, c, st), v in res[:5]), flush=True)
# careful re-measure of candidates, interleaved, min over rounds
print("--- interleaved")
for N in Ns:
    D = 128
    gh = torch.randn(2 * D, N * N, device="mps", dtype=torch.float16); gl = gh * 1e-3
    P = [N, D] + [0] * 5 + [int(terms == 3)]
    for nm in ("out", "in"):
        cands = [(64, 64, 4, 0), (64, 64, 4, 1), (32, 128, 4, 1), (128, 64, 4, 1), (64, 128, 8, 1), (128, 32, 4, 1)]
        best = {k: 1e9 for k in cands}
        y = torch.zeros(D, N * N, device="mps")
        for rnd in range(5):
            for a, b, c, st in cands:
                f = lambda: getattr(lib, f"tc_{nm}_{a}_{b}_{c}_{st}")(gh, gl, y, P, threads=(((N + b - 1) // b) * 32 * c, (N + a - 1) // a, D), group_size=(32 * c, 1, 1))
                best[(a, b, c, st)] = min(best[(a, b, c, st)], timeit(f, 15))
        print(f"N={N} terms={terms} {nm}: " + " ".join(f"{a}x{b}/{c}{'s' if st else ''}={v:.3f}" for (a, b, c, st), v in best.items()), flush=True)
