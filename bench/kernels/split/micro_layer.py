"""Per-op time of the fused split pair stack (N=274) for TERMS=3 and TERMS=1."""
import os, time, torch
from boltz.model.layers import mps_split_gemm as S
from boltz.model.layers.pairformer import PairformerLayer
def timeit(f, n=10):
    for _ in range(2): f()
    torch.mps.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.mps.synchronize(); return (time.perf_counter() - t) / n * 1e3
N = 274
L = PairformerLayer(384, 128, 16).to("mps").eval()
z = torch.randn(1, N, N, 128, device="mps"); pm = torch.ones(1, N, N, device="mps")
s = torch.randn(1, N, 384, device="mps"); m = torch.ones(1, N, device="mps")
os.environ["BOLTZ_MPS_SPLIT_GEMM"] = "1"
with torch.no_grad():
    for terms in ("3", "1"):
        os.environ["BOLTZ_MPS_SPLIT_TERMS"] = terms
        r = {
            "tri_mul_out": timeit(lambda: S.triangle_mult(L.tri_mul_out, z, pm, True, residual=True)),
            "tri_mul_in": timeit(lambda: S.triangle_mult(L.tri_mul_in, z, pm, False, residual=True)),
            "tri_att_start": timeit(lambda: S.triangle_attention(L.tri_att_start, z, pm, residual=True)),
            "tri_att_end": timeit(lambda: S.triangle_attention(L.tri_att_end, z, pm, residual=True)),
            "transition_z": timeit(lambda: L.transition_z._mps_split_forward(z, residual=True)),
            "layer": timeit(lambda: L(s, z, m, pm)),
        }
        print("terms", terms, {k: round(v, 2) for k, v in r.items()}, flush=True)
