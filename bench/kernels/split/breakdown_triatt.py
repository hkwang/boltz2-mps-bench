"""Per-stage GPU time of the split triangle attention (BOLTZ_MPS_SPLIT_TERMS honoured)."""
import math, os, sys, time, torch
os.environ.setdefault("BOLTZ_MPS_SPLIT_GEMM", "1")
from boltz.model.layers import mps_split_gemm as S
from boltz.model.layers.triangular_attention import mps_kernel
from boltz.model.layers.triangular_attention.attention import TriangleAttentionStartingNode as TS, TriangleAttentionEndingNode as TE
def timeit(f, n=20):
    for _ in range(3): f()
    torch.mps.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.mps.synchronize(); return (time.perf_counter() - t) / n * 1e3
N = int(sys.argv[1]) if len(sys.argv) > 1 else 274
torch.manual_seed(0)
for cls in (TS, TE):
    m = cls(128, 32, 4, inf=1e9).to("mps").eval()
    with torch.no_grad():
        for p in m.parameters(): p.normal_(0, 0.1)
        x = torch.randn(1, N, N, 128, device="mps"); mask = (torch.rand(1, N, N, device="mps") > 0.05).float()
        full = timeit(lambda: S.triangle_attention(m, x, mask, residual=True))
        xv, mv = (x, mask) if m.starting else (x.transpose(-2, -3), mask.transpose(-1, -2))
        ln = timeit(lambda: S.ln_split(xv[0], m.layer_norm.weight, m.layer_norm.bias, m.layer_norm.eps))
        xs = S.ln_split(xv[0], m.layer_norm.weight, m.layer_norm.bias, m.layer_norm.eps)
        S.triangle_attention(m, x, mask)
        _, win, wo = m.__dict__["_split_att_cache"][:3]
        gi = timeit(lambda: S.gemm(xs, win))
        y = S.gemm(xs, win); HD = 128; W = win[0].shape[0]
        y5 = y.view(1, N, N, W)
        q, k, v = (y5[..., i * HD:(i + 1) * HD].unflatten(-1, (4, 32)).transpose(-2, -3) for i in range(3))
        tb = y5[..., 4 * HD:].permute(0, 3, 1, 2).unsqueeze(1); mb = m.inf * (mv[..., :, None, None, :] - 1)
        g = y5[..., 3 * HD:4 * HD].unflatten(-1, (4, 32)).transpose(-2, -3)
        wl = S._p([])[7] == 1
        att = timeit(lambda: mps_kernel.tri_attention_gated_split(q, k, v, g, mb, tb, transpose_out=not m.starting, write_lo=wl))
        hh, hl = mps_kernel.tri_attention_gated_split(q, k, v, g, mb, tb, transpose_out=not m.starting, write_lo=wl)
        res = x.reshape(N * N, 128)
        go = timeit(lambda: S.gemm((hh.view(-1, HD), hl.view(-1, HD)), wo, residual=res))
        print(f"{cls.__name__[-12:]} N={N} terms={os.environ.get('BOLTZ_MPS_SPLIT_TERMS','3')}: full {full:.2f} | ln {ln:.2f} gemm_in {gi:.2f} attn {att:.2f} gemm_out {go:.2f} | sum {ln+gi+att+go:.2f}")
