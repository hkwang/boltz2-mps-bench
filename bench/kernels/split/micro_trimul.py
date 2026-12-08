"""Accuracy + timing of triangle multiplication: stock fp32 vs split-fp16 path (MPS)."""
import os, time, torch
from boltz.model.layers.triangular_mult import TriangleMultiplicationOutgoing as TO, TriangleMultiplicationIncoming as TI
torch.manual_seed(0)
import torch.nn.functional as Fn
def ref(m, x, mask, out):
    W = lambda l: l.weight.detach().cpu().double()
    ln = lambda l, v: Fn.layer_norm(v, (128,), W(l), l.bias.detach().cpu().double(), l.eps)
    xi = ln(m.norm_in, x)
    g = (xi @ W(m.p_in).T) * torch.sigmoid(xi @ W(m.g_in).T) * mask[..., None]
    a, b = g.chunk(2, -1)
    c = torch.einsum("bikd,bjkd->bijd" if out else "bkid,bkjd->bijd", a, b)
    return (ln(m.norm_out, c) @ W(m.p_out).T) * torch.sigmoid(xi @ W(m.g_out).T)
def timeit(f, n=10):
    for _ in range(2): f()
    torch.mps.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.mps.synchronize(); return (time.perf_counter() - t) / n * 1e3
for N in [274, 257, 70]:
    for cls in (TO, TI):
        m = cls(128).to("mps").eval()
        with torch.no_grad():
            for p in m.parameters(): p.normal_(0, 128 ** -0.5)
            m.norm_in.weight.normal_(1, .1); m.norm_out.weight.normal_(1, .1)
            x = torch.randn(1, N, N, 128, device="mps") * 2 + .5
            mask = (torch.rand(1, N, N, device="mps") > 0.05).float()
            os.environ["BOLTZ_MPS_SPLIT_GEMM"] = "0"; r32 = m(x, mask)
            r64 = ref(m, x.cpu().double(), mask.cpu().double(), cls is TO)
            os.environ["BOLTZ_MPS_SPLIT_GEMM"] = "1"; o = m(x, mask)
            sc = r64.abs().max().item()
            e32 = (r32.cpu().double() - r64).abs().max().item() / sc
            es = (o.cpu().double() - r64).abs().max().item() / sc
            os.environ["BOLTZ_MPS_SPLIT_GEMM"] = "0"; t32 = timeit(lambda: m(x, mask))
            os.environ["BOLTZ_MPS_SPLIT_GEMM"] = "1"; ts = timeit(lambda: m(x, mask))
        print(f"{cls.__name__[-8:]} N={N}: relerr fp32={e32:.2e} split={es:.2e} | ms fp32={t32:.2f} split={ts:.2f} x{t32/ts:.2f}", flush=True)
