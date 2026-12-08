import os, time, torch
from boltz.model.layers.triangular_attention.attention import TriangleAttentionStartingNode as TS, TriangleAttentionEndingNode as TE
def timeit(f, n=10):
    for _ in range(2): f()
    torch.mps.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.mps.synchronize(); return (time.perf_counter() - t) / n * 1e3
torch.manual_seed(0)
for N in (274, 70):
  for cls in (TS, TE):
    m = cls(128, 32, 4, inf=1e9).to("mps").eval()
    with torch.no_grad():
        for p in m.parameters(): p.normal_(0, 0.1)
        x = torch.randn(1, N, N, 128, device="mps"); mask = (torch.rand(1, N, N, device="mps") > 0.05).float()
        os.environ["BOLTZ_MPS_SPLIT_GEMM"] = "0"; r = m(x, mask=mask); t0 = timeit(lambda: m(x, mask=mask))
        rc = m.cpu()(x.cpu(), mask=mask.cpu()); m.to("mps")
        os.environ["BOLTZ_MPS_SPLIT_GEMM"] = "1"; o = m(x, mask=mask); t1 = timeit(lambda: m(x, mask=mask))
        sc = rc.abs().max().item()
        print(cls.__name__[-12:], N, f"err vs cpu32: mps32={(r.cpu()-rc).abs().max().item()/sc:.2e} split={(o.cpu()-rc).abs().max().item()/sc:.2e} | ms {t0:.2f} -> {t1:.2f}", flush=True)
