"""Accuracy + timing of Transition: stock fp32 vs split-fp16 fused path (MPS)."""
import os, sys, time, torch
from boltz.model.layers.transition import Transition
torch.manual_seed(0)
dev = "mps"
def timeit(f, n=20):
    for _ in range(3): f()
    torch.mps.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.mps.synchronize(); return (time.perf_counter() - t) / n * 1e3
for (R, D) in [(274 * 274, 128), (257 * 257, 128), (274, 384), (373 * 2, 384)]:
    m = Transition(D, 4 * D).to(dev).eval()
    with torch.no_grad():
        for p in m.parameters(): p.normal_(0, D ** -0.5)
        m.norm.weight.normal_(1, 0.1); m.norm.bias.normal_(0, 0.1)
        x = torch.randn(1, R, D, device=dev) * 3 + 1
        os.environ["BOLTZ_MPS_SPLIT_GEMM"] = "0"; ref32 = m(x)
        ref64 = m.cpu().double()(x.cpu().double()); m.float().to(dev)
        os.environ["BOLTZ_MPS_SPLIT_GEMM"] = "1"; out = m(x)
        sc = ref64.abs().max().item()
        e32 = (ref32.cpu().double() - ref64).abs().max().item() / sc
        es = (out.cpu().double() - ref64).abs().max().item() / sc
        os.environ["BOLTZ_MPS_SPLIT_GEMM"] = "0"; t32 = timeit(lambda: m(x))
        os.environ["BOLTZ_MPS_SPLIT_GEMM"] = "1"; ts = timeit(lambda: m(x))
    print(f"R={R} D={D}: err fp32={e32:.2e} split={es:.2e} | ms fp32={t32:.2f} split={ts:.2f} x{t32/ts:.2f}", flush=True)
