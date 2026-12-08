import torch, time, torch.nn.functional as F
from boltz.model.layers import mps_gemm as G
torch.manual_seed(0); dev = "mps"
def t(fn, reps=100):
    for _ in range(5): fn()
    torch.mps.synchronize(); t0 = time.perf_counter()
    for _ in range(reps): fn()
    torch.mps.synchronize(); return (time.perf_counter() - t0) / reps * 1e6
for M in (135, 274, 7):
    for dt in (torch.float16, torch.bfloat16):
        x = torch.randn(1, M, 768, device=dev, dtype=dt); w = torch.randn(3072, 768, device=dev, dtype=dt) * .03; b = torch.randn(3072, device=dev, dtype=dt)
        ref = F.linear(x, w, b); y = G.linear(x, w, b)
        e1 = (y.float() - ref.float()).abs().max().item()
        a = torch.randn(1, M, 768, device=dev); L = 3; gates = torch.randn(1, M, L, 2, 768, device=dev)
        w2 = torch.randn(768, 1536, device=dev, dtype=dt) * .03; u = torch.randn(1, M, 1536, device=dev, dtype=dt)
        ref2 = torch.addcmul(a, gates[:, :, 1, 0], F.linear(u, w2).float()); a2 = a.clone(); G.linear_residual(u, w2, a2, gates[:, :, 1, 0])
        e2 = (a2 - ref2).abs().max().item()
        w3 = torch.randn(3 * 1536, 768, device=dev, dtype=dt) * .03
        h = F.linear(x, w3); ref3 = h[..., :1536] * F.silu(h[..., 1536:3072]) * h[..., 3072:]
        e3 = (G.linear_swiglu(x, w3).float() - ref3.float()).abs().max().item()
        print(M, dt, f"linear+bias {e1:.1e}  residual {e2:.1e}  swiglu {e3:.1e} (ref max {ref3.abs().max().item():.1f})")
        if dt == torch.float16 and M > 7:
            print("   us: linear qkvg", f"{t(lambda: G.linear(x, w, b)):.1f} vs torch {t(lambda: F.linear(x, w, b)):.1f};",
                  "swiglu", f"{t(lambda: G.linear_swiglu(x, w3)):.1f} vs torch lin {t(lambda: F.linear(x, w3)):.1f};",
                  "resid", f"{t(lambda: G.linear_residual(u, w2, a2, gates[:, :, 1, 0])):.1f} vs torch lin {t(lambda: F.linear(u, w2)):.1f}")
