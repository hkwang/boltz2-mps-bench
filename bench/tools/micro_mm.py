import time, torch
import torch.nn.functional as F
def t(fn, reps=50):
    for _ in range(5): fn()
    torch.mps.synchronize(); t0 = time.perf_counter()
    for _ in range(reps): fn()
    torch.mps.synchronize(); return (time.perf_counter() - t0) / reps
dev = "mps"
for dt in (torch.float16, torch.bfloat16, torch.float32):
    for M, K, N in ((274, 768, 3072), (135, 768, 3072), (274, 768, 73728), (4096, 768, 3072), (274*274, 128, 128)):
        x = torch.randn(M, K, device=dev, dtype=dt); w = torch.randn(N, K, device=dev, dtype=dt); wt = w.t().contiguous()
        a = t(lambda: F.linear(x, w)); b = t(lambda: x @ wt)
        fl = 2 * M * K * N
        print(f"{str(dt)[6:]:8s} M={M:6d} K={K} N={N:6d}  linear {a*1e6:8.1f}us {fl/a/1e12:5.1f}TF   x@wT {b*1e6:8.1f}us {fl/b/1e12:5.1f}TF")
