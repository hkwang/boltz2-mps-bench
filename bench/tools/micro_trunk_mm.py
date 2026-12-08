"""fp32 vs fp16 matmul throughput at pdl1 pair-stack shapes (N=274, c_z=128)."""
import time, torch
N = 274; R = N * N
def bench(f, reps=20):
    for _ in range(3): f()
    torch.mps.synchronize(); t = time.perf_counter()
    for _ in range(reps): f()
    torch.mps.synchronize(); return (time.perf_counter() - t) / reps
for dt in (torch.float32, torch.float16):
    x = torch.randn(R, 128, device="mps", dtype=dt); h = torch.randn(R, 512, device="mps", dtype=dt)
    w1 = torch.randn(512, 128, device="mps", dtype=dt); w2 = torch.randn(128, 512, device="mps", dtype=dt)
    w3 = torch.randn(256, 128, device="mps", dtype=dt)
    a = torch.randn(128, N, N, device="mps", dtype=dt); b = torch.randn(128, N, N, device="mps", dtype=dt)
    for name, f, fl in [("lin 128->512", lambda: x @ w1.T, 2*R*128*512), ("lin 512->128", lambda: h @ w2.T, 2*R*512*128),
                        ("lin 128->256", lambda: x @ w3.T, 2*R*128*256), ("tri bmm 128x274^3", lambda: torch.bmm(a, b.transpose(1, 2)), 2*128*N**3),
                        ("copy z (R x128)", lambda: x.clone(), 0)]:
        t = bench(f); print(f"{str(dt):14s} {name:20s} {t*1e3:7.3f} ms" + (f"  {fl/t/1e12:5.1f} TF/s" if fl else f"  {2*x.numel()*x.element_size()/t/1e9:5.0f} GB/s"))
