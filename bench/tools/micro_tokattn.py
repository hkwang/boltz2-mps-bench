import time, torch
from boltz.model.layers.triangular_attention import mps_kernel as K
dev = "mps"
def t(fn, reps=200):
    for _ in range(10): fn()
    torch.mps.synchronize(); t0 = time.perf_counter()
    for _ in range(reps): fn()
    torch.mps.synchronize(); return (time.perf_counter() - t0) / reps * 1e6
for N in (135, 274):
    x = torch.randn(1, N, 4, 16, 48, device=dev, dtype=torch.float16)
    tb, mb = K.prep_token_bias(torch.randn(1, 1, 16, N, N, device=dev), torch.zeros(1, N, device=dev))
    ref = K.token_attention(x[:, :, 0], x[:, :, 1], x[:, :, 2], x[:, :, 3], mb, tb[0])
    for mt in ("f32", "f16"):
        for cfg in ((4, 16), (2, 16), (1, 16), (2, 32), (4, 32)):
            f = lambda: K.token_attention(x[:, :, 0], x[:, :, 1], x[:, :, 2], x[:, :, 3], mb, tb[0], mt=mt, cfg=cfg)
            d = (f().float() - ref.float()).abs().max().item()
            print(N, mt, cfg, f"{t(f):6.1f} us  d={d:.1e}")
    big = torch.randn(1, 4096, 4096, device=dev)
    print(N, "noop-ish add 1 elem", f"{t(lambda: x.add(0)):6.1f} us")
