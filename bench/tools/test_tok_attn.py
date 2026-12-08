import sys, time, torch
from boltz.model.layers.triangular_attention import mps_kernel as K
torch.manual_seed(0)
dev = "mps"
for N in (135, 274, 7):
    B, H, D, L = 1, 16, 48, 2
    qkvg = torch.randn(B, N, 4, H, D, device=dev) * 0.5
    bias = torch.randn(L, B, H, N, N, device=dev)
    mask = torch.ones(B, N, device=dev); mask[:, -3:] = 0
    mbias = (1 - mask) * -1e6
    tb, mb = K.prep_token_bias(bias, mbias)
    def ref(x, l):
        q, k, v, g = [x[:, :, j].float().transpose(1, 2) for j in range(4)]
        sc = q @ k.transpose(-1, -2) + bias[l] + mbias[:, None, None, :]
        return (torch.sigmoid(g) * (sc.softmax(-1) @ v)).transpose(1, 2)
    for dt, mt in ((torch.float32, "f32"), (torch.float16, "f32"), (torch.float16, "f16"), (torch.bfloat16, "f32")):
        x = qkvg.to(dt)
        o = K.token_attention(x[:, :, 0], x[:, :, 1], x[:, :, 2], x[:, :, 3], mb, tb[1], mt=mt)
        r = ref(x, 1)
        print(N, dt, mt, "max|d|", f"{(o.float() - r).abs().max().item():.2e}", "ref max", f"{r.abs().max().item():.2f}")
    x = qkvg.half()
    f = lambda: K.token_attention(x[:, :, 0], x[:, :, 1], x[:, :, 2], x[:, :, 3], mb, tb[1])
    for _ in range(3): f()
    torch.mps.synchronize(); t = time.perf_counter()
    for _ in range(100): f()
    torch.mps.synchronize(); print(N, f"kernel {(time.perf_counter()-t)*1e4:.1f} us/call")
