import torch, torch.nn.functional as F
from boltz.model.layers import mps_rowwise as R
torch.manual_seed(0); dev = "mps"
B, N, L, D = 1, 135, 3, 768
mod = torch.randn(B, N, L, 4, D, device=dev); gates = torch.randn(B, N, L, 2, D, device=dev)
for dt in (torch.float32, torch.float16, torch.bfloat16):
    a = torch.randn(B, N, D, device=dev) * 3 + 1
    ref = (mod[:, :, 1, 1] + mod[:, :, 1, 0] * F.layer_norm(a, (D,), eps=1e-5)).to(dt)
    out = R.ln_mod(a, mod[:, :, 1, 1], mod[:, :, 1, 0], 1e-5, dt)
    print(dt, "ln_mod", (out.float() - ref.float()).abs().max().item())
    y = torch.randn(B, N, D, device=dev, dtype=dt)
    a2 = a.clone(); ar = torch.addcmul(a, gates[:, :, 2, 1], y.float())
    ref = (mod[:, :, 2, 3] + mod[:, :, 2, 2] * F.layer_norm(ar, (D,), eps=1e-5)).to(dt)
    out = R.resid_ln_mod(a2, gates[:, :, 2, 1], y, mod[:, :, 2, 3], mod[:, :, 2, 2], 1e-5)
    print(dt, "resid_ln_mod", (out.float() - ref.float()).abs().max().item(), "resid", (a2 - ar).abs().max().item())
    h = torch.randn(B, N, 3 * 1536, device=dev, dtype=dt)
    ref = h[..., :1536] * F.silu(h[..., 1536:3072]) * h[..., 3072:]
    print(dt, "swiglu", (R.swiglu(h).float() - ref.float()).abs().max().item(), ref.abs().max().item())
