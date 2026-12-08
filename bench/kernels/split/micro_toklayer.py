"""Isolated (pipelined) GPU time of each kernel in one fp16 token-transformer layer, N tokens, D=768."""
import sys, time, torch, torch.nn.functional as F
from boltz.model.layers.mps_rowwise import resid_ln_mod, swiglu
from boltz.model.layers.triangular_attention import mps_kernel as K
def t(fn, reps=300):
    for _ in range(10): fn()
    torch.mps.synchronize(); t0 = time.perf_counter()
    for _ in range(reps): fn()
    torch.mps.synchronize(); return (time.perf_counter() - t0) / reps * 1e6
N = int(sys.argv[1]) if len(sys.argv) > 1 else 274
D, H, dh, inner = 768, 16, 48, 1536
h16 = dict(device="mps", dtype=torch.float16)
x = torch.randn(1, N, D, **h16)
wq = torch.randn(4 * D, D, **h16) * 0.03; bq = torch.zeros(4 * D, **h16)
wo = torch.randn(D, D, **h16) * 0.03
wh = torch.randn(3 * inner, D, **h16) * 0.03; wout = torch.randn(D, inner, **h16) * 0.03
a = torch.randn(1, N, D, device="mps"); g = torch.rand(1, N, D, device="mps"); sh = torch.randn(1, N, D, device="mps"); sc = torch.rand(1, N, D, device="mps")
tb, mb = K.prep_token_bias(torch.randn(1, 1, H, N, N, device="mps"), torch.zeros(1, N, device="mps"))
qkvg = F.linear(x, wq, bq).view(1, N, 4, H, dh)
o = K.token_attention(qkvg[:, :, 0], qkvg[:, :, 1], qkvg[:, :, 2], qkvg[:, :, 3], mb, tb[0]).view(1, N, D)
y = F.linear(o, wo); hh = F.linear(x, wh); sw = swiglu(hh)
parts = {
  "linear qkvg": lambda: F.linear(x, wq, bq),
  "token_attention": lambda: K.token_attention(qkvg[:, :, 0], qkvg[:, :, 1], qkvg[:, :, 2], qkvg[:, :, 3], mb, tb[0]),
  "linear o": lambda: F.linear(o, wo),
  "resid_ln_mod": lambda: resid_ln_mod(a, g, y, sh, sc, 1e-5),
  "linear h": lambda: F.linear(x, wh),
  "swiglu": lambda: swiglu(hh),
  "linear out": lambda: F.linear(sw, wout),
  "resid_ln_mod2": lambda: resid_ln_mod(a, g, y, sh, sc, 1e-5),
}
tot = 0
for k, f in parts.items():
    us = t(f); tot += us; print(f"{k:16s} {us:7.1f} us")
print(f"sum {tot:.1f} us/layer -> x24 = {tot*24/1e3:.2f} ms")
def layer():
    for f in parts.values(): f()
print(f"sequence of all 8 (pipelined): {t(layer):.1f} us")
