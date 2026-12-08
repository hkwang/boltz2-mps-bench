"""Op-level costs of the fused token transformer at a given N (synthetic weights, fp16 matmuls)."""
import sys, time, torch
import torch.nn.functional as F
N = int(sys.argv[1]); D, H, dh, L, inner = 768, 16, 48, 24, 1536
dev = "mps"; mm = torch.float16
def t(fn, reps=20):
    for _ in range(3): fn()
    torch.mps.synchronize(); t0 = time.perf_counter()
    for _ in range(reps): fn()
    torch.mps.synchronize(); return (time.perf_counter() - t0) / reps * 1e3
a = torch.randn(1, N, D, device=dev); s = torch.randn(1, N, D, device=dev)
w_sn = torch.randn(L * 4 * D, D, device=dev, dtype=mm) * .03; w_sr = torch.randn(L * 2 * D, D, device=dev, dtype=mm) * .03
w_qkvg = torch.randn(4 * D, D, device=dev, dtype=mm) * .03; w_o = torch.randn(D, D, device=dev, dtype=mm) * .03
w_h = torch.randn(3 * inner, D, device=dev, dtype=mm) * .03; w_out = torch.randn(D, inner, device=dev, dtype=mm) * .03
bm = torch.randn(H, N, N, device=dev)
ah = a.half()
r = {}
r["mod proj (all L)"] = t(lambda: F.linear(s.half(), w_sn))
r["gate proj (all L)"] = t(lambda: F.linear(s.half(), w_sr))
r["qkvg x L"] = L * t(lambda: F.linear(ah, w_qkvg))
r["o x L"] = L * t(lambda: F.linear(ah, w_o))
r["w_h x L"] = L * t(lambda: F.linear(ah, w_h))
r["w_out x L"] = L * t(lambda: F.linear(torch.randn(1, N, inner, device=dev, dtype=mm), w_out))
q = torch.randn(H, N, dh, device=dev); k = torch.randn(H, N, dh, device=dev); v = torch.randn(H, N, dh, device=dev)
r["attn fp32 baddbmm+softmax+bmm x L"] = L * t(lambda: torch.bmm(torch.baddbmm(bm, q, k.transpose(1, 2)).softmax(-1), v))
qh, kh, vh, bmh = q.half()[None], k.half()[None], v.half()[None], bm.half()[None]
r["sdpa fp16 x L"] = L * t(lambda: F.scaled_dot_product_attention(qh, kh, vh, attn_mask=bmh))
r["sdpa fp32 x L"] = L * t(lambda: F.scaled_dot_product_attention(q[None], k[None], v[None], attn_mask=bm[None]))
r["layernorm x 2L"] = 2 * L * t(lambda: F.layer_norm(a, (D,)))
r["addcmul x 4L"] = 4 * L * t(lambda: torch.addcmul(a, a, a))
r["empty-ish op x 1"] = t(lambda: a.add_(0))
for k_, v_ in r.items(): print(f"{k_:38s} {v_:7.3f} ms")
