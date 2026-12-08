import time, torch, math
from boltz.model.layers.triangular_attention.attention import TriangleAttentionStartingNode as TS, TriangleAttentionEndingNode as TE
from boltz.model.layers.triangular_attention import primitives as P
def timeit(f, n=10):
    for _ in range(2): f()
    torch.mps.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.mps.synchronize(); return (time.perf_counter() - t) / n * 1e3
N = 274
for cls in (TS, TE):
    m = cls(128, 32, 4, inf=1e9).to("mps").eval()
    x = torch.randn(1, N, N, 128, device="mps"); mask = torch.ones(1, N, N, device="mps")
    with torch.no_grad():
        for cs in (None, 128):
            print(cls.__name__, "chunk", cs, f"{timeit(lambda: m(x, mask=mask, chunk_size=cs)):.2f} ms")
        xl = m.layer_norm(x)
        q, k, v = m.mha._prep_qkv(xl, xl)
        tb = P.permute_final_dims(m.linear(xl), (2, 0, 1)).unsqueeze(-4)
        mb = 1e9 * (mask[..., :, None, None, :] - 1)
        print("  LN", f"{timeit(lambda: m.layer_norm(x)):.2f}", "qkv", f"{timeit(lambda: m.mha._prep_qkv(xl, xl)):.2f}",
              "core", f"{timeit(lambda: P._attention_core(q, k, v, [mb, tb])):.2f}",
              "wrap", f"{timeit(lambda: m.mha._wrap_up(P._attention_core(q, k, v, [mb, tb]).transpose(-2,-3), xl)):.2f}")
