"""Per-submodule synced timing of one diffusion score call (fast config env applies)."""
import sys, os, time; sys.path.insert(0, 'bench/tools')
from devharness import load
import torch
H = load(sys.argv[1]); m = H.m; sm = m.structure_module; net = sm.score_model
acc = {}
def wrap(obj, label):
    f = obj.forward
    def w(*a, **k):
        torch.mps.synchronize(); t = time.perf_counter(); r = f(*a, **k); torch.mps.synchronize()
        acc.setdefault(label, []).append(time.perf_counter() - t); return r
    obj.forward = w
for n in ["single_conditioner", "atom_attention_encoder", "s_to_a_linear", "token_transformer", "a_norm", "atom_attention_decoder"]:
    wrap(getattr(net, n), n)
wrap(net, "TOTAL")
ac = os.environ.get("AUTOCAST", "bf16")
ctx = (lambda: torch.autocast("mps", dtype=torch.bfloat16)) if ac == "bf16" else (lambda: torch.autocast("mps", enabled=False))
with torch.no_grad(), ctx():
    for rep in range(2):
        acc.clear()
        m(H.batch, recycling_steps=0, num_sampling_steps=20, diffusion_samples=1, run_confidence_sequentially=True)
print("tokens", H.n_tokens, "atoms", H.n_atoms)
for k, v in acc.items():
    print(f"{k:26s} {sum(v[2:])/len(v[2:])*1e3:7.2f} ms/call (n={len(v)})")
