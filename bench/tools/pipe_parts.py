"""Pipelined (unsynced between reps) GPU time of score-model parts with captured real inputs."""
import sys, os, time; sys.path.insert(0, 'bench/tools')
exec(open('bench/tools/prof_score.py').read().split('print("tokens"')[0])
import torch
net = sm.score_model
caps = {}
def grab(name):
    mod = getattr(net, name); f = mod.forward
    def w(*a, **k):
        caps.setdefault(name, (a, k)); return f(*a, **k)
    mod.forward = w; return f
origs = {n: grab(n) for n in ["single_conditioner", "atom_attention_encoder", "token_transformer", "atom_attention_decoder"]}
with torch.no_grad(): orig(cap["x"], cap["sigma"], cap["kw"])
for n, f in origs.items(): getattr(net, n).forward = f
def pipe(fn, reps=30):
    with torch.no_grad():
        for _ in range(3): fn()
        torch.mps.synchronize(); t = time.perf_counter()
        for _ in range(reps): fn()
        torch.mps.synchronize(); return (time.perf_counter() - t) / reps * 1e3
print(sys.argv[1], "full score call", f"{pipe(lambda: orig(cap['x'], cap['sigma'], cap['kw'])):.2f} ms")
for n, (a, k) in caps.items():
    print(f"  {n:24s} {pipe(lambda: origs[n](*a, **k)):.2f} ms")
