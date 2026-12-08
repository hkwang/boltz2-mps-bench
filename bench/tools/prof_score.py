import sys, time, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from devharness import load, timeit
H = load(sys.argv[1] if len(sys.argv) > 1 else "pdl1_hbr35dm")
m = H.m; sm = m.structure_module
cap = {}
orig = sm.preconditioned_network_forward
def grab(x, sigma, network_condition_kwargs):
    if not cap: cap.update(x=x.clone(), sigma=sigma, kw=network_condition_kwargs)
    return orig(x, sigma, network_condition_kwargs)
sm.preconditioned_network_forward = grab
with torch.no_grad():
    m(H.batch, recycling_steps=0, num_sampling_steps=2, diffusion_samples=1, run_confidence_sequentially=True)
sm.preconditioned_network_forward = orig
print("tokens", H.n_tokens, "atoms", H.n_atoms)
step = lambda: orig(cap["x"], cap["sigma"], cap["kw"])
t, _ = timeit(step, reps=10, warm=2); print(f"score call (synced): {t*1e3:.1f} ms")
# CPU dispatch time: enqueue 10 calls without sync
with torch.no_grad():
    torch.mps.synchronize(); t0 = time.perf_counter()
    for _ in range(10): step()
    t1 = time.perf_counter(); torch.mps.synchronize(); t2 = time.perf_counter()
print(f"enqueue-only per call: {(t1-t0)/10*1e3:.1f} ms; total incl drain {(t2-t0)/10*1e3:.1f} ms")
from torch.profiler import profile, ProfilerActivity
with torch.no_grad(), profile(activities=[ProfilerActivity.CPU]) as prof:
    for _ in range(3): step()
    torch.mps.synchronize()
ka = prof.key_averages()
n = sum(e.count for e in ka if e.key.startswith("aten::") and e.cpu_parent is None if hasattr(e,'cpu_parent')) if False else None
print(ka.table(sort_by="self_cpu_time_total", row_limit=22))
