"""Cα self-RMSD between predicted structures (no crystal, no A100 fold): CPU only.

Writes, next to this file:
  self_rmsd_vs_stock.csv  each config vs stock Boltz-2 on the same seed (l0092 seeds 0-19, pdl1 seeds 0-2).
                          ca_rmsd_vs_stock_A leaves out the l0092 fold-switching region (fit and RMSD);
                          ca_rmsd_all_A uses every Cα.
  l0092_switch_profile.csv per-residue deviation between the two stock fold modes, and the region left out
  self_rmsd_stock_reruns.csv stock vs stock: repeat runs of the same seed
  self_rmsd_reruns.csv    repeat runs (same seed 0, fresh process) within each timed config
  seed_inventory.csv      every seed directory found, whether it is used, and why not

usage: ../../env/bin/python self_rmsd.py
"""
import csv
import itertools
import json
import os
from pathlib import Path

import gemmi
import numpy as np

HERE = Path(__file__).parent
RES = HERE.parent / "results"
TARGETS = ["l0092_gal", "pdl1_hbr35dm"]

# Configs in commit order. Precision label and commit as in the report.
CFGS = [
    ("stock32", "stock 2d3f8ac", "stock fp32"), ("head32", "2c86aad", "fp32 default"),
    ("s32d", "682ad81", "fp32-accurate"), ("s16d", "682ad81", "fp16 denoiser"), ("s1d", "9bb047a", "fp16 operands"),
    ("s32g", "627ff97", "fp32-accurate"), ("s16g", "627ff97", "fp16 denoiser"), ("s1g", "627ff97", "fp16 operands"),
    ("s32h", "2c86aad", "fp32-accurate"), ("s16h", "2c86aad", "fp16 denoiser"), ("s1h", "2c86aad", "fp16 operands"),
    ("s1a", "64d16dd", "fp16 operands"), ("s32j", "6786dd7", "fp32-accurate"), ("s1j", "6786dd7", "fp16 operands"),
    ("s1k", "1d975fb", "fp16 operands"), ("s1l", "deff97b", "fp16 operands"), ("s16l", "deff97b", "fp16 denoiser"),
    ("s32m", "uncommitted", "fp32-accurate"), ("s16m", "uncommitted", "fp16 denoiser"),
    ("f32t", "84cb870", "compiled fp32 trunk (rejected)"), ("tri16", "e791ecf", "bf16 trunk + fp16 triangles (rejected)"),
    ("bf16", "c65ae34", "bf16 trunk (rejected)"),
]
REPORTED = {c for c, _, _ in CFGS}
# Seed directories that exist but are not in the comparison, and why (from FINDINGS.md / bench_seeds.sh history).
NOT_USED = {
    "s32": "early split-GEMM smoke test (seed 0 only), superseded by s32d",
    "s32b": "seed-0 check of the fused atom-attention kernel (0b42ef1); CIF byte-identical to s32h, so it adds no information",
    "s1b": "seed-0 check of the fused atom-attention kernel (0b42ef1); CIFs byte-identical to s1a",
    "s32c": "seed-0 check of raw AdaLN conditioning (80d8980); CIFs byte-identical to s32h",
    "s16c": "seed-0 check of raw AdaLN conditioning (80d8980); CIFs byte-identical to s16h",
    "s1c": "seed-0 check of raw AdaLN conditioning (80d8980); CIFs byte-identical to s1a",
    "s32e": "seed-0 check of lazy imports (cc68cb5); CIFs byte-identical to s32h",
    "s1e": "seed-0 check of lazy imports (cc68cb5); CIFs byte-identical to s1a",
    "f32ts": "torch.compile trunk + split GEMMs, seed 0 only; the compile path was abandoned for speed (f32t kept as a control)",
    "s16d_805": "commit 805fe2b (fused atom transformer), reverted; no longer in the code",
    "s1d_805": "commit 805fe2b (fused atom transformer), reverted; no longer in the code",
}


def ca_coords(cif):
    st = gemmi.read_structure(str(cif))
    out = {}
    for ch in st[0]:
        for r in ch:
            a = r.find_atom("CA", "*")
            if a is not None and r.het_flag != "H":
                out[(ch.name, r.seqid.num)] = np.array(a.pos.tolist())
    return out


def kabsch(P, Q):
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return float(np.sqrt(((Pc @ R - Qc) ** 2).sum(1).mean()))


_cache = {}


def load(cif):
    if cif not in _cache:
        _cache[cif] = ca_coords(cif)
    return _cache[cif]


def rmsd(a, b, skip=()):
    """Kabsch Cα RMSD; residues in `skip` (chain, resnum) are left out of both the fit and the RMSD."""
    A, B = load(a), load(b)
    keys = sorted(set(A) & set(B))
    assert len(keys) == len(A) == len(B), (a, b)
    keys = [k for k in keys if k not in skip]
    return kabsch(np.stack([A[k] for k in keys]), np.stack([B[k] for k in keys]))


def seed_cif(cfg, tgt, s):
    d = RES / "seeds" / cfg / f"{tgt}_s{s}"
    c = list(d.rglob("*_model_0.cif")) if d.exists() else []
    return c[0] if c else None


def seed_mode(cfg, s):
    f = RES / "seeds" / cfg / f"l0092_gal_s{s}" / "score.json"
    if not f.exists() or os.path.getsize(f) == 0:
        return ""
    return "A" if json.load(open(f))["ca_rmsd"] < 3 else "B"


def write(name, rows, cols):
    with open(HERE / name, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows))


NSEED = {"l0092_gal": 20, "pdl1_hbr35dm": 3}


def switch_region():
    """l0092 residues that move between the two fold modes, found from stock alone.

    For every (mode-A seed, mode-B seed) pair of stock runs: superpose iteratively on the residues within 2 Å,
    take per-residue Cα deviation, then the median over pairs. The switching region is the contiguous span
    around the largest deviation where that median exceeds 1.5 Å.
    """
    t = "l0092_gal"
    modes = {s: seed_mode("stock32", s) for s in range(20)}
    keys = sorted(load(seed_cif("stock32", t, 0)))
    X = {s: np.stack([load(seed_cif("stock32", t, s))[k] for k in keys]) for s in modes}
    idx = np.arange(len(keys))
    devs = []
    for a in [s for s in modes if modes[s] == "A"]:
        for b in [s for s in modes if modes[s] == "B"]:
            P, Q, core = X[a], X[b], idx
            for _ in range(5):
                Pc, Qc = P[core].mean(0), Q[core].mean(0)
                U, S, Vt = np.linalg.svd((P[core] - Pc).T @ (Q[core] - Qc))
                R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
                d = np.linalg.norm((P - Pc) @ R + Qc - Q, axis=1)
                core = idx[d < 2.0]
            devs.append(d)
    D = np.median(np.array(devs), 0)
    i = j = int(D.argmax())
    while i > 0 and D[i - 1] > 1.5:
        i -= 1
    while j < len(D) - 1 and D[j + 1] > 1.5:
        j += 1
    return keys[i:j + 1], D, keys


SWITCH, SWITCH_DEV, L_KEYS = switch_region()
SKIP = {"l0092_gal": set(SWITCH), "pdl1_hbr35dm": set()}
print(f"l0092 switching region: residues {SWITCH[0][1]}-{SWITCH[-1][1]} ({len(SWITCH)} of {len(L_KEYS)}); "
      f"max median deviation between modes {SWITCH_DEV.max():.1f} Å")
with open(HERE / "l0092_switch_profile.csv", "w") as f:
    f.write("chain,resnum,median_dev_A_vs_B_A,in_switch_region\n")
    for k, v in zip(L_KEYS, SWITCH_DEV):
        f.write(f"{k[0]},{k[1]},{v:.3f},{int(k in SKIP['l0092_gal'])}\n")

# ---- 1. each config vs stock on the same seed
rows = []
for c, commit, prec in CFGS:
    if c == "stock32":
        continue
    for t in TARGETS:
        for s in range(NSEED[t]):
            a, b = seed_cif("stock32", t, s), seed_cif(c, t, s)
            if a is None or b is None:
                continue
            rows.append(dict(config=c, commit=commit, precision=prec, target=t, seed=s, ca_rmsd_all_A=round(rmsd(a, b), 4),
                             ca_rmsd_vs_stock_A=round(rmsd(a, b, SKIP[t]), 5),
                             mode=seed_mode(c, s) if t == "l0092_gal" else "", stock_mode=seed_mode("stock32", s) if t == "l0092_gal" else ""))
write("self_rmsd_vs_stock.csv", rows, ["config", "commit", "precision", "target", "seed", "ca_rmsd_vs_stock_A", "ca_rmsd_all_A",
                                       "mode", "stock_mode"])

# ---- 2. stock vs stock: repeat runs of the same seed (precision floor)
rows = []
for t in TARGETS:
    # repeat runs of seed 0 in fresh processes (timing runs) + the seed-sweep run of seed 0
    runs = [(f"timing run r{k}", next((RES / "cli" / "stock" / f"{t}_r{k}").rglob("*_model_0.cif"), None)) for k in range(3)]
    runs.append(("seed-sweep run", seed_cif("stock32", t, 0)))
    runs = [(n, p) for n, p in runs if p]
    for (na, pa), (nb, pb) in itertools.combinations(runs, 2):
        rows.append(dict(target=t, kind="repeat run, same seed 0", a=na, b=nb, ca_rmsd_A=round(rmsd(pa, pb, SKIP[t]), 6),
                         ca_rmsd_all_A=round(rmsd(pa, pb), 6)))
write("self_rmsd_stock_reruns.csv", rows, ["target", "kind", "a", "b", "ca_rmsd_A", "ca_rmsd_all_A"])

# ---- 3. repeat runs within each timed config (seed 0)
rows = []
for c in sorted(p.name for p in (RES / "cli").iterdir() if p.is_dir()):
    for t in TARGETS:
        runs = [next((RES / "cli" / c / f"{t}_r{k}").rglob("*_model_0.cif"), None) for k in range(3)]
        runs = [r for r in runs if r]
        if len(runs) < 2:
            continue
        v = [rmsd(a, b) for a, b in itertools.combinations(runs, 2)]
        rows.append(dict(config=c, target=t, n_runs=len(runs), max_pairwise_ca_rmsd_A=f"{max(v):.2e}"))
write("self_rmsd_reruns.csv", rows, ["config", "target", "n_runs", "max_pairwise_ca_rmsd_A"])

# ---- 4. seed inventory
rows = []
for d in sorted((RES / "seeds").iterdir()):
    if not d.is_dir():
        continue
    c = d.name
    for t in TARGETS:
        have = sorted(int(p.name.rsplit("_s", 1)[1]) for p in d.glob(f"{t}_s*"))
        broken = [s for s in have if seed_cif(c, t, s) is None]
        if c in REPORTED:
            missing = [s for s in range(NSEED[t]) if s not in have]
            status = "used" if not broken else "used, except broken runs"
            why = ""
            if missing:
                why = f"seeds {missing[0]}-{missing[-1]} never run" if len(missing) > 1 else f"seed {missing[0]} never run"
        else:
            status, why = "not used", NOT_USED.get(c, "unlisted")
        # score every run against stock anyway, so nothing excluded is hidden
        v = [(s, rmsd(seed_cif("stock32", t, s), seed_cif(c, t, s), SKIP[t])) for s in have
             if s not in broken and seed_cif("stock32", t, s)]
        flips = [s for s in have if t == "l0092_gal" and s not in broken and seed_mode(c, s) and seed_mode(c, s) != seed_mode("stock32", s)]
        rows.append(dict(config=c, target=t, seeds_present=" ".join(map(str, have)) or "none", n=len(have),
                         broken=" ".join(map(str, broken)), status=status, reason=why,
                         max_ca_rmsd_vs_stock_A=f"{max(x for _, x in v):.3g}" if v else "",
                         fold_flips=" ".join(map(str, flips))))
write("seed_inventory.csv", rows, ["config", "target", "seeds_present", "n", "broken", "status", "reason",
                                   "max_ca_rmsd_vs_stock_A", "fold_flips"])


# ---- 5. crystal set: each config vs stock Boltz-2 (2d3f8ac, bench/results/acc/stock32) on the same seed.
# The earlier reference, c65ae34 ("fp32"), wrote byte-identical CIFs to stock on all 15 runs (checked 2026-12-07). Cα RMSD is superposed per chain and the worst chain reported, because
# 5M13 is a dimer whose second chain can sit differently (the same reason it is scored per chain against the crystal).
CRYSTAL = ["1RDV", "3K8Y", "2FZI", "6F7R", "5M13"]
CRY_CFGS = [("head32", "2c86aad", "fp32 default"), ("s32d", "682ad81", "fp32-accurate"), ("s32h", "2c86aad", "fp32-accurate"),
            ("s32j", "6786dd7", "fp32-accurate"), ("s32m", "uncommitted", "fp32-accurate"),
            ("s16d", "682ad81", "fp16 denoiser"), ("s16h", "2c86aad", "fp16 denoiser"), ("s16l", "deff97b", "fp16 denoiser"),
            ("s16m", "uncommitted", "fp16 denoiser"), ("s1d", "9bb047a", "fp16 operands"), ("s1h", "2c86aad", "fp16 operands"),
            ("s1a", "64d16dd", "fp16 operands"), ("s1j", "6786dd7", "fp16 operands"), ("s1k", "1d975fb", "fp16 operands"),
            ("s1l", "deff97b", "fp16 operands"), ("f32t", "84cb870", "compiled fp32 trunk (rejected)"),
            ("tri16", "e791ecf", "bf16 trunk + fp16 triangles (rejected)"), ("fast_v3", "84cb870", "bf16 trunk (rejected)")]


def acc_cif(cfg, t, s):
    d = RES / "acc" / cfg / f"{t}_s{s}"
    c = list(d.rglob("*_model_0.cif")) if d.exists() else []
    return c[0] if c else None


def rmsd_per_chain(a, b):
    A, B = load(a), load(b)
    out = []
    for ch in sorted({k[0] for k in A}):
        keys = sorted(k for k in A if k[0] == ch and k in B)
        if len(keys) > 2:
            out.append(kabsch(np.stack([A[k] for k in keys]), np.stack([B[k] for k in keys])))
    return max(out)


def crystal_score(cfg, t, s):
    f = RES / "acc" / cfg / f"{t}_s{s}" / "score.json"
    if not f.exists() or os.path.getsize(f) == 0:
        return ""
    d = json.load(open(f))
    return round(d.get("chain0_ca_rmsd", d["ca_rmsd"]), 4)


rows = []
for c, commit, prec in CRY_CFGS:
    for t in CRYSTAL:
        for s in range(3):
            a, b = acc_cif("stock32", t, s), acc_cif(c, t, s)
            if a is None or b is None:
                continue
            rows.append(dict(config=c, commit=commit, precision=prec, target=t, seed=s,
                             ca_rmsd_vs_stock_A=f"{rmsd_per_chain(a, b):.3g}"))
write("crystal_self_rmsd.csv", rows, ["config", "commit", "precision", "target", "seed", "ca_rmsd_vs_stock_A"])
