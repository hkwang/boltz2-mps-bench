"""Builds the report's data files from bench/results and the measured values recorded in bench/FINDINGS.md.

Raw-file values are read from disk; values only recorded in FINDINGS.md (older milestones) are typed in with
their FINDINGS.md section in the `source` column.
"""
import csv, glob, json, os, statistics

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "bench", "report_data")
R = lambda *p: os.path.join(ROOT, "bench", "results", *p)


def cli_runs(tag, tgt):
    vals = []
    for f in sorted(glob.glob(R("cli", tag, f"{tgt}_r*", "time.txt"))):
        for line in open(f):
            if line.startswith("real"):
                vals.append(float(line.split()[1]))
    return vals


def write(name, rows, cols):
    with open(os.path.join(OUT, name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


# ---------------- 1. cold wall-time milestones ----------------
# (milestone index, commit, short label, config family, cli tag or None, l0092 (med,min,max), pdl1 (med,min,max), source)
FAM = {"fp32": "fp32 default (no env)", "s32": "fp32-accurate (s32)", "s16": "fp16 denoiser (s16)", "s1": "fp16 operands (s1)"}
ms = [
    (0, "2d3f8ac", "stock", "fp32", "stock", None, None, "bench/results/cli/stock (re-measured 2026-12-07)"),
    (1, "10ee45f", "fp32 kernels", "fp32", None, (12.8, 12.7, 12.9), (30.6, 30.5, 30.6), "FINDINGS.md: End-to-end table"),
    (2, "ac7c460", "split GEMMs", "s32", None, (12.0, None, None), (21.7, None, None), "FINDINGS.md: Split-fp16 kernels (s32d)"),
    (3, "682ad81", "fused residuals", "s16", None, (9.4, 9.4, 9.4), (16.8, 16.8, 16.9), "FINDINGS.md: s16d"),
    (4, "9bb047a", "single-product", "s1", None, (8.9, 8.8, 8.9), (15.0, 14.8, 15.0), "FINDINGS.md: s1d"),
    (5, "627ff97", "no host syncs", "s32", None, (10.7, 10.7, 10.8), (19.4, 19.4, 19.4), "FINDINGS.md: Host syncs (s32g)"),
    (5, "627ff97", "no host syncs", "s16", None, (8.8, 8.8, 8.8), (16.4, 16.3, 16.4), "FINDINGS.md: Host syncs (s16g)"),
    (5, "627ff97", "no host syncs", "s1", None, (8.3, 8.2, 8.3), (14.1, 14.1, 14.1), "FINDINGS.md: Host syncs (s1g)"),
    (6, "2c86aad", "cold start + epilogues", "fp32", "head32", None, None, "bench/results/cli/head32"),
    (6, "2c86aad", "cold start + epilogues", "s32", "s32h", None, None, "bench/results/cli/s32h"),
    (6, "2c86aad", "cold start + epilogues", "s16", "s16h", None, None, "bench/results/cli/s16h"),
    (6, "2c86aad", "cold start + epilogues", "s1", "s1h", None, None, "bench/results/cli/s1h"),
    (7, "330992b", "fp16 attn inputs", "s1", "s1a", None, None, "bench/results/cli/s1a"),
    (8, "4581bf7", "atom attn + raw cond.", "s1", "s1c", None, None, "bench/results/cli/s1c"),
    (9, "cc68cb5", "lazy imports", "s1", "s1f", None, None, "bench/results/cli/s1f"),
    (10, "9886265", "direct weight load", "s1", "s1g2", None, None, "bench/results/cli/s1g2 (= s1i)"),
    (11, "ca28526", "skip init fills", "s32", "s32i", None, None, "bench/results/cli/s32i"),
    (11, "ca28526", "skip init fills", "s16", "s16i", None, None, "bench/results/cli/s16i"),
    (12, "deff97b", "tensor-op attention", "s32", "s32j", None, None, "bench/results/cli/s32j"),
    (12, "deff97b", "tensor-op attention", "s16", "s16l", None, None, "bench/results/cli/s16l"),
    (12, "deff97b", "tensor-op attention", "s1", "s1l", None, None, "bench/results/cli/s1l"),
]
rows = []
for idx, commit, label, fam, tag, l, p, src in ms:
    for tgt, rec in (("l0092_gal", l), ("pdl1_hbr35dm", p)):
        if tag:
            v = cli_runs(tag, tgt)
            med, lo, hi, runs, n = statistics.median(v), min(v), max(v), " ".join(f"{x:.2f}" for x in v), len(v)
        else:
            med, lo, hi = rec
            runs, n = "", 3
        cname = tag or {(1, "fp32"): "fp32 default", (2, "s32"): "s32d", (3, "s16"): "s16d", (4, "s1"): "s1d",
                        (5, "s32"): "s32g", (5, "s16"): "s16g", (5, "s1"): "s1g"}[(idx, fam)]
        cname = {"s1g2": "s1i", "head32": "fp32 default"}.get(cname, cname)
        rows.append(dict(milestone=idx, commit=commit, label=label, family=FAM[fam], config_tag=cname,
                         target=tgt, median_s=med, min_s=lo if lo is not None else "", max_s=hi if hi is not None else "",
                         n=n, runs_s=runs, power="65 W USB-C, charging, high power mode", source=src))
write("cold_milestones.csv", rows, ["milestone", "commit", "label", "family", "config_tag", "target", "median_s", "min_s",
                                    "max_s", "n", "runs_s", "power", "source"])

# ---------------- 2. waterfall: fastest config at each step (cold CLI, n=3) ----------------
steps = [
    ("stock", "2d3f8ac", "Stock Boltz-2 (fp32)", "start", (29.35, 29.22, 29.41), (56.19, 55.78, 56.21)),
    ("1", "32d6913…10ee45f", "Start-up/teardown trims, fused fp32 triangle-attention kernel, token-transformer kernels, denoiser cache", "bitwise-or-fp32",
     (12.8, 12.7, 12.9), (30.6, 30.5, 30.6)),
    ("2", "ac7c460", "Split-fp16 tensor-op GEMMs (fp32 = hi + lo, three fp16 products)", "bitwise-or-fp32", (12.0, None, None), (23.4, None, None)),
    ("3", "d4a5c07, 10ee45f (env)", "Fused fp16 denoiser GEMMs on the split trunk (s16 mode)", "reduced", (9.7, None, None), (18.2, None, None)),
    ("4", "682ad81", "Pair-stack residual updates fused into GEMM epilogues", "bitwise-or-fp32", (9.4, 9.4, 9.4), (16.8, 16.8, 16.9)),
    ("5", "2272f91, 9bb047a", "Single-product GEMMs: fp16 operands, fp32 accumulation (s1 mode)", "reduced", (8.9, 8.8, 8.9), (15.0, 14.8, 15.0)),
    ("6", "627ff97", "No host syncs per diffusion step; GPU 3x3 SVD", "validated", (8.3, 8.2, 8.3), (14.1, 14.1, 14.1)),
    ("7", "6c7d301, 2c86aad", "Cold start (deferred RNG draws, bulk weight move, fast exit); tensor-op store epilogues", "bitwise-or-fp32",
     None, None),
    ("8", "64d16dd, 330992b", "fp16 q/k/v/g into the triangle-attention core; more store epilogues", "validated", None, None),
    ("9", "0b42ef1…4581bf7", "Fused windowed atom attention; raw AdaLN conditioning in-kernel", "bitwise-or-fp32", None, None),
    ("10", "cc68cb5", "Lazy sklearn/pandas imports; numba warm-up thread", "bitwise-or-fp32", None, None),
    ("11", "9886265, ca28526", "Checkpoint straight from file to GPU; skip constant init fills", "bitwise-or-fp32", None, None),
    ("12", "40687e5…deff97b", "32x128 GEMM tiles; fused pair-bias kernel; tensor-op triangle and token attention", "validated", None, None),
]
tags = {"7": "s1h", "8": "s1a", "9": "s1c", "10": "s1f", "11": "s1g2", "12": "s1l"}
cfg = {"stock": "stock", "1": "fp32 default", "2": "s32", "3": "s16d (pre-682ad81)", "4": "s16d", "5": "s1d", "6": "s1g",
       "7": "s1h", "8": "s1a", "9": "s1c", "10": "s1f", "11": "s1i", "12": "s1l"}
wf = []
prev = {}
for sid, commits, what, kind, l, p in steps:
    for tgt, rec in (("l0092_gal", l), ("pdl1_hbr35dm", p)):
        if rec is None:
            v = cli_runs(tags[sid], tgt)
            rec = (statistics.median(v), min(v), max(v))
        med, lo, hi = rec
        row = dict(step=sid, commits=commits, change=what, kind=kind, config=cfg[sid], target=tgt,
                   after_s=round(med, 2), after_min_s=lo if lo is not None else "", after_max_s=hi if hi is not None else "")
        if tgt in prev:
            pm, plo, phi = prev[tgt]
            row["before_s"] = round(pm, 2)
            row["delta_s"] = round(med - pm, 2)
            if None not in (lo, hi, plo, phi):
                row["delta_lo_s"] = round(lo - phi, 2)  # most negative possible saving from the run ranges
                row["delta_hi_s"] = round(hi - plo, 2)
        prev[tgt] = rec
        wf.append(row)
write("waterfall_s1.csv", wf, ["step", "commits", "change", "kind", "config", "target", "before_s", "after_s", "after_min_s",
                               "after_max_s", "delta_s", "delta_lo_s", "delta_hi_s"])

# ---------------- 3. this session's interleaved harness A/B (predict_step, seed 0) ----------------
ab = [
    ("6786dd7", "Fused pair-bias LayerNorm + projection", "s1", "pdl1_hbr35dm", [6.916, 6.916, 6.923], [6.809, 6.816, 6.824]),
    ("6786dd7", "Fused pair-bias LayerNorm + projection", "s1", "l0092_gal", [2.471, 2.444, 2.438], [2.423, 2.44, 2.43]),
    ("6786dd7", "Fused pair-bias LayerNorm + projection", "s32", "pdl1_hbr35dm", [12.572, 12.209, 11.857], [12.493, 11.921, 11.68]),
    ("6786dd7", "Fused pair-bias LayerNorm + projection", "s32", "l0092_gal", [4.829, 4.868, 4.924], [4.834, 4.894, 4.923]),
    ("1d975fb", "Tensor-op triangle attention (fp16)", "s1", "pdl1_hbr35dm", [6.829, 6.825], [5.991, 6.001]),
    ("1d975fb", "Tensor-op triangle attention (fp16)", "s1", "l0092_gal", [2.441, 2.474], [2.319, 2.325]),
    ("deff97b", "Tensor-op token attention", "s1", "pdl1_hbr35dm", [5.996, 5.992], [5.751, 5.745]),
    ("deff97b", "Tensor-op token attention", "s1", "l0092_gal", [2.308, 2.336], [2.271, 2.275]),
    ("uncommitted", "Tensor-op triangle attention (exact fp32)", "s32", "pdl1_hbr35dm", [11.587, 11.846], [11.353, 11.555]),
    ("uncommitted", "Tensor-op triangle attention (exact fp32)", "s32", "l0092_gal", [4.785, 4.768], [4.751, 4.746]),
]
rows = []
for commit, what, c, tgt, off, on in ab:
    pairs = [b - a for a, b in zip(off, on)]  # runs were interleaved off/on, so pair them in order
    rows.append(dict(commit=commit, change=what, config=c, target=tgt, off_runs_s=" ".join(map(str, off)),
                     on_runs_s=" ".join(map(str, on)), off_median_s=statistics.median(off), on_median_s=statistics.median(on),
                     delta_s=round(statistics.median(on) - statistics.median(off), 3), paired_min_s=round(min(pairs), 3),
                     paired_max_s=round(max(pairs), 3), n_pairs=len(pairs),
                     method="bench_predict.py predict_step (GPU-synced), seed 0, off/on interleaved via env switch"))
write("ab_harness.csv", rows, ["commit", "change", "config", "target", "off_runs_s", "on_runs_s", "off_median_s", "on_median_s",
                               "delta_s", "paired_min_s", "paired_max_s", "n_pairs", "method"])

# ---------------- 4. l0092 seeds 0-19: Ca RMSD to the A100 fold, mode per seed ----------------
CFGS = [("stock32", "stock", "fp32 reference"), ("head32", "2c86aad", "fp32 default"), ("s32d", "682ad81", "fp32-accurate"),
        ("s16d", "682ad81", "fp16 denoiser"), ("s1d", "9bb047a", "fp16 operands"), ("s32g", "627ff97", "fp32-accurate"),
        ("s16g", "627ff97", "fp16 denoiser"), ("s1g", "627ff97", "fp16 operands"), ("s32h", "2c86aad", "fp32-accurate"),
        ("s16h", "2c86aad", "fp16 denoiser"), ("s1h", "2c86aad", "fp16 operands"), ("s1a", "64d16dd", "fp16 operands"),
        ("s32j", "6786dd7", "fp32-accurate"), ("s1j", "6786dd7", "fp16 operands"), ("s1k", "1d975fb", "fp16 operands"),
        ("s1l", "deff97b", "fp16 operands"), ("s16l", "deff97b", "fp16 denoiser"), ("s32m", "uncommitted", "fp32-accurate"),
        ("s16m", "uncommitted", "fp16 denoiser"), ("tri16", "e791ecf", "bf16 trunk, fp16 triangles (rejected)"),
        ("bf16", "c65ae34", "bf16 trunk (rejected)")]
ref = {s: json.load(open(R("seeds", "head32", f"l0092_gal_s{s}", "score.json")))["ca_rmsd"] for s in range(20)}
rows = []
for c, commit, prec in CFGS:
    for s in range(20):
        f = R("seeds", c, f"l0092_gal_s{s}", "score.json")
        if not os.path.exists(f):
            continue
        r = json.load(open(f))["ca_rmsd"]
        mode, rmode = ("A" if r < 3 else "B"), ("A" if ref[s] < 3 else "B")
        rows.append(dict(config=c, commit=commit, precision=prec, seed=s, ca_rmsd_A=r, mode=mode, fp32_mode=rmode,
                         same_mode=int(mode == rmode), fp32_ca_rmsd_A=ref[s]))
write("l0092_seeds.csv", rows, ["config", "commit", "precision", "seed", "ca_rmsd_A", "mode", "fp32_mode", "same_mode", "fp32_ca_rmsd_A"])

# ---------------- 5. crystal set: deltas vs fp32 on the same seed ----------------
def score(c, t, s):
    f = R("acc", c, f"{t}_s{s}", "score.json")
    if not os.path.exists(f) or os.path.getsize(f) == 0:
        return None
    d = json.load(open(f))
    ca = d.get("chain0_ca_rmsd", d["ca_rmsd"])
    lig = next((v for k, v in d.items() if k.startswith("lig_") and k.endswith("rmsd")), None)
    return ca, lig
ACC = [("head32", "2c86aad", "fp32 default"), ("s32d", "682ad81", "fp32-accurate"), ("s16d", "682ad81", "fp16 denoiser"),
       ("s1d", "9bb047a", "fp16 operands"), ("s32h", "2c86aad", "fp32-accurate"), ("s16h", "2c86aad", "fp16 denoiser"),
       ("s1h", "2c86aad", "fp16 operands"), ("s1a", "64d16dd", "fp16 operands"), ("s32j", "6786dd7", "fp32-accurate"),
       ("s1j", "6786dd7", "fp16 operands"), ("s1k", "1d975fb", "fp16 operands"), ("s1l", "deff97b", "fp16 operands"),
       ("s16l", "deff97b", "fp16 denoiser"), ("s32m", "uncommitted", "fp32-accurate"), ("s16m", "uncommitted", "fp16 denoiser"),
       ("f32t", "84cb870", "compiled fp32 trunk"), ("tri16", "e791ecf", "bf16 trunk, fp16 triangles (rejected)"),
       ("fast_v3", "84cb870", "bf16 trunk (rejected)")]
TG = ["1RDV", "3K8Y", "2FZI", "6F7R", "5M13"]
rows = []
for c, commit, prec in ACC:
    for t in TG:
        for s in range(3):
            a, b = score("fp32", t, s), score(c, t, s)
            if a is None or b is None:
                continue
            rows.append(dict(config=c, commit=commit, precision=prec, target=t, seed=s, fp32_ca_A=round(a[0], 5),
                             ca_A=round(b[0], 5), abs_d_ca_A=round(abs(b[0] - a[0]), 6),
                             fp32_lig_A=round(a[1], 5) if a[1] is not None else "", lig_A=round(b[1], 5) if b[1] is not None else "",
                             abs_d_lig_A=round(abs(b[1] - a[1]), 6) if a[1] is not None else ""))
write("crystal_deltas.csv", rows, ["config", "commit", "precision", "target", "seed", "fp32_ca_A", "ca_A", "abs_d_ca_A",
                                   "fp32_lig_A", "lig_A", "abs_d_lig_A"])
# fp32 seed-to-seed spread per target (the natural scale of variation)
rows = []
for t in TG:
    v = [score("fp32", t, s) for s in range(3)]
    ca = [x[0] for x in v]
    lig = [x[1] for x in v if x[1] is not None]
    rows.append(dict(target=t, fp32_ca_min_A=round(min(ca), 4), fp32_ca_max_A=round(max(ca), 4), ca_spread_A=round(max(ca) - min(ca), 4),
                     lig_spread_A=round(max(lig) - min(lig), 4) if lig else ""))
write("crystal_fp32_spread.csv", rows, ["target", "fp32_ca_min_A", "fp32_ca_max_A", "ca_spread_A", "lig_spread_A"])

# ---------------- 6. kernel-level numerical error ----------------
K = [
    ("Pair-bias LayerNorm + projection", "6786dd7", "fp32 (all configs)", "fp64 (CPU)", "MPS LayerNorm + Linear", 1.19e-6, 1.44e-6, "fused kernel", 3.8e-7, 4.8e-7, "N=274, 3 runs"),
    ("Triangle attention module", "uncommitted", "fp32-accurate (TERMS=3)", "CPU fp32", "simdgroup fp32 core", 1.10e-6, 1.57e-6, "tensor-op core, exact fp32", 1.13e-6, 1.56e-6, "start+end node, N=37/70/274"),
    ("Triangle attention core", "64d16dd", "fp16 operands (TERMS=1)", "CPU fp32", "fp32 q/k/v/g", 5.98e-4, 5.98e-4, "fp16 q/k/v/g", 6.06e-4, 6.06e-4, "N=274"),
    ("Triangle attention module", "1d975fb", "fp16 operands (TERMS=1)", "CPU fp32", "simdgroup core", 6.83e-4, 8.11e-4, "tensor-op core, fp16 S/P", 6.85e-4, 8.10e-4, "start+end node, N=37/70/274"),
    ("Token attention (denoiser)", "deff97b", "fp16 denoiser", "fp32 einsum", "simdgroup kernel", 2.88e-4, 2.98e-4, "tensor-op kernel", 2.88e-4, 2.98e-4, "N=130/274"),
    ("GEMM, fp32 operands", "ac7c460", "fp32-accurate", "fp64 (CPU)", "MPS fp32 matmul", 3.14e-7, 3.14e-7, "tensor-op fp32 matmul2d", 3.14e-7, 3.14e-7, "M=65536, K=64"),
]
write("kernel_error.csv", [dict(kernel=k, commit=c, mode=m, reference=r, before_kernel=b, before_lo=bl, before_hi=bh, after_kernel=a,
                                after_lo=al, after_hi=ah, note=n) for k, c, m, r, b, bl, bh, a, al, ah, n in K],
      ["kernel", "commit", "mode", "reference", "before_kernel", "before_lo", "before_hi", "after_kernel", "after_lo", "after_hi", "note"])

# ---------------- 7. warm server, s1l, all targets ----------------
rows = []
for t in ["l0092_gal", "pdl1_hbr35dm"] + TG:
    v = []
    for r in range(3):
        f = R("server_s1l", f"{t}_r{r}.log")
    # wall times are in the console log of the run; recorded here from bench_server.sh output
WARM = {"l0092_gal": [2.79, 2.82, 2.82], "pdl1_hbr35dm": [6.65, 6.54, 6.56], "1RDV": [2.11, 2.10, 2.10], "3K8Y": [5.84, 5.65, 5.99],
        "2FZI": [8.50, 8.52, 8.67], "6F7R": [12.92, 12.92, 13.27], "5M13": [22.69, 22.38, 24.01]}
write("warm_s1l.csv", [dict(target=t, median_s=statistics.median(v), min_s=min(v), max_s=max(v), runs_s=" ".join(map(str, v)), commit="deff97b",
                            power="65 W, 100%") for t, v in WARM.items()], ["target", "median_s", "min_s", "max_s", "runs_s", "commit", "power"])
print("ok")
