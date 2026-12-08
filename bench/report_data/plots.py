"""Render the report figures (PNG) from the CSVs in this directory.

Usage: python plots.py  (needs matplotlib + pandas; writes ../report/fig/*.png)
Run self_rmsd.py first (it writes the RMSD-to-stock CSVs).

Main text (fp32 precision only): fig1-fig4. Supplement (all precisions): figS1-figS6.
Every structural number is a Cα RMSD to stock Boltz-2 on the same seed, never a comparison between seeds.
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).parent
OUT = HERE.parent / "report" / "fig"
OUT.mkdir(parents=True, exist_ok=True)
for old in OUT.glob("*.png"):
    old.unlink()

# Okabe-Ito (colour-blind safe)
C_FP32 = "#0072B2"
C_VAL = "#009E73"
C_RED = "#E69F00"
C_S16 = "#CC79A7"
C_STOCK = "#9A9A9A"
C_BAD = "#D55E00"
INK, MUTED, GRID = "#222222", "#6B6B6B", "#E4E4E4"
TNAME = {"pdl1_hbr35dm": "pdl1_hbr35dm (PD-L1, 257 residues + ligand)", "l0092_gal": "l0092_gal (123 residues + galactose)"}
FP32_CFGS = ["head32", "s32d", "s32g", "s32h", "s32j", "s32m"]
REJ = {"f32t", "tri16", "bf16", "fast_v3"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9.5, "axes.edgecolor": "#BBBBBB", "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "savefig.dpi": 160, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def cp_interval(k, n, conf=0.95):
    """Clopper-Pearson two-sided interval for a binomial proportion (bisection, no scipy)."""
    a = (1 - conf) / 2

    def cdf(kk, p):
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(kk + 1))

    def solve(f, lo=0.0, hi=1.0):
        for _ in range(80):
            mid = (lo + hi) / 2
            if f(mid):
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2

    lower = 0.0 if k == 0 else solve(lambda p: 1 - cdf(k - 1, p) >= a)
    upper = 1.0 if k == n else solve(lambda p: cdf(k, p) <= a)
    return lower, upper


def refs_x(ax):
    for v, t in [(60, "A100 ≈ 60 s"), (20, "20 s goal"), (5, "5 s stretch")]:
        ax.axvline(v, color="#888888", ls=(0, (4, 3)), lw=1, zorder=1)
        ax.text(v, 1.005, t, transform=ax.get_xaxis_transform(), ha="center", va="bottom", color=MUTED, fontsize=8.5)


def color_of(prec, cfg):
    if cfg in REJ:
        return C_STOCK
    if prec.startswith("fp32") or prec.startswith("stock"):
        return C_FP32
    return C_S16 if "denoiser" in prec else C_RED


# ================================================================ waterfall (figure 1 / S1)
def errbar(ax, r, y):
    """min-max of the 3 runs behind the time at the end of this bar, drawn on the bar end."""
    if pd.isna(r.after_min_s) or not r.after_max_s > r.after_min_s:
        return
    ax.errorbar(r.after_s, y, xerr=[[r.after_s - r.after_min_s], [r.after_max_s - r.after_s]],
                fmt="none", ecolor=INK, elinewidth=1.3, capsize=4, capthick=1.3, zorder=5)


C_LOAD = "#A3DCC9"  # lighter C_VAL: start-up share of the cold run


def waterfall(ax, rows, total_label, kinds=None, warm=None):
    rows = rows.reset_index(drop=True)
    n = len(rows)
    labels = []
    prev = None
    for i, r in rows.iterrows():
        if r.step == "stock":
            labels.append(r.label)
            ax.barh(i, r.after_s, color=C_STOCK, height=0.62)
            ax.text(r.after_s - 1, i, f"{r.after_s:.1f} s", va="center", ha="right", color="white", fontsize=9, fontweight="bold")
        else:
            labels.append(f"{r.step}. {r.label}" if str(r.step).isdigit() else r.label)
            before = prev.after_s
            d = r.after_s - before
            col = kinds[r.step] if kinds else C_FP32
            if d > 0:
                ax.barh(i, d, left=before, color="white", edgecolor=C_STOCK, hatch="////", height=0.62)
            elif d < 0:
                ax.barh(i, -d, left=r.after_s, color=col, height=0.62)
            ax.plot([before, before], [i - 1 + 0.31, i - 0.31], color="#999999", lw=0.8)
            right = max(before, r.after_s if pd.isna(r.after_max_s) else r.after_max_s)
            ax.text(right + 0.8, i, f"{d:+.2f} s", va="center", color=INK, fontsize=8.5)
        errbar(ax, r, i)
        prev = r
    last, first = rows.iloc[-1], rows.iloc[0]
    if warm is None:
        ax.barh(n, last.after_s, color=C_FP32 if kinds is None else C_RED, height=0.62, edgecolor=INK, linewidth=0.8)
    else:
        # split the cold "Now" time: the warm-request time, then the remainder (process start-up + model loading)
        ax.barh(n, warm, color=C_VAL, height=0.62)
        ax.barh(n, last.after_s - warm, left=warm, color=C_LOAD, height=0.62)
        ax.barh(n, last.after_s, fill=False, height=0.62, edgecolor=INK, linewidth=0.8)
    errbar(ax, last, n)
    x_txt = (last.after_s if pd.isna(last.after_max_s) else last.after_max_s) + 0.8
    ax.text(x_txt, n if warm is None else n - 0.13, f"{last.after_s:.2f} s = {first.after_s / last.after_s:.1f}× faster than stock",
            va="center", fontweight="bold", fontsize=9)
    if warm is not None:
        ax.text(x_txt, n + 0.2, f"warm request {warm:.2f} s + start-up/loading {last.after_s - warm:.2f} s",
                va="center", fontsize=8.5, color=INK)
    labels.append(total_label)
    ax.set_yticks(range(n + 1), labels)
    ax.set_ylim(n + 0.6, -0.6)
    ax.set_xlim(0, 64)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Cold wall time of one `boltz predict` run (s)")
    refs_x(ax)


wf = pd.read_csv(HERE / "waterfall_fp32.csv", dtype={"step": str})
ses = pd.read_csv(HERE / "session_94w.csv")
WARM = {r.target: r.median_s for r in ses[(ses.build == "s32j") & (ses["mode"] == "warm")].itertuples()}
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
for ax, tgt in zip(axes, ["pdl1_hbr35dm", "l0092_gal"]):
    waterfall(ax, wf[wf.target == tgt], "Now (fp32 precision, s32j)", warm=WARM[tgt])
    ax.set_title(TNAME[tgt], loc="left", fontsize=11, fontweight="bold", pad=18)
fig.legend(handles=[Patch(color=C_STOCK, label="Stock"), Patch(color=C_FP32, label="Time removed by the step"),
                    Patch(color=C_VAL, label="Now: warm request"),
                    Patch(color=C_LOAD, label="Now: start-up + model loading (cold − warm)"),
                    Line2D([], [], color=INK, marker="|", lw=1.2, label="min–max of 3 runs")],
           loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.05))
fig.suptitle("Figure 1. Where the time went at fp32 precision: change in cold wall time at each step",
             x=0.01, ha="left", fontsize=12.5, fontweight="bold")
fig.text(0.01, 0.925, "Error bars: fastest and slowest of the 3 cold runs at the end of each bar. "
         "Steps 2–3 were timed without recorded ranges, so they have none. "
         "The Now bar is split at the median warm-request time (boltz serve, same session).", color=MUTED, fontsize=9)
fig.tight_layout(rect=(0, 0.03, 1, 0.92))
fig.savefig(OUT / "fig1_waterfall_fp32.png")
plt.close(fig)

# ================================================================ RMSD to stock (figure 2 / S3)
sv = pd.read_csv(HERE / "self_rmsd_vs_stock.csv")
sr = pd.read_csv(HERE / "self_rmsd_stock_reruns.csv")
FL = 1e-5


def rmsd_fig(configs, fname, title):
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.4 * (len(configs) + 1) + 2.5), sharey=True, gridspec_kw={"wspace": 0.12})
    rows_lab = ["stock (run again, same seed)"] + [f"{c} · {sv[sv.config == c].commit.iloc[0]}" for c in configs]
    for ax, tgt in zip(axes, ["l0092_gal", "pdl1_hbr35dm"]):
        rerun = sr[sr.target == tgt]
        ax.scatter([FL] * len(rerun), [0] * len(rerun), marker="o", s=26, color=C_STOCK, edgecolor="white", zorder=3)
        ax.text(FL * 1.6, 0, f"0 Å exactly ({len(rerun)} pairs of runs; files bit-identical)", va="center", fontsize=8, color=MUTED)
        for i, c in enumerate(configs, start=1):
            d = sv[(sv.config == c) & (sv.target == tgt)]
            ax.axhline(i, color=GRID, lw=0.8, zorder=0)
            if d.empty:
                ax.text(FL * 1.2, i, "not run (see seed inventory)", va="center", fontsize=8, color=MUTED, style="italic")
                continue
            col = color_of(d.precision.iloc[0], c)
            flip = ((d["mode"] != d.stock_mode) & (tgt == "l0092_gal")).to_numpy()
            n = len(d)
            ys = [i + (k - (n - 1) / 2) * (0.5 / max(n, 1)) for k in range(n)]
            xs = d.ca_rmsd_vs_stock_A.clip(lower=FL).to_numpy()
            ax.scatter(xs[~flip], [y for y, f in zip(ys, flip) if not f], s=22, color=col, edgecolor="white",
                       linewidth=0.5, zorder=3)
            if flip.any():
                ax.scatter(xs[flip], [y for y, f in zip(ys, flip) if f], marker="x", s=36, color=C_BAD, linewidth=1.8, zorder=4)
            pass
        ax.set_xscale("log")
        ax.set_xlim(FL * 0.8, 2)
        ax.set_xticks([1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1], ["≤1e-5", "1e-4", "0.001", "0.01", "0.1", "1 Å"])
        ax.minorticks_off()
        ax.grid(axis="y", visible=False)
        ax.set_title(("l0092_gal · seeds 0–19\n83 Cα; fold-switching residues 22–61 left out" if tgt == "l0092_gal"
                      else "pdl1_hbr35dm · seeds 0–2\nall Cα"), loc="left", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Cα RMSD to stock Boltz-2's structure for the same seed (log scale)")
    axes[0].set_yticks(range(len(rows_lab)), rows_lab, fontsize=8.5)
    for t, c in zip(axes[0].get_yticklabels()[1:], configs):
        if c in REJ:
            t.set_color(MUTED)
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    axes[0].set_ylim(len(rows_lab) - 0.5, -0.6)
    handles = [Line2D([], [], marker="o", ls="", color=C_STOCK, label="stock vs stock")]
    handles += [Line2D([], [], marker="o", ls="", color=C_FP32, label="one seed, fp32-precision build")]
    if any(c not in FP32_CFGS for c in configs):
        handles += [Line2D([], [], marker="o", ls="", color=C_S16, label="fp16 denoiser"),
                    Line2D([], [], marker="o", ls="", color=C_RED, label="fp16 matrix-multiply inputs"),
                    Line2D([], [], marker="x", ls="", color=C_BAD, mew=1.8, label="seed landed in the other fold")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=8.5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.16, right=0.98, top=0.86 if len(configs) < 10 else 0.93, bottom=0.17 if len(configs) < 10 else 0.08, wspace=0.12)
    fig.savefig(OUT / fname)
    plt.close(fig)


rmsd_fig(FP32_CFGS, "fig2_rmsd_to_stock_fp32.png",
         "Figure 2. Accuracy and precision at fp32: Cα RMSD to stock Boltz-2's structure on the same seed")
rmsd_fig(list(dict.fromkeys(sv.config)), "figS3_rmsd_to_stock_all.png",
         "Figure S3. All builds, all precisions: Cα RMSD to stock Boltz-2's structure on the same seed")

# ================================================================ figure 3: where l0092 switches
sw = pd.read_csv(HERE / "l0092_switch_profile.csv")
fig, ax = plt.subplots(figsize=(11, 2.8))
inr = sw.in_switch_region == 1
ax.bar(sw.resnum[~inr], sw.median_dev_A_vs_B_A[~inr], color=C_FP32, width=0.85, label=f"kept in the RMSD ({(~inr).sum()} residues)")
ax.bar(sw.resnum[inr], sw.median_dev_A_vs_B_A[inr], color=C_BAD, width=0.85,
       label=f"left out: fold-switching region, residues {sw.resnum[inr].min()}–{sw.resnum[inr].max()}")
ax.axhline(1.5, color="#888888", ls=(0, (4, 3)), lw=1)
ax.text(124, 1.5, " 1.5 Å", va="center", fontsize=8, color=MUTED)
ax.set_xlim(0, 128)
ax.set_xlabel("l0092 residue number")
ax.set_ylabel("Cα distance (Å)")
ax.legend(frameon=False, fontsize=8.5, loc="upper right")
ax.set_title("Figure 3. Stock l0092, fold A vs fold B: how far each residue's Cα moves between the two folds",
             loc="left", fontsize=11, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "fig3_switch_region.png")
plt.close(fig)

# ================================================================ seed grid (figure 4 / S4)
sd = pd.read_csv(HERE / "l0092_seeds.csv", dtype={"same_mode": int})


def seed_grid(cfgs, fname, title):
    fig, ax = plt.subplots(figsize=(11, 0.36 * len(cfgs) + 1.5))
    out = []
    for i, c in enumerate(cfgs):
        rs = sd[sd.config == c]
        for _, r in rs.iterrows():
            ax.add_patch(plt.Rectangle((r.seed + 0.06, i + 0.06), 0.88, 0.88, color=C_FP32 if r["mode"] == "A" else "#D6D6D6"))
            if r.same_mode != 1:
                ax.add_patch(plt.Rectangle((r.seed + 0.1, i + 0.1), 0.8, 0.8, fill=False, ec=C_BAD, lw=2))
                ax.text(r.seed + 0.5, i + 0.52, "×", ha="center", va="center", color=C_BAD, fontsize=11, fontweight="bold")
        k, n = int(rs.same_mode.sum()), len(rs)
        lo, _ = cp_interval(k, n)
        out.append((c, rs.commit.iloc[0], rs.precision.iloc[0], k, n, lo))
        ok = k == n
        ax.text(20.3, i + 0.5, f"{'✓' if ok else '✕'} {k}/{n}", va="center", fontsize=9, fontweight="bold",
                color="#1B7F3B" if ok else C_BAD)
        ax.text(22.1, i + 0.5, f"≥ {lo:.0%}", va="center", fontsize=8.5, color=MUTED)
    ax.set_xlim(0, 23.6)
    ax.set_ylim(len(cfgs), -0.6)
    ax.set_xticks([s + 0.5 for s in range(20)], range(20), fontsize=8)
    ax.xaxis.tick_top()
    names = {"stock32": "stock Boltz-2"}
    ax.set_yticks([i + 0.5 for i in range(len(cfgs))],
                  [f"{names.get(c, c)} · {sd[sd.config == c].commit.iloc[0]}" for c in cfgs], fontsize=8.5)
    for t, c in zip(ax.get_yticklabels(), cfgs):
        if c in REJ:
            t.set_color(MUTED)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.text(20.3, -0.35, "same fold\nas stock", fontsize=8, color=MUTED, va="bottom")
    ax.text(22.1, -0.35, "95% CI\nlower", fontsize=8, color=MUTED, va="bottom")
    ax.legend(handles=[Patch(color=C_FP32, label="fold A (Cα RMSD < 3 Å to the A100 fold)"), Patch(color="#D6D6D6", label="fold B"),
                       Patch(fill=False, ec=C_BAD, lw=2, label="different fold from stock on this seed")],
              loc="upper center", bbox_to_anchor=(0.45, -0.01), ncol=3, frameon=False, fontsize=8.5)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=28)
    fig.tight_layout()
    fig.savefig(OUT / fname)
    plt.close(fig)
    return out


seed_grid(["stock32"] + FP32_CFGS, "fig4_folds_fp32.png", "Figure 4. l0092, seeds 0–19: which fold did each seed land in?")
rows = seed_grid(list(dict.fromkeys(sd.config)), "figS4_folds_all.png",
                 "Figure S4. All builds: which fold did each l0092 seed land in?   (grey labels = rejected builds)")
pd.DataFrame(rows, columns=["config", "commit", "precision", "matched", "n", "cp95_lower"]).to_csv(
    OUT.parent / "seed_match.csv", index=False)

# ================================================================ crystal set (figure 5 / S5)
cr = pd.read_csv(HERE / "crystal_self_rmsd.csv")
TG = ["1RDV", "3K8Y", "2FZI", "6F7R", "5M13"]
MK = dict(zip(TG, ["o", "s", "D", "^", "v"]))
FLc = 1e-6


def crystal_fig(cfgs, fname, title):
    fig, ax = plt.subplots(figsize=(11.5, 0.42 * len(cfgs) + 2.0))
    for i, c in enumerate(cfgs):
        d = cr[cr.config == c]
        col = color_of(d.precision.iloc[0], c)
        ax.axhline(i, color=GRID, lw=0.8, zorder=0)
        for t in TG:
            e = d[d.target == t]
            ax.scatter(e.ca_rmsd_vs_stock_A.clip(lower=FLc), [i + (TG.index(t) - 2) * 0.09] * len(e), marker=MK[t], s=22,
                       color=col, edgecolor="white", linewidth=0.5, zorder=3)
        ax.text(1.0, i, f" {len(d)} runs · median {d.ca_rmsd_vs_stock_A.median():.2g} · max {d.ca_rmsd_vs_stock_A.max():.2g} Å",
                transform=ax.get_yaxis_transform(), va="center", fontsize=7.8, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(FLc * 0.8, 3)
    ax.set_xticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1], ["≤1e-6", "1e-5", "1e-4", "0.001", "0.01", "0.1", "1 Å"])
    ax.minorticks_off()
    ax.set_yticks(range(len(cfgs)), [f"{c} · {cr[cr.config == c].commit.iloc[0]}" for c in cfgs], fontsize=8.5)
    for t, c in zip(ax.get_yticklabels(), cfgs):
        if c in REJ:
            t.set_color(MUTED)
    ax.set_ylim(len(cfgs) - 0.5, -0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Cα RMSD to stock Boltz-2 on the same seed (per chain, worst chain; log scale)")
    ax.legend(handles=[Line2D([], [], marker=MK[t], ls="", color="#555555", label=t) for t in TG],
              loc="upper center", bbox_to_anchor=(0.45, -0.16 if len(cfgs) < 8 else -0.07), ncol=4, frameon=False, fontsize=8.5)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / fname)
    plt.close(fig)


crystal_fig(["head32", "s32d", "s32h", "s32j", "s32m"], "fig5_crystal_fp32.png",
            "Figure 5. Crystal set (5 complexes × seeds 0–2): Cα RMSD to stock Boltz-2, same seed")
crystal_fig(list(dict.fromkeys(cr.config)), "figS5_crystal_all.png",
            "Figure S5. Crystal set, all builds: Cα RMSD to stock Boltz-2, same seed")

# ================================================================ S1: waterfall, all precisions
STEP_LABEL = {
    "stock": "Stock Boltz-2 (fp32)", "1": "fp32 Metal kernels + start-up trims", "2": "Split-fp16 matrix multiplies (fp32)",
    "3": "fp16 denoiser matrix multiplies", "4": "Residual adds fused into GEMMs", "5": "fp16 matrix-multiply inputs",
    "6": "No CPU-GPU syncs per step; GPU SVD", "7": "Cold start + vectorised stores", "8": "fp16 attention inputs",
    "9": "Fused atom attention; raw AdaLN", "10": "Lazy imports", "11": "Weights file → GPU directly",
    "12": "Tensor-op attention + pair-bias kernel",
}
KIND = {"bitwise-or-fp32": C_FP32, "validated": C_VAL, "reduced": C_RED}
w1 = pd.read_csv(HERE / "waterfall_s1.csv", dtype={"step": str})
fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), sharey=True)
for ax, tgt in zip(axes, ["pdl1_hbr35dm", "l0092_gal"]):
    r = w1[w1.target == tgt].copy()
    r["label"] = [STEP_LABEL[s] for s in r.step]
    waterfall(ax, r, "Now: s1l (fp16 matrix-multiply inputs)", kinds={s: KIND.get(k, C_FP32) for s, k in zip(r.step, r.kind)})
    ax.set_title(TNAME[tgt], loc="left", fontsize=11, fontweight="bold", pad=18)
fig.legend(handles=[Patch(color=C_STOCK, label="Stock"), Patch(color=C_FP32, label="Byte-identical or fp32-accurate"),
                    Patch(color=C_VAL, label="Validated (not byte-identical)"),
                    Patch(color=C_RED, label="Enters a reduced-precision mode"),
                    Line2D([], [], color=INK, marker="|", lw=1.2, label="min–max of 3 runs")],
           loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.suptitle("Figure S1. The fastest build's history, including the reduced-precision steps",
             x=0.01, ha="left", fontsize=12.5, fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(OUT / "figS1_waterfall_all.png")
plt.close(fig)

# ================================================================ S2: A/B
ab = pd.read_csv(HERE / "ab_harness.csv")
fig, axes = plt.subplots(2, 1, figsize=(10, 7.2))
for ax, tgt in zip(axes, ["pdl1_hbr35dm", "l0092_gal"]):
    d = ab[ab.target == tgt].reset_index(drop=True)
    for i, r in d.iterrows():
        off = [float(v) for v in r.off_runs_s.split()]
        on = [float(v) for v in r.on_runs_s.split()]
        pairs = [b - a for a, b in zip(off, on)]
        col = C_STOCK if r.commit == "uncommitted" else (C_FP32 if r.config == "s32" else C_RED)
        for k, p in enumerate(pairs):
            ax.plot(p, i + (k - (len(pairs) - 1) / 2) * 0.13, "o", color=col, ms=6, markeredgecolor="white")
        med = sorted(pairs)[len(pairs) // 2] if len(pairs) % 2 else sum(pairs) / len(pairs)
        ax.plot([med] * 2, [i - 0.3, i + 0.3], color=INK, lw=2)
        ax.text(1.01, i, f"{med:+.3f} s ({med / r.off_median_s:+.1%})  n={len(pairs)}, range {min(pairs):+.3f}…{max(pairs):+.3f}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8)
    ax.axvline(0, color="#777777", lw=1.2)
    ax.set_yticks(range(len(d)), [f"{c} · {cf}\n{ch}" for c, cf, ch in zip(d.commit, d.config, d.change)], fontsize=8)
    ax.set_ylim(len(d) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in GPU prediction time, switched on − switched off (s)   ← faster")
    ax.set_title(TNAME[tgt], loc="left", fontsize=11, fontweight="bold")
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=C_FP32, label="one off/on pair, fp32 precision (s32)"),
                    Line2D([], [], marker="o", ls="", color=C_RED, label="one off/on pair, fp16 inputs (s1)"),
                    Line2D([], [], marker="o", ls="", color=C_STOCK, label="uncommitted"),
                    Line2D([], [], color=INK, lw=2, label="median of pairs")],
           loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("Figure S2. Newest kernels, each switched off and on in alternating runs", x=0.01, ha="left",
             fontsize=12.5, fontweight="bold")
fig.tight_layout(rect=(0, 0.04, 0.78, 0.95))
fig.savefig(OUT / "figS2_ab.png")
plt.close(fig)

# ================================================================ S6: kernel error
ke = pd.read_csv(HERE / "kernel_error.csv")
fig, ax = plt.subplots(figsize=(11, 0.62 * len(ke) + 1.3))
ax.axvspan(1e-7, 3e-6, color=C_FP32, alpha=0.07, lw=0)
ax.axvspan(1e-4, 1.5e-3, color=C_RED, alpha=0.10, lw=0)
ax.text(5.5e-7, -0.8, "fp32 level", ha="center", fontsize=8.5, color=MUTED)
ax.text(4e-4, -0.8, "fp16 level", ha="center", fontsize=8.5, color=MUTED)
for i, r in ke.iterrows():
    ax.plot([r.before_lo, r.before_hi], [i - 0.12] * 2, color=C_STOCK, lw=2)
    ax.plot(r.before_hi, i - 0.12, "o", mfc="white", mec=C_STOCK, mew=2, ms=7)
    ax.plot([r.after_lo, r.after_hi], [i + 0.12] * 2, color=C_FP32, lw=2)
    ax.plot(r.after_hi, i + 0.12, "o", color=C_FP32, ms=7, markeredgecolor="white")
    ax.text(1.0, i, f"{r.before_hi:.2e} → {r.after_hi:.2e}", transform=ax.get_yaxis_transform(), va="center",
            fontsize=8.5, color=INK)
ax.set_xscale("log")
ax.set_xlim(1e-7, 3e-3)
ax.minorticks_off()
ax.set_yticks(range(len(ke)), [f"{k}\n{c} · {m}" for k, c, m in zip(ke.kernel, ke.commit, ke["mode"])], fontsize=8.5)
ax.set_ylim(len(ke) - 0.5, -1.2)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Largest relative error vs a higher-precision reference (log scale); line spans the tested sizes")
ax.legend(handles=[Line2D([], [], marker="o", mfc="white", mec=C_STOCK, mew=2, color=C_STOCK, label="kernel replaced"),
                   Line2D([], [], marker="o", color=C_FP32, label="new kernel")],
          loc="lower right", frameon=False)
ax.set_title("Figure S6. Kernel error before and after each kernel change", loc="left", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "figS6_kernel_error.png")
plt.close(fig)

print("wrote", sorted(p.name for p in OUT.glob("*.png")))
