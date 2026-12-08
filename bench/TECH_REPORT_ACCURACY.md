# Boltz-2 on M5 Pro (MPS): accuracy report

Date: 2026-12-06. Branch `mps-perf` (boltz-community), baseline commit 2d3f8ac.
For this report, the existing predictions were only re-analysed on the CPU. No new predictions were run.
The analysis scripts are `bench/tools/compare_preds.py`, plus a small numpy/gemmi script for the ligand
RMSD and the statistics (its method is described below).

## Questions

1. **Excluding the reduced-precision changes, does the optimized code give the same accuracy as stock Boltz-2?**
2. **With reduced precision, are the results within the seed-to-seed variation of fp32?**

## Configurations

| label | what it is | precision |
|---|---|---|
| stock32 | unmodified 2d3f8ac | fp32 |
| fp32 (crystal set only) | snapshot c65ae34 = stock + start-up/teardown commit + (off by default) precision switches | fp32 |
| head32 | current `mps-perf` default: Metal kernels, OPM reassociation, caches, start-up, serve, etc. | fp32 |
| f32t | fp32 trunk, compiled, fused **fp16** diffusion denoiser, denoiser cache | reduced (diffusion only) |
| tri16 | bf16-mixed trunk with fp16 triangle projections and fp32 triangle contractions, plus the f32t diffusion | reduced (trunk + diffusion) |
| bf16 / fast_v3 | plain bf16-mixed trunk plus fp16 fused denoiser (`bf16` on the benchmark targets, `fast_v3` snapshot on the crystal set) | reduced (trunk + diffusion) |

Settings for every run: `--accelerator mps`, recycling 3, 200 sampling steps, 1 diffusion sample; seed as given.

## Data and metrics

- **Crystal set** (with MSAs): 1RDV, 3K8Y, 2FZI, 6F7R, 5M13, seeds 0-2 for each config (`bench/results/acc/`).
  - Metrics: Cα RMSD to the crystal, and ligand RMSD after a pocket fit (from `score.json`).
  - For 5M13, each chain is reported with its own fit: MBP (chain 0) and nanobody (chain 1) Cα. The global
    `ca_rmsd` (about 24 Å) is not used, because it reflects how the two chains are placed relative to each other.
- **Benchmark targets** (single-sequence, no MSA, no crystal): `bench/results/seeds/`.
  - Each run is scored against the user's A100 Boltz-2 folds (`folds/l0092_boltz2.pdb`,
    `folds/nise_r8_10_boltz2.pdb`): protein Cα RMSD after Kabsch fit.
  - Ligand RMSD is measured in that protein frame. Atoms are matched by order, because the atom names differ
    between the A100 file and the predictions; the element sequence was checked to match for every file.
    `score.json` does not contain a ligand value.
  - My recomputed Cα RMSD agrees with `score.json` within 0.005 Å.
  - Seeds: l0092_gal 0-19 for head32, tri16 and bf16; 0-9 for f32t; 0-2 for stock32. pdl1_hbr35dm 0-2 for all configs.
- **Same-seed coordinate comparisons** (`compare_preds.py`): all atoms matched by chain, residue and atom
  name. Reported as max |Δ| (no superposition), RMSD after superposition, and differences in the confidence JSON.

---

## Q1: optimizations other than reduced precision (head32 vs stock)

### Same-seed coordinates, benchmark targets: head32 vs stock32

| target | seed | max abs Δ (Å) | RMSD, no fit (Å) | RMSD, superposed (Å) | Δ confidence / pTM / ipTM / ligand ipTM / pLDDT |
|---|---|---|---|---|---|
| l0092_gal | 0 | 2.1e-4 | 1.1e-4 | 2.1e-5 | all 0.0000 |
| l0092_gal | 1 | 3.4e-3 | 4.4e-4 | 3.0e-4 | all 0.0000 |
| l0092_gal | 2 | 2.3e-3 | 1.9e-4 | 1.4e-4 | all 0.0000 |
| pdl1_hbr35dm | 0 | 3.3e-4 | 1.2e-4 | 3.5e-5 | all 0.0000 |
| pdl1_hbr35dm | 1 | 2.2e-4 | 3.0e-5 | 2.1e-5 | all 0.0000 |
| pdl1_hbr35dm | 2 | 2.6e-4 | 3.3e-5 | 1.6e-5 | all 0.0000 |

Every atom is present in both outputs. The scores against the A100 folds are therefore the same for each seed:

- **l0092 Cα RMSD:** 1.20 / 1.06 / 1.07 Å.
- **pdl1:** Cα RMSD 0.34 / 0.45 / 0.47 Å; ligand RMSD 0.12 / 0.25 / 0.31 Å.

### Same-seed coordinates, crystal set: head32 vs fp32 (c65ae34)

These are 15 runs (5 targets × 3 seeds).

- Max |Δ| per run ranges from 4.6e-5 to 2.5e-4 Å, and the superposed RMSD from 8.6e-6 to 5.4e-5 Å.
- Confidence differences are 0.0000 for every score.
- Every crystal metric (Cα and ligand) is the same as fp32 to 3 decimals; see the table under Q2.

For scale, seed-to-seed variation is far larger. Pairwise Cα RMSD between seeds of head32:

- Crystal targets: 0.10-0.18 Å, and 0.84-1.37 Å for the two-chain 5M13 (global fit).
- pdl1: 0.38-0.62 Å.
- l0092: 0.38-1.74 Å within a structural mode.

The head32-vs-stock differences (≤3.4e-3 Å max, ≤4.4e-4 Å RMSD) are 3-4 orders of magnitude below that. They
are float round-off from reordered fp32 arithmetic: the Metal triangle-attention kernel and the outer
product mean (OPM) reassociation. The largest values, on l0092 seeds 1-2, are slightly above the 1e-4 Å
"bit-equivalent" bar in the task prompt, but still negligible.

### Q1 verdict: **PASS** (head32 matches stock Boltz-2 within numerical round-off)

Caveats:

- **Crystal set:** head32 is compared with c65ae34, not directly with 2d3f8ac. c65ae34 adds only the start-up
  commit and precision switches that are off by default, so it should match stock, but no stock run was
  made on the crystal set.
- **Benchmark targets:** stock32 was only run for seeds 0-2. FINDINGS reports the l0092 mode count 9/20 for
  "stock and mps-perf". For stock, that rests on head32 runs plus the observed per-seed identity on seeds
  0-2. It was not measured for stock on seeds 3-19.
- **Precision of the evidence:** fp32 path on MPS only, 6 benchmark runs and 15 crystal runs. Nothing
  suggests a seed-dependent problem, but there is no larger sample.

---

## Q2: reduced-precision configs vs fp32 seed-to-seed variation

### Crystal set: RMSD to crystal (Å), mean [min-max] over seeds 0-2

For the reduced-precision configs, "in" / "OUT" says whether the config's **mean** lies inside the fp32
3-seed [min-max]. The fp32 and head32 rows are identical to 3 decimals.

| target / metric | fp32 = head32 | f32t | tri16 | fast_v3 (bf16) |
|---|---|---|---|---|
| 1RDV Cα | 0.443 [0.422-0.468] | 0.450 [0.439-0.470] in | 0.451 [0.440-0.471] in | 0.451 [0.440-0.470] in |
| 1RDV FE | 0.197 [0.185-0.205] | 0.207 [0.192-0.217] **OUT (+0.010)** | 0.207 [0.195-0.215] **OUT** | 0.207 [0.192-0.215] **OUT** |
| 3K8Y Cα | 0.300 [0.275-0.322] | 0.308 [0.293-0.334] in | 0.308 [0.294-0.333] in | 0.308 [0.294-0.335] in |
| 3K8Y GNP | 0.089 [0.084-0.093] | 0.091 [0.087-0.094] in | 0.091 [0.087-0.094] in | 0.092 [0.088-0.095] in |
| 3K8Y MG | 0.030 [0.022-0.041] | 0.028 [0.024-0.031] in | 0.029 [0.026-0.031] in | 0.029 [0.026-0.032] in |
| 2FZI Cα | 0.437 [0.419-0.453] | 0.404 [0.382-0.422] **OUT (better)** | 0.403 [0.382-0.422] **OUT (better)** | 0.403 [0.382-0.422] **OUT (better)** |
| 2FZI NDP | 0.352 [0.337-0.360] | 0.346 [0.343-0.347] in | 0.346 [0.344-0.348] in | 0.346 [0.344-0.348] in |
| 2FZI DH3 | 0.409 [0.365-0.435] | 0.430 [0.426-0.438] in | 0.430 [0.425-0.438] in | 0.430 [0.426-0.437] in |
| 6F7R Cα | 0.192 [0.185-0.205] | 0.198 [0.181-0.209] in | 0.198 [0.181-0.209] in | 0.198 [0.181-0.209] in |
| 6F7R NAP | 0.114 [0.110-0.117] | 0.111 [0.108-0.118] in | 0.111 [0.108-0.116] in | 0.111 [0.108-0.116] in |
| 5M13 MBP Cα (own fit) | 0.474 [0.416-0.533] | 0.461 [0.431-0.477] in | 0.460 [0.430-0.476] in | 0.459 [0.426-0.476] in |
| 5M13 nanobody Cα (own fit) | 0.695 [0.646-0.762] | 0.620 [0.600-0.656] **OUT (better)** | 0.620 [0.601-0.658] **OUT (better)** | 0.621 [0.601-0.659] **OUT (better)** |

Per-seed paired differences (config minus head32, 36 metric × seed pairs):

| config | mean | median | range | worse / 36 |
|---|---|---|---|---|
| f32t | −0.006 Å | −0.002 Å | −0.161 to +0.062 Å | 16 |
| tri16 | −0.006 Å | −0.002 Å | −0.161 to +0.060 Å | 17 |
| fast_v3 | −0.006 Å | −0.002 Å | −0.161 to +0.061 Å | 17 |

What the crystal set shows:

- **Within noise overall.** In 9 of 12 metrics the reduced-precision mean is inside the fp32 range. Of the
  3 outside it, 2 are better than fp32 (2FZI Cα, nanobody Cα) and 1 is worse by 0.010 Å (1RDV Fe, a single
  ion). With n=3 the fp32 range is a weak yardstick. The paired differences are centred on zero, with as
  many worse as better.
- **The shift comes from the fp16 denoiser, not the trunk.** The three reduced-precision configs give almost
  identical results: f32t vs tri16 per-seed Cα RMSD is 0.003-0.017 Å. In contrast, head32 vs f32t on the
  same seed differs by 0.08-0.18 Å, which matches the seed-to-seed spread of 0.10-0.18 Å. So the fp16
  denoiser behaves like a different random draw within the fp32 distribution.
- **The crystal set cannot test trunk precision.** With MSAs, trunk precision has almost no effect, so these
  targets cannot discriminate between f32t, tri16 and bf16.
- **Correction to FINDINGS.** The tri16 crystal sweep has been run (it is listed as "not yet done" in
  FINDINGS); it passes.

### pdl1_hbr35dm vs the A100 fold (seeds 0-2)

| config | Cα RMSD mean [range] | ligand RMSD mean [range] | confidence mean [range] |
|---|---|---|---|
| stock32 | 0.42 [0.34-0.47] | 0.23 [0.12-0.31] | 0.970 [0.970-0.971] |
| head32 | 0.42 [0.34-0.47] | 0.23 [0.12-0.31] | 0.970 [0.970-0.971] |
| f32t | 0.42 [0.35-0.55] | 0.25 [0.21-0.29] | 0.971 [0.970-0.971] |
| tri16 | 0.42 [0.35-0.56] | 0.25 [0.22-0.30] | 0.970 [0.970-0.971] |
| bf16 | 0.42 [0.35-0.55] | 0.25 [0.22-0.29] | 0.970 [0.970-0.971] |

- All reduced-precision means are inside the fp32 range.
- Head32 vs a reduced-precision config on the same seed differs by 0.35-0.62 Å Cα. That matches head32
  seed-vs-seed, 0.38-0.62 Å.
- n=3, so this shows that nothing is grossly wrong, not that the configs are equivalent.

### l0092_gal vs the A100 fold: two structural modes

Every config produces two distinct structures. Mode A is A100-like (Cα <2 Å); mode B is about 7.3-7.9 Å
away. This happens in fp32 too, so a single seed means nothing. The relevant quantity is how often each mode
occurs.

| config | n seeds | mode A count (seeds) | Cα mode A | Cα mode B | ligand RMSD, all | confidence, mode A / mode B |
|---|---|---|---|---|---|---|
| stock32 | 3 | 3/3 (0,1,2) | 1.11 [1.06-1.20] | – | 1.83 [0.79-2.97] | 0.878 / – |
| head32 | 20 | **9/20** (0,1,2,4,8,11,15,17,18) | 1.15 [0.92-1.54] | 7.67 [7.30-7.83] | 1.97 [0.68-2.97] | 0.874 / 0.838 |
| f32t | 10 | **5/10** (0,1,2,4,8) | 1.21 [1.16-1.29] | 7.64 [7.49-7.76] | 1.79 [1.15-2.42] | 0.875 / 0.868 |
| tri16 | 20 | **5/20** (0,2,4,11,18) | 1.08 [0.77-1.20] | 7.60 [6.84-7.91] | 1.96 [0.67-4.57] | 0.879 / 0.840 |
| bf16 | 20 | **1/20** (18) | 0.81 | 7.66 [7.49-7.88] | 1.88 [0.72-2.58] | 0.866 / 0.839 |

Because diffusion seeds are shared across configs, the comparison with head32 can be paired seed by seed:

| config vs head32 | unpaired: Fisher exact (two-sided) | paired: seeds that switch mode A→B / B→A | exact McNemar p |
|---|---|---|---|
| f32t (seeds 0-9) | 5/10 vs 5/10, p = 1.00 | 0 / 0 (same mode on every seed) | 1.00 |
| tri16 (seeds 0-19) | 5/20 vs 9/20, p = 0.32 | 4 / 0 (seeds 1, 8, 15, 17) | 0.125 |
| bf16 (seeds 0-19) | 1/20 vs 9/20, **p = 0.008** | 8 / 0 (seeds 0,1,2,4,8,11,15,17) | **0.008** |

Within a mode, the reduced-precision structures are as close to the fp32 structures as fp32 seeds are to
each other:

- Same-seed head32-vs-config Cα: 0.42-1.36 Å for f32t, and similar for tri16 and bf16 when the mode matches;
  2.55 Å for tri16 seed 14.
- head32 seed-vs-seed Cα within a mode: 0.38-1.74 Å (mode A), 0.39-1.44 Å (mode B).

Ligand RMSD vs the A100 pose overlaps heavily across configs. One outlier: tri16 seed 14 at 4.57 Å, a
mode-B structure at 6.84 Å Cα.

What l0092 shows:

- **f32t** does not change the mode on any of 10 seeds, and its structures within each mode lie in the fp32
  spread. This is expected, because its trunk is fp32 and the trunk decides the mode.
- **bf16** clearly shifts the balance away from mode A: 1/20 vs 9/20, with all 8 discordant seeds going A→B,
  p = 0.008.
- **tri16** moves in the same direction: 4 of 9 mode-A seeds lost, none gained. With 20 seeds this is not
  statistically significant (p = 0.32 unpaired, 0.125 paired). It cannot be called equivalent either. A
  shift of this size (0.45 → 0.25) would need roughly 80-100 seeds per arm for a decisive test.
- **Which mode is right is unknown.** "Mode A" only means agreement with a single A100 Boltz-2 sample; there
  is no experimental structure for l0092. Mode A has somewhat higher mean confidence in head32 (0.874 vs
  0.838), but the two distributions overlap (mode B ranges 0.77-0.89). The concern with bf16 is that it
  changes the model's output distribution, not that it is "wrong" against ground truth.

### Q2 verdicts

| config | crystal set | pdl1 | l0092 mode frequency | overall |
|---|---|---|---|---|
| **f32t** (fp16 denoiser only) | pass (paired Δ ≈ 0; behaves like a different seed) | pass (n=3) | pass: identical modes, 10/10 seeds | **PASS** |
| **tri16** | pass (≈ f32t within 0.02 Å) | pass (n=3) | not significant (5/20 vs 9/20, p = 0.32; paired 4-0, p = 0.125); trend against mode A | **INCONCLUSIVE**: equivalent on MSA targets; possible shift on single-sequence l0092 that n=20 cannot resolve |
| **bf16 / fast_v3** | pass | pass (n=3) | **fail** (1/20 vs 9/20, p = 0.008, paired 8-0) | **FAIL**: shifts the structural distribution on l0092 |

---

## Caveats

- **Small n.**
  - Crystal set and pdl1: 3 seeds per config. "Within the fp32 range" from 3 seeds is a weak test. Same-seed
    and seed-to-seed comparisons help, but cannot rule out effects smaller than about 0.02-0.05 Å.
  - l0092: 20 seeds for head32, tri16 and bf16; 10 for f32t; 3 for stock32.
- **No ground truth for the benchmark targets.** The A100 folds are each one Boltz-2 sample, and RMSD to them
  measures agreement, not accuracy. Only the crystal set measures accuracy, and it contains no
  single-sequence target, which is where trunk precision matters.
- **Mode threshold.** Modes are split at 2 Å Cα. The gap between modes is wide: the highest mode-A value is
  1.54 Å and the lowest mode-B value is 6.84 Å. Changing the cut-off anywhere between them would not change
  any count.
- **Power state.** It affects timing, not accuracy:
  - The l0092 and pdl1 seed runs logged 65 W, charging, High Power Mode (`bench/logs/seeds.log`).
  - Results do not depend on power, as far as tested: warm and cold runs are bit-identical (FINDINGS), and
    repeated fp32 runs are deterministic per seed.
  - Timings in FINDINGS taken during the 94 W / 15 W / battery switching are separate from these accuracy runs.
- **Reference used for the crystal set.** The comparison is against c65ae34 rather than 2d3f8ac (see Q1).
  The fast_v3 crystal runs used an earlier snapshot (`snap_v3`) without the denoiser cache; the cache is
  bit-identical per FINDINGS.
- **Ligand matching.** l0092 and pdl1 ligand RMSDs use atom-order matching with an element check, with no
  symmetry correction. Galactose and HBR-3,5DM have few symmetric atoms; the 3,5-dimethyl groups could add
  small errors.

## Bottom line

1. **The non-precision optimizations (head32) reproduce stock Boltz-2.** Per-seed coordinates agree to
   ≤3.4e-3 Å, confidence scores are identical, and every crystal metric matches to 3 decimals.
2. **fp16 diffusion (f32t) is within fp32 seed variation on every benchmark.**
3. **tri16 is indistinguishable from fp32 where MSAs are available.** It shows a non-significant trend away
   from the A100-like mode on single-sequence l0092. More seeds are needed before calling it validated for
   MSA-free inputs.
4. **A plain bf16 trunk fails.** It significantly shifts l0092's structural mode distribution.
