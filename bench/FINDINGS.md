# Boltz-2 on M5 Pro (MPS): findings log

Power state is recorded next to every timing (`bench/tools/power_state.sh`). From 2026-12-06 evening the supply
alternated between a 94 W adapter, 15 W USB-C fallback and battery; High Power Mode on. Short GPU bursts matched
earlier full-power numbers (score step: eager 20.85 vs 21.0 ms l0092, 42.65 vs 42.9 ms pdl1), and repeat
runs agree within ~1 s.

## End-to-end (cold `boltz predict`, n=3, median [min-max], seconds)

| config | l0092_gal wall | pdl1_hbr35dm wall | l0092 fold vs A100 (Ca RMSD) | pdl1 fold |
|---|---|---|---|---|
| stock baseline (2d3f8ac, fp32) | 33.4 [33.1-33.7] | 62.9 [61.5-66.9] | - | - |
| mps-perf fp32 (default) | 12.8 [12.7-12.9] | 30.6 [30.5-30.6] | 1.06-1.20 A (seeds 0-2) | 0.34 A |
| f32t: fp32 trunk + compile + fused fp16 denoiser + cache | 11.9 [11.8-11.9] | 23.6 [23.5-25.5] | 1.16 A | 0.35 A |
| fastc: bf16 trunk + compile + fused fp16 + cache | 10.7 [10.6-10.8] | 17.4 [17.4-18.2] | **7.5-7.7 A (wrong fold)** | 0.35 A |

Warm `boltz serve` requests (f32t, n=3): **l0092 5.15 s [5.13-5.17], pdl1 17.4 s [17.37-17.48]**; outputs
bit-identical to the cold f32t runs.

mps-perf fp32 vs stock fp32 predictions: max |d| 2-3e-4 A, RMSD 2-4e-5 A, confidence identical.

## bf16 trunk is marginal on MPS for l0092

- The bf16-mixed trunk lands l0092 in a wrong fold (7.6 A Ca RMSD to the A100 fold, lower confidence
  0.79-0.83 vs 0.87-0.89) for all diffusion seeds: the trunk output decides it.
- Stock bf16 (no MPS kernels) happens to land right (1.2 A), but injecting 0.05-0.2% random noise into the
  triangle-attention outputs flips it in 3/5 runs. fp32 with the same noise never flips (0/3).
- The Metal tri-attention kernel (0.17% rel. error per call under bf16, better than PyTorch's bf16 path at
  0.2-0.4%) and the shallow OPM reassociation each tip it to the wrong fold: they are not wrong, the bf16 trunk
  is on a knife edge. Trunk output rel. error vs fp32: stock bf16 z 2%, with kernel or OPM 42-45%.
- Robustness with modules forced to fp32 inside a bf16 trunk (right fold / runs, noise 2e-3):
  none 0/4, trimul 3/4, triatt 2/4, msa (OPM+PWA) 0/4, transitions 0/4, AttentionPairBias 1/4,
  trimul+triatt 6/6, trimul+apb 4/6, trimul+triatt+apb 6/6.
- But bf16-with-fp32-triangle-ops is barely faster than an fp32 trunk (pdl1 22.7 vs 23.6 s): the bf16
  speed-up came from the triangle ops themselves.
- 16-mixed trunk overflows (NaN -> SVD failure in weighted_rigid_align).

## RDKit conformer RNG is process-global

ETKDG embedding with randomSeed=-1 draws from RDKit's process-global RNG, so a second prediction in the same
process gets a different ligand conformer (l0092: 7.3 A different structure). `boltz serve` processes each
request's inputs in a fresh pre-spawned process to stay bit-identical to cold runs.

## Smaller wins

- Lightning teardown copied the model back to CPU: removed on MPS (teardown 0.9 -> 0.0 s).
- Standard-residue reference atoms computed once per residue type: input processing of the 7 inputs 4.0 -> 2.1 s.
- Denoiser sampling cache on MPS: bit-identical, ~0.2 s.
- Metal tensor-op GEMMs (MPP matmul2d): slower than MPS matmuls in situ (l0092 step 9.50 vs 8.76 ms) -> opt-in only.

## Crystal-set accuracy (RMSD to crystal, A; mean [range] over seeds 0-2)

| target | fp32 | f32t (fp32 trunk, fp16 fused denoiser) | fast_v3 (bf16 trunk) |
|---|---|---|---|
| 1RDV Ca / FE | 0.443 [0.42-0.47] / 0.197 | 0.450 [0.44-0.47] / 0.207 | 0.451 / 0.207 |
| 3K8Y Ca / GNP / MG | 0.300 [0.28-0.32] / 0.089 / 0.030 | 0.308 [0.29-0.33] / 0.091 / 0.028 | 0.308 / 0.092 / 0.029 |
| 2FZI Ca / NDP / DH3 | 0.437 [0.42-0.45] / 0.352 / 0.409 | 0.404 [0.38-0.42] / 0.346 / 0.430 | 0.403 / 0.346 / 0.430 |
| 6F7R Ca / NAP | 0.192 [0.19-0.20] / 0.114 | 0.198 [0.18-0.21] / 0.111 | 0.198 / 0.111 |
| 5M13 MBP / nanobody Ca (own fit) | 0.474 [0.42-0.53] / 0.695 [0.65-0.76] | 0.461 [0.43-0.48] / 0.620 [0.60-0.66] | 0.459 / 0.621 |

f32t is within fp32 seed noise everywhere. The MSA-based crystal set is insensitive to trunk precision (bf16 vs fp32
differ in the 3rd-4th decimal); the single-sequence l0092 is what exposes the bf16 trunk.

## Robust mixed precision: BOLTZ_MPS_TRIANGLE_PRECISION=fp16 (commit e791ecf)

- Forcing only the triangle *contractions* (einsum, attention core) to fp32 in a bf16 trunk: 1/6 right fold.
  fp16 triangle projections + fp32 contractions (rest bf16): **6/6** right fold (harness and built-in).
- Config "tri16" = BOLTZ_MPS_PRECISION=bf16-mixed BOLTZ_MPS_TRIANGLE_PRECISION=fp16 BOLTZ_MPS_COMPILE=1
  BOLTZ_FUSED_DENOISER=fp16 BOLTZ_DENOISER_CACHE=on
  - cold (n=3): l0092 **11.1 s** [11.0-13.9], pdl1 **18.4 s** [18.4-20.9]; folds 1.16 A / 0.35 A vs A100 folds.
  - warm `boltz serve` (n=3): l0092 **4.78 s** [4.75-4.82], pdl1 **12.25 s** [12.24-12.26]; bit-identical to cold.
- Warm f32t for comparison: l0092 5.15 s, pdl1 17.4 s.
- fp32 default path remains bit-identical to before this change.
- tri16 crystal-set sweep: done (bench/results/acc/tri16), indistinguishable from f32t (see TECH_REPORT_ACCURACY.md).

## fp32 trunk profile, pdl1 (uncompiled, synced; 64 layers x 4 recycles)

transition_z 3.0 s, tri_mul_in 2.8, tri_mul_out 2.8, tri_att_end 2.4, tri_att_start 2.4, msa_module 0.9,
attention 0.4, transition_s 0.1; total 16.0 s uncompiled, 13.0 s compiled. ~2-2.5 TFLOPS achieved (fp32).

## CORRECTION (supersedes the "bf16 trunk is marginal" framing above): l0092 is bimodal even in fp32

Seeds 0-2 happened to land in the A100-like fold for fp32. Over 20 diffusion seeds (score: Ca RMSD to the
user's A100 fold; "A" = < 2 A, the alternative mode is ~7.3-7.8 A):
- fp32 (stock and mps-perf default, identical per seed): A in 9/20 (seeds 0,1,2,4,8,11,15,17,18)
- f32t (fp32 trunk, fp16 fused denoiser): 5/10 (seeds 0-9; same seeds as fp32)
- tri16: 5/20 (seeds 0,2,4,11,18)
- bf16 trunk (fast config): 1/20 (seed 18)
So the two-mode behaviour exists in fp32; the bf16 trunk shifts the mode balance strongly (1/20 vs 9/20) and
tri16 partially (5/20). The noise-injection experiments (all at diffusion seed 0) measured trunk sensitivity at
one seed only. Data: bench/results/seeds/<cfg>/l0092_gal_s<N>/score.json, log bench/logs/seeds.log.
pdl1 seeds 0-2: all configs 0.34-0.56 A (stock 0.34/0.45/0.47, f32t 0.35/0.37/0.55, tri16 0.35/0.37/0.56,
bf16 0.35/0.37/0.55).
Crystal set: bench/results/acc/{fp32 (snapshot c65ae34 fp32), head32 (current branch fp32), f32t, tri16,
fast_v3 (bf16 trunk)}/<target>_s<seed>/score.json.

## Crystal-set cold timings (`boltz predict`, one process per fold, seeds 0-2, wall s sorted)
Power differed between sweeps: the `fp32` (snap_acc = stock-equivalent fp32) and `fast_v3` sweeps ran partly on a
15 W supply with the battery draining and throttling (wide ranges); head32/f32t/tri16 ran on high-power mode.
Use the minimum as the least-throttled figure.

| config | 1RDV (52 aa) | 3K8Y | 2FZI | 6F7R (316 aa) | 5M13 (499 aa) |
|---|---|---|---|---|---|
| fp32 stock-equivalent (snap_acc) | 11 11 12 | 28 28 29 | 59 65 80 | 165 207 289 | 152 171 316 |
| head32 (branch, fp32) | 9 9 10 | 21 21 22 | 33 33 33 | 50 50 50 | 86 86 86 |
| f32t (fp32 trunk, compiled; fp16 denoiser) | 9 10 12 | 17 17 19 | 25 26 27 | 38 38 40 | 67 67 69 |
| tri16 (bf16 trunk + fp16 tri proj + fp32 contractions) | 9 9 12 | 14 15 16 | 19 20 23 | 28 29 31 | 51 51 57 |

## Warm server (`boltz serve` + `BOLTZ_SERVER=... boltz predict`), all 7 targets, wall s per request (r0 r1 r2)
65 W USB-C, charging (43-44%), high power mode. Warm-up request excluded. head32 = branch at fp32 default settings.

| target | head32 (fp32) | f32t (fp32 trunk + fp16 denoiser) | tri16 (labelled reduced precision) |
|---|---|---|---|
| l0092_gal | 8.03 8.00 7.99 | 5.32 5.43 5.74 | 4.72 4.70 4.81 |
| pdl1_hbr35dm | 25.84 25.59 25.62 | 17.45 17.68 17.90 | 12.31 12.06 12.14 |
| 1RDV | 4.96 4.70 4.65 | 3.36 3.49 3.61 | 3.12 3.15 3.16 |
| 3K8Y | 16.79 16.47 16.47 | 12.20 11.64 12.07 | 8.11 8.14 8.09 |
| 2FZI | 28.30 28.32 28.02 | 20.28 20.88 20.47 | 13.40 13.67 13.64 |
| 6F7R | 44.79 44.70 44.66 | 33.25 32.68 32.70 | 21.81 21.87 21.86 |
| 5M13 | 81.45 81.33 81.72 | 61.46 63.25 61.50 | 44.94 45.07 45.49 |

## Split-fp16 fp32-accurate kernels (commit ac7c460, `BOLTZ_MPS_SPLIT_GEMM=1`)
fp32 x = hi + lo (fp16 each, ~22 bits); GEMMs accumulate hi*hi + hi*lo + lo*hi in fp32 with Metal 4 tensor ops
(matmul2d). Error vs fp64 equal to or below MPS fp32 matmul. Producers emit split operands (fused LN, SwiGLU /
gating epilogues, attention kernel writes gated split output).

Per call (pdl1 shapes, N=274), fp32 MPS -> split: transition_z 11.5 -> 3.9 ms; tri_mul 10.4 -> 3.6 ms;
tri_att 8.8-9.0 -> 6.1 ms (core attention kernel 2.6 ms of it stays fp32 SIMD); token transformer (fused fp32
denoiser) 35 -> 27 ms per score call. Split GEMMs reach 6-8 TF fp32-equivalent (ceiling ~ fp16 peak / 3).

Configs (cold, n=3, 65 W charging, high power):
| config | l0092 wall | l0092 predict_step | pdl1 wall | pdl1 predict_step |
|---|---|---|---|---|
| head32 (fp32) | 12.8 | 7.6 | 30.6 | 25.1 |
| s32 = head32 + split | 12.0 | 6.8 | 23.4 | 17.8 |
| s32d = s32 + fused fp32 denoiser + cache | 12.0 | 6.6 | 21.7 | 16.0 |
| f32ts = f32t + split (fp16 denoiser, compiled) | 11.5 | 6.1 | 20.1 | 14.4 |

Validation: s32 and s32d vs head32 seed 0: RMSD 2-3e-5 A, max |d| 2e-4 A, confidence identical (both targets).
l0092 seeds 0-19, s32d vs head32: **same mode on 20/20 seeds, Ca RMSD to the A100 fold equal to 0.01 A on every
seed** (A-mode seeds 0,1,2,4,8,11,15,17,18). Tests: 13 new MPS tests pass; full `-m "not slow"` 978 passed.

### s16d = split fp32 trunk + fused fp16 denoiser + cache (no compile); fused residuals (commit 682ad81)
- Cold (n=3): l0092 9.4 s [9.4-9.4] (predict_step 4.3), pdl1 16.8 s [16.8-16.9] (predict_step 11.3). 65 W, charging.
  Before fused residuals: 9.7 / 18.2 s. Fused residuals are bit-identical (max |d| = 0).
- l0092 seeds 0-19 vs fp32 (head32): **same mode 20/20**, Ca RMSD to A100 fold within 0.01 A per seed; coordinates
  differ from fp32 by ~0.03 A (fp16 denoiser only; trunk is fp32-accurate). f32t (compiled fp32 trunk) differs by
  0.1-0.2 A per seed because compile reassociates the trunk.
- Crystal set seeds 0-2, Ca RMSD to crystal: s32d identical to fp32 to 1e-5 A on all 15 runs; s16d within 1e-3 A
  (e.g. 2FZI 0.419/0.438/0.453 vs fp32 0.419/0.438/0.453; 6F7R 0.205/0.186/0.186 vs 0.205/0.185/0.185).
  (5M13 scores ~24 A for every config incl. fp32: chain-superposition artefact of the scorer, not a regression.)
- Crystal cold wall s (seeds 0-2): s16d 1RDV 8 8 8 | 3K8Y 14 14 14 | 2FZI 21 20 21 | 6F7R 30 31 30 | 5M13 54 53 54;
  s32d 10 9 10 | 16 17 17 | 23 23 23 | 34 33 33 | 58 54 54 (both before the fused-residual commit).

## s1d: fp16 GEMM operands with fp32 accumulation, everything else fp32 (`BOLTZ_MPS_SPLIT_TERMS=1`) -- labelled reduced precision
Same kernels with only the hi*hi product: GEMM operands rounded to fp16, fp32 accumulation; LayerNorm, softmax,
attention core, gating, the residual stream and all activations between kernels stay fp32. Denoiser fused fp16 + cache.
- Cold (n=3): l0092 8.9 s [8.8-8.9] (predict 3.8), pdl1 15.0 s [14.8-15.0] (predict 9.5).
- l0092 seeds 0-19: **same mode as fp32 on 20/20** (Ca RMSD to A100 fold per seed equal within 0.04 A, except
  s3 7.30 vs 6.97 A, both alternative mode). So the bf16 mode flips come from bf16 activations/residual stream,
  not from reduced-precision GEMM operands.
- pdl1 seeds 0-2: 0.34 / 0.45 / 0.47 A, identical to fp32.
- Crystal set seeds 0-2 (Ca RMSD; ligand RMSD) equal to fp32 within ~1e-3 A / 0.01 A on all 15 runs (5M13 artefact as for fp32).
  Cold wall: 1RDV 8 8 8 | 3K8Y 13 12 13 | 2FZI 17 17 17 | 6F7R 24 25 25 | 5M13 42 41 40 s.

## Warm server, split configs (wall s per request r0 r1 r2; 65 W charging 66-72%, high power)
s16d/s1d servers started after the "skip lo writes in single-product mode" edit (uncommitted at the time;
affects s1d only, numerically a no-op since lo is never read with TERMS=1).

| target | head32 fp32 (before) | s32d (fp32-accurate) | s16d (fp32 trunk, fp16 denoiser) | s1d (fp16 operands, labelled) | tri16 (before, labelled) |
|---|---|---|---|---|---|
| l0092_gal | 8.0 | 6.86 6.94 6.96 | 4.87 4.93 4.97 | **4.41 4.54 4.39** | 4.72 4.70 4.81 |
| pdl1_hbr35dm | 25.6 | 14.87 14.99 14.96 | 12.08 12.06 12.16 | 10.24 10.15 10.19 | 12.31 12.06 12.14 |
| 1RDV | 4.7 | 4.36 4.50 4.60 | 3.16 3.20 3.14 | 3.10 3.16 3.11 | 3.12 3.15 3.16 |
| 3K8Y | 16.5 | 10.94 11.14 11.14 | 8.64 8.63 8.61 | 7.53 7.70 7.68 | 8.11 8.14 8.09 |
| 2FZI | 28.3 | 16.70 16.88 17.32 | 13.98 13.99 14.06 | 11.89 11.96 12.21 | 13.40 13.67 13.64 |
| 6F7R | 44.7 | 25.71 26.03 26.56 | 22.41 22.52 22.51 | 18.73 18.98 18.86 | 21.81 21.87 21.86 |
| 5M13 | 81.5 | 50.25 49.74 50.57 | 44.69 45.06 45.31 | 36.04 35.41 36.01 | 44.94 45.07 45.49 |

## Misc kernel results (2026-12-07)
- ln_split128 (simdgroup per row): 0.62 -> 0.36 ms per pair LayerNorm. fp32-accurate path vs before: 3e-5 A.
  s16d vs before: 0.02 A RMSD (max 0.49 A on one atom) -- the fp16 denoiser amplifies fp32-level trunk reorderings;
  this is the s16d noise floor (s16d vs fp32 is 0.03 A).
- TERMS=1 kernels (N=274): gate_in_cm 0.71 ms (~27 TF), contraction 0.48-0.52, ln_cm 0.34, gate_out 0.49,
  transition 2.3, tri_mul 2.4, tri_att 5.3 (fp32 attention core 2.5-2.7 of it). Skipping lo writes saved only ~3%.
- Tried and dropped: tensor-op (MPP matmul2d) triangle attention core with threadgroup-memory online softmax:
  correct (fp16 level, rel 6e-4) but 3.5 ms vs 2.5 ms for the fp32 simdgroup kernel. Half-precision simdgroup
  matrices in the existing kernel: 2.3-2.4 ms (no real gain); other tile configs no better.

## Stock baseline re-measured under the same power state (2026-12-07, 65 W charging, high power)
snap_stock (2d3f8ac), cold, n=3: l0092 29.6 [29.6-29.7] s (predict 8.8), pdl1 56.4 [56.4-56.4] s (predict 35.1).
About 10% faster than the original baseline (33.4 / 62.9 s) taken under an unrecorded power state; REPORT.md uses these.

## Tried and reverted: fused atom-transformer inference path (commit 805fe2b, reverted)
One qkvg GEMM per atom + exact one-hot window map of k/v, SDPA with a cached additive bias, fused AdaLN/residual
row kernels. Synced microbenchmark without the denoiser cache: 2.63 -> 1.56 ms per atom-transformer call, fp32
outputs match to 2e-5 A, l0092 20/20 seeds still in the fp32 mode. But with BOLTZ_DENOISER_CACHE=on (the real
pipeline) it gave nothing: 100 sampling steps 3.42 s fused vs 3.38-3.50 s layerwise, and cold e2e was 0.2-0.4 s
slower (s16d pdl1 17.2 vs 16.8 s). The cache already removes most per-layer atom work, and the earlier "atom
transformers = 4.4 ms of a 17 ms score call" ablation was measured without the cache. Lesson: ablate with the cache on.
Also: torch.gather on MPS is slow (0.75 ms for a 8192x256 gather); the one-hot matmul to_keys is 0.09 ms.

## Host syncs in the diffusion sampler (commit 627ff97)
Per sampling step the sampler synced with the GPU: three `.item()` on the device-side noise schedule,
two diagnostic `.any()` checks in weighted_rigid_align, and torch.linalg.svd (3x3), which falls back to the
CPU on MPS (measured: host blocks for the whole queue). Each sync leaves the GPU idle while the CPU enqueues the
next ~5 ms of work.
- Schedule read once with tolist + deferred align warnings: bit-identical (max |d| = 0), pdl1 19.2 -> 17.4 ms/step.
- `BOLTZ_MPS_GPU_SVD=1`: Metal one-sided Jacobi 3x3 SVD (fp32): no sync; pdl1 17.4 -> 16.7 ms/step,
  l0092 11.9 -> 8.6 ms/step. fp32-path predictions move 4-7e-5 A (fp32 rounding of the rotation).
- New configs = previous + GPU SVD: s32g, s16g, s1g. l0092 seeds 0-19: **20/20 same mode as fp32 for all three**
  (Ca RMSD to A100 fold equal per seed within 0.01 A for s32g/s16g; s1g as s1d).
- Cold (n=3, 65 W charging 86-93%): s32g l0092 10.7 [10.7-10.8] / pdl1 19.4 [19.4-19.4];
  s16g 8.8 [8.8-8.8] / 16.4 [16.3-16.4]; s1g 8.3 [8.2-8.3] / 14.1 [14.1-14.1]. predict_step s1g: 3.0 / 8.5 s.

### Warm server, GPU-SVD configs (r0 r1 r2 s; 65 W charging ~92%, high power)
| target | s32g (fp32-accurate) | s16g (fp32 trunk, fp16 denoiser) | s1g (fp16 operands) |
|---|---|---|---|
| l0092_gal | 5.85 5.89 6.11 | 3.86 3.95 3.96 | **3.38 3.47 3.56** |
| pdl1_hbr35dm | 13.95 13.94 14.19 | 11.38 11.21 11.25 | 9.28 9.24 9.33 |
| 1RDV | 3.30 3.35 3.44 | 2.04 2.05 2.07 | 2.00 1.96 2.09 |
| 3K8Y | 10.02 10.26 10.75 | 8.19 8.58 8.60 | 7.29 7.28 7.46 |
| 2FZI | 15.75 16.06 16.61 | 13.07 13.01 13.09 | 10.86 11.16 11.64 |
| 6F7R | 24.37 25.03 25.38 | 21.16 21.31 21.36 | 17.76 17.82 18.01 |
| 5M13 | 46.77 48.09 48.06 | 42.22 42.86 43.29 | 33.49 34.88 34.24 |

## Cold start: deferred init draws, bulk weight move, fast exit (commit 7fac336)
Cold s1g l0092 timeline had ~5 s outside predict_step. Measured pieces: model construction 1.07 s, of which
0.57 s is default nn.Linear init drawing 5.14e8 numbers from the global CPU RNG (one 32-bit MT output per float32
element, uniform_ and the >=16-element normal_ path alike; verified one bulk draw of the same count leaves an identical
state); Lightning's model.to(mps) 0.88 s (5102 tensors, one host->device copy each); interpreter teardown ~0.4 s.
- `fast_load.count_init_draws` patches Tensor.uniform_/normal_ during load_from_checkpoint to skip-and-count the
  eligible draws (anything else that touches the global generator -> fallback to a normal build); a background thread
  advances a cloned generator by the count; KeepOnDeviceStrategy.model_to_device installs it (asserting the global
  generator was untouched meanwhile). First try used a TorchFunctionMode: intercepting every torch call made the
  load 1 s *slower*.
- `bulk_to_device`: 256 MiB chunks: cat on CPU -> one copy -> per-tensor empty + torch._foreach_copy_; 0.33 s.
- Console `boltz predict`: atexit handlers, flush, os._exit (BOLTZ_FAST_EXIT=0 to disable): 6.95 -> 6.55 s.
- Results: all output files byte-identical (l0092 and pdl1, 3 runs each). Harness cold s1g l0092 8.3 -> 7.15 s,
  pdl1 14.1 -> 13.0 s. Remaining cold fixed cost (l0092): imports 1.5 s (Lightning pulls torch._dynamo 0.36 s and
  torchmetrics -> scipy.signal 0.36 s; third-party), input processing 0.5 s, load 0.57, Lightning setup + RNG wait 0.56,
  write 0.19.
- Compiling the fused denoiser layer loop (token attention now a torch.library custom op so dynamo can trace it):
  -0.5 ms/step warm (8.65 -> 8.15 ms l0092) but +0.8 s cold even with a warm inductor cache, +3 s first time. Not used.

## Store epilogues, triangle bias in the LayerNorm kernel (commit 2c86aad)
- A 75k x 128 -> 516 fp32 split GEMM wrote at ~123 GB/s while a plain fill_ of the same output runs at 247 GB/s: the
  per-element scalar stores from the cooperative tensor were the bottleneck. matmul2d's cooperative_tensor::store
  (residual via cooperative_tensor::load) is bit-identical and 1.25 -> 0.99 ms (TERMS=1) / 1.95 -> 1.45 ms (TERMS=3).
- 516 vs 512 columns cost ~25% (a 9th column tile for 4 columns). The triangle bias (4 heads) is now computed in fp32
  from the normalized row inside the LN kernel and written pre-scaled by log2(e) into the attention kernel's key-padded
  layout (also drops the bias-prep kernel). Triangle attention N=274: 5.6 -> 4.5 ms (s32), 4.7 -> 4.0 ms (s1);
  error vs CPU fp32 unchanged (1.0-1.3e-6 rel). Triangle mult TERMS=1 2.4 -> 2.1 ms.
- l0092 seeds 0-19 (configs renamed s32h/s16h/s1h for the new code, same env as the g configs): s32h and s1h 20/20 in
  the fp32 mode, 9 A-mode. s32h Ca RMSD identical to s32g on every seed (2 decimals); s1h within 0.05 A of s1g except
  seed 4 (1.37 vs 1.55 A, both A-mode).
- Tried: MPP tensor-op GEMM for the denoiser's fp16 qkvg projection only: 104 -> 54 us isolated, but per sampling
  step 8.6 -> 8.8 ms (l0092) and 16.6 -> 16.9 ms (pdl1): interleaving custom compute kernels between MPS matmuls costs
  more than the kernel saves. The existing all-tensor-op path (BOLTZ_MPS_TENSOR_GEMM=1) is also slower (9.4 / 17.2 ms).
- Token-transformer accounting (pdl1, fp16, per score call 13 ms): per-layer kernels sum to 8.3 ms in isolation
  (qkvg 85 us, token attention 84, linear h 80, out 32, o 20, 2x resid_ln_mod 18, swiglu 10), AdaLN conditioning GEMMs
  1.6 ms at 29 TF, the rest is dependency stalls between ~200 small kernels.

## Cold and warm timings after 2c86aad (h configs; 65 W charging 94-99%, high power)
Real console command (`bench/tools/cli3.sh`: /usr/bin/time of `boltz predict`, includes fast exit; stock via
`python -c "from boltz.main import cli; cli()"` on snap_stock), n=3, r0 r1 r2:
| config | l0092_gal | pdl1_hbr35dm |
|---|---|---|
| stock | 29.22 29.35 29.41 | 55.78 56.19 56.21 |
| head32 (fp32 default) | 10.94 11.02 11.16 | 28.73 28.69 29.92 |
| s32h (fp32-accurate) | 9.80 8.90 8.91 | 16.76 16.69 16.86 |
| s16h | 7.25 7.24 7.16 | 14.19 14.20 14.19 |
| s1h | 6.93 6.91 6.83 | 12.45 12.25 12.21 |
Harness (bench_predict.py, normal interpreter exit) wall / predict_step: s32h 9.3 / 5.0 and 17.1 / 12.5;
s16h 7.7 / 3.3 and 14.6 / 9.9; s1h 7.1 / 2.8 and 12.7 / 8.1.

Warm server (`bench_server.sh`, all 7 targets in one server), r0 r1 r2:
| target | head32 | s32h | s16h | s1h |
|---|---|---|---|---|
| l0092_gal | 7.72 7.71 7.70 | 5.42 5.49 5.57 | 3.82 3.77 3.83 | 3.34 3.41 3.45 |
| pdl1_hbr35dm | 25.31 25.30 25.39 | 12.84 12.92 12.90 | 10.70 10.46 10.53 | 8.83 8.80 8.90 |
| 1RDV | 4.42 4.40 4.45 | 3.05 3.10 3.10 | 2.04 2.04 2.03 | 1.95 1.95 2.00 |
| 3K8Y | 16.19 16.24 16.25 | 9.35 9.35 9.44 | 7.92 7.90 8.04 | 7.12 7.15 7.28 |
| 2FZI | 27.79 27.79 27.79 | 14.60 14.78 14.96 | 12.27 12.25 12.34 | 10.47 10.56 10.82 |
| 6F7R | 44.04 44.06 43.98 | 22.72 23.35 23.25 | 19.78 19.88 20.07 | 16.91 17.07 17.16 |
| 5M13 | 80.39 80.53 80.51 | 43.69 44.13 44.27 | 39.58 40.21 40.59 | 31.51 32.25 33.46 |
Pitfall (cost two runs): the shell is zsh, so `env $G ...` with G="A=1 B=1" does not word-split; the first
s32h/s16h server runs silently ran without BOLTZ_MPS_SPLIT_GEMM and looked like a warm-server regression
(s32h pdl1 24.4 s). A/B against a 627ff97 worktree showed no regression; rerun with explicit env above.

## fp16 attention inputs in single-product mode (64d16dd) and smaller items (330992b)
- TERMS=1: projection GEMM writes fp16 q/k/v/g (gemm_split_h); attention kernel instance with half inputs and fp32
  simdgroup matrices. N=274 3.93 -> 3.50 ms (fp16 matrices too: 3.45 ms, slightly more error; not default).
  Error vs CPU fp32 5.98e-4 -> 6.06e-4 rel. Default on with TERMS=1 (config s1a), BOLTZ_MPS_ATTN_HALF=0 to disable.
  pdl1 predict_step 8.10 -> 7.91 s. Validation s1a: l0092 seeds 0-19 20/20 fp32 mode (9 A, within 0.05 A of s1h);
  pdl1 0.34/0.45/0.47; crystal max |dCa| 0.0014, |dlig| 0.0007 vs fp32.
- s1a timings: real CLI cold l0092 6.47 6.45 6.50, pdl1 11.85 11.86 11.89; warm (all 7 targets in one server)
  l0092 3.30 3.26 3.31, pdl1 8.49 8.49 8.51, 1RDV 1.94 1.98 2.07, 3K8Y 6.84 6.86 7.31, 2FZI 10.07 10.15 10.42,
  6F7R 16.29 16.35 17.01, 5M13 30.56 31.41 32.46 (65 W charging 95%).
- Store epilogues for gate_in_cm and gemm_swiglu_split: bit-identical, gains only at TERMS=3 small N.
- Split-K token attention prototype (bench/kernels/split/proto_toksk.py): each simdgroup 8 queries x 1/4 of the keys,
  K/V fragments loaded straight from device memory (transposed simdgroup_load for K), no barriers in the key loop,
  one threadgroup combine. Same error as the existing kernel; N=274 fp32 104 -> 73 us, fp16 79 -> 70 us; N=150 ~12%.
  ~0.15 s per pdl1 fold for s32h, ~0.04 s for s1a: not integrated.
- Tensor-op GEMM denoiser path (BOLTZ_MPS_TENSOR_GEMM=1) with linear 32x128 and residual/swiglu 32x64 or 64x64:
  l0092 9.2-9.5 ms/step, pdl1 17.0-17.4 vs 8.6 / 16.8 with MPS matmuls. Stays opt-in.
- Phase breakdown s1a (synced phases): l0092 pairformer 0.82 s, diffusion 2.35 s; pdl1 pairformer 3.73 s,
  diffusion 3.71 s, MSA 0.28 s.

### Barrier-free triangle attention core (negative)
`bench/kernels/split/proto_tri_nb.py`: each simdgroup owns 8 queries and streams all keys with K/V fragments loaded
straight from device memory (no threadgroup staging, no barriers). Slower than the current staged kernel in every
config: N=274 fp16 inputs 2.46 ms (current) vs 3.31 ms (best: 2 or 4 SG × 2 key tiles); fp32 2.59 vs 3.76 ms;
N=101 fp16 0.19 vs 0.22 ms. The device-memory K/V reloads (one per simdgroup) cost more than the barriers saved. Dropped.

### Fused windowed atom attention (64b96b3, bitwise identical, default on MPS)
Atom encoder/decoder attention ran the stock einsum chain (q/k permute-copies, bmm, scale, +bias, +mask, softmax,
bmm, permute, gate): ~145 µs per layer, 6 layers per step. `mps_atom_attention.atom_attention` does it in one kernel
per (window, head) with 8x8 fp32 simdgroup matrices, keeping the reference's elementwise order. Isolated:
145 → 70–86 µs per layer. `bench/kernels/split/proto_atomattn.py` also has SDPA (129 µs) and a scalar online-softmax
variant (106–140 µs) for comparison. Skipping `repeat_interleave(1)` copies (6 call sites) saved another ~0.1 ms per step.
l0092 pipelined (s1a env): encoder 1.48 → 1.29 ms, decoder 1.29 → 1.02 ms per step (≈ −90 ms per fold).
CIF and confidence JSON byte-identical to s1a/s32h for l0092 s0 and pdl1 s0. BOLTZ_MPS_ATOM_ATTN=0 disables it.

### fp16 conditioning consumed in-kernel (80d8980, bitwise identical)
The fp16 token transformer's per-step AdaLN/gate conditioning matmuls (L*6*768 outputs per token) were upcast to fp32,
sigmoided and made contiguous before the layer loop (~14M elements of traffic per step, ~0.5 ms on l0092).
`ln_mod`/`resid_ln_mod` gained fp16 "raw" variants that apply 1/(1+exp(-x)) themselves; that equals
torch.sigmoid(x.float()) on MPS for all 63,490 non-NaN fp16 values (exp2-based variant: 5,008 mismatches).
l0092 score call 8.2 -> 7.4 ms. CIFs byte-identical (s1c vs s1a, s16c vs s16h; l0092 and pdl1 seed 0).

### addmm instead of F.linear with bias (negative, reverted)
On MPS `F.linear(x, w, b)` is 10-17 us slower per call than `torch.addmm(b, x2d, w.t())` for small/medium shapes and
bitwise identical (fp32/fp16/bf16, strided inputs); fp32 addmm is 2x slower above ~32k rows. Routing every biased
nn.Linear plus the fused token-transformer projections through addmm (`bench/kernels/split/proto_mps_linear_addmm.py`)
was byte-identical on l0092/pdl1 but gave no end-to-end gain (harness predict_step l0092 2.56-2.59 s both ways, pdl1
7.31-7.33 both ways, 3 runs each): the bias overhead overlaps with other GPU work when pipelined. Reverted.

### fp32 raw conditioning (4581bf7) and start-up trims (cc68cb5)
- 1/(1+exp(-x)) == torch.sigmoid on MPS for all 2^32 fp32 inputs (exhaustive GPU check), so the fp32 token
  transformer also skips its sigmoid/contiguous passes: l0092 fp32 score call 16.7 -> 16.5 ms, CIFs byte-identical.
- process_inputs (0.54 s on l0092) was almost all imports: mmcif.py's module-level sklearn KDTree import (sklearn
  pulls pandas too) and csv.py's pandas import. Lazy imports: 0.54 -> 0.33 s.
- numba (featurizer import + cached kernel load + typed-dict compile, ~0.25 s) warmed in a daemon thread on MPS:
  only ~0.06 s of overlap (GIL-bound), kept.
- Real CLI cold, s1 config, 65 W charging, n=3: l0092 6.04 6.10 6.15 -> 5.52 5.57 5.62 s; pdl1 11.22 11.21 11.24 ->
  10.60 10.66 10.73 s. Without the warm thread l0092 5.63 5.64 5.63.

### Checkpoint straight to MPS (9886265) and skipped constant fills (ca28526)
- `torch.load(map_location="meta")` unpickles the 2.3 GB checkpoint in 0.07 s and stamps each storage with its file
  offset (`_checkpoint_offset`). The state dict is one contiguous 1.94 GiB span (5102 fp32 tensors, 64-byte aligned).
  A whole-file mmap -> MPS copy takes 0.03-0.07 s.
- First version assigned views into one 2 GiB device buffer: bitwise outputs, but score calls +0.9 ms/step because
  the denoiser cache budgets retained *storages* (128 MiB) and declined every entry. (Also a bug on the way:
  `as_strided` storage_offset is absolute, so all weights first pointed at the buffer start -> NaN.) Final version:
  256 MiB staging chunks from the mmap, one contiguous device storage per tensor, `load_state_dict(assign=True)`,
  `empty_cache()` after.
- Harness s1: l0092 total 5.71 -> 5.11 s, pdl1 11.53 -> 10.54 s; peak RSS 4.6 -> 1.2 GiB; MPS peak unchanged.
  Real CLI cold s1: l0092 5.21 5.22 5.23 s, pdl1 10.25 10.27 10.29 s.
- final_init_/gating_init_/bias_init_* on parameters skipped under skip_trunc_normal_init: load 0.49 -> 0.46 s
  (A/B, 3 runs each).
- Current code vs validated configs: CIF, confidence JSON, pae/pde/plddt npz byte-identical (s1 vs s1a, s16 vs s16h,
  s32 vs s32h; l0092 and pdl1 seed 0). Cold CLI (n=3): s32i l0092 7.56 [7.43-8.25] pdl1 14.73 [14.72-14.92];
  s16i 5.83 [5.80-5.86] / 12.53 [12.37-12.76]. Warm server s1i: l0092 3.13, pdl1 8.07, 1RDV 2.14, 3K8Y 6.49,
  2FZI 10.03, 6F7R 16.08, 5M13 31.18.

### Split-GEMM tiles in single-product mode (40687e5) and contraction store epilogue (de23963)
- sweep_split_tiles.py: with BOLTZ_MPS_SPLIT_TERMS=1 every BM/BN/simdgroup choice is bitwise identical (single fp16
  product per k, same accumulation order per element), so tiles are free to tune there. 32x128 / 4 simdgroups won
  at N=124 and 274: swiglu 1.11 -> 0.76 ms, gate_in_cm 0.61 -> 0.43, gemm_h 0.63 -> 0.46, gate_out 0.41 -> 0.37.
  TERMS=3 keeps 64x64: other tiles flip the last fp32 bit on some elements (would need a validation round).
- tri_contract: cooperative-tensor `store` epilogue instead of scalar stores (bitwise equal); N=274 TERMS=1
  0.52 -> 0.41 ms, TERMS=3 1.01 -> 0.93 ms.
- Harness predict_step s1: l0092 2.55 -> 2.44 s, pdl1 7.33 -> 6.91 s; s32: l0092 4.79, pdl1 11.71 s. CIFs
  byte-identical (s1, s32; l0092, pdl1).
- Tried for the pair-bias projection (LN + Linear(128 -> 16), run per pairformer layer): a butterfly reduce-scatter
  of the 16 per-lane partial dots was 0.62 ms vs 0.35 ms for 16 plain simd_sums (register pressure). Kept simd_sum.

### Fused pair-bias LayerNorm + head projection (6786dd7, non-bitwise, validated as s1j/s32j)
- AttentionPairBias.proj_z = LN(128) + Linear(128 -> 16) on [N, N, 128], once per pairformer layer. One simdgroup per
  pair row (float4 per lane), 16 simd_sum dot products, writes [1, H, A, B]. N=274: 0.66 -> 0.35 ms; error vs fp64
  3.8-4.8e-7 (MPS LN + linear: 1.2-1.4e-6).
- Validation (65 W, 100%): l0092 seeds 0-19, s1j and s32j both 20/20 in the fp32 mode (A = 0,1,2,4,8,11,15,17,18).
  pdl1 s0-2 Ca RMSD 0.34/0.45/0.47 (same as s1h/s32h). Crystal set 5 targets x 3 seeds: Ca and ligand RMSD equal to
  fp32 at 2 decimals on all 15 (6F7R s0 0.21 vs 0.20 for s1, as for s1h).
- Harness predict_step, interleaved A/B (BOLTZ_MPS_LN_PROJ=0/1), n=3: s1 pdl1 6.92 -> 6.82 s, l0092 2.45 -> 2.43;
  s32 pdl1 12.2 -> 12.0 (noisy), l0092 flat.

### Tensor-op triangle attention with cooperative-tensor softmax (tri_attn_ct; s1 config only)
- MPP exposes everything an in-register flash attention needs at single-simdgroup scope: matmul2d destination
  cooperative tensors, `reduce_rows` (max/sum) into row-reduction cooperative tensors, `map_iterator` from a row
  tensor to the matrix elements, `get_left_input_cooperative_tensor(dest)` to feed a (half) destination as the next
  matmul's left operand, and cooperative `load` of a strided device tensor in the destination layout. The earlier
  tensor-op prototype (3.5 ms) round-tripped S/P through threadgroup memory with threadgroup barriers.
- Kernel: one simdgroup per 16 queries of a (b, i, h) row, BK=32 keys per step: S = Q K^T (fp16 operands, fp32 acc),
  tri bias and key mask loaded as cooperative tensors (mask via a stride-0 row tensor, padded with -1e30 past J so the
  loop has no bounds checks), fp32 online softmax, P -> half destination -> left input, O += P V. The per-row rescale
  factor moves between the two ops' row layouts through 64 B of threadgroup memory (simdgroup barrier only).
- Core at N=274 (prototype bench/kernels/split/proto_attn_ct.py): 2.48 ms (fp16 inputs, fp32 simdgroup matrices)
  -> 1.43 (gathered biases) -> 1.34 (bias CT load) -> 0.95 ms (mask CT load, no bounds checks). Same error
  (5.9e-4 rel vs fp32 reference). Ablation at 1.33 ms: rescale 0.06, P V matmul 0.22, the rest Q K^T + softmax.
  Tiles: BQ 16/32 x BK 32 best (0.92-0.95); BK 64 or BQ 64 much worse (register spills).
- Whole TriangleAttention module, N=274, TERMS=1: starting 3.71 -> 2.09 ms, ending 3.67 -> 2.14 ms; error vs CPU
  fp32 unchanged (7-8e-4). Harness predict_step s1: pdl1 6.83 -> 6.00 s, l0092 2.46 -> 2.32 s.
- Same kernel with head dim 48 for the diffusion token attention (fp16 denoiser): 112 -> 28 us per layer call at
  N=274 (measured under load), same error as the existing kernel.
- Validated as s1k (triangle core): l0092 seeds 0-19 20/20 in the fp32 mode; pdl1 s0-2 0.34/0.45/0.47; crystal set
  max |dCa| 0.0007, |dlig| 0.0015 A vs fp32. Committed 1d975fb.
- Token attention (deff97b): prep_token_bias pads the key mask with -1e30 (the simdgroup kernel overrides padded keys,
  so its outputs stay byte-identical: CIFs cmp-equal vs s1k). Harness s1: pdl1 6.00 -> 5.75 s, l0092 2.32 -> 2.27 s.
  s1l and s16l: l0092 20/20, pdl1 unchanged, crystal |dCa| <= 0.0012, |dlig| <= 0.0011 A.
- Cold CLI (n=3, 65 W 100%): s1l l0092 4.92 [4.91-4.97], pdl1 8.64 [8.62-8.77]; s16l 5.74 / 11.88; s32j 7.74 / 15.30
  (s32 drifted ~0.5 s slower than the earlier s32i run under the same nominal power state; harness A/B shows no
  regression). Warm server s1l: l0092 2.82, pdl1 6.56, 1RDV 2.10, 3K8Y 5.84, 2FZI 8.52, 6F7R 12.92, 5M13 22.69 s.
