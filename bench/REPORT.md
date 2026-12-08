# Boltz-2 on Apple M5 Pro (MPS): optimization report

Branch `mps-perf` of boltz-community, baseline commit 2d3f8ac (v2.15.2). Patch: `bench/mps-perf.patch`
(`git diff 2d3f8ace..mps-perf`). Versions: `bench/versions.txt` (macOS 26.7.1, torch 2.15.0,
Python 3.12.16). `BOLTZ2_OPT` unset in every run. Fixed settings in every run: `--accelerator mps --seed <s>`,
recycling 3, 200 sampling steps, 1 diffusion sample, no MSA server. The detailed log is `bench/FINDINGS.md`, and
the accuracy analysis is `bench/TECH_REPORT_ACCURACY.md`.

## Configurations

The default is fp32 and needs no environment variables. Every other mode is opt-in through environment variables.
`G` below stands for `BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_DENOISER_CACHE=on`.

| name | env | precision |
|---|---|---|
| stock | unmodified 2d3f8ac | fp32 |
| head32 | `mps-perf`, no env | fp32 (default path) |
| **s32h** | `G BOLTZ_FUSED_DENOISER=fp32` | **fp32-accurate** (split-fp16 GEMMs, error at or below MPS fp32) |
| **s16h** | `G BOLTZ_FUSED_DENOISER=fp16` | trunk fp32-accurate; denoiser GEMMs fp16 (reduced, labelled) |
| s1h | s16h + `BOLTZ_MPS_SPLIT_TERMS=1`, before 64d16dd | trunk GEMM operands fp16 with fp32 accumulation; LN, softmax, attention accumulation, residual stream fp32 (reduced, labelled) |
| s1a | same env as s1h, after 64d16dd | s1h + fp16 q/k/v/g into the triangle attention core (default with TERMS=1 since 64d16dd; `BOLTZ_MPS_ATTN_HALF=0` reverts to s1h) |
| **s32i / s16i / s1i** | env of s32h / s16h / s1a, current code (ca28526) | same as s32h / s16h / s1a: every change since is byte-identical in the output CIF and confidence files |
| **s32j** | env of s32h, after 6786dd7 | fp32-accurate; fused pair-bias LN + projection kernel (fp32, error 4e-7 vs MPS 1.3e-6; not byte-identical, validated) |
| **s16l / s1l** | env of s16h / s1a, after deff97b | s1l: s1i + fused pair bias + tensor-op triangle attention core + tensor-op token attention; s16l: s16i + fused pair bias + tensor-op token attention (reduced, labelled, validated) |

The "i" names mark the current code. The "h" names mark the code after 2c86aad. The env is identical to the earlier s32g/s16g/s1g
(and, without `BOLTZ_MPS_GPU_SVD`, s32d/s16d/s1d); FINDINGS.md has their history.

## Timings: `boltz predict`, cold (one process per fold)

The real console command, timed with `/usr/bin/time` (`bench/tools/cli3.sh`). n=3, median [min-max], seconds.
Power: 65 W USB-C, charging (94-100%), high power mode. Speed-up is relative to stock. The "i" rows were measured
on 2026-12-07 (65 W, 100%, charged): s32i and s16i at ca28526, s1i at 9886265 (ca28526 saves another ~0.05 s).

| target | config | wall | speed-up |
|---|---|---|---|
| l0092_gal | **stock** | 29.4 [29.2-29.4] | 1.0x |
| | head32 | 11.0 [10.9-11.2] | 2.7x |
| | s32h (fp32-accurate) | 8.9 [8.9-9.8] | 3.3x |
| | s16h | 7.2 [7.2-7.3] | 4.1x |
| | s1h | 6.9 [6.8-6.9] | 4.3x |
| | s1a | 6.5 [6.5-6.5] | 4.5x |
| | **s32i (fp32-accurate)** | 7.6 [7.4-8.3] | 3.9x |
| | **s16i** | 5.8 [5.8-5.9] | 5.0x |
| | **s1i** | 5.2 [5.2-5.2] | 5.6x |
| | **s32j (fp32-accurate)** | 7.7 [7.7-7.8] | 3.8x |
| | **s16l** | 5.7 [5.7-5.8] | 5.2x |
| | **s1l** | **4.9 [4.9-5.0]** | **6.0x** |
| pdl1_hbr35dm | **stock** | 56.2 [55.8-56.2] | 1.0x |
| | head32 | 28.7 [28.7-29.9] | 2.0x |
| | s32h (fp32-accurate) | 16.8 [16.7-16.9] | 3.3x |
| | s16h | 14.2 [14.2-14.2] | 4.0x |
| | s1h | 12.3 [12.2-12.5] | 4.6x |
| | s1a | 11.9 [11.9-11.9] | 4.7x |
| | **s32i (fp32-accurate)** | 14.7 [14.7-14.9] | 3.8x |
| | **s16i** | 12.5 [12.4-12.8] | 4.5x |
| | **s1i** | 10.3 [10.3-10.3] | 5.5x |
| | **s32j (fp32-accurate)** | 15.3 [15.1-15.4] | 3.7x |
| | **s16l** | 11.9 [11.8-12.1] | 4.7x |
| | **s1l** | **8.6 [8.6-8.8]** | **6.5x** |

The j/l rows were measured on 2026-12-07 at deff97b (65 W, 100%, finishing charge), after several hours of
benchmarking; s32j is within noise of s32i here (harness A/B with the same thermal state: pdl1 −0.2 s).

`predict_step` alone (harness, `bench/tools/cold3.sh`): s32h 5.0 / 12.5 s, s16h 3.3 / 9.9 s, s1h 2.8 / 8.1 s
(l0092 / pdl1); stock 8.8 / 35.1 s. Peak MPS driver memory: 4.3 GiB (l0092), 5.5-6.4 GiB (pdl1).

Fixed cold cost outside `predict_step` for l0092 (s1i, harness timeline), ~2.6 s (was ~3.7 s with s1h):
- Python imports: 1.4 s. Lightning imports torch._dynamo (0.36 s) and torchmetrics, which imports scipy.signal
  (0.36 s); these are third-party.
- CLI and predict-time imports: 0.17 s
- input parsing: 0.15 s (was 0.5 s: sklearn and pandas are now imported lazily)
- checkpoint load: 0.45 s (metadata-only unpickle, model construction, weights file -> MPS; was 0.57 s)
- Lightning setup: 0.14 s (was 0.56 s: no weight move left)
- writing outputs: 0.18 s
- interpreter exit: ~0.05 s
Peak RSS is 1.2 GiB (was 4.6 GiB), since the weights never land in CPU memory.

## Timings: warm server (`boltz serve`, then `BOLTZ_SERVER=<sock> boltz predict ...`)

The server keeps the model and kernels resident. Each request parses its inputs in a fresh process, so its results
are bit-identical to a cold run. Wall time per request, median of 3, after one warm-up request; all seven targets were
served by one server per config.

| target | head32 fp32 | s32h | s16h | s1h | s1a | s1i | s1l |
|---|---|---|---|---|---|---|---|
| l0092_gal | 7.7 | 5.5 | 3.8 | 3.4 | 3.3 | 3.1 | **2.8** |
| pdl1_hbr35dm | 25.3 | 12.9 | 10.5 | 8.8 | 8.5 | 8.1 | **6.6** |
| 1RDV | 4.4 | 3.1 | 2.0 | 2.0 | 2.0 | 2.1 | 2.1 |
| 3K8Y | 16.2 | 9.4 | 7.9 | 7.2 | 6.9 | 6.5 | 5.8 |
| 2FZI | 27.8 | 14.8 | 12.3 | 10.6 | 10.2 | 10.0 | 8.5 |
| 6F7R | 44.0 | 23.3 | 19.9 | 17.1 | 16.4 | 16.1 | 12.9 |
| 5M13 | 80.5 | 44.1 | 40.2 | 32.3 | 31.4 | 31.2 | 22.7 |

From stock cold to the warm server: pdl1 8.5x with s1l (56.2 s to 6.6 s) and 4.4x fp32-accurate with s32h
(to 12.9 s); l0092 10.5x with s1l (29.4 s to 2.8 s). s1l warm measured at deff97b, 65 W, 100%.

## Goals

- **Under 20 s per fold:** met for both targets, cold and fp32-accurate (s32i 7.6 s and 14.7 s), and in every
  reduced configuration.
- **A100 reference (~60 s per fold):** beaten by 4.1-7.9x cold fp32-accurate (s32i), by 5.8-11.5x cold with s1i,
  and by 7.4-19x on the warm server. With s1l: 7.0-12.2x cold, 9.1-21x warm.
- **Stretch goal, under 5 s:**
  - Met for l0092, cold and warm, with s1l: 4.9 s cold (real console command), 2.8 s warm. About 2.5 s of the
    cold run is fixed process overhead (1.4 s of it Python/Lightning imports).
  - Not met for pdl1: best is 6.6 s warm, 8.6 s cold (s1l). The floor at s1i was (s1l: triangle attention
    ~2.1 ms instead of ~3.6 ms per call, token attention 28 instead of ~100 µs per layer):
    - pairformer: 256 layers at ~15 ms, ~3.7 s
    - diffusion: 200 score calls, ~3.3 s
    - MSA module, confidence and overhead: ~1 s

## Validation

**Coordinate agreement**
- head32 vs stock: max |d| 2-3e-4 Å, RMSD 2-4e-5 Å, identical confidence.
- s32h vs head32: fp32-equivalent. The crystal set agrees with fp32 to 1e-4 Å. The cold-start changes (6c7d301) are
  byte-identical in every output file.
- The kernels in 2c86aad are bit-identical, except for the triangle bias, which is now computed in fp32 inside the
  LayerNorm kernel. Error vs CPU fp32 is unchanged at 1.0-1.3e-6 relative.

**l0092 behaviour match.** l0092 is bimodal even in fp32. The test is the fraction of seeds 0-19 that land in the
A100-like mode, and whether each seed lands in the same mode as fp32.

| config | seeds in A-mode (of 20) | same mode as fp32 per seed |
|---|---|---|
| stock / head32 | 9 (0, 1, 2, 4, 8, 11, 15, 17, 18) | — |
| s32h | 9 | 20/20 (Cα RMSD equal to s32g on every seed) |
| s16h | 9 | 20/20 (within 0.02 Å of s16g) |
| s1h | 9 | 20/20 (within 0.05 Å of s1g, except seed 4: 1.37 vs 1.55 Å, both A-mode) |
| s1a | 9 | 20/20 (within 0.05 Å of s1h) |
| s32j, s1j (fused pair bias) | 9 | 20/20 |
| s1k (+ tensor-op triangle attention) | 9 | 20/20 |
| s1l, s16l (+ tensor-op token attention) | 9 | 20/20 |
| tri16 (older bf16) | 5 | 16/20 (inconclusive) |
| bf16 | 1 | fail |

**pdl1, seeds 0-2.** head32, s32h, s16h, s1h, s1a, s32j, s1j, s1k, s1l and s16l all give Cα RMSD of 0.34, 0.45 and 0.47 Å (confidence 0.970-0.9705).

**Crystal set (1RDV 3K8Y 2FZI 6F7R 5M13, seeds 0-2; Cα and ligand RMSD to crystal, vs fp32 on the same seed)**
- s32h: max |ΔCα| 1e-4 Å, max |Δligand| < 1e-4 Å.
- s16h: max |ΔCα| 0.0009 Å, max |Δligand| 0.0015 Å.
- s1h: max |ΔCα| 0.0016 Å, max |Δligand| 0.0009 Å.
- s1a: max |ΔCα| 0.0014 Å, max |Δligand| 0.0007 Å.
- s32j: max |ΔCα| and |Δligand| < 1e-4 Å.
- s1j 0.0008 / 0.0012 Å; s1k 0.0007 / 0.0015 Å; s1l 0.0012 / 0.0007 Å; s16l 0.0011 / 0.0011 Å (|ΔCα| / |Δligand|).
- For comparison, fp32 seed-to-seed spread in Cα RMSD is 0.02-0.16 Å.
- 5M13 scores ~24 Å in every configuration, fp32 included. This is an artefact of the scorer's global superposition;
  per-chain values are 0.4-0.5 Å, and TECH_REPORT_ACCURACY.md has the details.

**Tests**
- `pytest -m "not slow"`: 1013 passed, 54 skipped (deff97b) (run from `boltz-community/`; from the parent directory 8
  `test_mmseqs2.py` cases fail with `ModuleNotFoundError: No module named 'tests'`, a path issue).
- `pytest -m mps`: 51 passed.
- `tests/model/layers/test_mps_split_gemm.py`: 29 passed (incl. fused pair bias, tensor-op triangle and token
  attention vs CPU fp32 and vs the simdgroup kernels, inference-mode masks). `tests/model/test_fast_load.py`: 10 passed (RNG replay
  bit-identical, fallback detection, bulk move with tied weights and buffers, file-to-device load equal to a normal
  load with one storage per tensor). `test_mps_atom_attention.py` 3 passed; `test_mps_token_kernels.py` 26 passed
  (raw-conditioning row kernels bitwise equal).

## Changes, with rationale

Listed in commit order; the per-commit detail is in `git log 2d3f8ace..mps-perf`.

**Start-up, teardown and serving**
1. 32d6913 — start-up and teardown. Lazy imports, skipping the redundant truncated-normal init before loading, and no
   `.cpu()` round-trip at teardown. Cold fixed overhead went from ~20 s to ~5.5 s.
2. fadf216 — keep the model on the MPS device at teardown.
3. 205c208, a64f5cf, 5c32dc1 — `boltz serve`: a warm process with a model cache, a fresh input-parsing process per
   request (RDKit's RNG is process-global), and per-residue-type memoization of reference atoms.

**Precision switches**
4. c65ae34, 84cb870 — opt-in precision switches and an experimental compile path.
5. e791ecf — `BOLTZ_MPS_TRIANGLE_PRECISION=fp16` (tri16).

**fp32 kernels and caches**
6. 5385100 — fused Metal triangle-attention kernel (fp32, default on).
7. f992166 — outer product mean reassociated for shallow MSAs.
8. d4a5c07 — Metal kernels for the fused token transformer.
9. 10ee45f — denoiser cache on MPS. Bit-identical.

**Split-fp16 kernels**
10. ac7c460 — split-fp16 tensor-op kernels, `BOLTZ_MPS_SPLIT_GEMM=1`:
    - fp32 = hi + lo in fp16; GEMMs accumulate hi·hi + hi·lo + lo·hi in fp32 using Metal 4 `matmul2d`.
    - Error vs fp64 is ≤ MPS fp32 matmul.
    - Fused LN producers, SwiGLU and gating epilogues, channel-major triangle contraction, and an attention kernel
      that writes gated split output.
11. 682ad81 — pair-stack residual updates fused into the output epilogues. Bit-identical, −1.4 s on pdl1.
12. 2272f91 — `BOLTZ_MPS_SPLIT_TERMS=1`: hi·hi only (fp16 operands, fp32 accumulation). Labelled reduced precision.
13. 9bb047a — simdgroup-per-row LayerNorm, and lo halves skipped in single-product mode.
14. 805fe2b, reverted in de7dbb1 — fused atom-transformer path. Faster in isolation, no gain with the denoiser cache.

**Sampler, cold start, epilogues (this round)**
15. 627ff97 — no host syncs per diffusion step:
    - The noise schedule is read once.
    - Alignment warnings are deferred.
    - `BOLTZ_MPS_GPU_SVD=1` adds a Metal one-sided Jacobi 3x3 SVD; `torch.linalg.svd` fell back to the CPU and
      blocked on the whole queue.
    - Effect: l0092 11.9 to 8.6 ms per step.
16. 6c7d301 — cold start. Byte-identical outputs; −1.2 s cold, plus 0.4 s from the fast exit.
    - Default `nn.Linear` init drew 5.1e8 numbers from the CPU RNG only to be overwritten. Featurization continues
      from that RNG stream, so the draws are counted, skipped, and replayed on a cloned generator in a background
      thread, landing bit-identically before data loading.
    - Weights move to MPS in 256 MiB chunks instead of 5,102 single copies (0.88 to 0.33 s).
    - `boltz predict` leaves through `os._exit` after the atexit handlers (`BOLTZ_FAST_EXIT=0` restores normal exit).
17. 2c86aad — tensor-op store epilogues and the triangle bias moved into the LayerNorm kernel:
    - GEMM epilogues write through `matmul2d`'s cooperative-tensor store instead of scalar stores. Bit-identical.
    - The 4-head triangle bias is computed in the LayerNorm kernel, so the q/k/v/g GEMM is 512 wide rather than 516.
    - Triangle attention at N=274: 5.6 to 4.5 ms (fp32-accurate), 4.7 to 4.0 ms (TERMS=1).
    - Triangle multiplication at TERMS=1: 2.4 to 2.1 ms.

18. 64d16dd — single-product mode only: the projection GEMM writes fp16 q/k/v/g and the attention core reads half
    inputs (fp32 simdgroup matrices, softmax and accumulation). Error 5.98e-4 to 6.06e-4 relative (the fp16 GEMM
    operands dominate). Triangle attention 3.93 to 3.50 ms; pdl1 predict 8.10 to 7.91 s.
19. 330992b — store epilogues for the triangle-mult input gate and the transition SwiGLU GEMM. Bit-identical.

**Bit-identical speed-ups and start-up work (this round)**
20. 0b42ef1 — the init-draw replay starts right after seeding, from a recorded draw count.
21. 64b96b3 — fused fp32 windowed atom attention (one Metal kernel per window and head with 8x8 simdgroup matrices,
    the reference's elementwise order), and no `repeat_interleave(1)` copies. Default on (`BOLTZ_MPS_ATOM_ATTN=0`).
22. 80d8980, 4581bf7 — the token transformer's per-step AdaLN/gate conditioning stays as the raw matmul output; the
    row kernels apply `1/(1+exp(-x))`, which equals `torch.sigmoid` on MPS for every fp16 value and all 2^32 fp32
    values (checked exhaustively). l0092 score call 8.2 to 7.4 ms (fp16), 16.7 to 16.5 ms (fp32).
23. cc68cb5 — sklearn and pandas imported where used (0.35 s); numba warmed on a background thread.
24. 9886265 — checkpoint weights go from the file straight to MPS: metadata-only unpickle (`map_location="meta"`
    records file offsets), mmap, 256 MiB chunks, one contiguous storage per tensor, `load_state_dict(assign=True)`.
    −0.45-0.6 s cold, peak RSS 4.6 to 1.2 GiB. `BOLTZ_MPS_DIRECT_LOAD=0` disables it.
25. ca28526 — constant parameter fills skipped while building a model that a strict load overwrites.
26. 40687e5, de23963 — split GEMMs and the triangle contraction use 32x128 tiles in single-product mode (bitwise
    identical there; 10-30% per kernel) and a cooperative-tensor store epilogue for the contraction.
27. 6786dd7 — the pair bias of every pairformer attention (LayerNorm + Linear(128 -> 16) over N^2 rows) is one fp32
    kernel: 0.66 to 0.35 ms at N=274, error vs fp64 4e-7 (MPS 1.3e-6). Not byte-identical; validated (s32j, s1j).
28. 1d975fb — triangle attention core on tensor ops with the online softmax kept in cooperative tensors (MPP
    `reduce_rows`, destination -> left-input conversion, cooperative bias/mask loads). Single-product mode only (fp16
    attention inputs): core 2.48 to 0.95 ms, module 3.7 to 2.1 ms at N=274, same error. Validated (s1k).
29. deff97b — the same kernel with head dim 48 for the fp16 denoiser's token attention: 112 to 28 µs per layer.
    Validated (s1l, s16l).

**Tried and dropped (details in FINDINGS.md)**
- torch.compile of the denoiser layer loop: −0.5 ms per step warm, but +0.8 s cold.
- A tensor-op GEMM for the denoiser qkvg projection: 2x faster in isolation, slower in the chain, because interleaving
  custom kernels with MPS matmuls costs more than it saves.
- A tensor-op triangle-attention core with S/P through threadgroup memory: 3.5 ms vs 2.8 ms (superseded by item 28,
  which keeps them in cooperative tensors).
- Half-precision simdgroup matrices in the attention core.
- The fused atom transformer.
- Split-K token attention (no barriers, device-direct K/V): fp32 104 to 73 µs, fp16 79 to 70 µs per layer; ~0.15 s per pdl1 fold for s32h, not integrated.
- Tensor-op GEMM tile sweeps for the fp16 denoiser path: none beat MPS matmuls per step.
- A barrier-free triangle-attention core (device-direct K/V per simdgroup): 3.3 ms vs 2.5 ms.
- `addmm` for biased linears: 10-17 µs faster per call in isolation and bitwise equal, no end-to-end gain.

## Ranked remaining bottlenecks (pdl1, s1i)

Pairformer layer at N=274 (s1i, isolated): triangle attention 3.6 + 3.6 ms, triangle multiplication 2.3 + 2.1 ms,
z transition 1.9 ms, single attention with pair bias 1.2 ms; 15.0 ms per layer, 256 layers per fold.

1. **Triangle attention: 2 × 3.5 ms per layer, ~1.8 s.**
   - The SIMD core takes ~2.4 ms of each call.
   - A faster core needs the online softmax to stay in registers on tensor-op cooperative tensors.
2. **Diffusion token transformer: ~13 ms per score call, ~2.6 s.**
   - Per-layer kernels sum to 8.3 ms in isolation: qkvg 85 µs, token attention 84 µs, SwiGLU projection 80 µs, and so on.
   - The AdaLN conditioning GEMMs take 1.6 ms at 29 TF. They depend on sigma, so they are recomputed every step.
   - The rest, ~3 ms, is dependency stalls between ~200 small kernels.
3. **Triangle multiplication: 2 × 2.1 ms per layer, ~1.1 s.** Bandwidth- and tensor-op-bound.
4. **Transition: ~2.2 ms per layer, ~0.55 s.**
5. **Atom encoder and decoder** (l0092 synced: 1.6 + 1.6 ms per score call), mostly small launch-bound ops.
6. **Cold-only fixed cost: ~2.6 s (l0092).** Python and Lightning imports take 1.4 s of it. The warm server removes
   all of it.

## Reproduction

```bash
cd <repo root>
# env: see prompts/boltz2_mps_optimize.md (micromamba env ./env, pip install -e ./boltz-community[test])
git -C boltz-community checkout mps-perf
# NOTE: run from bash (or write env pairs out); zsh does not word-split "$G"
G="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_DENOISER_CACHE=on"
# cold, real console command, 3x per target (bench/results/cli/<tag>/)
bash -c "bench/tools/cli3.sh stock; bench/tools/cli3.sh head32; \
  bench/tools/cli3.sh s32i $G BOLTZ_FUSED_DENOISER=fp32; bench/tools/cli3.sh s16i $G BOLTZ_FUSED_DENOISER=fp16; \
  bench/tools/cli3.sh s1i $G BOLTZ_MPS_SPLIT_TERMS=1 BOLTZ_FUSED_DENOISER=fp16"
# cold with phase timeline (harness)
bash -c "bench/tools/cold3.sh s1h $G BOLTZ_MPS_SPLIT_TERMS=1 BOLTZ_FUSED_DENOISER=fp16"
# warm server, all targets
TARGETS="l0092_gal pdl1_hbr35dm 1RDV 3K8Y 2FZI 6F7R 5M13" bash -c \
  "bench/tools/bench_server.sh srv_s1a $G BOLTZ_MPS_SPLIT_TERMS=1 BOLTZ_FUSED_DENOISER=fp16"
# validation
TARGETS=l0092_gal SEEDS="$(seq -s ' ' 0 19)" bash bench/tools/bench_seeds.sh "s32h s16h s1a"
TARGETS=pdl1_hbr35dm SEEDS="0 1 2" bash bench/tools/bench_seeds.sh "s32h s16h s1h"
bash bench/tools/acc_sweep.sh "s32h s16h s1h" "1RDV 3K8Y 2FZI 6F7R 5M13" "0 1 2"
# tests
(cd boltz-community && ../env/bin/python -m pytest -q -m "not slow" && ../env/bin/python -m pytest -q -m mps)
```
