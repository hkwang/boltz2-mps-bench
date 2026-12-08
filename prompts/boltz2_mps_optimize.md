# Task: Make Boltz-2 inference on Apple Silicon (MPS) run under 20 s per fold — work continuously until done

You are an autonomous performance engineer. Work without stopping to ask questions unless a
decision genuinely belongs to the user (for example, changing the scientific settings below). Keep iterating:
measure, profile, change one thing, re-measure, validate. Repeat until you meet the goal or can
show with evidence what blocks it.

## Working style (from the user)

- You may delegate to **at most 1 subagent at a time**. Give it a self-contained, narrowly scoped brief
  (ideally work that doesn't need the GPU for timing, or tell it explicitly when it may use the GPU), and
  never run timing benchmarks while it is using the GPU.
- Time is not a constraint: **go extremely deep**. Out-of-distribution ideas are welcome if they might
  reach the goal: custom Metal kernels (`torch.mps.compile_shader`), MPSGraph, `torch.compile`/Inductor on
  MPS, fused/rewritten layers, algorithmic restructuring (e.g. caching timestep-invariant work across
  the 200 diffusion steps), reduced precision where validated, start-up/IO elimination, and so on. Prototype, measure,
  keep what works, and record what didn't, with numbers.

## Goal

Optimize `boltz predict` from boltz-community
(https://github.com/Novel-Therapeutics/boltz-community) on a MacBook Pro with an Apple M5 Pro
(18 CPU cores = 6 performance + 12 efficiency, 24 GB unified memory, macOS 26) until each benchmark target
folds in **under 20 s wall-clock** (updated goal, 2026-12-06). The user's reference is ~60 s per fold for the
same targets on an NVIDIA A100 (no MSAs, no cuEquivariance kernels); the stock MPS baseline measured
61.5 s wall (66.8 s with phase-profiling syncs) for `pdl1_hbr35dm`, so the goal is ~3× faster than both.

**Stretch goal (user, 2026-12-06): keep going to under 5 s per fold if possible.** That likely needs both
per-fold compute ≲4 s (trunk + diffusion + confidence) and near-zero fixed overhead (e.g. a persistent
warm process that keeps the model and compiled graphs resident, or equivalent). Report honestly which
parts reach it and what the remaining floor is.

Do not stop at the first improvement. After each verified win, re-profile, find the next
bottleneck, and keep going until the goal is met. If you stall, finish with evidence that identifies
the remaining bottleneck and what it would take to remove it.

## Hard constraints (keep fixed between baseline and every comparison)

- Entry point: the normal `boltz predict` CLI (or `boltz.main.cli` called in-process with the same args).
- Settings: `--accelerator mps --seed 0`, default `--recycling_steps 3 --sampling_steps 200
  --diffusion_samples 1`, default step scale. No MSA server. Do not reduce the work done to get speed.
- Precision: fp32 is the baseline (the CLI forces fp32 on MPS). Reduced precision (bf16/fp16 matmuls
  or autocast, as the A100 path already uses bf16-mixed for the trunk) is **allowed** as a labelled
  configuration, but only if it passes the accuracy check on the PDB set below (RMSD to the crystal structure
  not meaningfully worse than fp32 on the same seeds). Always report fp32-path and reduced-precision results
  separately. Measured on this machine: fp32 matmul ≈3.5–7.4 TFLOPS, fp16/bf16 ≈17–26 TFLOPS.
- Inputs: the YAMLs below, unchanged (verify their SHA-256 checksums).
- Environment variable `BOLTZ2_OPT` must stay **unset**. The repo installs `boltz2_opt_autoload.pth`, a
  `.pth` hook that imports a CUDA-oriented optimization kit (`boltz2_opt`) at interpreter start-up when
  that variable is set. The baseline must be the stock path.

## Environment (already set up; recreate if missing)

```bash
cd <repo root>
# repo:    ./boltz-community  (baseline commit 2d3f8aceca34ffdb5d340a01a3239d46f2cc3f10, v2.15.2)
# python:  ./env  (micromamba, Python 3.12, torch 2.15.0, editable install with [test] extras)
micromamba create -y -p ./env python=3.12 pip -c conda-forge
./env/bin/pip install -e "./boltz-community[test]"
# weights + CCD: ~/.boltz (boltz2_conf.ckpt, boltz2_aff.ckpt, mols/)
./env/bin/python -c "from pathlib import Path; from boltz.main import download_boltz2; download_boltz2(Path.home()/'.boltz')"
```

Versions are recorded in `bench/versions.txt`. Regenerate it if anything changes.

## Benchmark inputs (`bench/inputs/`, checksums in `SHA256SUMS`)

Source structures are in `./folds/`. They are **Boltz-2 predictions**, not crystal structures (the B-factor column
holds pLDDT), so use them only for sequences and ligand identity, not as ground truth.

1. `pdl1_hbr35dm.yaml` (from `folds/nise_r8_10_boltz2.pdb`)
   - A: designed protein, 142 aa, `msa: empty`
   - B: PD-L1 IgV domain, 115 aa, `msa: empty`
   - C: ligand HBR-3,5DM `Cc1cc(/C=C2\SC(=S)NC2=O)cc(C)c1O` (Z isomer; verified against the PDB's 17 heavy atoms)
2. `l0092_gal.yaml` (from `folds/l0092_boltz2.pdb`)
   - A: protein, 123 aa, `msa: empty`
   - B: ligand β-D-galactose `OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@H]1O` (stereo from coordinates)
   - The PDB's 73 waters (chain W) are intentionally excluded.

Ignore `folds/021_NISE_...` (the MDM2 complex); the user excluded it.

### Accuracy set: experimental PDB structures, with MSAs (for validating reduced precision and any non-exact change)

Score by RMSD to the crystal structure (Cα RMSD after superposition over modeled residues; ligand RMSD
after pocket superposition where there is a ligand; also lDDT). Compare fp32 vs reduced precision on identical seeds
(use several seeds, e.g. 0–2, to measure seed noise). Sequences are public PDB entries, so generating
MSAs via `--use_msa_server` is OK. Generate them once, cache the CSV/A3M files under `bench/msas/`, and
point the YAMLs at the cached files so that timed runs never hit the network.

- `folds/1RDV.pdb`: rubredoxin (D. vulgaris Miyazaki F), 52 aa + Fe ion (CCD `FE`), 2.0 Å.
- `folds/6F7R.pdb`: AKR1B1 aldose reductase, 316 aa + NADP+ (0.92 Å). User-supplied NADP+ SMILES:
  `O=C(N)c1ccc[n+](c1)[C@H]2[C@H](O)[C@H](O)[C@H](O2)COP([O-])(=O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c4ncnc5N)[C@@H]([C@@H]3O)OP(=O)(O)O`
  (ignore citrate, waters).
- `folds/5M13.cif`: MBP (373 aa entity) + synthetic nanobody (126 aa), 1.37 Å (ignore EDO, waters).

Use the full entity (SEQRES) sequences as input and compute RMSD over residues that are modeled in the crystal.

## Measurement

Use `bench/tools/bench_predict.py`:

```bash
# clean timing (no per-phase syncs)
./env/bin/python bench/tools/bench_predict.py bench/results/<tag>_<target>_r<N>.json -- \
  bench/inputs/<target>.yaml --accelerator mps --out_dir bench/results/<tag>_<target>_r<N> --seed 0 --override
# phase breakdown (syncs MPS at module boundaries; slightly inflates totals)
BENCH_PHASES=1 ./env/bin/python bench/tools/bench_predict.py ...
```

It records the CLI wall time, checkpoint load time, `predict_step` time, per-module times
(input embedder, MSA module, pairformer, diffusion conditioning, diffusion sampling and score-model calls,
confidence), peak MPS driver/current memory, and peak RSS. Also run under `/usr/bin/time -l` for the OS
"peak memory footprint".

Rules:
- At least 3 runs per target per configuration; report median and range. Note whether the first run
  was cold (the OS file cache affects checkpoint load time).
- Power (user, 2026-12-06): there is no adapter-wattage requirement. The battery must **never drop below 5%**: keep
  `bench/tools/battery_guard.sh` running (it SIGSTOPs GPU jobs at 8% and resumes them at 15%). Record the power
  state (`pmset -g ac` wattage, battery %, charging or draining, power mode) with every timing, and compare
  configurations only when they ran under the same power state. A 15 W USB-C supply cannot sustain the GPU, so
  long runs drain the battery and may throttle; label such timings.
- Run benchmarks one at a time. Never run tests or other GPU jobs while timing. Keep the laptop on AC power
  and note thermal state.
- Report "wall" (what the user experiences) and "predict_step" (model compute) separately. The A100
  comparison is wall-clock per fold, so start-up and checkpoint loading count. If you amortize them
  (for example, several inputs per process), report both per-fold and amortized numbers honestly.

## Workflow (loop)

1. Baseline: 3× clean runs per target on the unmodified commit, plus 1 phase-profiled run. Save the
   output directories; these are the reference predictions.
2. Profile: find the single largest GPU-time or memory cost. Use `BENCH_PHASES=1`, then go deeper with
   `torch.profiler` (MPS activities and/or `torch.mps.profiler` with Instruments signposts) inside the
   top phase. Look for host↔device syncs (`.item()`, `.cpu()`), fp32 einsum attention where a fused
   `F.scaled_dot_product_attention` would do, repeated work across the 200 diffusion steps, unneeded
   chunking, CPU-side featurization, data-loader workers, and checkpoint-load overhead.
3. Change: implement the **smallest** change that addresses that bottleneck. Keep MPS-specific changes
   gated so CUDA/CPU behaviour is unchanged.
4. Benchmark: same commands, 3× per target.
5. Validate against the baseline predictions:
   - Same seed → compare CIF coordinates: per-atom RMSD after superposition and max abs deviation;
     Cα lDDT vs baseline. fp32-equivalent changes should be ~1e-4 Å or below. If a numerically
     non-identical change (different kernel order) is used, show that the deviation is at the scale of
     seed-to-seed noise or below: run baseline seeds 0–2 to measure that noise.
   - Confidence JSON: pLDDT, pTM, ipTM, ligand ipTM within small tolerance; ranking unchanged.
   - Structure checks / ligand stereochemistry still pass.
6. Test: run the relevant tests, e.g. `./env/bin/python -m pytest boltz-community/tests -x -q -m "not slow"`,
   plus `-m mps`, plus tests covering any file you touched. Fix regressions.
7. If the change fails validation, tests, or doesn't speed things up, revert it, record why, and try the next
   candidate. Otherwise commit it on a branch (`mps-perf`) and go back to step 2.
8. Stop only when every timing target is under 20 s wall per fold with validation passing, or when you have
   evidence (profile and numbers) naming the remaining bottleneck and why it can't be removed within the
   constraints.

## Deliverables

- The patch (`git diff 2d3f8ace..mps-perf` saved to `bench/mps-perf.patch`) with a short rationale per change.
- Exact reproduction commands: environment set-up, baseline, patched run, validation script, tests.
- A table per target: wall time, predict_step, checkpoint load, peak MPS memory, peak RSS, before and after
  (median [min–max], n runs), plus the speed-up.
- Validation results (RMSD/lDDT and confidence deltas) and test results, including any failures shown verbatim.
- A ranked list of the next bottlenecks with measured cost.

Report outcomes faithfully: if something failed, was skipped, or is unverified, say so.
