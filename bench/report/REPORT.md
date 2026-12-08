# Faster Boltz-2 on an Apple M5 Pro GPU at full (fp32) precision

*Technical report on branch `mps-perf` of boltz-community, compared with stock Boltz-2 v2.15.2 (commit `2d3f8ac`). December 2026.*

## Summary

This report describes a set of changes that make Boltz-2 structure prediction run several times faster on the GPU of an Apple M5 Pro laptop without lowering its numerical precision. The main text is restricted to builds that keep every calculation at the accuracy of standard 32-bit floating point (fp32). Faster modes that deliberately lower the precision of some steps are covered separately in the Supplement.

| | Stock Boltz-2 | This branch, fp32 precision (s32j) | Speed-up |
|---|---|---|---|
| pdl1_hbr35dm (PD-L1, 257 residues + ligand), cold run | 56.3 s (56.1–56.3) | 14.7 s (14.6–15.1) | 3.8× |
| l0092_gal (123 residues + galactose), cold run | 29.7 s (29.5–30.6) | 7.6 s (7.5–7.7) | 3.9× |

Each time is the median of three runs, with the fastest and slowest run in parentheses. Stock and s32j were timed back to back in one session on 7 December 2026. The A100 data-center GPU used as a reference takes about 60 s on pdl1, so the laptop now finishes that target roughly 4 times sooner.

The branch also adds a server mode (`boltz serve`) that keeps the model loaded between predictions, so start-up is paid once. In the same session, a warm s32j request took 12.35 s on pdl1 and 5.14 s on l0092, against the 56.33 s and 29.68 s of a cold stock run. That is 4.6 and 5.8 times faster (Section 2.1).

The predicted structures barely change. We compared every structure with the one stock Boltz-2 produces from the same random seed. On l0092 the typical difference in Cα position is 6e-5 Å, and the largest on any of 20 seeds is 0.002 Å. On pdl1 the difference never exceeds 7e-5 Å, and on a set of five complexes with known crystal structures it stays at or below 1e-4 Å. Every l0092 seed folded into the same overall shape as it did in stock. For comparison, running stock a second time with the same seed reproduces its output bit for bit, and a chemical bond is about 1.5 Å long.

## 1. Background

### 1.1 What Boltz-2 computes

Boltz-2 predicts the three-dimensional structure of a biomolecular complex from its chemical description. The input is one or more protein sequences, plus any small molecules written as SMILES strings. The output is a coordinate for every atom, together with the model's confidence in it.

A prediction runs in four stages. First, the CPU parses the input into tokens, one per amino acid and one per heavy atom of each small molecule; our two benchmark targets have about 130 and 274 tokens. Second, a stack of Pairformer layers on the GPU (the "trunk") refines a pair representation, which is an N × N grid holding 128 numbers for every pair of tokens. This is where the model works out which parts of the molecule are in contact. The two most expensive operations in each layer, triangle multiplication and triangle attention, update each pair of tokens by consulting every third token, so their cost grows with the cube of the token count. The trunk runs four times in succession, an initial pass followed by three "recycling" passes that refine its own output. Third, a diffusion module turns that representation into coordinates. It starts from random atom positions and removes noise over 200 steps, running a transformer over tokens and atoms at each step. The random starting positions are set by a seed, so different seeds can give different structures while the same seed should always give the same one. Finally, the CPU writes the structures and confidence scores to disk.

### 1.2 How it runs on an Apple GPU

On a Mac, PyTorch runs Boltz-2 on the GPU through its MPS backend. Each PyTorch operation, whether a matrix multiplication, a softmax or a simple addition, is sent to the GPU as a separate small program called a kernel. Stock Boltz-2 launches many thousands of kernels per prediction, and each one reads its inputs from memory and writes its result back. A large share of the run time therefore goes to overhead rather than arithmetic: launching kernels, streaming the large pair grid through memory again and again, and pauses in which the CPU waits for the GPU to finish.

Most of the speed-up described here comes from replacing groups of PyTorch operations with custom kernels written in Metal, Apple's GPU programming language. A custom kernel can perform several steps in one pass and keep intermediate values on the chip, a technique known as fusion. The M5 GPU also has dedicated matrix units, which Metal 4 exposes as "tensor operations". They multiply matrices much faster than the GPU's general-purpose cores, but only for 16-bit (fp16) numbers.

### 1.3 Numerical precision

Standard 32-bit floating point (fp32) carries about seven significant decimal digits, and 16-bit floating point (fp16) about three. Stock Boltz-2 computes in fp32. In this report a build has "fp32 precision" when every kernel it runs has a numerical error at or below that of PyTorch's own fp32 code on the same GPU.

Two techniques let the fp32 builds use the fp16 matrix units without losing accuracy. The first is split-fp16 arithmetic. Each fp32 number x is stored as the sum of two fp16 numbers, a high part and a low part. The product of two numbers is then assembled from three fp16 products (high × high, high × low and low × high), and their sum is kept in fp32. The measured error, 3.1e-7 relative, matches PyTorch's fp32 matrix multiplication, and three passes through the matrix units still take less time than one pass through the general cores. The second technique is to write exact fp32 kernels for the operations where precision matters most, such as softmax, normalisation and attention scores.

None of this makes the output bit-identical to stock. Floating-point addition is not exactly associative, so adding the same numbers in a different order gives a slightly different result. The resulting differences in atom positions are of order 1e-5 Å, and Section 3 measures them.

### 1.4 How speed was measured

We timed cold runs: one complete `boltz predict` command in a fresh process, from starting Python and loading the model weights through to writing the output files. This is the time a user waits for a single prediction. Every run used the same settings: a fixed seed matched across builds, three recycling passes, 200 sampling steps, one diffusion sample, no MSA server, and `BOLTZ2_OPT` unset. The laptop was in high-power mode on a charger with the battery charging, and its power state was logged with every run. Most runs used a 65 W charger. The stock and final s32j times in the Summary, Figure 1 and Section 2.1 come from a later session on a 94 W charger without an external fan, in which the two builds were timed back to back. Each configuration was run three times, and we report the median together with the fastest and slowest run.

### 1.5 How accuracy and precision were measured

Accuracy is measured as the Cα RMSD to stock on the same seed. For each predicted structure we take the α-carbon (Cα) atom of every residue, superpose those atoms optimally onto stock's prediction for the same seed using the Kabsch algorithm, and compute the root-mean-square distance between them. Because both runs start from the same random noise, a difference can only come from the code change. A value of 0 Å means the two structures are identical. To check precision, we reran stock with the same seed. If stock did not reproduce itself exactly, small differences could not be attributed to the code.

### 1.6 Build names

| Name | Meaning |
|---|---|
| stock | unmodified Boltz-2 v2.15.2 |
| head32 | branch code with default settings (plain fp32 plus the fp32 Metal kernels) |
| s32d, s32g, s32h, s32j, s32m | branch code with split-fp16 matrix multiplication and the fused fp32 denoiser (`BOLTZ_MPS_SPLIT_GEMM=1`); the letter marks the code version: d = `682ad81`, g = `627ff97`, h = `2c86aad`, i = `ca28526`, j = `6786dd7`, m = uncommitted |

## 2. Speed at fp32 precision

![Figure 1](fig/fig1_waterfall_fp32.png)

Figure 1 traces the fp32 build from stock to its current state. Each bar is the time one step removed from a cold run. The error bar at the end of each bar spans the fastest and slowest of the three cold runs behind that time. Most spreads are 0.1 to 0.4 s, which is why the bars look like short ticks at this scale. The table below gives the same uncertainty as a range for each step's change. Steps 2 and 3 were timed without recording the spread, so they have no error bars. The stock bar and the final s32j total come from the same session, so their ratio is the speed-up in the Summary. Steps 1 to 6 were timed in earlier sessions. The final bar is split at the warm-request time from the same session (§2.1). The dark green part is what a request to an already-running `boltz serve` takes: 12.35 s for pdl1 and 5.14 s for l0092. The light green part is the rest of the cold run, about 2.4 s on both targets, which is process start-up and model loading. Because that cost is the same for both targets, it makes up a third of the cold time on the small l0092 target but only a sixth on pdl1.

| Step | Commits | What changed | Why it is faster | pdl1 | l0092 |
|---|---|---|---|---|---|
| 1 | `32d6913`…`10ee45f` | Custom Metal kernels for triangle attention and for the diffusion transformer; the denoiser reuses work that does not change between steps; start-up skips work that is immediately overwritten | Triangle attention no longer stores an N³-sized table of scores, the 24-layer diffusion transformer runs as a few large kernels instead of hundreds of small ones, and start-up is about 14 s shorter | −25.7 s | −16.9 s |
| 2 | `ac7c460` | Matrix multiplication moved to the matrix units using split-fp16 arithmetic, with normalisation and gating folded into the same kernels | The matrix units are much faster than the general cores; one pair-stack operation dropped from 11.5 to 3.9 ms per call | −7.2 s | −0.8 s |
| 3 | `d4a5c07`, `10ee45f` | Fused fp32 diffusion-transformer kernels and denoiser cache switched on in this build | Fewer kernel launches across the 200 steps | −1.7 s | ±0.0 s |
| 4 | `682ad81`, `627ff97` | Residual additions done inside the matrix-multiply kernels; the diffusion loop no longer waits on the CPU, because the noise schedule is read once and a small 3 × 3 rotation fit runs on the GPU | One fewer pass over the pair grid per layer, and the GPU no longer sits idle | −2.3 s | −1.3 s |
| 5 | `6c7d301`, `2c86aad` | Random-number draws that the checkpoint overwrites are skipped and replayed in the background; weights are copied to the GPU in large chunks; the process exits quickly; matrix results are written with vector stores | About 1.6 s less fixed cost and faster writes | −2.6 s [−2.7, −2.5] | −1.8 s [−1.9, −0.9] |
| 6 | `0b42ef1`…`ca28526` | Atom-level attention fused into one kernel; rarely used Python libraries loaded only on demand; weights read straight from the file to the GPU | Fewer launches, shorter start-up, peak memory down from 4.6 to 1.2 GB | −2.0 s [−2.1, −1.8] | −1.4 s [−2.4, −0.7] |
| 7 | `6786dd7` | One kernel computes the pair-bias term (normalisation followed by projection) | One pass over the data instead of three | +0.01 s* | 0.00 s* |

\*An earlier timing of s32j, made several hours after s32i, made step 7 look like a slowdown of 0.57 s on pdl1. That gap came from the machine running slower later in the day, not from the kernel. Re-timed alongside stock, s32j takes 14.74 s on pdl1 and 7.56 s on l0092, the same as s32i's 14.73 s and 7.56 s. When s32i and s32j were run alternately in one session, their medians differed by +0.01 s on pdl1 and −0.22 s on l0092, both well inside the half-second spread of single cold runs. A finer test, which switched the kernel on and off and timed only the GPU work (Figure S2), gave a median of −0.18 s on pdl1 with all three pairs faster, and +0.005 s on l0092. The kernel therefore does not cost time. One further change, not yet committed, runs the matrix products inside triangle attention on the matrix units at exact fp32 (build s32m). In the same alternating runs it saved 0.26 s on pdl1. It has not been cold-timed yet.

### 2.1 Warm requests compared with a cold stock run

A cold run pays for starting Python, importing libraries and loading the 2.3 GB of model weights before any prediction begins. Someone predicting many structures can avoid that with `boltz serve`, which this branch adds. The server loads the model once and then answers requests from the ordinary `boltz predict` command. The time we report for a warm request is the wall clock of that client command, so it still includes reading the input, building features, the GPU work and writing the output files. The first request to a new server pays some one-time setup (8.91 s against 5.14 s on l0092), so we discard it. Stock Boltz-2 has no server mode, so the fair comparison is a warm s32j request against what a stock user actually waits for, which is a cold run.

All three rows below come from one session on 7 December 2026, run back to back: the s32j server first, then s32j cold, then stock cold. The laptop was on a 94 W charger at 99% battery in high-power mode, with no external fan. Both builds ran under the same conditions, so the ratios are a fair comparison.

| | pdl1 | l0092 | Speed-up over stock cold (pdl1 / l0092) |
|---|---|---|---|
| stock, cold | 56.33 s (56.09–56.33) | 29.68 s (29.53–30.59) | |
| s32j, cold | 14.74 s (14.60–15.09) | 7.56 s (7.54–7.70) | 3.8× / 3.9× |
| s32j, warm | 12.35 s (12.31–12.43) | 5.14 s (5.14–5.14) | 4.6× / 5.8× |

Keeping the model loaded saves about 2.4 s per prediction on both targets. That is a larger share of the total on the small l0092 than on pdl1, where the GPU work dominates. The warm and cold s32j runs wrote byte-identical structure files. Against the stock run from the same session, their Cα RMSD on seed 0 is 2.9e-5 Å on l0092 (outside residues 22–61) and 4.3e-5 Å on pdl1. Both values fall within the fp32 range in Section 3.1. The new stock runs were byte-identical to the earlier stock runs. The data are in `bench/report_data/session_94w.csv`.

## 3. Accuracy and precision on l0092 and pdl1

### 3.1 Cα RMSD to stock on the same seed

![Figure 2](fig/fig2_rmsd_to_stock_fp32.png)

In Figure 2 each dot is one seed, placed at the Cα RMSD between that build's structure and stock's structure for the same seed. The top row compares stock with a second run of itself. On both targets the answer is exactly 0 Å: three separately timed runs and one run from the seed sweep wrote byte-identical files. The left panel shows l0092 with residues 22–61 left out, for the reason given in Section 3.2. The right panel shows pdl1 with every Cα included.

| Build | Commit | l0092, 20 seeds: median / max | l0092 seeds in the same fold as stock | pdl1: median / max |
|---|---|---|---|---|
| stock, run again | | 0 / 0 Å | 20/20 | 0 / 0 Å |
| head32 | `2c86aad` | 3e-5 / 3.1e-4 Å | 20/20 | 2e-5 / 3e-5 Å (3 seeds) |
| s32d | `682ad81` | 4.5e-5 / 0.0027 Å | 20/20 | 2e-5 Å (1 seed) |
| s32g | `627ff97` | 6e-5 / 0.0023 Å | 20/20 | not run |
| s32h | `2c86aad` | 6e-5 / 0.0021 Å | 20/20 | 6e-5 / 7e-5 Å (3 seeds) |
| s32j | `6786dd7` | 6e-5 / 0.0020 Å | 20/20 | 5e-5 / 7e-5 Å (3 seeds) |
| s32m | uncommitted | 5e-5 / 0.0015 Å | 20/20 | 5e-5 / 6e-5 Å (3 seeds) |

A median of 5e-5 Å is about one thirty-thousandth of a bond length, and the worst l0092 seed for any fp32 build is 0.0027 Å. Every commit in the fp32 lineage stays at this level, so none of the speed-ups in Section 2 changed the structures in a way we could detect. These small non-zero values are not run-to-run noise. Every timed build reproduced its own output when rerun on the same seed: 29 build-and-target sets of three runs each agree to within 1e-14 Å (`bench/report_data/self_rmsd_reruns.csv`). What remains is the effect of adding numbers in a different order.

### 3.2 Why residues 22–61 of l0092 are left out

![Figure 3](fig/fig3_switch_region.png)

l0092 can fold in two different ways, depending on the seed. Stock places 9 of its 20 seeds in what we call fold A, close to the A100 reference structure (seeds 0, 1, 2, 4, 8, 11, 15, 17 and 18), and the other 11 in fold B. Figure 3 shows that the two folds differ almost entirely in residues 22–61, which move by as much as 34 Å between them, while the other 83 residues sit in nearly the same place in both. If a build ever pushed a seed into the other fold, an RMSD over all residues would be around 7 Å and would drown out everything else. We therefore compute the l0092 RMSD in Section 3.1 on the 83 residues outside the switching region, using them both for the superposition and for the distance, and check separately in Section 3.3 whether any seed changed fold.

The region was fixed using stock runs alone, before any optimised build was examined. We took every pair of stock structures in which one was in fold A and the other in fold B, superposed each pair on the residues that agree, and found the median distance each residue moved across all pairs. The switching region is the continuous stretch where that median exceeds 1.5 Å. This is the only point in the report where structures from different seeds are compared, and it serves only to locate the region. pdl1 has no such switch, so all of its Cα atoms are used.

### 3.3 Did any seed change fold?

![Figure 4](fig/fig4_folds_fp32.png)

Figure 4 shows the fold each l0092 seed landed in for stock and for every fp32 build. A structure counts as fold A when its Cα RMSD to the A100 reference fold is under 3 Å. Every build put all 20 seeds in the same fold as stock. With 20 agreements out of 20, the 95% Clopper-Pearson confidence interval for the per-seed agreement rate runs from 83% to 100%. This is a pass-or-fail count; the continuous RMSD in Section 3.1 is the more sensitive test.

### 3.4 Which seeds were run, and why some are missing

No seed was excluded because of its result. Every seed that was run for these builds appears in Figures 2 and 4, and the gaps in the record are runs that were never made. On pdl1, every build was run on seeds 0 to 2 only. pdl1 does not switch folds, so three seeds were judged enough, and the 20-seed sweep was reserved for l0092, where any single seed can be misleading. Build s32g has no pdl1 runs at all, because the sweep at its commit (`627ff97`) covered l0092 only. The next build, s32h, does cover pdl1; it adds only cold-start and output-writing changes, and its l0092 results match s32g on every seed. Build s32d was run on pdl1 seed 0 only.

A few result folders exist on disk but are not plotted. Folders s32b, s32c and s32e each hold a seed-0 check of a single commit: the fused atom attention (`0b42ef1`), the raw conditioning change (`80d8980`, `4581bf7`) and the lazy imports (`cc68cb5`). Comparing the files with `cmp` showed each to be byte-identical to s32h. Folder s32 holds the first smoke test of the split-fp16 kernels, which was superseded by s32d; its RMSD to stock is 2.7e-5 Å. Builds in the reduced-precision modes are listed in Supplement S7.

## 4. Precision on the crystal-structure benchmark

![Figure 5](fig/fig5_crystal_fp32.png)

The crystal set consists of five complexes whose structures have been solved experimentally and deposited in the Protein Data Bank: 1RDV, 3K8Y, 2FZI, 6F7R and 5M13. They range from 52 to 499 residues. Four of them include a ligand, and 5M13 has two protein chains. They were run with multiple-sequence alignments, on seeds 0 to 2.

The reference is stock Boltz-2, run on the same three seeds. An earlier draft of this report used commit `c65ae34` as a stand-in, because stock had not yet been run on this set. That commit is stock plus a single start-up change. When stock was run, its 15 output files turned out byte-identical to those of `c65ae34`, so none of the numbers below changed. The superposition is done one chain at a time and the worse chain is reported, because the two chains of 5M13 can sit differently relative to each other. A single global fit would mix that placement into the number.

| Build | Commit | 15 runs: median / max Cα RMSD to stock |
|---|---|---|
| head32 | `2c86aad` | 1.6e-5 / 5.7e-5 Å |
| s32d | `682ad81` | 1.7e-5 / 4.6e-5 Å |
| s32h | `2c86aad` | 3.0e-5 / 1.1e-4 Å |
| s32j | `6786dd7` | 3.5e-5 / 9.2e-5 Å |
| s32m | uncommitted | 3.6e-5 / 7.5e-5 Å |

All five fp32 builds reproduce stock's structures to about 1e-4 Å or better on every complex. As a result, their RMSD to the experimental crystal structures agrees with stock's to three decimal places (the per-target medians run from 0.19 to 0.47 Å). Each crystal-set run was made only once per seed, so the rerun test was done on the benchmark targets only (Section 3.1).

## 5. Limitations

The timing ranges are the spread of three runs, not confidence intervals; with only three runs they show the noise we saw, not a bound on it. Within a session the spread was usually 0.5–2% of the median, but builds timed at different times of day can differ by about 0.5 s on pdl1, as the first timing of step 7 showed. For changes smaller than about a second, alternating on/off runs are the more reliable measure. Several steps in Figure 1 group commits that were only timed together; the commit table in Supplement S8 gives per-kernel timings where they were measured. Testing covered two benchmark targets at up to 20 seeds and five crystal complexes at three seeds each, and larger complexes were not swept. Finally, 20 matching folds out of 20 rules out a fold-flip rate above 17% at 95% confidence, but it does not show that the rate is zero. The continuous RMSD measurement in Section 3.1 is the stronger evidence.

---

## Supplement: reduced-precision modes and full records

This supplement covers every build, including two faster modes that lower the precision of some steps on purpose. Both are opt-in and neither is the default.

In the s16 mode, the matrix multiplications in the diffusion transformer take fp16 inputs, while the trunk keeps fp32 precision. The s1 mode goes further: every split matrix multiplication keeps only the high-by-high product, which amounts to rounding its inputs to fp16 while still accumulating in fp32. Normalisation, softmax, attention scores and the values passed between layers all remain fp32, and the error per matrix multiplication is about 3e-4 relative. Several rejected builds appear as negative controls. They are bf16 (a trunk in a 16-bit format with an 8-bit mantissa), tri16 (the same trunk with fp16 triangle operations), and f32t and fast_v3 (both compiled with torch.compile).

### S1. Speed in every mode

![Figure S1](fig/figS1_waterfall_all.png)

Figure S1 traces the fastest build, s1l, from stock, with each step colored by its accuracy class.

| Build | pdl1 cold | l0092 cold | pdl1 warm (`boltz serve`) | l0092 warm |
|---|---|---|---|---|
| stock | 56.19 s (55.78–56.21) | 29.35 s (29.22–29.41) | | |
| s32j (fp32 precision) | 15.30 s (15.08–15.40) | 7.74 s (7.67–7.77) | 12.35 s (12.31–12.43)† | 5.14 s (5.14–5.14)† |
| s16l (fp16 denoiser) | 11.88 s (11.79–12.09) | 5.74 s (5.65–5.78) | | |
| s1l (fp16 matrix-multiply inputs) | 8.64 s (8.62–8.77), 6.5× | 4.92 s (4.91–4.97), 6.0× | 6.56 s (6.54–6.65) | 2.82 s (2.79–2.82) |

The cold times in this table were all measured in one earlier session on a 65 W charger, so they can be compared with each other. That session timed s32j about 0.5 s slower on pdl1 than the later session used in the main text (see the note under the step table in Section 2). A warm run keeps the model loaded in a `boltz serve` process between requests, so start-up is paid only once. †The s32j warm times come from the later 94 W session (Section 2.1). The table below gives the details of each step in Figure S1.

| Step | Commits | Kernel / system change | Why it is faster on M5 | Δ pdl1 | Δ l0092 | Accuracy |
|---|---|---|---|---|---|---|
| 1 | `32d6913`…`10ee45f` | Fused fp32 Metal triangle-attention kernel (flash-style online softmax in simdgroup 8×8 matrices, one threadgroup per row×head). Fused 24-layer token-transformer kernels (one qkvg GEMM, fused AdaLN/residual/gating). Denoiser cache on MPS. Start-up trims: lazy imports, skip init that the checkpoint overwrites. | Never materialises the N³×heads score tensor. Hundreds fewer launches per denoiser step. About 14 s less fixed process cost. | −25.59 s [−25.71, −25.18] | −16.55 s [−16.71, −16.32] | fp32-accurate / byte-identical |
| 2 | `ac7c460` | Split-fp16 GEMMs: each fp32 operand stored as hi + lo fp16, accumulating hi·hi + hi·lo + lo·hi in fp32 on Metal 4 tensor ops (`matmul2d`). LayerNorm producers and SwiGLU/gating epilogues fused in. | fp16 tensor-op throughput at fp32-level error. Transition 11.5 → 3.9 ms, tri-mul 10.4 → 3.6 ms per call. | −7.20 s | −0.80 s | fp32-accurate (error 3.1e-7 = MPS fp32) |
| 3 | `d4a5c07` | fp16 GEMMs in the fused denoiser (s16 mode) | Denoiser runs 200×. Half-precision tensor ops roughly double its GEMM rate. | −5.20 s | −2.30 s | labelled reduced precision |
| 4 | `682ad81` | Pair-stack residual adds fused into GEMM output epilogues | One fewer full pass over the N²×128 pair tensor per block | −1.40 s | −0.30 s | byte-identical |
| 5 | `2272f91`, `9bb047a` | Single-product GEMMs (s1 mode): hi·hi only, fp32 accumulation. Simdgroup-per-row LayerNorm. | One third of the tensor-op work. LayerNorm 0.62 → 0.36 ms. | −1.80 s [−2.10, −1.80] | −0.50 s [−0.60, −0.50] | labelled reduced precision (~3e-4 operand error) |
| 6 | `627ff97` | No host syncs per diffusion step: noise schedule read once, warnings deferred, Metal one-sided Jacobi 3×3 SVD replacing the CPU fallback | The GPU no longer idles while the CPU waits on `.item()` and the SVD. l0092 step 11.9 → 8.6 ms. | −0.90 s [−0.90, −0.70] | −0.60 s [−0.70, −0.50] | validated |
| 7 | `6c7d301`, `2c86aad` | Cold start: 5.1e8 default-init RNG draws replayed on a background thread, weights moved in 256 MiB chunks, fast exit. GEMM stores through cooperative tensors. Triangle bias computed inside the LayerNorm kernel (GEMM 512 wide, not 516). | About 1.6 s less fixed cost. Vectorised stores. One column tile removed. Triangle attention 4.7 → 4.0 ms. | −1.85 s [−1.89, −1.65] | −1.39 s [−1.47, −1.27] | byte-identical / fp32-accurate |
| 8 | `64d16dd`, `330992b` | Projection writes fp16 q/k/v/g. Attention core reads half inputs, with fp32 softmax and accumulation. More store epilogues. | Half the attention input bandwidth. Triangle attention 3.93 → 3.50 ms. | −0.39 s [−0.60, −0.32] | −0.44 s [−0.48, −0.33] | validated |
| 9 | `0b42ef1`…`4581bf7` | Fused fp32 windowed atom attention (one kernel per window×head). AdaLN conditioning consumed raw, with sigmoid in-kernel (bit-equal to `torch.sigmoid` for all 2³² inputs). | Fewer launches and passes per score call. l0092 score call 8.2 → 7.4 ms. | −0.64 s [−0.68, −0.61] | −0.37 s [−0.46, −0.30] | byte-identical |
| 10 | `cc68cb5` | Lazy sklearn/pandas imports. numba warmed on a background thread. | 0.35 s fewer imports | −0.56 s [−0.64, −0.48] | −0.53 s [−0.63, −0.42] | byte-identical |
| 11 | `9886265`, `ca28526` | Checkpoint mmap'd straight to the GPU (metadata-only unpickle). Constant init fills skipped. | 0.45–0.6 s less load. Peak RSS 4.6 → 1.2 GiB. | −0.39 s [−0.48, −0.31] | −0.35 s [−0.41, −0.29] | byte-identical |
| 12 | `40687e5`…`deff97b` | 32×128 GEMM tiles. Fused pair-bias LN+Linear kernel. Tensor-op flash attention: online softmax kept in cooperative tensors (`reduce_rows` max/sum), half P fed back as the next matmul's left operand, bias/mask loaded as cooperative tensors. Used for triangle attention (dh 32) and token attention (dh 48). | Both attention matmuls on the M5 matrix units with no threadgroup round trips. Triangle core 2.48 → 0.95 ms. Token attention 112 → 28 µs per call. Pair bias 0.66 → 0.35 ms. | −1.63 s [−1.67, −1.48] | −0.30 s [−0.32, −0.24] | validated |

### S2. Isolating single changes with alternating runs

![Figure S2](fig/figS2_ab.png)

A cold run lasts 5 to 15 s, and the machine's speed drifts slowly over a day. An improvement of 0.1 s is therefore invisible when two builds are timed hours apart. For the newest kernels we added an on/off switch to each change and ran the same program with the switch alternately off and on within one session, timing only the GPU prediction step. Each dot in Figure S2 is one off/on pair, and slow drift cancels within a pair. The largest recent gain is the tensor-op triangle attention in the s1 mode, which saved 0.83 s (12%) on pdl1. The fused pair-bias kernel at fp32 precision could not be separated from noise with three pairs: its effect ranged from −0.29 to −0.08 s on pdl1 and from −0.001 to +0.026 s on l0092.

### S3. Cα RMSD to stock for every build

![Figure S3](fig/figS3_rmsd_to_stock_all.png)

| Build | Commit | Precision | l0092: median / max (Å) | l0092 same fold as stock | pdl1: median / max (Å) | Crystal set: median / max (Å) |
|---|---|---|---|---|---|---|
| head32 | `2c86aad` | fp32 default | 3e-05 / 0.00031 | 20/20 | 2e-05 / 3e-05 | 1.6e-05 / 5.7e-05 |
| s32d | `682ad81` | fp32-accurate | 4.5e-05 / 0.0027 | 20/20 | 2e-05 (1 seed) | 1.7e-05 / 4.6e-05 |
| s32g | `627ff97` | fp32-accurate | 6e-05 / 0.0023 | 20/20 | not run | not run |
| s32h | `2c86aad` | fp32-accurate | 6e-05 / 0.0021 | 20/20 | 6e-05 / 7e-05 | 3e-05 / 0.00011 |
| s32j | `6786dd7` | fp32-accurate | 6e-05 / 0.002 | 20/20 | 5e-05 / 7e-05 | 3.5e-05 / 9.2e-05 |
| s32m | uncommitted | fp32-accurate | 5e-05 / 0.0015 | 20/20 | 5e-05 / 6e-05 | 3.6e-05 / 7.5e-05 |
| s16d | `682ad81` | fp16 denoiser | 0.006 / 0.058 | 20/20 | 0.0052 / 0.0058 | 0.0016 / 0.0076 |
| s16g | `627ff97` | fp16 denoiser | 0.0057 / 0.038 | 20/20 | not run | not run |
| s16h | `2c86aad` | fp16 denoiser | 0.0064 / 0.056 | 20/20 | 0.0043 / 0.0073 | 0.0015 / 0.03 |
| s16l | `deff97b` | fp16 denoiser | 0.0086 / 0.14 | 20/20 | 0.0045 / 0.0055 | 0.0015 / 0.016 |
| s16m | uncommitted | fp16 denoiser | 0.006 / 0.14 | 20/20 | 0.004 / 0.0055 | 0.0011 / 0.0069 (6 of 15 runs) |
| s1d | `9bb047a` | fp16 inputs | 0.019 / 0.27 | 20/20 | 0.0068 / 0.0068 | 0.0014 / 0.028 |
| s1g | `627ff97` | fp16 inputs | 0.018 / 0.42 | 20/20 | not run | not run |
| s1h | `2c86aad` | fp16 inputs | 0.014 / 0.27 | 20/20 | 0.0041 / 0.0067 | 0.0017 / 0.02 |
| s1a | `64d16dd` | fp16 inputs | 0.022 / 0.42 | 20/20 | 0.0047 / 0.0089 | 0.0018 / 0.022 |
| s1j | `6786dd7` | fp16 inputs | 0.024 / 0.42 | 20/20 | 0.0046 / 0.0046 | 0.0016 / 0.035 |
| s1k | `1d975fb` | fp16 inputs | 0.018 / 0.35 | 20/20 | 0.0047 / 0.0073 | 0.0014 / 0.0083 |
| s1l | `deff97b` | fp16 inputs | 0.016 / 0.35 | 20/20 | 0.0052 / 0.0084 | 0.0017 / 0.015 |
| f32t | `84cb870` | compiled fp32 trunk (rejected) | 0.40 / 0.66 (10 seeds) | 10/10 | 0.45 / 0.62 | 0.15 / 1.5 |
| tri16 | `e791ecf` | bf16 trunk + fp16 triangles (rejected) | 0.52 / 1.3 | 16/20 | 0.45 / 0.62 | 0.15 / 1.5 |
| bf16 | `c65ae34` | bf16 trunk (rejected) | 0.52 / 0.89 | 12/20 | 0.45 / 0.62 | not run |
| fast_v3 | `84cb870` | bf16 trunk, compiled (rejected) | not run | | not run | 0.15 / 1.5 |

Unless noted, pdl1 values cover three seeds and crystal values cover 15 runs.

The builds fall into three precision levels, and each level stays flat from commit to commit: about 5e-5 Å for fp32, about 0.006 Å for the fp16 denoiser, and about 0.02 Å for fp16 matrix-multiply inputs. The occasional larger values in the s1 rows, between 0.15 and 0.42 Å, always come from the same four l0092 seeds (1, 3, 4 and 8). All four stay in the same fold as stock. On those seeds a small numerical difference appears to grow over the 200 diffusion steps, while on pdl1 the same builds never exceed 0.009 Å. The rejected builds sit at 0.4 to 0.5 Å on both targets and change the fold of some l0092 seeds. Most of their difference comes from torch.compile, which reorders the trunk's arithmetic; f32t, tri16 and fast_v3 agree with one another to about 0.001 Å on the crystal set.

### S4. Fold per seed for every build

![Figure S4](fig/figS4_folds_all.png)

Every reported build matches stock on all 20 seeds, giving a 95% confidence interval of 83% to 100% for the agreement rate. The rejected tri16 build moved 4 seeds into the other fold (interval 56% to 94%), and bf16 moved 8 (36% to 81%), always from fold A to fold B. f32t, which was run on 10 seeds, moved none.

### S5. Crystal set for every build

![Figure S5](fig/figS5_crystal_all.png)

The crystal set shows the same three levels as S3. The fp32 builds stay at or below 1.1e-4 Å. The fp16 builds have medians between 0.001 and 0.002 Å and a worst case of 0.035 Å. The rejected compiled builds range from 0.08 to 1.5 Å.

### S6. Kernel error

![Figure S6](fig/figS6_kernel_error.png)

Figure S6 gives each kernel's largest relative error against a higher-precision reference (fp64 or CPU fp32), before and after it was replaced. The fp32 kernels sit near 1e-6, and the fused pair-bias kernel is three times more accurate than the PyTorch operations it replaced. Kernels in the fp16 modes sit between 3e-4 and 8e-4. No change moved a kernel from one level to the other.

### S7. Seed inventory for reduced-precision and rejected builds

Builds s16g and s1g, like s32g, were run on l0092 only at commit `627ff97`, so they have no pdl1 seeds. The rejected f32t build was stopped after l0092 seeds 0 to 9: none of them had changed fold, and the compile path had already been dropped because it was slow. The uncommitted s16m build has 6 of its 15 crystal-set runs, because its validation was paused when the GPU was needed for other work (`bench/RESUME.md`).

Several further folders are not plotted. Folders s1b, s1c, s1e and s16c each hold a seed-0 check of a single commit, and each is byte-identical to s1a or s16h. Folder f32ts holds a seed-0 run of a compiled trunk with split kernels, an approach that was abandoned; its RMSD to stock is 0.31 Å on l0092 and 0.56 Å on pdl1. Folders s16d_805 and s1d_805 hold 20-seed l0092 sweeps made at commit `805fe2b`, which was later reverted, so that code no longer exists. Their RMSD to stock is at most 0.14 and 0.42 Å respectively, and no seed changed fold. All of these runs were scored against stock anyway, and the results are listed in `bench/report_data/seed_inventory.csv`.

### S8. Every commit, what it changed, and how its accuracy was established

| # | Commits | Change | Accuracy | Evidence | Measured effect |
|---|---|---|---|---|---|
| 1 | `32d6913` `fadf216` | Start-up trims | ✓ byte-identical | equal to stock to 2–4e-5 Å (fp32 reorder only) | fixed overhead ~20 → 5.5 s |
| 2 | `205c208` `a64f5cf` `5c32dc1` | `boltz serve` warm server | ✓ byte-identical | bit-identical to cold | warm l0092 2.8 s |
| 3 | `c65ae34` `84cb870` `e791ecf` | bf16/fp16 trunk switches, compile path | ✕ rejected | l0092 12/20 and 16/20; crystal drift 0.06 Å | not used |
| 4 | `5385100` | Fused fp32 triangle-attention kernel | ✓ fp32-accurate | error at MPS fp32 level | part of step 1 |
| 5 | `f992166` | Outer-product-mean reassociation | ✓ fp32-accurate | fp32 reassociation only | part of step 1 |
| 6 | `d4a5c07` | Fused token-transformer kernels | ✓ fp32-accurate | fp16 GEMMs only in opt-in s16 | part of step 1 |
| 7 | `10ee45f` | Denoiser cache on MPS | ✓ byte-identical | bit-identical | part of step 1 |
| 8 | `ac7c460` | Split-fp16 tensor-op GEMMs | ✓ fp32-accurate | error ≤ MPS fp32; l0092 20/20; crystal < 1e-5 Å | pdl1 30.6 → 23.4 s |
| 9 | `682ad81` | Residuals in GEMM epilogues | ✓ byte-identical | max \|d\| = 0 | pdl1 18.2 → 16.8 s |
| 10 | `2272f91` `9bb047a` | Single-product GEMMs (s1) | ◐ labelled reduced precision | operand error ~3e-4; l0092 20/20; crystal ≤ 0.0016 Å | pdl1 16.8 → 15.0 s |
| 11 | `805fe2b` `de7dbb1` | Fused atom transformer | ↺ reverted | — | no gain with the denoiser cache on |
| 12 | `627ff97` | No host syncs; GPU 3×3 SVD | ✓ validated | coordinates move 4–7e-5 Å; l0092 20/20 | pdl1 15.0 → 14.1 s |
| 13 | `6c7d301` | Cold-start RNG replay, chunked move, fast exit | ✓ byte-identical | all output files identical | ~−1.6 s |
| 14 | `2c86aad` `1f115b8` | Cooperative-tensor store epilogues; bias inside LayerNorm | ✓ fp32-accurate | error unchanged (1.0–1.3e-6) | pdl1 14.1 → 12.25 s (with #13) |
| 15 | `64d16dd` `330992b` | fp16 q/k/v/g into the attention core | ✓ validated | error 5.98 → 6.06e-4; l0092 20/20; crystal ≤ 0.0014 Å | pdl1 12.25 → 11.86 s |
| 16 | `0b42ef1`…`4581bf7` | Fused atom attention; raw AdaLN | ✓ byte-identical | CIF and confidence files identical | pdl1 11.86 → 11.22 s |
| 17 | `cc68cb5` | Lazy imports | ✓ byte-identical | identical | pdl1 11.22 → 10.66 s |
| 18 | `9886265` `ca28526` | Weights file → GPU | ✓ byte-identical | identical | pdl1 10.66 → 10.27 s |
| 19 | `40687e5` `de23963` | 32×128 tiles; cooperative-tensor triangle store | ✓ byte-identical | single product per k is order-independent | swiglu 1.11 → 0.76 ms |
| 20 | `6786dd7` | Fused pair-bias LN + projection | ✓ validated | error 4e-7 (MPS 1.3e-6); l0092 20/20; crystal < 3e-5 Å (s32j) | 0.66 → 0.35 ms per layer |
| 21 | `1d975fb` | Tensor-op triangle attention | ✓ validated | error unchanged (7–8e-4); l0092 20/20; crystal ≤ 0.0007 Å | core 2.48 → 0.95 ms; −0.83 s A/B |
| 22 | `deff97b` | Tensor-op token attention (dh 48) | ✓ validated | error unchanged (2.9e-4); l0092 20/20; crystal ≤ 0.0012 Å | 112 → 28 µs per call |
| 23 | *uncommitted* | Exact-fp32 tensor-op triangle attention (s32/s16) | … in validation | error 1.1–1.6e-6; l0092 20/20 (s32m, s16m); crystal s32m < 3e-5 Å; s16m 6/15 runs | module 4.74 → 4.1 ms; −0.26 s A/B |

The accuracy classes are defined as follows. A byte-identical change leaves the output files unchanged. An fp32-accurate change keeps kernel error at or below PyTorch's fp32 code on MPS. A validated change alters the output slightly but passes the fold, RMSD and crystal tests above. A labelled reduced-precision change is part of an opt-in mode that is reported separately.

### Reproducing this report

The RMSD values, the fold-switching region and the seed inventory are produced by `env/bin/python bench/report_data/self_rmsd.py`. The script runs on the CPU, reads the saved CIF files, needs gemmi, and writes `self_rmsd_vs_stock.csv`, `self_rmsd_stock_reruns.csv`, `self_rmsd_reruns.csv`, `l0092_switch_profile.csv`, `crystal_self_rmsd.csv` and `seed_inventory.csv`. The figures are drawn by `python bench/report_data/plots.py`, which needs matplotlib and pandas. The timing tables in `bench/report_data/` are built from `bench/results/` by `build.py`, except `waterfall_fp32.csv` and `commits.csv`, which were assembled by hand with a source given for each row. Paused GPU work and the steps to resume it are listed in `bench/RESUME.md`.
