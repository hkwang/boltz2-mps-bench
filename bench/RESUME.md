# Paused 2026-12-07 (user needed the GPU) — how to resume

## State
- Branch `mps-perf`, last commit deff97b (tensor-op token attention). All committed work is validated.
- **Uncommitted, under validation:** exact-fp32 tensor-op triangle attention core for the fp32-accurate trunk
  (s16/s32, TERMS=3). Files: `src/boltz/model/layers/mps_split_gemm.py` (`tri_attn_ct<T, DH>` templated on
  half/float, `tri_attn_ct_f32` instance, call site `tc = Dh == 32 and H == 4 and _ln128_ok(x3) and half_mt in ("", "f32")`),
  `tests/model/layers/test_mps_split_gemm.py` (CT test parametrized over TERMS 1/3; passes).
- Measured: module N=274 4.74 -> 4.1-4.2 ms, error vs CPU fp32 unchanged (1.1-1.6e-6). Harness s32 pdl1
  ~11.7 -> ~11.45 s, l0092 ~-0.03 s.

## Validation progress (configs s32m, s16m; same env as s32h / s16h)
- Done: l0092 seeds 0-19 for both (all 20/20 in the fp32 mode by eye: A-mode = 0,1,2,4,8,11,15,17,18),
  pdl1 s0-2 for both (0.34/0.45/0.47), crystal set for s32m (all 15), s16m 1RDV + 3K8Y.
- Remaining: s16m 2FZI, 6F7R, 5M13 (seeds 0-2). The scripts skip finished runs, so resume with:
  ```bash
  cd <repo root>
  bash bench/tools/acc_sweep.sh "s32m s16m" "1RDV 3K8Y 2FZI 6F7R 5M13" "0 1 2" >> bench/logs/val_m.log 2>&1
  ```
- Then: compare vs fp32/s32h/s16h (python snippet as for s1l in this session), run
  `../env/bin/python scripts/update_upstream_contract.py` and `pytest -m "not slow"` from `boltz-community/`,
  commit, regenerate `bench/mps-perf.patch`, add FINDINGS/REPORT entries (item 30), re-time cold s32/s16.

## Next ideas after that
- s1 pairformer layer is ~10 ms (tri_mul 1.85 x2, tri_att 2.0 x2, transition 1.56); s32 ~20 ms.
- Diffusion s1: ~14 ms per score call; token transformer linears are MPS fp16 matmuls.
- battery_guard.sh is still running in the background (not GPU work).

## Added for the technical report (bench/report/REPORT.md), 2026-12-07
Run only after the user says to resume GPU work.
1. (s32i/s32j alternating cold done 2026-12-07, bench/logs/ab_ij.log; s32m still to do) Re-time the fp32-precision build cold at HEAD (s32j, and s32m once committed), 3 runs each target, in one session
   interleaved with s32i-equivalent code if possible: the report's waterfall step 7 shows +0.57 s on pdl1 that the
   interleaved A/B attributes to time-of-day drift (`bench/tools/cold3.sh`).
2. Done 2026-12-07: stock32 crystal set run (bench/results/acc/stock32); byte-identical to c65ae34 on all 15 runs.
   self_rmsd.py now uses stock32 as the crystal reference.

3. Done 2026-12-07: s32j warm/cold and stock cold timed in one session (94 W, no fan); see
   bench/report_data/session_94w.csv and REPORT.md section 2.1. Item 1 is partly covered (s32j cold 14.74 s).

## Paused again 2026-12-07 (user request), mid stock cold timing
- Done this session (94 W charger, no fan): s32j warm/cold + stock cold (session_94w.csv); s32i/s32j alternating
  cold (bench/logs/ab_ij.log, results/cli/s32i_ab, s32j_ab); stock on the crystal set (acc/stock32).
- stock_ab has 5 of 6 cold runs (bench/logs/stock_ab.log); the pdl1 r2 run was stopped part-way and deleted. Finish it with:
  ```bash
  cd <repo root>
  out=bench/results/cli/stock_ab/pdl1_hbr35dm_r2; mkdir -p $out
  /usr/bin/time -p env PYTHONPATH=$PWD/snap_stock/src ./env/bin/python -c "from boltz.main import cli; cli()" predict bench/inputs/pdl1_hbr35dm.yaml --accelerator mps --out_dir $out/pred --seed 0 --override > $out/log.txt 2> $out/time.txt
  echo "stock_ab pdl1_hbr35dm r2 $(grep real $out/time.txt | awk '{print $2}') s  $(bench/tools/power_state.sh)" >> bench/logs/stock_ab.log
  ```
- Figure 1 / Summary now use stock_b + s32j_b (same session); the stock_ab run is optional extra data.
