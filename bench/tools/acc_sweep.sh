#!/bin/bash
# Accuracy sweep on the crystal set from the frozen snapshot worktree. usage: acc_sweep.sh "<cfgs>" "<targets>" "<seeds>"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd $ROOT
for cfg in $1; do
  case $cfg in
    fp32) envs="PYTHONPATH=$ROOT/snap_acc/src" ;;
    stock32) envs="PYTHONPATH=$ROOT/snap_stock/src" ;;
    fast_v3) envs="PYTHONPATH=$ROOT/snap_v3/src BOLTZ_MPS_PRECISION=bf16-mixed BOLTZ_MPS_COMPILE=1 BOLTZ_FUSED_DENOISER=fp16" ;;
    fast_v3_d32) envs="PYTHONPATH=$ROOT/snap_v3/src BOLTZ_MPS_PRECISION=bf16-mixed BOLTZ_MPS_COMPILE=1 BOLTZ_FUSED_DENOISER=fp32" ;;
    f32t) envs="BOLTZ_MPS_COMPILE=1 BOLTZ_FUSED_DENOISER=fp16 BOLTZ_DENOISER_CACHE=on" ;;
    tri16) envs="BOLTZ_MPS_PRECISION=bf16-mixed BOLTZ_MPS_TRIANGLE_PRECISION=fp16 BOLTZ_MPS_COMPILE=1 BOLTZ_FUSED_DENOISER=fp16 BOLTZ_DENOISER_CACHE=on" ;;
    head32) envs="X=1" ;;
    s32) envs="BOLTZ_MPS_SPLIT_GEMM=1" ;;
    s32g) envs="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_FUSED_DENOISER=fp32 BOLTZ_DENOISER_CACHE=on" ;;
    s16g) envs="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_FUSED_DENOISER=fp16 BOLTZ_DENOISER_CACHE=on" ;;
    s1g) envs="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_MPS_SPLIT_TERMS=1 BOLTZ_FUSED_DENOISER=fp16 BOLTZ_DENOISER_CACHE=on" ;;
    # h = g configs after 7fac336+ (tri-bias in LN kernel, store epilogue); same env
    s32h) envs="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_FUSED_DENOISER=fp32 BOLTZ_DENOISER_CACHE=on" ;;
    # s32c = s32h env + raw fp32 token conditioning (bitwise identical)
    s32c) envs="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_FUSED_DENOISER=fp32 BOLTZ_DENOISER_CACHE=on" ;;
    s16h) envs="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_FUSED_DENOISER=fp16 BOLTZ_DENOISER_CACHE=on" ;;
    s1h) envs="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_MPS_SPLIT_TERMS=1 BOLTZ_FUSED_DENOISER=fp16 BOLTZ_DENOISER_CACHE=on" ;;
    # a = s1h env with fp16 attention inputs (default with TERMS=1 since BOLTZ_MPS_ATTN_HALF was added)
    s1a) envs="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_MPS_SPLIT_TERMS=1 BOLTZ_FUSED_DENOISER=fp16 BOLTZ_DENOISER_CACHE=on" ;;
    # e = after 80d8980 + addmm for biased nn.Linear on MPS (BOLTZ_MPS_ADDMM, bitwise identical)
    s1e) envs="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_MPS_SPLIT_TERMS=1 BOLTZ_FUSED_DENOISER=fp16 BOLTZ_DENOISER_CACHE=on" ;;
    s32e) envs="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_FUSED_DENOISER=fp32 BOLTZ_DENOISER_CACHE=on" ;;
    # c = s1a/s16h env after 64b96b3 + raw fp16 token conditioning (both bitwise identical)
    s1c) envs="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_MPS_SPLIT_TERMS=1 BOLTZ_FUSED_DENOISER=fp16 BOLTZ_DENOISER_CACHE=on" ;;
    s16c) envs="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_FUSED_DENOISER=fp16 BOLTZ_DENOISER_CACHE=on" ;;
    # b = fused fp32 windowed atom attention (BOLTZ_MPS_ATOM_ATTN)
    s1b) envs="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_MPS_SPLIT_TERMS=1 BOLTZ_FUSED_DENOISER=fp16 BOLTZ_DENOISER_CACHE=on BOLTZ_MPS_ATOM_ATTN=1" ;;
    s32b) envs="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_FUSED_DENOISER=fp32 BOLTZ_DENOISER_CACHE=on BOLTZ_MPS_ATOM_ATTN=1" ;;
    # j = after de23963 + fused LN+proj pair bias (ln_proj128, non-bitwise)
    s1j) envs="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_MPS_SPLIT_TERMS=1 BOLTZ_FUSED_DENOISER=fp16 BOLTZ_DENOISER_CACHE=on" ;;
    s32j) envs="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_FUSED_DENOISER=fp32 BOLTZ_DENOISER_CACHE=on" ;;
    # k = j + tensor-op triangle attention core with cooperative-tensor softmax (BOLTZ_MPS_ATTN_TC, TERMS=1 only)
    s1k) envs="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_MPS_SPLIT_TERMS=1 BOLTZ_FUSED_DENOISER=fp16 BOLTZ_DENOISER_CACHE=on" ;;
    # l = k + tensor-op token attention in the fp16 denoiser (BOLTZ_MPS_TOK_TC)
    s1l) envs="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_MPS_SPLIT_TERMS=1 BOLTZ_FUSED_DENOISER=fp16 BOLTZ_DENOISER_CACHE=on" ;;
    s16l) envs="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_FUSED_DENOISER=fp16 BOLTZ_DENOISER_CACHE=on" ;;
    # m = fp32-accurate trunk with the exact-fp32 tensor-op triangle attention core (after deff97b)
    s32m) envs="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_FUSED_DENOISER=fp32 BOLTZ_DENOISER_CACHE=on" ;;
    s16m) envs="BOLTZ_MPS_GPU_SVD=1 BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_FUSED_DENOISER=fp16 BOLTZ_DENOISER_CACHE=on" ;;
    s1d) envs="BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_MPS_SPLIT_TERMS=1 BOLTZ_FUSED_DENOISER=fp16 BOLTZ_DENOISER_CACHE=on" ;;
    s16d) envs="BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_FUSED_DENOISER=fp16 BOLTZ_DENOISER_CACHE=on" ;;
    s32d) envs="BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_FUSED_DENOISER=fp32 BOLTZ_DENOISER_CACHE=on" ;;
    f32ts) envs="BOLTZ_MPS_SPLIT_GEMM=1 BOLTZ_MPS_COMPILE=1 BOLTZ_FUSED_DENOISER=fp16 BOLTZ_DENOISER_CACHE=on" ;;
    t_bf16) envs="PYTHONPATH=$ROOT/snap_acc/src BOLTZ_MPS_PRECISION=bf16-mixed" ;;
    t_bf16_d_fp16) envs="PYTHONPATH=$ROOT/snap_acc/src BOLTZ_MPS_PRECISION=bf16-mixed BOLTZ_MPS_DIFFUSION_DTYPE=fp16" ;;
    t_bf16_d_bf16) envs="PYTHONPATH=$ROOT/snap_acc/src BOLTZ_MPS_PRECISION=bf16-mixed BOLTZ_MPS_DIFFUSION_DTYPE=bf16" ;;
    t_fp16_d_fp16) envs="PYTHONPATH=$ROOT/snap_acc/src BOLTZ_MPS_PRECISION=16-mixed BOLTZ_MPS_DIFFUSION_DTYPE=fp16" ;;
  esac
  for tgt in $2; do for seed in $3; do
    out=bench/results/acc/$cfg/${tgt}_s$seed
    [ -f $out/score.json ] && continue
    mkdir -p $out
    s=$(date +%s)
    env $envs ./env/bin/python -c "from boltz.main import cli; cli()" predict bench/inputs_pdb/$tgt.yaml --accelerator mps --out_dir $out --seed $seed --override > $out/log.txt 2>&1
    e=$(date +%s); echo "$((e-s))" > $out/wall_s.txt
    cif=$(ls $out/boltz_results_$tgt/predictions/$tgt/${tgt}_model_0.cif 2>/dev/null)
    x=$(ls folds/$tgt.* | head -1)
    [ -n "$cif" ] && ./env/bin/python bench/tools/score_vs_crystal.py $x $cif $tgt > $out/score.json 2>> $out/log.txt
    echo "$cfg $tgt $seed $((e-s))s $(cat $out/score.json 2>/dev/null | head -c 200)"
  done; done
done
