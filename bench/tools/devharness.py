"""Dev harness: load Boltz-2 + one real featurized input on MPS, expose pieces for profiling.

Usage (as a module):
    from devharness import load
    H = load("pdl1_hbr35dm")   # uses bench/results/baseline/<tgt>_r1/pred processed dir
    H.trunk()                  # returns dict with s, z, s_inputs, relpos etc.
    H.score_step(...)          # one denoiser call
"""
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def _processed(tgt):
    for tag in ("baseline", "p1_startup"):
        p = ROOT / f"bench/results/{tag}/{tgt}_r1/pred/boltz_results_{tgt}/processed"
        if p.exists():
            return p
    raise FileNotFoundError(tgt)


class Harness:
    pass


def load(tgt="pdl1_hbr35dm", dev="mps"):
    from boltz.data.module.inferencev2 import PredictionDataset, collate
    from boltz.data.types import Manifest
    from boltz.main import (Boltz2DiffusionParams, BoltzSteeringParams, MSAModuleArgs,
                            PairformerArgsV2)
    from boltz.model.layers.initialize import skip_trunc_normal_init
    from boltz.model.models.boltz2 import Boltz2

    P = _processed(tgt)
    ds = PredictionDataset(manifest=Manifest.load(P / "manifest.json"), target_dir=P / "structures", msa_dir=P / "msa",
                           mol_dir=Path.home() / ".boltz/mols",
                           constraints_dir=P / "constraints" if (P / "constraints").exists() else None,
                           template_dir=P / "templates" if (P / "templates").exists() else None,
                           extra_mols_dir=P / "mols" if (P / "mols").exists() else None)
    torch.manual_seed(0)
    batch = collate([ds[0]])
    batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
    steering = BoltzSteeringParams(); steering.fk_steering = False; steering.physical_guidance_update = False
    steering.contact_guidance_update = True
    dp = Boltz2DiffusionParams(); dp.step_scale = 1.5
    with skip_trunc_normal_init():
        m = Boltz2.load_from_checkpoint(Path.home() / ".boltz/boltz2_conf.ckpt", strict=True, map_location="cpu", weights_only=False,
                                        predict_args={"recycling_steps": 3, "sampling_steps": 200, "diffusion_samples": 1,
                                                      "max_parallel_samples": None, "write_confidence_summary": True,
                                                      "write_full_pae": False, "write_full_pde": False},
                                        diffusion_process_args=asdict(dp), ema=False, use_kernels=False,
                                        use_flash_attn=False, pairformer_args=asdict(PairformerArgsV2()),
                                        msa_args=asdict(MSAModuleArgs(subsample_msa=True, num_subsampled_msa=1024,
                                                                      use_paired_feature=True)),
                                        steering_args=asdict(steering))
    m.setup("predict")
    m = m.eval().to(dev)
    H = Harness(); H.m = m; H.batch = batch; H.dev = dev; H.n_tokens = int(batch["token_pad_mask"].sum())
    H.n_atoms = int(batch["atom_pad_mask"].sum())
    return H


def timeit(fn, reps=5, warm=1, sync=torch.mps.synchronize):
    with torch.no_grad():
        for _ in range(warm):
            fn()
        sync(); t = time.perf_counter()
        for _ in range(reps):
            out = fn()
        sync()
    return (time.perf_counter() - t) / reps, out
