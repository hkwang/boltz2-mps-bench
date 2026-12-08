"""Run the stock `boltz predict` CLI in-process and record timings + memory.

Usage:  python bench_predict.py <json_out> -- <args passed to `boltz predict`>

Always records: wall time of the whole CLI call, model checkpoint load time,
predict_step time (MPS-synchronized), peak MPS driver/current allocation
(polled every 10 ms), and process peak RSS.
With BENCH_PHASES=1 it also times trunk/diffusion/confidence sub-modules
(synchronizing MPS at each boundary, which slightly perturbs total time).
"""
import time as _t
_T0 = _t.perf_counter()
import json
import os
import resource
import sys
import threading
import time
from collections import defaultdict

import torch


def main():
    out_path = sys.argv[1]
    assert sys.argv[2] == "--"
    cli_args = sys.argv[3:]

    PHASES = os.environ.get("BENCH_PHASES") == "1"
    dev_sync = torch.mps.synchronize if torch.backends.mps.is_available() else (lambda: None)

    rec = {"timeline": [], "args": cli_args, "phases": defaultdict(float), "phase_calls": defaultdict(int)}
    peak = {"driver": 0, "current": 0}
    stop = threading.Event()


    def poll():
        while not stop.is_set():
            try:
                peak["driver"] = max(peak["driver"], torch.mps.driver_allocated_memory())
                peak["current"] = max(peak["current"], torch.mps.current_allocated_memory())
            except Exception:
                pass
            time.sleep(0.01)


    from boltz.main import cli  # noqa: E402
    from boltz.model.models.boltz2 import Boltz2  # noqa: E402

    # checkpoint load
    _orig_load = Boltz2.load_from_checkpoint.__func__


    def _load(cls, *a, **k):
        rec["timeline"].append(("load_from_checkpoint:start", round(time.perf_counter() - _T0, 3)))
        t = time.perf_counter()
        m = _orig_load(cls, *a, **k)
        rec["phases"]["load_checkpoint"] += time.perf_counter() - t
        rec["timeline"].append(("load_from_checkpoint:end", round(time.perf_counter() - _T0, 3)))
        if PHASES:
            _install_phase_hooks(m)
        return m


    Boltz2.load_from_checkpoint = classmethod(_load)

    # predict_step
    _orig_ps = Boltz2.predict_step


    def _ps(self, *a, **k):
        rec["timeline"].append(("predict_step:start", round(time.perf_counter() - _T0, 3)))
        dev_sync()
        t = time.perf_counter()
        out = _orig_ps(self, *a, **k)
        dev_sync()
        rec["phases"]["predict_step"] += time.perf_counter() - t
        rec["phase_calls"]["predict_step"] += 1
        rec["timeline"].append(("predict_step:end", round(time.perf_counter() - _T0, 3)))
        return out


    Boltz2.predict_step = _ps


    def _timed(name, fn):
        def w(*a, **k):
            dev_sync()
            t = time.perf_counter()
            r = fn(*a, **k)
            dev_sync()
            rec["phases"][name] += time.perf_counter() - t
            rec["phase_calls"][name] += 1
            return r
        return w


    def _install_phase_hooks(m):
        for name in ["input_embedder", "msa_module", "pairformer_module",
                     "diffusion_conditioning", "confidence_module", "distogram_module"]:
            mod = getattr(m, name, None)
            if mod is not None:
                mod.forward = _timed(name, mod.forward)
        m.structure_module.sample = _timed("diffusion_sample", m.structure_module.sample)
        sm = m.structure_module
        sm.preconditioned_network_forward = _timed("score_model_calls", sm.preconditioned_network_forward)


    # ---- wall-clock timeline (marks relative to interpreter-script start) ----

    def mark(ev):
        rec["timeline"].append((ev, round(time.perf_counter() - _T0, 3)))

    def wrap_marks(owner, attr, label):
        fn = getattr(owner, attr)
        is_cm = isinstance(owner.__dict__.get(attr), classmethod)
        raw = fn.__func__ if is_cm else fn

        import functools

        @functools.wraps(raw)
        def w(*a, **k):
            mark(label + ":start")
            try:
                return raw(*a, **k)
            finally:
                mark(label + ":end")
        setattr(owner, attr, classmethod(w) if is_cm else w)

    import boltz.main as bm
    import pytorch_lightning as pl
    from boltz.data.write.writer import BoltzWriter
    mark("imports_done")
    wrap_marks(bm, "process_inputs", "process_inputs")
    wrap_marks(pl.LightningModule, "load_state_dict", "load_state_dict")
    wrap_marks(pl.Trainer, "predict", "trainer_predict")
    wrap_marks(BoltzWriter, "write_on_batch_end", "write_outputs")
    wrap_marks(Boltz2, "on_predict_start", "on_predict_start") if hasattr(Boltz2, "on_predict_start") else None

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    t0 = time.perf_counter()
    code = 0
    try:
        cli.main(args=["predict", *cli_args], standalone_mode=False)
    except SystemExit as e:
        code = e.code
    rec["wall_cli"] = time.perf_counter() - t0
    mark("cli_return")
    stop.set()
    th.join()
    rec["exit"] = code
    rec["peak_mps_driver_GiB"] = peak["driver"] / 2**30
    rec["peak_mps_current_GiB"] = peak["current"] / 2**30
    rec["peak_rss_GiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # bytes on macOS
    rec["torch"] = torch.__version__
    with open(out_path, "w") as f:
        json.dump(rec, f, indent=2)
    print(json.dumps({k: v for k, v in rec.items() if k != "args"}, indent=1))


if __name__ == "__main__":
    main()
