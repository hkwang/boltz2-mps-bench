# Boltz-2 on Apple Silicon (MPS)

Benchmarks, Metal kernel prototypes and the write-up for making Boltz-2 inference fast on an
Apple M5 Pro GPU. The model changes live on the `mps-perf` branch of a boltz-community fork; this
repository holds that branch as patches plus everything used to measure and validate it.

The current result: at full fp32 precision a cold `boltz predict` run takes 14.7 s on pdl1_hbr35dm
(stock: 56.3 s, 3.8× faster) and 7.6 s on l0092_gal (stock: 29.7 s, 3.9×). On both targets the Cα RMSD to
stock Boltz-2's structure for the same seed is below 5e-5 Å. See [the report](bench/report/REPORT.md).

## Layout

| Path | What it is |
|---|---|
| `bench/report/REPORT.md` | Technical report (start here); figures in `bench/report/fig/` |
| `bench/report_data/` | CSVs behind the report (summarised from the raw runs in `bench/results/`, which are not committed), `plots.py` (figures) and `self_rmsd.py` (RMSD tables) |
| `bench/report_page/` | Interactive HTML version of the results |
| `bench/REPORT.md`, `bench/FINDINGS.md`, `bench/TECH_REPORT_ACCURACY.md` | Running optimization log, per-change findings, accuracy notes |
| `bench/RESUME.md` | Where the work stands and what is queued next |
| `bench/patches/` | The `mps-perf` branch as `git format-patch` files against Boltz 2.15.2 (`2d3f8ac`) |
| `bench/mps-perf.patch` | The same changes as one diff (`git diff 2d3f8ac..mps-perf`) |
| `bench/tools/` | Benchmark harnesses (cold `boltz predict`, warm `boltz serve`, A/B, accuracy sweeps), profilers, battery guard |
| `bench/kernels/` | Standalone Metal kernel prototypes, micro-benchmarks and tests |
| `bench/inputs/`, `bench/inputs_pdb/`, `bench/msas/` | Benchmark inputs and the crystal-structure accuracy set with its MSAs |
| `bench/logs/` | Logs of benchmark sessions |
| `bench/versions.txt` | Software versions and checkpoint hashes |
| `folds/` | Reference structures (crystal and Boltz-2 folds) |
| `prompts/` | The task brief the optimization work follows |

## Setting up

The scripts expect this layout at the repository root, and run `boltz` from the root (MSA paths in
`bench/inputs_pdb/*.yaml` are relative to it):

```sh
# Boltz with the MPS changes
git clone https://github.com/Novel-Therapeutics/boltz-community.git
git -C boltz-community checkout -b mps-perf 2d3f8ac
git -C boltz-community am ../bench/patches/*.patch

# Python 3.12 environment in ./env (the original is a conda env; exact versions in bench/versions.txt)
python3.12 -m venv env && env/bin/pip install -e boltz-community

# Frozen source snapshots used by the A/B and accuracy scripts, e.g. stock and the current build
for c in stock:2d3f8ac j:6786dd7; do
  mkdir -p snap_${c%%:*} && git -C boltz-community archive ${c#*:} | tar -x -C snap_${c%%:*}
done
```

Run the battery guard (`bench/tools/battery_guard.sh`) during any long benchmark on a laptop.

## Reproducing the figures

```sh
cd bench/report_data
python self_rmsd.py   # needs the raw runs in bench/results (not committed)
python plots.py       # needs matplotlib and pandas; writes bench/report/fig/
```

`plots.py` only reads the CSVs in this directory, so it runs from a fresh clone.
