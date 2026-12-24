# ppbench: measurement harness and data for the zero-bubble feasibility condition

Reproducibility package for the manuscript

> D. A. Vuong, "A feasibility condition for zero-bubble pipeline-parallel training schedules and the measurement of the weight-gradient share", submitted to *Performance Evaluation* (Elsevier), 2026.

Author: Duc Anh Vuong (ORCID 0009-0007-2066-767X), Department of Computer Science,
Illinois Institute of Technology, Chicago, IL, USA. Contact: avuong3@hawk.illinoistech.edu

Version 1.0.0. Code: MIT licence. Data and figures: CC BY 4.0. See `LICENSE`.

## What is in this package

| Path | Contents | Used in the paper |
|---|---|---|
| `results_cpu/op_level.jsonl` | 49 operation-level configurations (primary protocol) | Sections 7.1 to 7.5 |
| `results_cpu/cpu_sweep.jsonl` | 33 block-level configurations (subtraction protocol) | Section 7.6 |
| `results_cpu/analysis.json` | every statistic quoted in the manuscript | Sections 6 and 7 |
| `results_cpu/cpu_env.json` | the machine the data were measured on | Section 5.4 |
| `figures_cpu/` | the six figures of the manuscript | Figures 1 to 6 |
| `scripts/00_selftest.py` | checks the closed forms and the measurement plumbing, no GPU needed | Section 3, Appendix A |
| `scripts/06_op_level.py` | operation-level measurement sweep | Section 7 |
| `scripts/05_cpu_sweep.py` | block-level (subtraction) measurement sweep | Section 7.6 |
| `scripts/07_cpu_analysis.py` | computes every statistic and draws every figure | Sections 6 and 7 |
| `ppbench/` | Python package: model, per-pass timing, configuration | all |

The published A100 profiles of Qi et al. (ICLR 2024, Appendix D, Table 9) that Section 6
analyses are embedded in `scripts/07_cpu_analysis.py` and reproduced in Appendix C of the manuscript.

## Reproduce the paper

Requirements: Python 3.9 or later, PyTorch 2.5 or later, NumPy, Matplotlib. No GPU and no network access are needed.

```bash
pip install torch numpy matplotlib

# 1. Recompute every statistic and figure from the released measurements (seconds)
python scripts/07_cpu_analysis.py

# 2. Verify the closed forms and the measurement plumbing
python scripts/00_selftest.py

# 3. Re-measure on your own machine (optional; minutes to hours, resumable)
python scripts/06_op_level.py  --grid all
python scripts/05_cpu_sweep.py --grid all     # comparison protocol
python scripts/07_cpu_analysis.py
```

Step 1 reproduces the numbers in the manuscript from the released data. Step 3 produces new
measurements: timings are hardware-specific, so the coefficients will differ from those in the
paper while the analysis is the same. Both sweeps take `--max-seconds` and append to their
output file, so they can be run in chunks.

Expected headline output of step 1:

```
CPU configurations      : 49  (34 trusted at spread <= 0.3)
measured w (all)        : 0.176 .. 1.313  (median 0.698)
zero bubble feasible    : 6/49 overall; 1/28 at S >= 512
published A100 profiles : 0/12 feasible, headroom 0.51..0.75
1/w = 1.125 + 0.555*S/d   R2=0.711  (vs R2=0.436 for w linear in S/d)
wgrad/dgrad at equal FLOPs: 0.58 .. 1.42
bf16 lowers w by        : 58 % (median of 6 paired shapes)
```

## Measurement environment of the released data

Intel Xeon processor at 2.10 GHz, 2 cores, 7 GiB RAM, Linux, Python 3.11.15, PyTorch 2.7.1,
AVX-512 including AVX-512-BF16 (`results_cpu/cpu_env.json`). All released measurements were taken on a CPU.

## Optional GPU extension (not used in the paper)

`scripts/01_env_check.py`, `scripts/02_profile_passes.py`, `scripts/03_analyze.py`,
`scripts/99_pipeline_dryrun.py`, `ppbench/runner.py`, `run_all.sh` and `kaggle_ppbench.ipynb`
run the same per-pass profiling and PyTorch's pipeline schedules (`torch.distributed.pipelining`)
on GPUs. They need two or more GPUs plus the `datasets` and `transformers` packages. No result
in the manuscript comes from them; they are included so that the campaign can be repeated on accelerators.

## How to cite

Please cite the manuscript and this package (see `CITATION.cff`).
