# Measured data

| file | contents |
|---|---|
| `op_level.jsonl` | 49 operation-level configurations (primary protocol, Sections 7.1 to 7.5) |
| `cpu_sweep.jsonl` | 33 block-level configurations (subtraction protocol, Section 7.6 comparison) |
| `analysis.json` | every statistic quoted in the manuscript |
| `cpu_env.json` | the machine |

Headline: measured w = T_W/T_B spans 0.176-1.313 (median 0.698).
Zero bubble attainable in 6/49 configurations overall,
1/28 at S >= 512.
Published A100 profiles: 0/12 feasible.

Regenerate: python scripts/06_op_level.py --grid all && python scripts/07_cpu_analysis.py
