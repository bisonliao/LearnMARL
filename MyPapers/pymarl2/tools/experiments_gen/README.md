# KAN-QMIX experiment section generator

This folder contains a reusable generator for the interpretability-focused
`experiments.tex` section.

Given one completed TensorBoard run and one `edge_curves` directory, the script:

- reads TensorBoard scalars such as `test_battle_won_mean`,
  `interpret/monotone_grad_min`, and agent-level `credit/*` tags;
- reads `edge_curves/t_*.npz` files containing `q_grid` and `edge_values`;
- writes PDF figures under the paper figure directory;
- writes a self-contained `experiments.tex` section;
- optionally compiles a standalone `experiments.pdf` preview with `latexmk`.

## Quick use

From the repository root:

```bash
python tools/experiments_gen/generate_experiments.py \
  --tb-run-dir results/tb_logs/kan_qmix_harder__2s3z__seed=42__2026-06-15_08-36-24 \
  --edge-dir results/interpret/kan_qmix_harder__2s3z__seed=42__2026-06-15_08-36-24/edge_curves \
  --paper-dir KAN_QMIX_ICML \
  --command "python src/main.py --config=kan_qmix_harder --env-config=sc2 with env_args.map_name=2s3z t_max=1000000 seed=42" \
  --spline-knots 9 \
  --compile-pdf
```

Outputs:

- `KAN_QMIX_ICML/experiments.tex`
- `KAN_QMIX_ICML/experiments_summary.json`
- `KAN_QMIX_ICML/experiments.pdf` when `--compile-pdf` is used
- `KAN_QMIX_ICML/figures/<prefix>_learning.pdf`
- `KAN_QMIX_ICML/figures/<prefix>_credit.pdf`
- `KAN_QMIX_ICML/figures/<prefix>_edge_residuals.pdf`
- `KAN_QMIX_ICML/figures/<prefix>_edge_slope_variability.pdf`

## Prompt template for Codex

You can ask Codex:

```text
Use tools/experiments_gen/generate_experiments.py to refresh the KAN-QMIX
interpretability experiments section from this run:
TB run dir: <results/tb_logs/...>
edge curves dir: <results/interpret/.../edge_curves>
training command: <optional exact command>
paper dir: KAN_QMIX_ICML
Compile experiments.pdf if possible.
```

## Required input format

The TensorBoard run must contain at least:

- `test_battle_won_mean`
- `test_return_mean`
- `interpret/monotone_grad_min`
- `interpret/monotone_grad_mean`
- `credit/grad_agent_entropy`
- `credit/agent_<i>/grad_mean`
- `credit/agent_<i>/grad_std`
- `credit/agent_<i>/grad_max`
- `credit/agent_<i>/alpha_mean`
- `credit/agent_<i>/edge_range`

The `edge_curves` directory must contain `t_*.npz` snapshots with:

- `q_grid`
- `edge_values` shaped as `(points, agents, hidden_channels)`

## Notes

- The generated section is intentionally a single-run interpretability case
  study. It avoids claims about baseline superiority or multi-seed robustness.
- The script uses `\path{...}` for long commands and run identifiers to reduce
  LaTeX overfull-line warnings.
- The generated `experiments.tex` is a section fragment. To include it in the
  main paper, manually replace the placeholder experiments section with
  `\input{experiments}`.
