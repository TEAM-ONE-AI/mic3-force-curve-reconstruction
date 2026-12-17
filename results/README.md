# Reference results

These are the original evaluation tables from the final experiments. Values are not regenerated for this repository. Only the overview image is regenerated from the CSVs.

| Directory | Important tables |
|---|---|
| `compression_sweep/` | `scores.csv` (30 × 7 × 6 per-scan scores); `medians.csv`; `paired.csv`, `crossover.csv`; `feature_scores.csv`, `feature_medians.csv` (full-map force summaries) |
| `full_field_100/` | `full_scores.csv`, `full_medians.csv` (all six methods across seven full scans) |
| `precision_100/`, `precision_25/` | `scores.csv`, `medians.csv` (including hidden and spatial-contrast metrics); `point_tails.csv`, `tail_medians.csv`; `curvature.csv`, `curvature_medians.csv`; `paired_scans.csv`, `paired_summary.csv` |

Each directory contains the original experiment's input manifest, acquisition metadata and status summary. The precision directories also contain method notes.

`relative_error_pct` is whole-curve relative RMS error, including the retained positions (which have zero reconstruction error). Force errors ending in `_pN` are in piconewtons. Curvature rows use the specified quantile of reference-only absolute smoothed second derivative; the subset is shared across methods. Paired significance tests are exploratory, not proof of independent-specimen generalization.

Run `python verify_results.py` from the repository root to verify the archived numerical comparisons. Run `python plot_results.py` to regenerate the overview.
