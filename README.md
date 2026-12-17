# AFM force curve reconstruction

**Microscopy Hackathon 3 · Challenge 1.14 · Nanosurf**

Recover densely sampled force curves from sparse, uniformly spaced measurements using supervised spatial regression and convolutional learning. The spatial (XY) grid is retained in full.

[Read the two-page report](report.pdf) · [Open the reproducibility notebook](reproduce.ipynb)

## Main results

Seven compatible PS-LDPE scans (512 × 512 pixels, 612 force samples per cycle at 4.9 kHz) were evaluated by leave-one-scan-out validation. We compared six methods at 30 retained-point densities. All methods preserve measured values exactly.

| Retained samples | Data removed | Sample compression | Best median relative RMS error | PCHIP | Highest-curvature 1% MAE: learned vs PCHIP |
|---:|---:|---:|---|---:|---:|
| 100 / 612 | 83.66% | 6.12× | **1.46%** · spatial ridge | 1.94% | **135 vs 300 pN** |
| 25 / 612 | 95.92% | 24.48× | **9.85%** · spatial CNN | 24.13% | **987 vs 3,635 pN** |

![Whole-curve compression sweep and sharp-feature comparison](results/overview.png)

Interpolation is already effective for overall curve shape at moderate compression. The learned methods are particularly beneficial at sharp features: spatial ridge reduces the median MAE in the highest-curvature 1% of missing positions by **55%** at 83.7% removal, and the spatial CNN reduces it by **73%** at 95.9% removal. Both beat PCHIP on all seven scans in their respective subsets. The percentage reductions compare scan-median MAEs, not the median of paired fractional reductions.

Spatial ridge also reduces the median full-map MAE of force-derived measurements at 100 retained points:

| Measurement | Directly from sparse data | After reconstruction |
|---|---:|---:|
| Retraction minimum | 45 pN | **33 pN** |
| Approach maximum | 102 pN | **87 pN** |
| Cycle mean | 28 pN | **14 pN** |

These are retrospective undersampling results, not measurements at higher physical actuation rates. Median error improvements are not universal across scans.

## Repository layout

```text
afm_reconstruction/
  data.py                    NHF loading, force calibration, checksums
  benchmark.py               shared sampling, models and evaluation
  compression_sweep.py       30-density benchmark and force maps
  full_field.py              full-field six-method validation at 100 points
  precision.py               pointwise error and curvature at 100 or 25 points
data/
  manifest.json              original input filenames, sizes and SHA-256 hashes
  README.md                  data preparation
results/
  compression_sweep/         1,260 per-scan scores and force-map metrics
  full_field_100/            full-field reconstruction metrics
  precision_100/             missing-point, curvature and paired comparisons
  precision_25/              missing-point, curvature and paired comparisons
  overview.png               figure generated from the archived CSVs
report.pdf                   final two-page scientific report
reproduce.ipynb              interactive reproduction and result audit
reproduce.py                 full experiment runner
verify_results.py            audit archived or reproduced scores
plot_results.py              regenerate overview figure
requirements.txt             main dependencies
requirements-notebook.txt    Jupyter interface and kernel
environment-lock.txt         original complete Python package freeze
```

Only experiments supporting the final submission are included. Original scores and summaries are preserved; their directories and the research modules have been renamed for clarity without changing the model algorithms.

## Start here: Jupyter notebook

The main entry point is [reproduce.ipynb](reproduce.ipynb). The notebook explains the protocol, audits and visualises the archived results, verifies the original inputs, and runs all four final experiments from scratch when switched to reproduction mode.

After creating the Python environment below, install the notebook dependencies:

```bash
python -m pip install -r requirements-notebook.txt
python -m jupyterlab
```

Open `reproduce.ipynb` in the repository root. The default `MODE = "audit"` needs no raw data or GPU. To reproduce the complete experiments, place the NHF data as instructed, set `MODE = "reproduce"`, choose the prepared environment kernel, and use **Run All**. Allow about 45 minutes on the original GPU plus data verification and disk I/O. Select a fresh output directory for each run.

## Quick audit (no dataset or GPU required)

Run with Python 3.12:

```bash
python verify_results.py
```

This checks the archived benchmark grid (30 densities × 7 scans × 6 methods), each training split, scan medians, sharp-feature comparisons and full-map property medians.

## Reproduce the experiments

### 1. Environment

The original experiments used Python 3.12.10 and PyTorch 2.9.1 with CUDA 12.8 on Windows. Set up an environment in the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
```

Use a PyTorch build compatible with your GPU and driver; CPU-only execution is supported but substantially slower. The code selects CUDA when available. `environment-lock.txt` records the exact original package versions. GPU kernels and software versions may affect numerical reproducibility.

### 2. Data

Obtain the original challenge example NHF files from the Nanosurf challenge organizers. Place the nine originals in `data/raw/`, with their exact filenames. See [the data guide](data/README.md) and [input manifest](data/manifest.json).

```bash
python reproduce.py verify
```

The runner validates sizes and SHA-256 hashes before training. Seven compatible acquisitions are selected automatically; the other two are excluded due to different drive rates and sampling densities. Raw data are not redistributed.

### 3. Run

```bash
python reproduce.py all
```

The stage-specific commands are:

| Command | Experiment | Original GPU runtime |
|---|---|---:|
| `python reproduce.py sweep` | 30 densities and full-field force-property maps | ~31 min |
| `python reproduce.py full` | All six methods at 100 points, all spatial pixels | ~8.5 min |
| `python reproduce.py precision100` | Missing-point tails and curvature at 100 points | ~3 min |
| `python reproduce.py precision25` | Missing-point tails and curvature at 25 points | ~3 min |

Outputs go into `reproduced/` by default, leaving the reference results unchanged. Use `--out another_directory` to repeat a run. At least 10 GB of free storage beyond the approximately 4.95 GB inputs and ample RAM are recommended; fold predictions and weights are generated locally.

To audit the reproduced output and regenerate the overview figure:

```bash
python verify_results.py --results reproduced
python plot_results.py --results reproduced
```

The overview uses the bundled archived metrics by default. The audit checks the reference claims; if a new training run differs in model rankings or paired wins, report that difference rather than treating it as identical.

## Methods and evaluation

**Sampling.** For a retained-point budget k, the common sampling indices are obtained by rounding k evenly spaced positions from 0 to 611, including endpoints. Each XY pixel uses the same sampling mask. Reconstructed values replace only missing positions.

**Training and validation.** The seven compatible scans (S03–S09) are each held out in turn. Training samples 4,096 interior centres per training scan (24,576 across six scans); evaluation uses 8,192 fixed interior centres per held-out scan. Full-field validation evaluates all 262,144 pixels and replicates sparse edge neighbours. Standardisation and learned parameters are fitted on training data only.

**Models.**

| Method | Input and estimation |
|---|---|
| Training mean | Mean full curve of training scans at missing indices |
| Linear | Linear interpolation through retained values |
| PCHIP | Shape-preserving piecewise cubic Hermite interpolation |
| Ridge | Standardised retained centre-curve samples |
| Spatial ridge | Centre samples plus mean of four cardinal neighbours |
| Spatial CNN | Ridge residual predicted from a 3×3 sparse neighbourhood; spatiotemporal convolutions, 12 AdamW epochs |

Ridge regularisation is 0.001 times training size after standardisation.

**Metrics.** Relative RMS error is 100 × RMS(prediction − reference) / RMS(reference), computed across all force values within each scan; observed samples have zero reconstruction error. Hidden MAE and RMSE use only missing samples. Results report equal-weight medians across the seven held-out scans.

For sharp-feature evaluation, rank missing positions by the magnitude of the reference curve's second derivative (11-point, degree-3 Savitzky–Golay filter). The 99th-percentile subset is selected separately per scan and shared across methods. The complete held-out curves are used only for evaluation. This is a cycle-index curvature proxy, not geometric arc-length curvature.

The force maps measure retraction minimum (second half of the cycle), approach maximum (first half), and cycle mean. Values computed from the direct sparse samples and reconstructed curves are compared with the full reference. Reported map MAEs are scan medians of pixel MAEs.

## Limitations

- Acquisitions were digitally undersampled at the original 4.9 kHz actuation rate. Genuine higher-speed acquisition may change the force-curve physics.
- The seven compatible scans share material and acquisition settings. Transfer to independent materials, specimens and probes has not been validated; scans are not necessarily independent specimens.
- Relative whole-curve RMS can hide local errors. Curvature is a retrospective reference-defined evaluation criterion.
- Force-sample reduction is not a measured NHF file-size ratio and does not establish acquisition speedup.
- Force extrema and cycle averages are force summaries, not calibrated modulus or fitted adhesion parameters.

**Data availability:** Nanosurf challenge 1.14 example data, available from the organizers. The exact input manifest is included. Raw data and large model checkpoints are not included; checkpoints can be regenerated by running the precision stages.
