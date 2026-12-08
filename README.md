# Conformal Pose Forecasting for Human–Robot Collision Detection

A conformal-prediction pipeline built on top of the **SeS-GCN** pose forecaster from the ECCV 2022 paper *"Pose Forecasting in Industrial Human-Robot Collaboration"* ([arXiv](https://arxiv.org/abs/2208.07308), original repo: [AlessioSam/CHICO-PoseForecasting](https://github.com/AlessioSam/CHICO-PoseForecasting)).

The pipeline wraps the SeS-GCN predictions with joint-level conformal ellipsoids (Mahalanobis non-conformity, 375 quantile regressors) and a dynamic cylinder-inflation mechanism — producing calibrated uncertainty sets that are used for physical collision checking via the Flexible Collision Library (FCL). Several inflation variants are implemented: standard (ellipsoid-only), kinematic (velocity-based), and hemispherical (dynamic4).

---

## Pipeline at a glance

```
pipeline/extract_chico_preds.py   (preprocessing: SeS-GCN teacher → .pkl)
        ↓
Phase 1+2  data_prep.py            (BallTree, KNN features, Σ covariance)
Phase 2.5  score_extraction.py     (Mahalanobis non-conformity scores)
Phase 3    train_regressor.py      (375 quantile regressors, one per joint×horizon)
Phase 3.5  evaluate_fcl.py (val)   (FCL collision check on validation set)
Phase 4    test_inference.py       (inference on test pkl)
Phase 5    evaluate_fcl.py (test)  (FCL collision check on test set)
```

---

## Repository layout

```
.
├── main.py                         # Sole pipeline entrypoint
├── config/
│   └── config.yaml                 # All pipeline settings
│
├── pipeline/                       # Conformal-prediction contribution
│   ├── pipeline_utils.py           # Logging, paths, shared constants
│   ├── data_prep.py                # Phase 1+2: BallTree / KNN / covariance
│   ├── score_extraction.py         # Phase 2.5: non-conformity scores
│   ├── regressor_factory.py        # Quantile regressor factory (XGB, QRF, ...)
│   ├── train_regressor.py          # Phase 3: train + calibrate regressors
│   ├── test_inference.py           # Phase 4: test-set inference
│   ├── evaluate_fcl.py             # Phase 3.5 / 5: FCL collision evaluation
│   ├── evaluate_dynamic_pure.py    # CLI: kinematics-only ablation
│   ├── evaluate_model_default.py   # CLI: non-inflated baseline
│   └── extract_chico_preds.py      # CLI: preprocessing (SeS-GCN → .pkl)
│
├── results/                        # Experiment outputs (auto-generated)
│   ├── extract_results.py          # Aggregate logs → CSV
│   ├── plot_results.py             # Coverage / F1 plots
│   ├── plot_dynamic4.py            # Dynamic4 grid-search plots
│   ├── csv_results/                # Output of extract_results.py
│   ├── figures/                    # Output of plot_*.py
│   ├── offline_workspace/          # Cached BallTree / score artefacts
│   ├── single_experiment/          # Single-run outputs
│   └── batch_experiments/          # Batch-run outputs
│
├── visualizations/
│   ├── visualize_collision_cases.py  # Per-clip PNG / GIF renderer
│   ├── input/                        # Place test_results.pkl here
│   └── output/                       # Rendered cases
│
│ === From the original CHICO repository (only what the pipeline uses) ===
├── models/SeSGCN_teacher.py          # SeS-GCN teacher network
├── checkpoints/chico/chico_3d_25frames_Teacher  # its CHICO weights (10 -> 25 frames)
├── utils_chico/data_utils.py         # CHICO action lists
└── data/CHICO/dataset/               # put the raw CHICO dataset here
```

---

## Requirements & setup

Python 3.11 (see `.python-version`). Install dependencies with [uv](https://github.com/astral-sh/uv):

```bash
uv sync
```

GPU note: XGBoost (`device: "cuda"`), TabPFN, TabICLv2, and RealMLP all use CUDA. QRF and LightGBM run on CPU.

---

## Data & checkpoint matrix

| Artefact | Needed for | Where to put it | How to obtain |
|---|---|---|---|
| Raw CHICO `.pkl` per-action files | `extract_chico_preds.py` | `data/CHICO/dataset/<subject>/...` | [OneDrive link](https://univr-my.sharepoint.com/:f:/g/personal/federico_cunico_univr_it/Eh3Mau4d7WpLpP06TsMimzABKD344Bmy3xFFk473QlPrhA?e=rwLhhV) |
| SeS-GCN Teacher checkpoint `chico_3d_25frames_Teacher` | `extract_chico_preds.py` | `checkpoints/chico/chico_3d_25frames_Teacher` | Included (from the upstream CHICO release) |
| `chico_calib_extraction.pkl` (~433 MB, ~30 095 clips) | Pipeline calibration / validation (`config.yaml` → `val_data`) | **Repo root** | `python pipeline/extract_chico_preds.py --split calib` (subjects S00, S04) |
| `chico_extraction.pkl` (~879 MB, ~61 034 clips) | Pipeline test data (`config.yaml` → `test_data`) | **Repo root** | `python pipeline/extract_chico_preds.py --split test` (subjects S02, S03, S18, S19) |
| `scores_and_diags*.pkl`, `trained_regressors.pkl`, `val_results_bundle.pkl`, `test_results.pkl` | Internal pipeline artefacts | Auto-written under `results/<mode>/<exp_name>/` | **Auto-generated** by `python main.py` |
| `offline_workspace*.pkl` | Calibration features, scaler, residuals and covariances, shared by all runs | `results/offline_workspace/` | **Auto-generated** by `python main.py`; delete it if you regenerate the calibration pkl |
| `gt_collisions_cache.pkl`, `VAL_gt_collisions_cache.pkl` | Ground-truth collision cache (depends only on the data) | **Repo root** | **Auto-generated** by `python main.py`; delete them if you regenerate the extraction pkls |
| `visualizations/input/test_results.pkl` | Collision-case visualiser | `visualizations/input/` | Copy `results/<mode>/<exp_name>/test_results.pkl` here after a run |

---

## How to run

### Preprocessing (once, or when switching calibration/test split)

Run from the repository root:

```bash
python pipeline/extract_chico_preds.py --split calib   # -> chico_calib_extraction.pkl
python pipeline/extract_chico_preds.py --split test    # -> chico_extraction.pkl
```

### Main pipeline

```bash
# Edit config/config.yaml, then:
python main.py
```

Key config flags in `config/config.yaml`:

| Flag | Values | Effect |
|---|---|---|
| `experiment_mode` | `"single"` / `"batch"` | One run vs. Cartesian grid of hyperparameters |
| `active_model` | `"qrf"` / `"xgb"` / `"tabicl"` / … | Quantile regressor to use |
| `collision_tuning.mode` | `"standard"` / `"dynamic4"` / … | Cylinder-inflation variant |
| `pipeline_flags.collision_only` | `true` / `false` | Re-run Phase 5 only from an existing bundle |
| `pipeline_flags.skip_test_inference` | `true` / `false` | Train + val FCL only, skip test set |

### Standalone ablation scripts

```bash
python pipeline/evaluate_dynamic_pure.py --help   # kinematics-only baseline (no conformal)
python pipeline/evaluate_model_default.py --help  # non-inflated predictions baseline
```

---

## Visualisation & analysis

```bash
# Aggregate experiment logs into results/csv_results/
python results/extract_results.py

# Coverage / F1 comparison plots → results/figures/
python results/plot_results.py

# Dynamic4 grid-search plots → results/figures/
python results/plot_dynamic4.py

# Per-clip PNG / GIF collision scenes (requires visualizations/input/test_results.pkl)
uv run visualizations/visualize_collision_cases.py
uv run visualizations/visualize_collision_cases.py --tau 0.07 --max_cases 5
```

---

## Credits

The pose forecaster (SeS-GCN), its CHICO weights and the CHICO dataset come from
*Pose Forecasting in Industrial Human-Robot Collaboration*, A. Sampieri, G. D'Amely,
A. Avogaro, F. Cunico, G. Skenderi, F. Setti, M. Cristani, F. Galasso, ECCV 2022
([paper](https://arxiv.org/abs/2208.07308), [code](https://github.com/AlessioSam/CHICO-PoseForecasting),
[dataset](https://univr-my.sharepoint.com/:f:/g/personal/federico_cunico_univr_it/Eh3Mau4d7WpLpP06TsMimzABKD344Bmy3xFFk473QlPrhA?e=rwLhhV),
[video](https://youtu.be/BacKk_5XwQE)).
This repository keeps only the parts of that code used by the conformal pipeline; the SeS-GCN
training notebooks, the student model and the Human3.6M checkpoints are available in the original
repository.
