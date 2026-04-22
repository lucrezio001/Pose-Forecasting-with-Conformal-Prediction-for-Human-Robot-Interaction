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
├── scratchpad/                     # Archived scratch artefacts
│
│ === Original CHICO upstream (untouched) ===
├── models/
├── utils/
├── utils_chico/
├── checkpoints/
├── data/
├── images/
├── main_teacher.ipynb
└── main_student.ipynb
```

---

## Requirements & setup

Python 3.10+. Install dependencies with [uv](https://github.com/astral-sh/uv):

```bash
uv sync
```

GPU note: XGBoost (`device: "cuda"`), TabPFN, TabICLv2, and RealMLP all use CUDA. QRF and LightGBM run on CPU.

---

## Data & checkpoint matrix

| Artefact | Needed for | Where to put it | How to obtain |
|---|---|---|---|
| Raw CHICO `.pkl` per-action files | `extract_chico_preds.py` and the two notebooks | `data/CHICO/dataset/<subject>/...` | [OneDrive link](https://univr-my.sharepoint.com/:f:/g/personal/federico_cunico_univr_it/Eh3Mau4d7WpLpP06TsMimzABKD344Bmy3xFFk473QlPrhA?e=rwLhhV) |
| SeS-GCN Teacher checkpoint `chico_3d_25frames_Teacher` | `extract_chico_preds.py` and notebooks | `checkpoints/chico/chico_3d_25frames_Teacher` (+ masks under `checkpoints/chico/masks/`) | Upstream CHICO release |
| `chico_calib_extraction.pkl` (~433 MB, ~8 400 clips) | Pipeline calibration / validation (`config.yaml` → `val_data`) | **Repo root** | `python pipeline/extract_chico_preds.py` with subjects `['S00', 'S04']` and `OUTPUT_FILE='chico_calib_extraction.pkl'` |
| `chico_extraction.pkl` (~879 MB, ~61 034 clips) | Pipeline test data (`config.yaml` → `test_data`) | **Repo root** | `python pipeline/extract_chico_preds.py` with the test-split subjects and `OUTPUT_FILE='chico_extraction.pkl'` |
| `offline_workspace*.pkl`, `scores_and_diags*.pkl`, `trained_regressors.pkl`, `val_results_bundle.pkl`, `test_results.pkl`, `*gt_collisions_cache.pkl` | Internal pipeline artefacts | Auto-written under `results/<mode>/<exp_name>/` | **Auto-generated** by `python main.py` |
| `visualizations/input/test_results.pkl` | Collision-case visualiser | `visualizations/input/` | Copy `results/<mode>/<exp_name>/test_results.pkl` here after a run |

---

## How to run

### Preprocessing (once, or when switching calibration/test split)

```bash
python pipeline/extract_chico_preds.py
```

Edit `SUBJECTS` and `OUTPUT_FILE` at the top of the script to switch between calibration and test splits.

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

## Original CHICO paper

<h3 align="center">European Conference on Computer Vision 2022</h3>
<h1 align="center">Pose Forecasting in Industrial Human-Robot Collaboration</h1>

<div align="center">
Alessio Sampieri, Guido D'Amely, Andrea Avogaro, Federico Cunico, Geri Skenderi, Francesco Setti, Marco Cristani, and Fabio Galasso.
</div>

<h2 align="center">Abstract</h2>
<div align="center">
<p>
Pushing back the frontiers of collaborative robots in industrial environments, we propose a new Separable-Sparse Graph Convolutional Network (SeS-GCN) for pose forecasting. For the first time, SeS-GCN bottlenecks the interaction of the spatial, temporal and channel-wise dimensions in GCNs, and it learns sparse adjacency matrices by a teacher-student framework.
Compared to the state-of-the-art, it only uses 1.72% of the parameters and it is ~4 times faster, while still performing comparably in forecasting accuracy on Human3.6M at 1 second in the future, which enables cobots to be aware of human operators.
As a second contribution, we present a new benchmark of Cobots and Humans in Industrial COllaboration (CHICO).
CHICO includes multi-view videos, 3D poses and trajectories of 20 human operators and cobots, engaging in 7 realistic industrial actions. Additionally, it reports 226 genuine collisions, taking place during the human-cobot interaction.
We test SeS-GCN on CHICO for two important perception tasks in robotics: human pose forecasting, where it reaches an average error of 85.3 mm (MPJPE) at 1.00 sec in the future with a run time of 2.3 msec, and collision detection, by comparing the forecasted human motion with the known cobot motion, obtaining an F1-score of 0.64.
</p>
</div>

![](images/Teaser_HRC.png)

<h3 align="center">
<b>Read the <a href="https://arxiv.org/abs/2208.07308">Paper</a>!</b>
</h3>

<h3 align="center">
<b>Download the dataset <a href="https://univr-my.sharepoint.com/:f:/g/personal/federico_cunico_univr_it/Eh3Mau4d7WpLpP06TsMimzABKD344Bmy3xFFk473QlPrhA?e=rwLhhV">here</a>!</b>
</h3>

<h3 align="center">
<b>Watch the <a href="https://youtu.be/BacKk_5XwQE">Video</a>!</b>
</h3>
