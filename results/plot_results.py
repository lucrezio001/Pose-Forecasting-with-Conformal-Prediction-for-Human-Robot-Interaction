"""
plot_results.py
===============
Generates comparative plots for the results chapter.
Input:  csv_results/  (produced by extract_results.py)
Output: figures/

Usage:
    python plot_results.py
    python plot_results.py --csv_dir /path --out_dir /path
"""

import os
import csv
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(SCRIPT_DIR, "csv_results")
DEFAULT_OUT = os.path.join(SCRIPT_DIR, "figures")
DPI = 150

# ─── Ground-truth reference (model_default_results.txt) ───────────────────────
GT_PRECISION = 0.7531
GT_RECALL    = 0.5470
GT_F1        = 0.6337

MODEL_COLORS  = {"QRF": "steelblue", "XGBoost": "darkorange", "TabICL": "seagreen"}
MODEL_MARKERS = {"QRF": "o", "XGBoost": "s", "TabICL": "^"}
HORIZONS_MS   = [80, 160, 320, 400, 560, 720, 880, 1000]
JOINT_NAMES   = [
    "Pelvis", "R_Hip", "R_Knee", "R_Ankle",
    "L_Hip", "L_Knee", "L_Ankle",
    "Head", "Neck",
    "R_Shoulder", "R_Elbow", "R_Wrist",
    "L_Shoulder", "L_Elbow", "L_Wrist",
]


# ─────────────────────────────────────────────────────────────────────────────
# UTILS
# ─────────────────────────────────────────────────────────────────────────────
def load_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))

def flt(v):
    return float(v) if v not in (None, "", "None") else None

def savefig(out_dir, name):
    path = os.path.join(out_dir, name)
    plt.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {name}")

def aggregate(rows, key_fields, value_fields):
    """Mean of value_fields grouped by key_fields (ignores None)."""
    buckets = defaultdict(list)
    for r in rows:
        key = tuple(r[k] for k in key_fields)
        buckets[key].append(r)
    result = []
    for key, group in sorted(buckets.items()):
        entry = dict(zip(key_fields, key))
        for vf in value_fields:
            vals = [flt(r[vf]) for r in group if flt(r[vf]) is not None]
            entry[vf] = np.mean(vals) if vals else None
        result.append(entry)
    return result

def is_tabicl4000(r):
    """True if row is a TabICL experiment with sample_size=4000."""
    return r["model"] == "TabICL" and str(r.get("sample_size", "")) == "4000"

def filter_for_collision(rows):
    """Keep QRF, XGBoost (all), TabICL ss=4000 only."""
    return [r for r in rows if r["model"] != "TabICL" or is_tabicl4000(r)]

def best_config_per_model(rows_summary, alpha=0.1):
    """Return {model: best_row} at given alpha. TabICL restricted to ss=4000."""
    best = {}
    for r in rows_summary:
        if flt(r["alpha"]) != alpha:
            continue
        if r["model"] == "TabICL" and not is_tabicl4000(r):
            continue
        model = r["model"]
        cov   = flt(r["val_coverage_pct"])
        if cov is None:
            continue
        if model not in best or abs(cov - 90) < abs(flt(best[model]["val_coverage_pct"]) - 90):
            best[model] = r
    return best

def xticks_target_coverage():
    alphas = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    # round() before int() avoids floating-point truncation (e.g. 1-0.9 = 0.09999...)
    return [1 - a for a in alphas], [f"{int(round((1-a)*100))}%" for a in alphas]


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 1 — Collision metrics vs Alpha  (QRF / XGBoost / TabICL-4000 + GT ref)
# ─────────────────────────────────────────────────────────────────────────────
def plot_collision_vs_alpha(rows, out_dir, show_gt=False):
    rows_f = filter_for_collision(rows)
    agg = aggregate(rows_f, ["model", "alpha"],
                    ["test_precision", "test_recall", "test_f1"])

    gt_vals = {
        "test_precision": GT_PRECISION,
        "test_recall":    GT_RECALL,
        "test_f1":        GT_F1,
    }
    gt_labels = {
        "test_precision": f"GT Precision = {GT_PRECISION:.4f}",
        "test_recall":    f"GT Recall = {GT_RECALL:.4f}",
        "test_f1":        f"GT F1 = {GT_F1:.4f}",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    metrics = [
        ("test_precision", "Precision"),
        ("test_recall",    "Recall"),
        ("test_f1",        "F1 Score"),
    ]
    xt, xl = xticks_target_coverage()

    for ax, (metric, label) in zip(axes, metrics):
        by_model = defaultdict(list)
        for r in agg:
            by_model[r["model"]].append(
                (float(r["alpha"]), flt(r[metric]))
            )
        for model, pts in sorted(by_model.items()):
            pts = sorted(pts)
            ax.plot([1 - p[0] for p in pts], [p[1] for p in pts],
                    color=MODEL_COLORS[model],
                    marker=MODEL_MARKERS[model],
                    linewidth=2, markersize=6, label=model)

        # Ground-truth horizontal reference (optional)
        if show_gt:
            ax.axhline(gt_vals[metric], color="crimson", linestyle=":",
                       linewidth=1.8, label=gt_labels[metric])

        ax.set_xlabel("Target Coverage (1 - alpha)")
        ax.set_ylabel(label)
        ax.set_title(f"{label} vs. Target Coverage (Test set)")
        ax.set_xticks(xt)
        ax.set_xticklabels(xl)
        # Dynamic y-axis: show ALL points with 10% padding around min/max
        all_vals = [p[1] for pts in by_model.values() for p in pts if p[1] is not None]
        if all_vals:
            y_min, y_max = min(all_vals), max(all_vals)
            margin = max((y_max - y_min) * 0.10, 0.01)
            ax.set_ylim(max(0, y_min - margin), min(1.0, y_max + margin))
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    savefig(out_dir, "collision_metrics_vs_alpha.png")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 2 — Coverage heatmap: 3 models in one figure (alpha=0.1)
# ─────────────────────────────────────────────────────────────────────────────
def plot_coverage_heatmap(rows_summary, rows_temporal, out_dir):
    best = best_config_per_model(rows_summary, alpha=0.1)

    model_order = ["QRF", "XGBoost", "TabICL"]
    model_order = [m for m in model_order if m in best]

    mat = []
    ylabels = []
    for model in model_order:
        exp  = best[model]["exp_name"]
        data = sorted(
            [r for r in rows_temporal if r["exp_name"] == exp],
            key=lambda r: int(r["horizon_ms"])
        )
        covs = [flt(r["coverage_pct"]) for r in data]
        mat.append(covs)
        ylabels.append(model)

    mat = np.array(mat)   # (3, 8)

    fig, ax = plt.subplots(figsize=(10, 3.5))
    im = ax.imshow(mat, cmap=plt.cm.RdYlGn, vmin=80, vmax=100, aspect="auto")
    plt.colorbar(im, ax=ax, label="Coverage (%)")

    ax.set_xticks(range(len(HORIZONS_MS)))
    ax.set_xticklabels([f"{h}ms" for h in HORIZONS_MS])
    ax.set_yticks(range(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=10)
    ax.set_xlabel("Prediction Horizon")
    ax.set_title("Coverage (%) by Horizon and Model (alpha=0.1)")

    for row_i, covs in enumerate(mat):
        for col_i, cov in enumerate(covs):
            ax.text(col_i, row_i, f"{cov:.1f}%", ha="center", va="center",
                    fontsize=8.5,
                    color="black" if 81 < cov < 99 else "white")

    plt.tight_layout()
    savefig(out_dir, "coverage_heatmap_all_models.png")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 3 — Inference time: QRF / XGBoost / TabICL-4000 (bar + log)
# ─────────────────────────────────────────────────────────────────────────────
def plot_inference_time(rows, out_dir):
    rows_f = filter_for_collision(rows)   # TabICL only ss=4000
    model_data = defaultdict(list)
    for r in rows_f:
        v = flt(r["inf_per_clip_ms"])
        if v is not None:
            model_data[r["model"]].append(v)

    order = [m for m in ["QRF", "XGBoost", "TabICL"] if m in model_data]
    means  = [np.mean(model_data[m]) for m in order]
    stds   = [np.std(model_data[m])  for m in order]
    colors = [MODEL_COLORS[m] for m in order]
    labels = ["QRF", "XGBoost", "TabICL\n(ss=4000)"]

    fig, ax = plt.subplots(figsize=(6, 5.5))
    bars = ax.bar(labels, means, yerr=stds, capsize=5,
                  color=colors, edgecolor="white", linewidth=0.8, alpha=0.85)
    ax.set_yscale("log")
    ax.set_ylabel("Avg inference per clip (ms, log scale)", fontsize=10)
    ax.set_title("Inference Time per Clip by Model", fontsize=11, pad=20)
    ax.axhline(40, color="red", linestyle="--", linewidth=1.5,
               label="40 ms real-time budget (25 fps)")
    ax.legend(fontsize=9, loc="upper left")

    # Place text labels inside bars near the top to avoid overflow
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, mean / 1.15,
                f"{mean:.2f} ms", ha="center", va="top", fontsize=9.5,
                fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.6))

    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    savefig(out_dir, "inference_time_comparison.png")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 4 — TabICL inference time by sample size (2000 / 4000 / 8000)
# ─────────────────────────────────────────────────────────────────────────────
def plot_tabicl_inference_by_samplesize(rows, out_dir):
    ss_vals = ["2000", "4000", "8000"]
    ss_data = {ss: [] for ss in ss_vals}
    for r in rows:
        if r["model"] != "TabICL":
            continue
        ss = str(r.get("sample_size", ""))
        if ss in ss_data:
            v = flt(r["inf_per_clip_ms"])
            if v is not None:
                ss_data[ss].append(v)

    labels = [f"ss={ss}" for ss in ss_vals if ss_data[ss]]
    means  = [np.mean(ss_data[ss]) for ss in ss_vals if ss_data[ss]]
    stds   = [np.std(ss_data[ss])  for ss in ss_vals if ss_data[ss]]
    colors = ["#4caf50", "#2e7d32", "#1b5e20"][:len(labels)]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(labels, means, yerr=stds, capsize=5,
                  color=colors, edgecolor="white", linewidth=0.8)
    ax.set_ylabel("Avg inference per clip (ms)")
    ax.set_title("TabICL Inference Time by Sample Size")
    ax.axhline(40, color="red", linestyle="--", linewidth=1.5,
               label="40 ms real-time budget")
    ax.legend(fontsize=9)
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, mean + 0.5,
                f"{mean:.1f} ms", ha="center", va="bottom", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    savefig(out_dir, "tabicl_inference_by_samplesize.png")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 5 — Physical uncertainty per coordinate (TabICL-4000, alpha=0.1)
#           One figure per axis: X, Y, Z
#           Two bar groups per joint: 80ms and 1000ms
# ─────────────────────────────────────────────────────────────────────────────
def plot_physical_uncertainty_by_axis(rows_summary, rows_physical, out_dir):
    # Find TabICL-4000, alpha=0.1
    tabicl_row = None
    for r in rows_summary:
        if flt(r["alpha"]) == 0.1 and is_tabicl4000(r):
            if tabicl_row is None or abs(flt(r["val_coverage_pct"]) - 90) < \
               abs(flt(tabicl_row["val_coverage_pct"]) - 90):
                tabicl_row = r
    if tabicl_row is None:
        print("  [WARN] No TabICL ss=4000 row found — skipping physical uncertainty")
        return

    exp = tabicl_row["exp_name"]
    phys_80   = sorted(
        [r for r in rows_physical if r["exp_name"] == exp and int(r["horizon_ms"]) == 80],
        key=lambda r: int(r["joint_idx"])
    )
    phys_1000 = sorted(
        [r for r in rows_physical if r["exp_name"] == exp and int(r["horizon_ms"]) == 1000],
        key=lambda r: int(r["joint_idx"])
    )

    n = len(JOINT_NAMES)
    x = np.arange(n)
    bar_w = 0.35

    axes_map = [
        ("delta_x_cm", "X", "steelblue"),
        ("delta_y_cm", "Y (height)", "darkorange"),
        ("delta_z_cm", "Z (depth)", "seagreen"),
    ]

    for col, axis_label, color_80 in axes_map:
        color_1000 = tuple(min(1.0, c * 0.6) for c in matplotlib.colors.to_rgb(color_80))

        v80   = [flt(r[col]) or 0 for r in phys_80]
        v1000 = [flt(r[col]) or 0 for r in phys_1000]

        fig, ax = plt.subplots(figsize=(13, 4.5))
        ax.bar(x - bar_w / 2, v80,   bar_w, label="80 ms",
               color=color_80,   alpha=0.9, edgecolor="white", linewidth=0.5)
        ax.bar(x + bar_w / 2, v1000, bar_w, label="1000 ms",
               color=color_1000, alpha=0.9, edgecolor="white", linewidth=0.5)

        ax.set_xticks(x)
        ax.set_xticklabels([f"{i}\n{jn}" for i, jn in enumerate(JOINT_NAMES)],
                           fontsize=7.5)
        ax.set_ylabel(f"Physical Uncertainty +/-{axis_label} (cm)")
        ax.set_title(
            f"Physical Uncertainty +/-{axis_label} (cm) per Joint — TabICL ss=4000, alpha=0.1"
        )
        ax.legend(fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        col_key = col.split("_")[1]  # x / y / z
        savefig(out_dir, f"physical_uncertainty_{col_key}_tabicl4000.png")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main(csv_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    rows_summary  = load_csv(os.path.join(csv_dir, "results_summary.csv"))
    rows_temporal = load_csv(os.path.join(csv_dir, "results_temporal.csv"))
    rows_physical = load_csv(os.path.join(csv_dir, "results_physical.csv"))

    print(f"Loaded: {len(rows_summary)} experiments, "
          f"{len(rows_temporal)} temporal rows, "
          f"{len(rows_physical)} physical rows")
    print(f"Output: {out_dir}\n")

    print("[1] Collision Metrics vs Alpha (QRF / XGBoost / TabICL-4000)")
    plot_collision_vs_alpha(rows_summary, out_dir, show_gt=False)

    print("[2] Coverage Heatmap — all 3 models in one figure")
    plot_coverage_heatmap(rows_summary, rows_temporal, out_dir)

    print("[3] Inference Time — QRF / XGBoost / TabICL-4000")
    plot_inference_time(rows_summary, out_dir)

    print("[4] TabICL Inference Time by Sample Size (2000 / 4000 / 8000)")
    plot_tabicl_inference_by_samplesize(rows_summary, out_dir)

    print("[5] Physical Uncertainty per axis X/Y/Z — TabICL-4000 only")
    plot_physical_uncertainty_by_axis(rows_summary, rows_physical, out_dir)

    print(f"\nDone. {len(os.listdir(out_dir))} figures in: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_dir", default=DEFAULT_CSV)
    parser.add_argument("--out_dir", default=DEFAULT_OUT)
    args = parser.parse_args()
    main(args.csv_dir, args.out_dir)
