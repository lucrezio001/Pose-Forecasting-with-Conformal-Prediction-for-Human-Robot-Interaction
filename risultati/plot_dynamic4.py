"""
plot_dynamic4.py
================
Grafici per i risultati del dynamic enlargement (dynamic4).
Input:  batch_experiments/<exp_folder>/grid_search_dynamic4.csv
Output: figures/

Utilizzo:
    python plot_dynamic4.py
    python plot_dynamic4.py --batch_dir /path --out_dir /path
"""

import os
import re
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
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BATCH = os.path.join(SCRIPT_DIR, "batch_experiments")
DEFAULT_OUT   = os.path.join(SCRIPT_DIR, "figures")
DPI = 150

# ─────────────────────────────────────────────────────────────────────────────
# STYLE (coerente con plot_results.py)
# ─────────────────────────────────────────────────────────────────────────────
MODEL_COLORS  = {"QRF": "steelblue", "XGBoost": "darkorange", "TabICL": "seagreen"}
MODEL_MARKERS = {"QRF": "o",         "XGBoost": "s",           "TabICL": "^"}
MODEL_ORDER   = ["QRF", "XGBoost", "TabICL"]

TAU_VALUES  = [0.03, 0.07, 0.15]
TAU_COLORS  = {0.03: "#2ca02c", 0.07: "#ff7f0e", 0.15: "#d62728"}
TAU_MARKERS = {0.03: "o",       0.07: "s",       0.15: "^"}

GT = {"precision": 0.7531, "recall": 0.5470, "f1": 0.6337}

# ─────────────────────────────────────────────────────────────────────────────
# UTILS
# ─────────────────────────────────────────────────────────────────────────────
def flt(v):
    return float(v) if v not in (None, "", "None") else None

def savefig(out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    plt.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {name}")

def set_ylim_metric(ax, vals):
    """Adaptive y-axis with hard cap at [0, 1]."""
    clean = [v for v in vals if v is not None]
    if not clean:
        ax.set_ylim(0, 1)
        return
    y_min, y_max = min(clean), max(clean)
    margin = max((y_max - y_min) * 0.10, 0.01)
    ax.set_ylim(max(0.0, y_min - margin), min(1.0, y_max + margin))

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
_FOLDER_RE = re.compile(
    r"^exp_(qrf|xgb|tabicl)_a([\d.]+)_",
    re.IGNORECASE
)
_MODEL_MAP = {"qrf": "QRF", "xgb": "XGBoost", "tabicl": "TabICL"}


def load_all(batch_dir):
    """
    Walk batch_dir, load grid_search_dynamic4.csv from each matching folder.
    Returns list of dicts with extra keys: model (str), alpha (float),
    tau (float), tanh_k (float), precision, recall, f1.

    Duplicates with same (model, alpha, tau, tanh_k) are averaged.
    """
    raw = defaultdict(list)  # key=(model, alpha, tau, tanh_k) → list of metric dicts

    for folder in os.listdir(batch_dir):
        m = _FOLDER_RE.match(folder)
        if not m:
            continue
        model_key = m.group(1).lower()
        alpha = float(m.group(2))
        model = _MODEL_MAP.get(model_key)
        if model is None:
            continue

        csv_path = os.path.join(batch_dir, folder, "grid_search_dynamic4.csv")
        if not os.path.isfile(csv_path):
            continue

        with open(csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                tau    = flt(row.get("tau"))
                tanh_k = flt(row.get("tanh_k"))
                prec   = flt(row.get("precision"))
                rec    = flt(row.get("recall"))
                f1     = flt(row.get("f1"))
                if tau is None:
                    continue
                key = (model, round(alpha, 2), round(tau, 4), round(tanh_k or 0, 4))
                raw[key].append({"precision": prec, "recall": rec, "f1": f1})

    # Average duplicates
    data = []
    for (model, alpha, tau, tanh_k), entries in raw.items():
        rec = {
            "model":  model,
            "alpha":  alpha,
            "tau":    tau,
            "tanh_k": tanh_k,
        }
        for metric in ("precision", "recall", "f1"):
            vals = [e[metric] for e in entries if e[metric] is not None]
            rec[metric] = float(np.mean(vals)) if vals else None
        data.append(rec)

    return data


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE A — Per ogni τ: precision / recall / F1 vs target coverage
# ─────────────────────────────────────────────────────────────────────────────
def plot_per_tau(data, tau_val, out_dir):
    """
    One figure per tau value.
    3 subplots: Precision | Recall | F1
    Lines: one per model (QRF, XGBoost, TabICL)
    X-axis: target coverage = 1 − α
    """
    subset = [r for r in data if abs(r["tau"] - tau_val) < 1e-6]
    if not subset:
        print(f"  No data for tau={tau_val}, skipping.")
        return

    metrics = [
        ("precision", "Precision"),
        ("recall",    "Recall"),
        ("f1",        "F1 Score"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle(fr"Dynamic Enlargement — $\tau = {tau_val}$", fontsize=13)

    for ax, (metric, label) in zip(axes, metrics):
        # GT reference
        ax.axhline(GT[metric], color="crimson", linestyle=":",
                   linewidth=1.6, label=f"GT {label} = {GT[metric]:.3f}", zorder=1)

        # One line per model
        for model in MODEL_ORDER:
            pts = sorted(
                [(r["alpha"], r[metric]) for r in subset
                 if r["model"] == model and r[metric] is not None],
                key=lambda x: x[0]
            )
            if not pts:
                continue
            xs = [1 - a for a, _ in pts]   # target coverage
            ys = [v        for _, v in pts]
            ax.plot(xs, ys,
                    color=MODEL_COLORS[model],
                    marker=MODEL_MARKERS[model],
                    linewidth=2, markersize=6,
                    label=model, zorder=2)

        ax.set_xlabel("Target Coverage (1 − α)")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.set_xticks([round(1 - a * 0.1, 1) for a in range(1, 10)])
        ax.invert_xaxis()   # higher coverage on the left (lower α)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        all_vals = [r[metric] for r in subset if r[metric] is not None] + [GT[metric]]
        set_ylim_metric(ax, all_vals)

    plt.tight_layout()
    tau_str = str(tau_val).replace(".", "")
    savefig(out_dir, f"dynamic4_metrics_tau{tau_str}.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE B — Confronto τ per metrica: una figura per precision, recall, F1
# ─────────────────────────────────────────────────────────────────────────────
def plot_tau_comparison(data, metric, label, out_dir):
    """
    1 row × 3 columns (one per model).
    Each subplot: <metric> vs target coverage, one line per τ value.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle(fr"Dynamic Enlargement — {label} vs Coverage per $\tau$", fontsize=13)

    for ax, model in zip(axes, MODEL_ORDER):
        ax.axhline(GT[metric], color="crimson", linestyle=":",
                   linewidth=1.6, label=f"GT {label} = {GT[metric]:.3f}", zorder=1)

        for tau_val in TAU_VALUES:
            pts = sorted(
                [(r["alpha"], r[metric]) for r in data
                 if r["model"] == model and abs(r["tau"] - tau_val) < 1e-6
                 and r[metric] is not None],
                key=lambda x: x[0]
            )
            if not pts:
                continue
            xs = [1 - a for a, _ in pts]
            ys = [v        for _, v in pts]
            ax.plot(xs, ys,
                    color=TAU_COLORS[tau_val],
                    marker=TAU_MARKERS[tau_val],
                    linewidth=2, markersize=6,
                    label=fr"$\tau = {tau_val}$", zorder=2)

        ax.set_xlabel("Target Coverage (1 − α)")
        ax.set_ylabel(label)
        ax.set_title(model)
        ax.set_xticks([round(1 - a * 0.1, 1) for a in range(1, 10)])
        ax.invert_xaxis()
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        all_vals = [r[metric] for r in data
                    if r["model"] == model and r[metric] is not None] + [GT[metric]]
        set_ylim_metric(ax, all_vals)

    plt.tight_layout()
    savefig(out_dir, f"dynamic4_tau_comparison_{metric}.png")


# ─────────────────────────────────────────────────────────────────────────────
# CSV EXPORT — tutti i risultati in un unico file
# ─────────────────────────────────────────────────────────────────────────────
def save_results_csv(data, out_dir):
    """
    Scrive tutti i record in dynamic4_results.csv con colonne:
    model, alpha, target_coverage, tau, tanh_k, TP, FP, FN, TN, precision, recall, f1
    Ordinato per model, tau, alpha.
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "dynamic4_results.csv")
    fieldnames = [
        "model", "alpha", "target_coverage", "tau", "tanh_k",
        "precision", "recall", "f1",
    ]
    rows = sorted(data, key=lambda r: (r["model"], r["tau"], r["alpha"]))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "model":           r["model"],
                "alpha":           f"{r['alpha']:.2f}",
                "target_coverage": f"{1 - r['alpha']:.2f}",
                "tau":             r["tau"],
                "tanh_k":          r["tanh_k"],
                "precision":       f"{r['precision']:.6f}" if r["precision"] is not None else "",
                "recall":          f"{r['recall']:.6f}"    if r["recall"]    is not None else "",
                "f1":              f"{r['f1']:.6f}"        if r["f1"]        is not None else "",
            })
    print(f"  Saved: dynamic4_results.csv  ({len(rows)} rows)")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Plot dynamic4 grid-search results.")
    parser.add_argument("--batch_dir", default=DEFAULT_BATCH)
    parser.add_argument("--out_dir",   default=DEFAULT_OUT)
    args = parser.parse_args()

    print(f"Loading data from: {args.batch_dir}")
    data = load_all(args.batch_dir)
    print(f"  Loaded {len(data)} unique (model, alpha, tau, tanh_k) records.")

    print("Generating plots...")

    # Figure A — per tau
    for tau_val in TAU_VALUES:
        plot_per_tau(data, tau_val, args.out_dir)

    # Figure B — tau comparison per metrica
    for metric, label in [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1 Score")]:
        plot_tau_comparison(data, metric, label, args.out_dir)

    print("Saving CSV...")
    save_results_csv(data, args.out_dir)

    print("Done.")


if __name__ == "__main__":
    main()
