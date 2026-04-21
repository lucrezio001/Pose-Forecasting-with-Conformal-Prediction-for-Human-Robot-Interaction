"""
extract_results.py
==================
Legge tutti i risultati degli esperimenti in batch_experiments/ e produce 3 CSV:

  results_summary.csv         — una riga per esperimento (metriche globali + collision + tempi)
  results_temporal.csv        — una riga per (esperimento × orizzonte)
  results_physical.csv        — una riga per (esperimento × orizzonte × giunto) — solo 80ms e 1000ms

Utilizzo:
    python extract_results.py
    python extract_results.py --batch_dir /path/to/batch_experiments --out_dir /path/to/output

Ri-eseguibile: sovrascrive sempre i CSV di output.
"""

import os
import re
import csv
import argparse

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BATCH = os.path.join(SCRIPT_DIR, "batch_experiments")
DEFAULT_OUT   = os.path.join(SCRIPT_DIR, "csv_results")

JOINT_NAMES = [
    "Pelvis", "R_Hip", "R_Knee", "R_Ankle",
    "L_Hip", "L_Knee", "L_Ankle",
    "Head", "Neck",
    "R_Shoulder", "R_Elbow", "R_Wrist",
    "L_Shoulder", "L_Elbow", "L_Wrist",
]
HORIZONS_MS = [80, 160, 320, 400, 560, 720, 880, 1000]


# ─────────────────────────────────────────────────────────────────────────────
# PARSE FOLDER NAME
# ─────────────────────────────────────────────────────────────────────────────
def parse_folder_name(name):
    """Extract model type and hyperparameters from experiment folder name."""
    info = {"exp_name": name}

    m = re.search(r"_a([\d.]+)", name)
    info["alpha"] = float(m.group(1)) if m else None
    info["target_coverage"] = round(1.0 - info["alpha"], 1) if info["alpha"] is not None else None

    m = re.search(r"_pw(\d+)", name)
    info["past_window"] = int(m.group(1)) if m else None

    if name.startswith("exp_qrf_"):
        info["model"] = "QRF"
        m = re.search(r"_est(\d+)", name)
        info["n_estimators"] = int(m.group(1)) if m else None
        m = re.search(r"_md(\d+)", name)
        info["max_depth"] = int(m.group(1)) if m else None
        info["sample_size"] = None
        info["lr"] = None

    elif name.startswith("exp_xgb_"):
        info["model"] = "XGBoost"
        m = re.search(r"_est(\d+)", name)
        info["n_estimators"] = int(m.group(1)) if m else None
        m = re.search(r"_md(\d+)", name)
        info["max_depth"] = int(m.group(1)) if m else None
        m = re.search(r"_lr([\d.]+)", name)
        info["lr"] = float(m.group(1)) if m else None
        info["sample_size"] = None

    elif name.startswith("exp_tabicl_"):
        info["model"] = "TabICL"
        m = re.search(r"_ss(\d+)", name)
        info["sample_size"] = int(m.group(1)) if m else None
        info["n_estimators"] = None
        info["max_depth"] = None
        info["lr"] = None

    else:
        info["model"] = "Unknown"
        info["n_estimators"] = None
        info["max_depth"] = None
        info["sample_size"] = None
        info["lr"] = None

    return info


# ─────────────────────────────────────────────────────────────────────────────
# PARSE val_metrics_summary.txt
# ─────────────────────────────────────────────────────────────────────────────
def parse_val_metrics(path):
    """Returns dict with global metrics, temporal list, and physical dict."""
    if not os.path.exists(path):
        return {}

    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()

    result = {}

    # ── Global ────────────────────────────────────────────────────────────────
    m = re.search(r"Coverage Media:\s*([\d.]+)%", text)
    result["val_coverage_pct"] = float(m.group(1)) if m else None

    m = re.search(r"Mean Radius.*?:\s*([\d.]+)", text)
    result["val_mean_radius"] = float(m.group(1)) if m else None

    m = re.search(r"Media Fisica Globale.*?X:\s*([\d.]+)\s*\|\s*Y:\s*([\d.]+)\s*\|\s*Z:\s*([\d.]+)", text)
    if m:
        result["val_phys_x_cm"] = float(m.group(1))
        result["val_phys_y_cm"] = float(m.group(2))
        result["val_phys_z_cm"] = float(m.group(3))
    else:
        result["val_phys_x_cm"] = result["val_phys_y_cm"] = result["val_phys_z_cm"] = None

    # ── Temporal (coverage + width per horizon) ────────────────────────────
    temporal = []
    pattern = re.compile(
        r"^\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([\d.]+)%\s*\|\s*([\d.]+)",
        re.MULTILINE
    )
    for m in pattern.finditer(text):
        temporal.append({
            "horizon_ms": int(m.group(1)),
            "frame_idx":  int(m.group(2)),
            "coverage_pct": float(m.group(3)),
            "avg_width": float(m.group(4)),
        })
    result["temporal"] = temporal

    # ── Physical extents at frame 1 (80ms) and frame 24 (1000ms) ─────────
    # Find all "Frame N (Xms)" blocks and extract joint ±X ±Y ±Z
    physical = {}
    frame_blocks = re.split(r"Frame\s+(\d+)\s+\((\d+)ms\)", text)
    # frame_blocks[0] = text before first block
    # then triples: (frame_num, ms, block_text)
    i = 1
    while i + 2 < len(frame_blocks):
        frame_num = int(frame_blocks[i])
        ms_val    = int(frame_blocks[i + 1])
        block     = frame_blocks[i + 2]
        i += 3

        if ms_val not in [80, 1000]:
            continue

        joints_data = []
        # Lines like: "00 Pelvis       | 2.73    | 3.18    | 2.32"
        line_pat = re.compile(
            r"(\d+)\s+(\w[\w ]*?)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)"
        )
        for lm in line_pat.finditer(block):
            joints_data.append({
                "joint_idx":  int(lm.group(1)),
                "joint_name": lm.group(2).strip(),
                "delta_x_cm": float(lm.group(3)),
                "delta_y_cm": float(lm.group(4)),
                "delta_z_cm": float(lm.group(5)),
            })
        if joints_data:
            physical[ms_val] = joints_data

    result["physical"] = physical
    return result


# ─────────────────────────────────────────────────────────────────────────────
# PARSE execution_performance.txt
# ─────────────────────────────────────────────────────────────────────────────
def parse_execution(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()

    result = {}
    for key, pat in [
        ("total_time_s",     r"Tempo Totale Esperimento:\s*([\d.]+)"),
        ("training_time_s",  r"Tempo Training.*?:\s*([\d.]+)"),
        ("inference_total_s",r"Tempo Inferenza Test.*?:\s*([\d.]+)"),
        ("inf_per_clip_ms",  r"MEDIA INFERENZA PER CLIP:\s*([\d.]+)"),
        ("inf_per_frame_ms", r"MEDIA INFERENZA PER FRAME:\s*([\d.]+)"),
    ]:
        m = re.search(pat, text)
        result[key] = float(m.group(1)) if m else None

    return result


# ─────────────────────────────────────────────────────────────────────────────
# PARSE fcl_evaluation_results.txt  (or VAL_fcl_evaluation_results.txt)
# ─────────────────────────────────────────────────────────────────────────────
def parse_fcl(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()

    result = {}
    for key, pat in [
        ("tp",        r"TP:\s*(\d+)"),
        ("fp",        r"FP:\s*(\d+)"),
        ("fn",        r"FN:\s*(\d+)"),
        ("tn",        r"TN:\s*(\d+)"),
        ("precision", r"Precision:\s*([\d.]+)"),
        ("recall",    r"Recall:\s*([\d.]+)"),
        ("f1",        r"F1 Score:\s*([\d.]+)"),
    ]:
        m = re.search(pat, text)
        if m:
            result[key] = int(m.group(1)) if key in ("tp","fp","fn","tn") else float(m.group(1))
        else:
            result[key] = None
    return result


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main(batch_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    experiments = sorted([
        d for d in os.listdir(batch_dir)
        if os.path.isdir(os.path.join(batch_dir, d)) and d.startswith("exp_")
    ])
    print(f"Found {len(experiments)} experiment folders in {batch_dir}")

    rows_summary  = []
    rows_temporal = []
    rows_physical = []

    for exp in experiments:
        exp_dir = os.path.join(batch_dir, exp)
        print(f"  Processing: {exp}")

        info = parse_folder_name(exp)
        val  = parse_val_metrics(os.path.join(exp_dir, "val_metrics_summary.txt"))
        perf = parse_execution(os.path.join(exp_dir, "execution_performance.txt"))
        fcl_test = parse_fcl(os.path.join(exp_dir, "fcl_evaluation_results.txt"))
        fcl_val  = parse_fcl(os.path.join(exp_dir, "VAL_fcl_evaluation_results.txt"))

        # ── Summary row ───────────────────────────────────────────────────
        row = {
            "exp_name":          info["exp_name"],
            "model":             info["model"],
            "alpha":             info["alpha"],
            "target_coverage":   info["target_coverage"],
            "n_estimators":      info["n_estimators"],
            "max_depth":         info["max_depth"],
            "sample_size":       info["sample_size"],
            "lr":                info["lr"],
            "past_window":       info["past_window"],
            # Val conformal
            "val_coverage_pct":  val.get("val_coverage_pct"),
            "val_mean_radius":   val.get("val_mean_radius"),
            "val_phys_x_cm":     val.get("val_phys_x_cm"),
            "val_phys_y_cm":     val.get("val_phys_y_cm"),
            "val_phys_z_cm":     val.get("val_phys_z_cm"),
            # Test collision
            "test_tp":           fcl_test.get("tp"),
            "test_fp":           fcl_test.get("fp"),
            "test_fn":           fcl_test.get("fn"),
            "test_tn":           fcl_test.get("tn"),
            "test_precision":    fcl_test.get("precision"),
            "test_recall":       fcl_test.get("recall"),
            "test_f1":           fcl_test.get("f1"),
            # Val collision
            "val_tp":            fcl_val.get("tp"),
            "val_fp":            fcl_val.get("fp"),
            "val_fn":            fcl_val.get("fn"),
            "val_tn":            fcl_val.get("tn"),
            "val_precision":     fcl_val.get("precision"),
            "val_recall":        fcl_val.get("recall"),
            "val_f1":            fcl_val.get("f1"),
            # Timing
            "total_time_s":      perf.get("total_time_s"),
            "training_time_s":   perf.get("training_time_s"),
            "inference_total_s": perf.get("inference_total_s"),
            "inf_per_clip_ms":   perf.get("inf_per_clip_ms"),
            "inf_per_frame_ms":  perf.get("inf_per_frame_ms"),
        }
        rows_summary.append(row)

        # ── Temporal rows ─────────────────────────────────────────────────
        for t in val.get("temporal", []):
            rows_temporal.append({
                "exp_name":    exp,
                "model":       info["model"],
                "alpha":       info["alpha"],
                "n_estimators":info["n_estimators"],
                "sample_size": info["sample_size"],
                "past_window": info["past_window"],
                "horizon_ms":  t["horizon_ms"],
                "frame_idx":   t["frame_idx"],
                "coverage_pct":t["coverage_pct"],
                "avg_width":   t["avg_width"],
            })

        # ── Physical rows ─────────────────────────────────────────────────
        for ms_val, joints in val.get("physical", {}).items():
            for jd in joints:
                rows_physical.append({
                    "exp_name":    exp,
                    "model":       info["model"],
                    "alpha":       info["alpha"],
                    "n_estimators":info["n_estimators"],
                    "sample_size": info["sample_size"],
                    "past_window": info["past_window"],
                    "horizon_ms":  ms_val,
                    "joint_idx":   jd["joint_idx"],
                    "joint_name":  jd["joint_name"],
                    "delta_x_cm":  jd["delta_x_cm"],
                    "delta_y_cm":  jd["delta_y_cm"],
                    "delta_z_cm":  jd["delta_z_cm"],
                })

    # ── Write CSVs ─────────────────────────────────────────────────────────
    def write_csv(rows, filename):
        if not rows:
            print(f"  [WARN] No rows for {filename}")
            return
        path = os.path.join(out_dir, filename)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print(f"  Saved {len(rows)} rows -> {filename}")

    write_csv(rows_summary,  "results_summary.csv")
    write_csv(rows_temporal, "results_temporal.csv")
    write_csv(rows_physical, "results_physical.csv")
    print(f"\nDone. CSVs saved to: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract CHICO batch experiment results to CSV")
    parser.add_argument("--batch_dir", default=DEFAULT_BATCH,
                        help="Path to batch_experiments/ folder")
    parser.add_argument("--out_dir",   default=DEFAULT_OUT,
                        help="Output directory for CSV files")
    args = parser.parse_args()
    main(args.batch_dir, args.out_dir)
