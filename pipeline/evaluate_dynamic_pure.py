"""
evaluate_dynamic_pure.py
========================
Pure kinematic baseline: NO conformal.

Inflation formula:
    R_soft = tau * V_rel * (1 + cos_theta_full) / 2

where:
  - V_rel          = relative velocity norm (human segment - robot link)
  - cos_theta_full = approach cosine in [-1, 1]
  - tau            = hyperparameter (grid search)

Stage 1 (conformal alarm): REMOVED
R_cp / W / Cov: NOT USED (pure ablation)

Useful for comparing dynamic4 (conformal + kinematics) vs kinematics alone.

Usage:
    uv run evaluate_dynamic_pure.py
    uv run evaluate_dynamic_pure.py --taus 0.03 0.05 0.08 0.12
"""

import argparse
import csv
import os
import pickle
import sys

# Allow running as `python pipeline/evaluate_dynamic_pure.py` from the repo root.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import fcl
import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from pipeline.evaluate_fcl import (
    CONN_HUMAN,
    SEGMENT_RADII,
    SOGLIA_COLLISIONE,
    RAGGIO_ROBOT,
    _MAX_ANAT_RADIUS,
    _CONN_ROBOT_A,
    _CONN_ROBOT_B,
    _SEG_A,
    _SEG_B,
    crea_cilindro,
    _build_robot_objects,
    check_collision_gt,
)
from pipeline.pipeline_utils import FRAME_RATE_S


# ---------------------------------------------------------------------------
# Pure kinematic pre-computation (no W, no Cov, no R_cp)
# ---------------------------------------------------------------------------
def _precompute_kinematic_pure(
    preds_h_c: np.ndarray,    # (25, 15, 3)
    targets_r_c: np.ndarray,  # (25, N_rob, 3)
    tau: float,
) -> dict:
    """
    Compute V_rel, cos_theta_full and AABB skip_frames for all 25 frames.
    Does not use any conformal quantity (no W, Cov, R_cp).

    Returns:
        V_rel          (25, 16, 8)  -- relative velocity norm seg x robot_link
        cos_theta_full (25, 16, 8)  -- approach cosine in [-1, 1]
        skip_frames    (25,)        -- True if AABB allows skipping the frame
    """
    T = preds_h_c.shape[0]

    # Human velocities (from network predictions)
    vel_h = np.zeros((T, 15, 3))
    vel_h[1:] = np.diff(preds_h_c, axis=0) / FRAME_RATE_S  # (T-1, 15, 3)

    # Robot velocities (from GT — no data leakage)
    r_centers = 0.5 * (targets_r_c[:, _CONN_ROBOT_A] + targets_r_c[:, _CONN_ROBOT_B])  # (T, 8, 3)
    vel_r = np.zeros((T, 8, 3))
    vel_r[1:] = np.diff(r_centers, axis=0) / FRAME_RATE_S  # (T-1, 8, 3)

    # Velocity per human segment: mean of joints A and B
    v_seg = 0.5 * (vel_h[:, _SEG_A] + vel_h[:, _SEG_B])  # (T, 16, 3)

    # Relative velocity (segment, robot_link) -- (T, 16, 8, 3)
    v_diff = v_seg[:, :, np.newaxis, :] - vel_r[:, np.newaxis, :, :]

    # Relative velocity norm
    V_rel = np.linalg.norm(v_diff, axis=-1)  # (T, 16, 8)

    # Direction vector from human segment centre to robot link centre
    centro_h_seg = 0.5 * (preds_h_c[:, _SEG_A] + preds_h_c[:, _SEG_B])  # (T, 16, 3)
    d_diff = r_centers[:, np.newaxis, :, :] - centro_h_seg[:, :, np.newaxis, :]  # (T, 16, 8, 3)

    convergenza = np.sum(v_diff * d_diff, axis=-1)  # (T, 16, 8)

    norm_d = np.linalg.norm(d_diff, axis=-1)  # (T, 16, 8)
    denom = V_rel * norm_d
    safe_denom = np.where(denom > 1e-5, denom, 1.0)
    cos_theta_raw = np.where(denom > 1e-5, convergenza / safe_denom, 0.0)
    cos_theta_full = np.clip(cos_theta_raw, -1.0, 1.0)  # (T, 16, 8)

    # AABB: upper bound on R_soft = tau * V_rel * (1+cos)/2 <= tau * V_rel
    # For frame h: if every human point is farther from every robot point than
    # THRESHOLD + r_anat_max + r_robot + tau * V_rel_max[h], collision is impossible.
    V_rel_max_h = V_rel.max(axis=(1, 2))  # (T,)
    max_margins = SOGLIA_COLLISIONE + _MAX_ANAT_RADIUS + RAGGIO_ROBOT + tau * V_rel_max_h  # (T,)

    h_min = preds_h_c.min(axis=1) - max_margins[:, np.newaxis]  # (T, 3)
    h_max = preds_h_c.max(axis=1) + max_margins[:, np.newaxis]  # (T, 3)
    r_min = targets_r_c.min(axis=1)
    r_max = targets_r_c.max(axis=1)
    skip_frames = np.any(h_min > r_max, axis=1) | np.any(h_max < r_min, axis=1)  # (T,)

    return {
        'V_rel':           V_rel,
        'cos_theta_full':  cos_theta_full,
        'skip_frames':     skip_frames,
    }


# ---------------------------------------------------------------------------
# Single-frame collision check (pure kinematics, no R_cp)
# ---------------------------------------------------------------------------
def _check_pure_frame(
    preds_h_frame: np.ndarray,      # (15, 3)
    targets_r_frame: np.ndarray,    # (N_rob, 3)
    robot_objs: list,
    tau: float,
    V_rel_h: np.ndarray,            # (16, 8)
    cos_theta_full_h: np.ndarray,   # (16, 8)
) -> bool:
    req = fcl.DistanceRequest()
    for seg_idx, (a, b) in enumerate(CONN_HUMAN):
        r_anat = SEGMENT_RADII[(a, b)]
        for rob_idx, rob_obj in enumerate(robot_objs):
            cos_t  = cos_theta_full_h[seg_idx, rob_idx]
            V_rel  = V_rel_h[seg_idx, rob_idx]
            R_soft = tau * V_rel * ((1.0 + cos_t) / 2.0)
            hum_cyl = crea_cilindro(preds_h_frame[a], preds_h_frame[b], r_anat + R_soft)
            res = fcl.DistanceResult()
            if fcl.distance(hum_cyl, rob_obj, req, res) <= SOGLIA_COLLISIONE:
                return True
    return False


# ---------------------------------------------------------------------------
# joblib worker: compute (gt_crash, pred_crash) for one clip
# ---------------------------------------------------------------------------
def _valuta_clip_pure(
    i: int,
    targets_h_i: np.ndarray,  # (T, 15, 3)
    preds_h_i: np.ndarray,    # (T, 15, 3)
    targets_r_i: np.ndarray,  # (T, N_rob, 3)
    tau: float,
    use_cache: bool,
    cache_gt: list | None,
) -> tuple[int, bool, bool]:
    gt_crash = cache_gt[i] if use_cache else check_collision_gt(targets_h_i, targets_r_i)

    kin = _precompute_kinematic_pure(preds_h_i, targets_r_i, tau)
    pred_crash = False
    for h in range(25):
        if kin['skip_frames'][h]:
            continue
        robot_objs = _build_robot_objects(targets_r_i[h])
        if _check_pure_frame(
            preds_h_i[h], targets_r_i[h], robot_objs,
            tau,
            V_rel_h=kin['V_rel'][h],
            cos_theta_full_h=kin['cos_theta_full'][h],
        ):
            pred_crash = True
            break

    return (i, gt_crash, pred_crash)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
BUNDLE_PATH = 'chico_extraction.pkl'
CACHE_PATH  = 'gt_collisions_cache.pkl'


def main():
    parser = argparse.ArgumentParser(
        description="Dynamic-pure collision baseline: kinematics only, no conformal"
    )
    parser.add_argument(
        '--taus',
        nargs='+',
        type=float,
        default=[0.03, 0.05, 0.08, 0.12, 0.15],
        help="Tau values for grid search (default: 0.03 0.05 0.08 0.12 0.15)"
    )
    args = parser.parse_args()

    bundle_path = BUNDLE_PATH
    cache_path  = CACHE_PATH
    taus        = args.taus
    n_jobs      = -1

    # ------------------------------------------------------------------
    # Load bundle
    # ------------------------------------------------------------------
    if not os.path.exists(bundle_path):
        print(f"[ERROR] Bundle not found: '{bundle_path}'", file=sys.stderr)
        sys.exit(1)

    print(f"Loading bundle: {bundle_path}")
    with open(bundle_path, 'rb') as f:
        data = pickle.load(f)

    targets_h = data['targets_human']
    targets_r = data['targets_robot']
    preds_h   = data.get('preds_human') or data.get('preds')

    if preds_h is None:
        print("[ERROR] Bundle contains neither 'preds_human' nor 'preds'.", file=sys.stderr)
        sys.exit(1)

    num_clips = targets_h.shape[0]
    print(f"Total clips : {num_clips}")
    print(f"Grid search : taus = {taus}")

    # ------------------------------------------------------------------
    # GT cache
    # ------------------------------------------------------------------
    use_cache = False
    cache_gt  = None
    if os.path.exists(cache_path):
        use_cache = True
        with open(cache_path, 'rb') as f:
            cache_gt = pickle.load(f)
        print(f"GT cache loaded: {cache_path} ({len(cache_gt)} entries)")
    else:
        print("GT cache not found — recomputing (slower).")

    # ------------------------------------------------------------------
    # Grid search over taus
    # ------------------------------------------------------------------
    miglior_f1    = -1.0
    migliori_tau  = None
    best_pred     = None
    gt_np         = None
    grid_rows     = []

    for tau in taus:
        print(f"\n[tau={tau}] Computing pure-kinematic collisions...")
        risultati = list(tqdm(
            Parallel(n_jobs=n_jobs, return_as="generator")(
                delayed(_valuta_clip_pure)(
                    i, targets_h[i], preds_h[i], targets_r[i],
                    tau, use_cache, cache_gt
                )
                for i in range(num_clips)
            ),
            total=num_clips,
            desc=f"  [pure tau={tau}]",
            unit="clip",
        ))
        risultati.sort(key=lambda x: x[0])

        if gt_np is None:
            gt_np = np.array([r[1] for r in risultati])
        current_pred = np.array([r[2] for r in risultati])

        TP = int(np.sum(  gt_np  &  current_pred))
        FP = int(np.sum((~gt_np) &  current_pred))
        FN = int(np.sum(  gt_np  & (~current_pred)))
        TN = int(np.sum((~gt_np) & (~current_pred)))

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        print(f"  tau={tau} -> TP:{TP} FP:{FP} FN:{FN} TN:{TN} | P:{precision:.4f} R:{recall:.4f} F1:{f1:.4f}")
        grid_rows.append({
            'tau':       tau,
            'TP':        TP,
            'FP':        FP,
            'FN':        FN,
            'TN':        TN,
            'precision': round(precision, 6),
            'recall':    round(recall, 6),
            'f1':        round(f1, 6),
        })

        if f1 >= miglior_f1:
            miglior_f1   = f1
            migliori_tau = tau
            best_pred    = current_pred.copy()

    # ------------------------------------------------------------------
    # Save GT cache (if it did not already exist)
    # ------------------------------------------------------------------
    if not use_cache and gt_np is not None:
        with open(cache_path, 'wb') as f:
            pickle.dump(gt_np.tolist(), f)
        print(f"\nGT cache saved: {cache_path}")

    # ------------------------------------------------------------------
    # Final results (best tau)
    # ------------------------------------------------------------------
    TP = int(np.sum(  gt_np  &  best_pred))
    FP = int(np.sum((~gt_np) &  best_pred))
    FN = int(np.sum(  gt_np  & (~best_pred)))
    TN = int(np.sum((~gt_np) & (~best_pred)))
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print()
    print("=" * 50)
    print("  DYNAMIC-PURE RESULTS (kinematics only)")
    print("=" * 50)
    print(f"  Total clips  : {num_clips}")
    print(f"  GT crashes   : {int(gt_np.sum())} ({gt_np.mean()*100:.1f}%)")
    print(f"  Best tau     : {migliori_tau}")
    print(f"  Pred crashes : {int(best_pred.sum())} ({best_pred.mean()*100:.1f}%)")
    print(f"  TP: {TP:5d}  FP: {FP:5d}")
    print(f"  FN: {FN:5d}  TN: {TN:5d}")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1-score  : {f1:.4f}")
    print("=" * 50)

    # ------------------------------------------------------------------
    # Save text and CSV files
    # ------------------------------------------------------------------
    out_dir  = os.path.dirname(os.path.abspath(bundle_path))
    txt_path = os.path.join(out_dir, 'dynamic_pure_results.txt')
    csv_path = os.path.join(out_dir, 'dynamic_pure_grid.csv')

    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("Dynamic-Pure Results (kinematics only, no conformal)\n")
        f.write("=" * 50 + "\n")
        f.write(f"Bundle: {bundle_path}\n")
        f.write(f"Total clips: {num_clips}\n")
        f.write(f"GT crashes: {int(gt_np.sum())} ({gt_np.mean()*100:.1f}%)\n")
        f.write(f"Best tau: {migliori_tau}\n")
        f.write(f"Pred crashes: {int(best_pred.sum())} ({best_pred.mean()*100:.1f}%)\n")
        f.write("---\n")
        f.write(f"TP: {TP}\nFP: {FP}\nFN: {FN}\nTN: {TN}\n")
        f.write(f"Precision: {precision:.4f}\nRecall: {recall:.4f}\nF1 Score: {f1:.4f}\n")

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['tau', 'TP', 'FP', 'FN', 'TN', 'precision', 'recall', 'f1'])
        writer.writeheader()
        writer.writerows(grid_rows)

    print(f"Results saved to: {txt_path}")
    print(f"Grid CSV saved to: {csv_path}")


if __name__ == '__main__':
    main()
