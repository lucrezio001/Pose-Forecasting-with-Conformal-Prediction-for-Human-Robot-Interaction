"""
evaluate_model_default.py
=========================
Computes Precision, Recall and F1-score for the "model-default" baseline:
- Ground truth:  check_collision_gt(targets_h, targets_r)  -- same as all other scripts
- Prediction:    check_collision_gt(preds_h,   targets_r)  -- same GT logic but with predicted coordinates

No conformal method, no dynamic inflation: the human ground-truth pose is simply
replaced with the network prediction, and correctly detected collisions are measured.

Usage:
    uv run evaluate_model_default.py
    uv run evaluate_model_default.py --bundle path/to/test_results.pkl
    uv run evaluate_model_default.py --cache  path/to/gt_collisions_cache.pkl
"""

import argparse
import os
import pickle
import sys

# Allow running as `python pipeline/evaluate_model_default.py` from the repo root.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from pipeline.evaluate_fcl import (
    check_collision_gt,
    _frame_quick_reject,
    _GT_MAX_MARGIN,
)


# ---------------------------------------------------------------------------
# joblib worker: compute gt_crash and pred_crash for a single clip i.
# ---------------------------------------------------------------------------
def _valuta_clip_default(
    i: int,
    targets_h_i: np.ndarray,   # (T, 15, 3) -- GT human pose
    preds_h_i: np.ndarray,     # (T, 15, 3) -- predicted human pose
    targets_r_i: np.ndarray,   # (T, 9, 3)  -- GT robot pose
    use_cache: bool,
    cache_gt: list | None,
) -> tuple[int, bool, bool]:
    """
    Returns (i, gt_crash, pred_crash) where:
    - gt_crash   = check_collision_gt(targets_h_i,  targets_r_i)
    - pred_crash = check_collision_gt(preds_h_i,    targets_r_i)  -- same function, predicted coords
    """
    gt_crash   = cache_gt[i] if use_cache else check_collision_gt(targets_h_i, targets_r_i)
    pred_crash = check_collision_gt(preds_h_i, targets_r_i)
    return (i, gt_crash, pred_crash)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Model-default collision precision/recall/F1")
    parser.add_argument(
        '--bundle',
        default='chico_extraction.pkl',
        help="Path to the pickle bundle with preds_human, targets_human, targets_robot "
             "(default: chico_extraction.pkl in the current directory)"
    )
    parser.add_argument(
        '--cache',
        default='gt_collisions_cache.pkl',
        help="Path to the GT collisions cache (default: gt_collisions_cache.pkl)"
    )
    parser.add_argument(
        '--jobs',
        type=int,
        default=-1,
        help="Number of parallel joblib workers (default: -1 = all cores)"
    )
    args = parser.parse_args()

    bundle_path = args.bundle
    cache_path  = args.cache
    n_jobs      = args.jobs

    # ------------------------------------------------------------------
    # Load bundle
    # ------------------------------------------------------------------
    if not os.path.exists(bundle_path):
        print(f"[ERROR] Bundle not found: '{bundle_path}'", file=sys.stderr)
        sys.exit(1)

    print(f"Loading bundle: {bundle_path}")
    with open(bundle_path, 'rb') as f:
        data = pickle.load(f)

    targets_h = data['targets_human']   # (N, T, 15, 3)
    targets_r = data['targets_robot']   # (N, T, 9, 3)
    preds_h   = data.get('preds_human') or data.get('preds')  # key varies by source

    num_clips = targets_h.shape[0]
    print(f"Total clips: {num_clips}")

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
        print(f"GT cache not found — recomputing (slower).")

    # ------------------------------------------------------------------
    # Parallel computation
    # ------------------------------------------------------------------
    print("Computing model-default collisions (parallel)...")
    risultati = list(tqdm(
        Parallel(n_jobs=n_jobs, return_as="generator")(
            delayed(_valuta_clip_default)(
                i,
                targets_h[i], preds_h[i], targets_r[i],
                use_cache, cache_gt
            )
            for i in range(num_clips)
        ),
        total=num_clips,
        desc="  [model-default]",
        unit="clip",
    ))
    risultati.sort(key=lambda x: x[0])

    gt_collisions   = np.array([r[1] for r in risultati])
    pred_collisions = np.array([r[2] for r in risultati])

    # ------------------------------------------------------------------
    # Save GT cache (if it did not already exist)
    # ------------------------------------------------------------------
    if not use_cache:
        with open(cache_path, 'wb') as f:
            pickle.dump(gt_collisions.tolist(), f)
        print(f"GT cache saved: {cache_path}")

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    TP = int(np.sum(  gt_collisions  &  pred_collisions))
    FP = int(np.sum((~gt_collisions) &  pred_collisions))
    FN = int(np.sum(  gt_collisions  & (~pred_collisions)))
    TN = int(np.sum((~gt_collisions) & (~pred_collisions)))

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print()
    print("=" * 45)
    print("  MODEL-DEFAULT RESULTS (preds vs GT logic)")
    print("=" * 45)
    print(f"  Total clips : {num_clips}")
    print(f"  GT crashes  : {gt_collisions.sum()} ({gt_collisions.mean()*100:.1f}%)")
    print(f"  Pred crashes: {pred_collisions.sum()} ({pred_collisions.mean()*100:.1f}%)")
    print(f"  TP: {TP:5d}  FP: {FP:5d}")
    print(f"  FN: {FN:5d}  TN: {TN:5d}")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1-score  : {f1:.4f}")
    print("=" * 45)

    out_dir  = os.path.dirname(os.path.abspath(bundle_path))
    out_path = os.path.join(out_dir, 'model_default_results.txt')
    with open(out_path, 'w') as f:
        f.write("Model-Default Results (predicted coordinates, GT collision logic)\n")
        f.write("=" * 45 + "\n")
        f.write(f"Bundle: {bundle_path}\n")
        f.write(f"Total clips: {num_clips}\n")
        f.write(f"GT crashes: {int(gt_collisions.sum())} ({gt_collisions.mean()*100:.1f}%)\n")
        f.write(f"Pred crashes: {int(pred_collisions.sum())} ({pred_collisions.mean()*100:.1f}%)\n")
        f.write("---\n")
        f.write(f"TP: {TP}\nFP: {FP}\nFN: {FN}\nTN: {TN}\n")
        f.write(f"Precision: {precision:.4f}\nRecall: {recall:.4f}\nF1 Score: {f1:.4f}\n")
    print(f"Results saved to: {out_path}")


if __name__ == '__main__':
    main()
