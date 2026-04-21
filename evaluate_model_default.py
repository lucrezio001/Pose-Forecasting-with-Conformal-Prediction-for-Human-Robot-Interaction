"""
evaluate_model_default.py
=========================
Calcola Precision, Recall e F1-score del modello "default":
- Ground truth:  check_collision_gt(targets_h, targets_r)   -- stesso di tutti gli altri script
- Predizione:    check_collision_gt(preds_h,   targets_r)   -- stessa logica GT ma con coordinate predette

Nessun metodo conformal, nessun gonfiamento dinamico: semplicemente si sostituisce
la posa umana ground truth con quella predetta dalla rete e si misura quante collisioni
vengono rilevate in modo corretto.

Usage:
    uv run evaluate_model_default.py
    uv run evaluate_model_default.py --bundle path/to/test_results.pkl
    uv run evaluate_model_default.py --cache  path/to/gt_collisions_cache.pkl
"""

import argparse
import os
import pickle
import sys

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Importa le primitive di collision da evaluate_fcl (stesso modulo del pipeline).
# In questo modo la logica geometrica e le soglie rimangono identiche.
# ---------------------------------------------------------------------------
from evaluate_fcl import (
    check_collision_gt,
    _frame_quick_reject,
    _GT_MAX_MARGIN,
)


# ---------------------------------------------------------------------------
# Worker per la parallelizzazione (joblib).
# Calcola gt_crash e pred_crash per un singolo clip i.
# ---------------------------------------------------------------------------
def _valuta_clip_default(
    i: int,
    targets_h_i: np.ndarray,   # (T, 15, 3) -- posa umana GT
    preds_h_i: np.ndarray,     # (T, 15, 3) -- posa umana predetta
    targets_r_i: np.ndarray,   # (T, 9, 3)  -- posa robot GT
    use_cache: bool,
    cache_gt: list | None,
) -> tuple[int, bool, bool]:
    """
    Ritorna (i, gt_crash, pred_crash) dove:
    - gt_crash   = check_collision_gt(targets_h_i,  targets_r_i)
    - pred_crash = check_collision_gt(preds_h_i,    targets_r_i)  <-- stessa funzione, coord predette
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
        help="Path al bundle pickle con preds_human, targets_human, targets_robot "
             "(default: chico_extraction.pkl nella directory corrente)"
    )
    parser.add_argument(
        '--cache',
        default='gt_collisions_cache.pkl',
        help="Path alla cache GT collisions (default: gt_collisions_cache.pkl)"
    )
    parser.add_argument(
        '--jobs',
        type=int,
        default=-1,
        help="Numero di job paralleli joblib (default: -1 = tutti i core)"
    )
    args = parser.parse_args()

    bundle_path = args.bundle
    cache_path  = args.cache
    n_jobs      = args.jobs

    # ------------------------------------------------------------------
    # Caricamento bundle
    # ------------------------------------------------------------------
    if not os.path.exists(bundle_path):
        print(f"[ERRORE] Bundle non trovato: '{bundle_path}'", file=sys.stderr)
        sys.exit(1)

    print(f"Carico bundle: {bundle_path}")
    with open(bundle_path, 'rb') as f:
        data = pickle.load(f)

    targets_h = data['targets_human']   # (N, T, 15, 3)
    targets_r = data['targets_robot']   # (N, T, 9, 3)
    preds_h   = data.get('preds_human') or data.get('preds')  # key diversa a seconda della fonte

    num_clips = targets_h.shape[0]
    print(f"Clip totali: {num_clips}")

    # ------------------------------------------------------------------
    # Cache GT
    # ------------------------------------------------------------------
    use_cache = False
    cache_gt  = None
    if os.path.exists(cache_path):
        use_cache = True
        with open(cache_path, 'rb') as f:
            cache_gt = pickle.load(f)
        print(f"Cache GT caricata: {cache_path} ({len(cache_gt)} entry)")
    else:
        print(f"Cache GT non trovata — la ricalcolo (piu' lento).")

    # ------------------------------------------------------------------
    # Calcolo parallelo
    # ------------------------------------------------------------------
    print("Calcolo collisioni model-default (parallelo)...")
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
    # Salvataggio cache GT (se non esisteva)
    # ------------------------------------------------------------------
    if not use_cache:
        with open(cache_path, 'wb') as f:
            pickle.dump(gt_collisions.tolist(), f)
        print(f"Cache GT salvata: {cache_path}")

    # ------------------------------------------------------------------
    # Metriche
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
    print("  RISULTATI MODEL-DEFAULT (preds vs GT logic)")
    print("=" * 45)
    print(f"  Clip totali : {num_clips}")
    print(f"  GT crash    : {gt_collisions.sum()} ({gt_collisions.mean()*100:.1f}%)")
    print(f"  Pred crash  : {pred_collisions.sum()} ({pred_collisions.mean()*100:.1f}%)")
    print(f"  TP: {TP:5d}  FP: {FP:5d}")
    print(f"  FN: {FN:5d}  TN: {TN:5d}")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1-score  : {f1:.4f}")
    print("=" * 45)

    # Salva anche su file di testo accanto al bundle
    out_dir  = os.path.dirname(os.path.abspath(bundle_path))
    out_path = os.path.join(out_dir, 'model_default_results.txt')
    with open(out_path, 'w') as f:
        f.write("Risultati Model-Default (coordinate predette, logica GT)\n")
        f.write("=" * 45 + "\n")
        f.write(f"Bundle: {bundle_path}\n")
        f.write(f"Clip totali: {num_clips}\n")
        f.write(f"GT crash: {int(gt_collisions.sum())} ({gt_collisions.mean()*100:.1f}%)\n")
        f.write(f"Pred crash: {int(pred_collisions.sum())} ({pred_collisions.mean()*100:.1f}%)\n")
        f.write("---\n")
        f.write(f"TP: {TP}\nFP: {FP}\nFN: {FN}\nTN: {TN}\n")
        f.write(f"Precision: {precision:.4f}\nRecall: {recall:.4f}\nF1 Score: {f1:.4f}\n")
    print(f"Risultati salvati in: {out_path}")


if __name__ == '__main__':
    main()
