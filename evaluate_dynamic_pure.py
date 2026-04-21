"""
evaluate_dynamic_pure.py
========================
Baseline cinematica pura: NESSUN conformal.

Formula di gonfiamento:
    R_soft = tau * V_rel * (1 + cos_theta_full) / 2

dove:
  - V_rel       = norma velocita' relativa (segmento umano - link robot)
  - cos_theta_full = coseno angolo tra V_rel e direzione di avvicinamento in [-1,1]
  - tau         = iperparametro (grid search)

Stage 1 (allarme conformal): RIMOSSO
R_cp / W / Cov: NON USATI (ablation puro)

Utile per confrontare dynamic4 (conformal + cinematica) vs cinematica sola.

Usage:
    uv run evaluate_dynamic_pure.py
    uv run evaluate_dynamic_pure.py --taus 0.03 0.05 0.08 0.12
"""

import argparse
import csv
import os
import pickle
import sys

import fcl
import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from evaluate_fcl import (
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
from pipeline_utils import FRAME_RATE_S


# ---------------------------------------------------------------------------
# Pre-calcolo cinematico puro (no W, no Cov, no R_cp)
# ---------------------------------------------------------------------------
def _precompute_kinematic_pure(
    preds_h_c: np.ndarray,    # (25, 15, 3)
    targets_r_c: np.ndarray,  # (25, N_rob, 3)
    tau: float,
) -> dict:
    """
    Calcola V_rel, cos_theta_full e skip_frames AABB per tutti i 25 frame.
    Non usa nulla di conformal (nessun W, Cov, R_cp).

    Returns:
        V_rel          (25, 16, 8)  -- norma velocita' relativa seg x link_robot
        cos_theta_full (25, 16, 8)  -- coseno avvicinamento in [-1, 1]
        skip_frames    (25,)        -- True se AABB permette di saltare il frame
    """
    T = preds_h_c.shape[0]

    # Velocita' umane (da predizioni rete)
    vel_h = np.zeros((T, 15, 3))
    vel_h[1:] = np.diff(preds_h_c, axis=0) / FRAME_RATE_S  # (T-1, 15, 3)

    # Velocita' robot (da GT — nessun data leakage)
    r_centers = 0.5 * (targets_r_c[:, _CONN_ROBOT_A] + targets_r_c[:, _CONN_ROBOT_B])  # (T, 8, 3)
    vel_r = np.zeros((T, 8, 3))
    vel_r[1:] = np.diff(r_centers, axis=0) / FRAME_RATE_S  # (T-1, 8, 3)

    # Velocita' per segmento umano: media tra giunti A e B
    v_seg = 0.5 * (vel_h[:, _SEG_A] + vel_h[:, _SEG_B])  # (T, 16, 3)

    # v_diff: velocita' relativa (segmento, link_robot) -- (T, 16, 8, 3)
    v_diff = v_seg[:, :, np.newaxis, :] - vel_r[:, np.newaxis, :, :]

    # Norma velocita' relativa
    V_rel = np.linalg.norm(v_diff, axis=-1)  # (T, 16, 8)

    # Vettore direzione segmento umano -> link robot
    centro_h_seg = 0.5 * (preds_h_c[:, _SEG_A] + preds_h_c[:, _SEG_B])  # (T, 16, 3)
    d_diff = r_centers[:, np.newaxis, :, :] - centro_h_seg[:, :, np.newaxis, :]  # (T, 16, 8, 3)

    convergenza = np.sum(v_diff * d_diff, axis=-1)  # (T, 16, 8)

    norm_d = np.linalg.norm(d_diff, axis=-1)  # (T, 16, 8)
    denom = V_rel * norm_d
    safe_denom = np.where(denom > 1e-5, denom, 1.0)
    cos_theta_raw = np.where(denom > 1e-5, convergenza / safe_denom, 0.0)
    cos_theta_full = np.clip(cos_theta_raw, -1.0, 1.0)  # (T, 16, 8)

    # AABB: bound superiore su R_soft = tau * V_rel * (1+cos)/2 <= tau * V_rel
    # Per frame h: se ogni punto umano e' lontano da ogni punto robot piu' di
    # SOGLIA + r_anat_max + r_robot + tau * V_rel_max[h], la collisione e' impossibile.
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
# Check collisione singolo frame (cinematica pura, no R_cp)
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
# Worker per joblib: calcola (gt_crash, pred_crash) per un clip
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
        description="Dynamic-pure collision baseline: pura cinematica, nessun conformal"
    )
    parser.add_argument(
        '--taus',
        nargs='+',
        type=float,
        default=[0.03, 0.05, 0.08, 0.12, 0.15],
        help="Valori tau per la grid search (default: 0.03 0.05 0.08 0.12 0.15)"
    )
    args = parser.parse_args()

    bundle_path = BUNDLE_PATH
    cache_path  = CACHE_PATH
    taus        = args.taus
    n_jobs      = -1

    # ------------------------------------------------------------------
    # Caricamento bundle
    # ------------------------------------------------------------------
    if not os.path.exists(bundle_path):
        print(f"[ERRORE] Bundle non trovato: '{bundle_path}'", file=sys.stderr)
        sys.exit(1)

    print(f"Carico bundle: {bundle_path}")
    with open(bundle_path, 'rb') as f:
        data = pickle.load(f)

    targets_h = data['targets_human']
    targets_r = data['targets_robot']
    preds_h   = data.get('preds_human') or data.get('preds')

    if preds_h is None:
        print("[ERRORE] Bundle non contiene 'preds_human' ne' 'preds'.", file=sys.stderr)
        sys.exit(1)

    num_clips = targets_h.shape[0]
    print(f"Clip totali : {num_clips}")
    print(f"Grid search : taus = {taus}")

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
        print("Cache GT non trovata -- la ricalcolo (piu' lento).")

    # ------------------------------------------------------------------
    # Grid search su taus
    # ------------------------------------------------------------------
    miglior_f1    = -1.0
    migliori_tau  = None
    best_pred     = None
    gt_np         = None
    grid_rows     = []

    for tau in taus:
        print(f"\n[tau={tau}] Calcolo collisioni cinematica pura...")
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
    # Salvataggio cache GT (se non esisteva)
    # ------------------------------------------------------------------
    if not use_cache and gt_np is not None:
        with open(cache_path, 'wb') as f:
            pickle.dump(gt_np.tolist(), f)
        print(f"\nCache GT salvata: {cache_path}")

    # ------------------------------------------------------------------
    # Risultati finali (tau migliore)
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
    print("  RISULTATI DYNAMIC-PURE (solo cinematica)")
    print("=" * 50)
    print(f"  Clip totali  : {num_clips}")
    print(f"  GT crash     : {int(gt_np.sum())} ({gt_np.mean()*100:.1f}%)")
    print(f"  Best tau     : {migliori_tau}")
    print(f"  Pred crash   : {int(best_pred.sum())} ({best_pred.mean()*100:.1f}%)")
    print(f"  TP: {TP:5d}  FP: {FP:5d}")
    print(f"  FN: {FN:5d}  TN: {TN:5d}")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1-score  : {f1:.4f}")
    print("=" * 50)

    # ------------------------------------------------------------------
    # Salvataggio file di testo e CSV
    # ------------------------------------------------------------------
    out_dir  = os.path.dirname(os.path.abspath(bundle_path))
    txt_path = os.path.join(out_dir, 'dynamic_pure_results.txt')
    csv_path = os.path.join(out_dir, 'dynamic_pure_grid.csv')

    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("Risultati Dynamic-Pure (pura cinematica, nessun conformal)\n")
        f.write("=" * 50 + "\n")
        f.write(f"Bundle: {bundle_path}\n")
        f.write(f"Clip totali: {num_clips}\n")
        f.write(f"GT crash: {int(gt_np.sum())} ({gt_np.mean()*100:.1f}%)\n")
        f.write(f"Best tau: {migliori_tau}\n")
        f.write(f"Pred crash: {int(best_pred.sum())} ({best_pred.mean()*100:.1f}%)\n")
        f.write("---\n")
        f.write(f"TP: {TP}\nFP: {FP}\nFN: {FN}\nTN: {TN}\n")
        f.write(f"Precision: {precision:.4f}\nRecall: {recall:.4f}\nF1 Score: {f1:.4f}\n")

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['tau', 'TP', 'FP', 'FN', 'TN', 'precision', 'recall', 'f1'])
        writer.writeheader()
        writer.writerows(grid_rows)

    print(f"Risultati salvati in: {txt_path}")
    print(f"Grid CSV salvato in : {csv_path}")


if __name__ == '__main__':
    main()
