import os
import pickle
import numpy as np
from sklearn.preprocessing import StandardScaler
from .pipeline_utils import (
    get_logger, load_dataset,
    FRAME_RATE_S, _CONN_ROBOT_A, _CONN_ROBOT_B,
)

def compute_15_distances(targets_human: np.ndarray, targets_robot: np.ndarray) -> np.ndarray:
    """
    Compute the minimum distance from each of the 15 human joints to any robot link.

    Vectorised: replaces a double Python loop over (H, J) with a single numpy
    broadcast, reducing cost from H * 15 Python calls to one numpy kernel.

    Memory note: the intermediate tensor has shape (N, H, 15, R, 3).
    For H=1, R=9, N=5000 → ~16 MB (float32); for H=25 → ~400 MB.
    Pass a horizon subset (e.g. [:, 0:1, ...]) when memory is constrained.

    Args:
        targets_human: Human joint positions, shape (N, H, 15, 3).
        targets_robot:  Robot joint positions, shape (N, H, R, 3).

    Returns:
        dist_matrix: Minimum distance from each human joint to any robot joint,
                     shape (N, H, 15).
    """
    # (N, H, 15, 1, 3) - (N, H, 1, R, 3)  →  (N, H, 15, R, 3)
    diffs = targets_human[..., np.newaxis, :] - targets_robot[:, :, np.newaxis, ...]
    dists = np.linalg.norm(diffs, axis=-1)   # (N, H, 15, R)
    return np.min(dists, axis=-1)            # (N, H, 15)

def compute_knn_features(
    targets_h: np.ndarray,
    targets_r: np.ndarray,
    preds_h: np.ndarray,
) -> np.ndarray:
    """
    Compute the (N, 38) KNN feature vector.

    Feature layout (F=38, unscaled):
        [ dist_0 … dist_14 ]       — 15 minimum joint→robot distances at frame H=0
        [ vel_h_0 … vel_h_14 ]     — 15 human joint velocity norms  (H=0 → H=1)
        [ vel_r_0 … vel_r_7  ]     —  8 robot link-centre velocity norms (H=0 → H=1)

    Velocities are finite differences between H=0 and H=1, divided by FRAME_RATE_S.
    Human velocities use GCN predictions (consistent between calibration and test;
    available in both pkl files). Robot velocities use ground truth (always known,
    zero data leakage).

    Args:
        targets_h: GT human joint positions, shape (N, 25, 15, 3).
        targets_r: GT robot joint positions, shape (N, 25,  9, 3).
        preds_h:   GCN predictions,          shape (N, 25, 15, 3).

    Returns:
        X_knn: Feature matrix, shape (N, 38), dtype float32.
    """
    # --- 15 minimum joint→robot distances at frame H=0 ---
    distances = compute_15_distances(
        targets_h[:, 0:1, ...], targets_r[:, 0:1, ...]
    )[:, 0, :]                                            # (N, 15)

    # --- 15 human joint velocity norms (H=0 → H=1, from predictions) ---
    vel_h_vec = (preds_h[:, 1, :, :] - preds_h[:, 0, :, :]) / FRAME_RATE_S  # (N, 15, 3)
    vel_h_norm = np.linalg.norm(vel_h_vec, axis=-1)                           # (N, 15)

    # --- 8 robot link-centre velocity norms (H=0 → H=1, from GT) ---
    r_centers_0 = 0.5 * (
        targets_r[:, 0, _CONN_ROBOT_A, :] + targets_r[:, 0, _CONN_ROBOT_B, :]
    )  # (N, 8, 3)
    r_centers_1 = 0.5 * (
        targets_r[:, 1, _CONN_ROBOT_A, :] + targets_r[:, 1, _CONN_ROBOT_B, :]
    )  # (N, 8, 3)
    vel_r_norm = np.linalg.norm(
        (r_centers_1 - r_centers_0) / FRAME_RATE_S, axis=-1
    )                                                                          # (N, 8)

    return np.concatenate([distances, vel_h_norm, vel_r_norm], axis=1).astype(np.float32)


def process_offline_data(train_data_path: str, exp_dir: str, use_velocity_features: bool = True) -> dict:
    """
    Phases 1 & 2: build and cache the offline artefacts required by the pipeline.

    Loads the calibration dataset, computes KNN features (F=38: distances +
    velocities), fits a StandardScaler, and computes residuals and global
    covariance matrices for all (joint, horizon) pairs.

    Note: BallTree has been removed. KNN search now uses batched torch.cdist on
    GPU inside score_extraction.py and test_inference.py.

    Caching: if 'offline_workspace[_vel].pkl' already exists in exp_dir, it is
    loaded directly without recomputation.

    Args:
        train_data_path: Path to the calibration pickle file
                         (e.g. 'chico_calib_extraction.pkl').
        exp_dir:         Directory where 'offline_workspace[_vel].pkl' is saved.
        use_velocity_features: If True, use 38-D features (dist + vel); if False,
                               use 15-D (distances only). Controls which cached
                               workspace file is loaded.

    Returns:
        offline_artifacts: Dictionary with keys:
            'scaler'         — StandardScaler fitted on KNN features (F=38 or F=15).
            'storici_residui'— {j: {h: array(N, 3)}} — residuals for each (j, h).
            'sigma_global'   — {j: {h: array(3, 3)}} — global covariance matrix.
            'X_knn_scaled'   — Scaled KNN features, shape (N, 38 or 15).
    """
    log = get_logger()
    # Separate workspace per feature set: prevents silently loading the wrong
    # workspace when use_velocity_features changes between runs.
    ws_suffix = '_vel' if use_velocity_features else ''
    ws_label  = '38D (dist + vel)' if use_velocity_features else '15D (dist only)'
    log.info(f"=== PHASE 1 & 2: OFFLINE SETUP (KNN features {ws_label} + torch.cdist) ===")

    out_pkl = os.path.join(exp_dir, f'offline_workspace{ws_suffix}.pkl')
    if os.path.exists(out_pkl):
        log.info(f"Cached artefacts found at '{out_pkl}', loading from cache.")
        with open(out_pkl, 'rb') as f:
            return pickle.load(f)

    log.info(f"Loading calibration set: {train_data_path}")
    train_data = load_dataset(train_data_path)

    targets_h = train_data['targets_human']
    targets_r = train_data['targets_robot']
    preds_h = train_data['preds']

    log.info(f"Computing KNN features (N, {ws_label})...")
    X_knn = compute_knn_features(targets_h, targets_r, preds_h)  # always (N, 38)
    if not use_velocity_features:
        # Keep only the 15 joint→robot distance columns
        from .pipeline_utils import N_JOINTS as _NJ
        X_knn = X_knn[:, :_NJ]   # (N, 15)

    log.info(f"Scaling to {X_knn.shape[1]} dimensions (StandardScaler)...")
    scaler = StandardScaler().fit(X_knn)
    X_knn_scaled = scaler.transform(X_knn).astype(np.float32)

    log.info("Computing residual tensor and global covariance matrices...")
    residui_train = targets_h - preds_h  # (N, 25, 15, 3)
    N = residui_train.shape[0]

    # Uniform [j][h] indexing — same as nc_scores and sigma_global:
    #   storici_residui[j][h]  →  joint first, horizon second
    storici_residui = {j: {h: None for h in range(1, 26)} for j in range(15)}
    sigma_global = {j: {} for j in range(15)}

    # Compute all 375 covariance matrices (j, h) in a single einsum.
    means = residui_train.mean(axis=0)              # (25, 15, 3)
    centered = residui_train - means[np.newaxis]     # (N, 25, 15, 3)
    sigma_all = np.einsum('nhjp,nhjq->hjpq', centered, centered) / (N - 1)  # (25, 15, 3, 3)

    for j in range(15):
        for h in range(1, 26):
            storici_residui[j][h] = residui_train[:, h-1, j, :]
            sigma_global[j][h] = sigma_all[h-1, j]

    offline_artifacts = {
        'scaler':          scaler,
        'storici_residui': storici_residui,
        'sigma_global':    sigma_global,
        'X_knn_scaled':    X_knn_scaled,
    }

    os.makedirs(exp_dir, exist_ok=True)
    with open(out_pkl, 'wb') as f:
        pickle.dump(offline_artifacts, f)

    log.info(f"Offline workspace saved to '{out_pkl}'.")
    return offline_artifacts
