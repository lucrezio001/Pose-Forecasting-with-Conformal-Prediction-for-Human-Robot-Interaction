import numpy as np
import os
import pickle
from tqdm import tqdm
from .pipeline_utils import KNN_BLEND_LOCAL, SVD_EPSILON, compute_mahalanobis_scores_batch, svd_pseudoinverse, get_logger, knn_torch_batched

def compute_non_conformity_scores(offline_artifacts: dict, config: dict) -> tuple[dict, dict]:
    """
    Phase 2.5: compute non-conformity scores and covariance diagonals.

    For each sample n, joint j, and horizon h, computes the Mahalanobis score
    of the residual against the calibration distribution:
        score(n, j, h) = eps(n,j,h)ᵀ · Σ_inv(n,j,h) · eps(n,j,h)

    Covariance estimation:
    - use_knn=False: Σ = sigma_global[j][h] (constant; one SVD per (j,h))
    - use_knn=True:  Σ = KNN_BLEND_LOCAL * Σ_local + (1-KNN_BLEND_LOCAL) * Σ_global

    Args:
        offline_artifacts: Output of process_offline_data.
        config:            Config dict with 'ablation' (use_knn_matrices,
                           temporal_strategy) and 'model_params' (k_neighbors).

    Returns:
        nc_scores:     {j: {h: array(N)}}    — Mahalanobis scores.
        cov_diagonals: {j: {h: array(N, 3)}} — per-axis variances (X, Y, Z).
    """
    log = get_logger()
    log.info("=== PHASE 2.5: Non-Conformity Scores and Covariances (15 joints × 25 horizons) ===")

    abl_cfg = config.get('ablation', {})
    use_knn = abl_cfg.get('use_knn_matrices', True)
    temporal_strategy = abl_cfg.get('temporal_strategy', 'per_horizon')

    k_neighbors = config['model_params']['k_neighbors']
    X_knn_scaled = offline_artifacts['X_knn_scaled']
    storici_residui = offline_artifacts['storici_residui']
    sigma_global = offline_artifacts['sigma_global']

    N = X_knn_scaled.shape[0]

    if use_knn:
        # Self-query: each calibration sample finds its k neighbours within
        # the same set (X_query = X_ref = X_knn_scaled).
        # Batched torch.cdist on GPU: ~15 ms for 30k×30k (F=38).
        log.info(f"KNN (torch.cdist) for {N} calibration samples (k={k_neighbors})...")
        all_neighbors_indices = knn_torch_batched(X_knn_scaled, X_knn_scaled, k=k_neighbors)

    nc_scores = {j: {h: np.zeros(N) for h in range(1, 26)} for j in range(15)}
    cov_diagonals = {j: {h: np.zeros((N, 3)) for h in range(1, 26)} for j in range(15)}

    for j in tqdm(range(15), desc="      Processing joints"):
        for h in range(1, 26):
            h_matrix = 25 if temporal_strategy == 'constant' else h
            res_all = storici_residui[j][h]   # (N, 3)
            sig_glob = sigma_global[j][h_matrix]

            if not use_knn:
                # Fast path: sig_target is constant across all N samples.
                # One SVD per (j, h), then vectorised Mahalanobis over all N.
                scores_h_j, diags_h_j = compute_mahalanobis_scores_batch(
                    res_all, sig_glob, SVD_EPSILON
                )
            else:
                # KNN path: each sample has its own local covariance.
                # SVD cannot be shared; computed individually per sample.
                scores_h_j = np.zeros(N)
                diags_h_j = np.zeros((N, 3))
                for n in range(N):
                    idx_neighbors = all_neighbors_indices[n]
                    sig_loc = np.cov(res_all[idx_neighbors], rowvar=False)
                    sig_target = KNN_BLEND_LOCAL * sig_loc + (1.0 - KNN_BLEND_LOCAL) * sig_glob
                    sig_inv = svd_pseudoinverse(sig_target, SVD_EPSILON)
                    eps_n = res_all[n]
                    scores_h_j[n] = eps_n.T @ sig_inv @ eps_n
                    diags_h_j[n] = np.diag(sig_target)

            nc_scores[j][h] = scores_h_j
            cov_diagonals[j][h] = diags_h_j

    return nc_scores, cov_diagonals

def process_and_save_scores(offline_artifacts: dict, config: dict, offline_dir: str) -> tuple[dict, dict]:
    abl_cfg = config.get('ablation', {})
    suffix = ""
    if not abl_cfg.get('use_knn_matrices', True): suffix += "_noKNN"
    if abl_cfg.get('temporal_strategy', 'per_horizon') == 'constant': suffix += "_constTime"

    bundle_filename = f'scores_and_diags{suffix}.pkl'
    bundle_path = os.path.join(offline_dir, bundle_filename)

    log = get_logger()
    if os.path.exists(bundle_path):
        log.info(f"Cached scores bundle found at '{bundle_path}', loading from cache.")
        with open(bundle_path, 'rb') as f:
            data_bundle = pickle.load(f)
        return data_bundle['nc_scores'], data_bundle['cov_diagonals']

    nc_scores, cov_diagonals = compute_non_conformity_scores(offline_artifacts, config)

    log.info(f"Saving scores bundle to '{bundle_path}'...")
    with open(bundle_path, 'wb') as f:
        pickle.dump({'nc_scores': nc_scores, 'cov_diagonals': cov_diagonals}, f)

    return nc_scores, cov_diagonals
