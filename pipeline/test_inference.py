import os
import pickle
import numpy as np
from tqdm import tqdm
from joblib import Parallel, delayed
from .data_prep import compute_knn_features
from .train_regressor import KINEMATIC_GROUPS, JOINT_NAMES
from .pipeline_utils import build_feature_matrix, KNN_BLEND_LOCAL, SVD_EPSILON, compute_mahalanobis_scores_batch, svd_pseudoinverse, get_logger, load_dataset, validate_offline_artifacts, knn_torch_batched, N_JOINTS

def compute_scores_for_joint(j, N_test, temp_strat, use_knn, storici_residui, sigma_global, test_residuals, test_neighbors):
    """
    Compute Mahalanobis scores and covariance matrices for joint j over the full test set.

    Anti-crash strategy (WinError 1450 on Windows with joblib):
    Returns plain NumPy arrays (3D/4D) instead of dicts.
    Joblib memory-maps them automatically with zero overhead.

    SVD optimisation:
    - use_knn=False: one SVD per (j, h), vectorised Mahalanobis over N.
    - use_knn=True:  one SVD per sample (each sample has a different local covariance).

    Args:
        j:               Human joint index (0..14).
        N_test:          Number of clips in the test set.
        temp_strat:      'per_horizon' or 'constant' (always use h=25 for sigma).
        use_knn:         If True, use local KNN covariance per sample.
        storici_residui: Calibration residuals: storici_residui[h][j] → array(N_calib, 3).
        sigma_global:    Global covariances: sigma_global[j][h] → array(3, 3).
        test_residuals:  Test-set residuals, shape (N_test, 25, 15, 3).
        test_neighbors:  KNN neighbour indices for each test clip, shape (N_test, k) or None.

    Returns:
        j:        Joint index (for reordering in the Parallel call).
        scores_j: Mahalanobis scores, shape (25, N_test).
        covs_j:   Covariance matrices, shape (25, N_test, 3, 3).
    """
    scores_j = np.zeros((25, N_test))
    covs_j = np.zeros((25, N_test, 3, 3))

    for h in range(1, 26):
        h_matrix = 25 if temp_strat == 'constant' else h
        res_calib = storici_residui[j][h]   # (N_calib, 3)
        sig_glob = sigma_global[j][h_matrix]
        eps_all = test_residuals[:, h-1, j, :]  # (N_test, 3)

        if not use_knn:
            # Fast path: constant covariance across all samples
            sig_inv = svd_pseudoinverse(sig_glob, SVD_EPSILON)
            scores_j[h-1] = np.sum((eps_all @ sig_inv) * eps_all, axis=1)
            covs_j[h-1] = np.broadcast_to(sig_glob, (N_test, 3, 3)).copy()
        else:
            # KNN path: local covariance per sample
            for n in range(N_test):
                sig_loc = np.cov(res_calib[test_neighbors[n]], rowvar=False)
                sig_target = KNN_BLEND_LOCAL * sig_loc + (1.0 - KNN_BLEND_LOCAL) * sig_glob
                sig_inv = svd_pseudoinverse(sig_target, SVD_EPSILON)
                scores_j[h-1, n] = eps_all[n] @ sig_inv @ eps_all[n]
                covs_j[h-1, n] = sig_target

    return j, scores_j, covs_j

def run_test_inference(
    config: dict,
    exp_dir: str,
    offline_artifacts: dict,
    models_dict: dict | None = None,
) -> tuple[str, int]:
    """
    Phase 4: batch inference on the test set with the trained regressors.

    Flow:
    1. Load the test set and compute KNN distance features.
    2. Compute non-conformity scores for each (joint, horizon) in parallel
       (joblib prefer='threads' — numpy releases the GIL for linear-algebra
       operations, so threads are sufficient and lighter than processes).
    3. Run batch inference with the trained models to obtain predicted thresholds
       for each clip × frame × joint.
    4. Assemble the result bundle and save it as 'test_results.pkl'.

    Args:
        config:            Runtime config.
        exp_dir:           Experiment directory (contains 'trained_regressors.pkl').
        offline_artifacts: Output of process_offline_data.
        models_dict:       If provided, use these in-memory models instead of loading
                           from disk (needed for TabPFN/TabICL which cannot be pickled).

    Returns:
        res_path: Path to the saved 'test_results.pkl'.
        N_test:   Number of clips in the test set.
    """
    log = get_logger()
    log.info("=== PHASE 4: TEST SET INFERENCE (PARALLEL) ===")

    test_pkl = config['directories']['test_data']
    log.info(f"Loading test set: {test_pkl}")
    abl_cfg = config.get('ablation', {})
    use_velocity_features = abl_cfg.get('use_velocity_features', True)
    validate_offline_artifacts(offline_artifacts, use_velocity_features=use_velocity_features)
    test_data = load_dataset(test_pkl)

    targets_h = test_data['targets_human']
    targets_r = test_data['targets_robot']
    preds = test_data['preds']

    log.info("Computing spatial features (KNN distances) on the test set...")
    # compute_knn_features always returns (N, 38); if use_velocity_features=False
    # we trim to (N, 15) — consistent with the offline_workspace.pkl (F=15).
    X_knn = compute_knn_features(targets_h, targets_r, preds)  # (N, 38)
    if not use_velocity_features:
        X_knn = X_knn[:, :N_JOINTS]   # (N, 15)
    scaler = offline_artifacts['scaler']
    X_test_scaled = scaler.transform(X_knn).astype(np.float32)
    N_test = X_test_scaled.shape[0]

    use_knn = abl_cfg.get('use_knn_matrices', True)
    temp_strat = abl_cfg.get('temporal_strategy', 'per_horizon')

    storici_residui = offline_artifacts['storici_residui']
    sigma_global = offline_artifacts['sigma_global']
    k_neighbors = config['model_params']['k_neighbors']
    X_calib_scaled = offline_artifacts['X_knn_scaled']

    test_neighbors = None
    if use_knn:
        # Batched torch.cdist: N_test queries against N_calib (F=38), ~15 ms on GPU
        log.info(f"KNN (torch.cdist) for {N_test} test samples (k={k_neighbors})...")
        test_neighbors = knn_torch_batched(X_test_scaled, X_calib_scaled, k=k_neighbors)

    test_residuals = targets_h - preds

    log.info("Computing Mahalanobis scores (parallel across 15 joints)...")
    # n_jobs=4: explicit cap to avoid exhausting the Windows thread pool (WinError 1450)
    # after a long grid search. With use_knn=False (common case), the per-joint work
    # is just 1 SVD + vectorised Mahalanobis — 4 threads are sufficient.
    risultati = Parallel(n_jobs=4, prefer="threads")(
        delayed(compute_scores_for_joint)(
            j, N_test, temp_strat, use_knn, storici_residui, sigma_global, test_residuals, test_neighbors
        ) for j in range(15)
    )

    risultati.sort(key=lambda x: x[0])

    true_test_scores = {j: {h: ris[1][h-1] for h in range(1, 26)} for j, ris in enumerate(risultati)}
    test_covariances = {j: {h: ris[2][h-1] for h in range(1, 26)} for j, ris in enumerate(risultati)}

    active_model_name = config.get('active_model', 'xgb').upper()
    log.info(f"Batch inference with {active_model_name} models...")
    if models_dict is None:
        model_path = os.path.join(exp_dir, 'trained_regressors.pkl')
        log.info(f"Loading models from disk: '{model_path}'...")
        with open(model_path, 'rb') as f:
            models_dict = pickle.load(f)
    else:
        log.info("Using in-memory models (no disk access).")

    predicted_thresholds = np.zeros((N_test, 25, 15))
    use_distances = abl_cfg.get('use_distances', True)
    use_time = abl_cfg.get('use_time_feature', True)
    past_window = abl_cfg.get('past_window', 2)

    for j in range(15):
        group = KINEMATIC_GROUPS.get(j, [j])
        for h in range(1, 26):
            X_h = build_feature_matrix(
                X_test_scaled, h, true_test_scores, group,
                use_distances, use_time, past_window
            )
            regressor = models_dict[j][h]
            preds_h = np.maximum(regressor.predict(X_h), 0)
            predicted_thresholds[:, h-1, j] = preds_h

    log.info("Assembling final results...")
    # (15, 25, N_test, 3, 3) → transpose → (N_test, 25, 15, 3, 3)
    cov_matrix_bundle = np.stack(
        [np.stack([test_covariances[j][h] for h in range(1, 26)], axis=0) for j in range(15)],
        axis=0,
    ).transpose(2, 1, 0, 3, 4)

    results_bundle = {
        'targets_human': targets_h,
        'targets_robot': targets_r,
        'preds_human': preds,
        'predicted_thresholds_mah': predicted_thresholds,
        'covariances': cov_matrix_bundle,
        'true_test_scores': true_test_scores
    }

    res_path = os.path.join(exp_dir, 'test_results.pkl')
    with open(res_path, 'wb') as f:
        pickle.dump(results_bundle, f)

    log.info(f"Inference complete. Results saved to: {res_path}")
    return res_path, N_test
