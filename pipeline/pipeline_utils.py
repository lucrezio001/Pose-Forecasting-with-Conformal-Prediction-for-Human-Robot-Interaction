"""
Shared utilities for the CHICO conformal-prediction pipeline.
Contains constants, feature-engineering helpers, vectorised SVD operations,
and I/O helpers (structured logging, dataset loading).
"""
import logging
import os
import pickle
import numpy as np

# ─── PIPELINE CONSTANTS ───────────────────────────────────────────────────────

N_JOINTS: int = 15        # Number of human joints in the CHICO dataset
N_HORIZONS: int = 25      # Predicted future frames (1–25)
FRAME_RATE_MS: int = 40   # Frame interval in milliseconds (25 fps)
FRAME_RATE_S: float = FRAME_RATE_MS / 1000.0  # Frame interval in seconds (0.04 s)

# Robot link connectivity: 9 sequential joints → 8 links (base → end-effector).
# Mirrors CONN_ROBOT in evaluate_fcl.py; redefined here to avoid a circular import.
N_ROBOT_LINKS: int = 8
_CONN_ROBOT_A: np.ndarray = np.arange(N_ROBOT_LINKS, dtype=np.int32)
_CONN_ROBOT_B: np.ndarray = np.arange(1, N_ROBOT_LINKS + 1, dtype=np.int32)

# KNN feature vector dimensionality (used by BallTree / torch.cdist):
#   15 minimum joint→robot distances  (spatial state)
#   15 human joint velocity norms     (human kinematics, H=0→H=1)
#    8 robot link velocity norms      (robot kinematics, H=0→H=1)
N_KNN_FEATURES: int = N_JOINTS + N_JOINTS + N_ROBOT_LINKS  # = 38

# Fraction of the calibration set reserved for the internal validation split.
# 95% goes to regressor training; 5% to FCL evaluation.
TRAIN_VAL_SPLIT: float = 0.05

# Mixing coefficient for local covariance estimation (KNN blend):
# sig_target = KNN_BLEND_LOCAL * sig_local + (1 - KNN_BLEND_LOCAL) * sig_global
KNN_BLEND_LOCAL: float = 0.95

# Numerical regularisation threshold for the SVD pseudo-inverse:
# eigenvalues < SVD_EPSILON are zeroed instead of inverted.
SVD_EPSILON: float = 0.001


# ─── LOGGING ──────────────────────────────────────────────────────────────────

def setup_logging(exp_dir: str | None = None, level: int = logging.INFO) -> logging.Logger:
    """
    Configure and return the main pipeline logger.

    Always writes to stdout; also writes to 'pipeline.log' inside exp_dir when provided.
    Format includes timestamp, level, and message — useful for overnight batch runs.

    Args:
        exp_dir: Experiment directory where 'pipeline.log' is written. If None,
                 stdout only.
        level:   Logging level (default: INFO).

    Returns:
        Configured logger named 'chico'.
    """
    logger = logging.getLogger('chico')
    # Avoid duplicate handlers when called multiple times (e.g. N-experiment batch)
    if logger.handlers:
        return logger

    logger.setLevel(level)
    fmt = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S')

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    if exp_dir is not None:
        os.makedirs(exp_dir, exist_ok=True)
        file_handler = logging.FileHandler(os.path.join(exp_dir, 'pipeline.log'))
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger


def get_logger() -> logging.Logger:
    """Return the 'chico' logger (or a base logger if setup has not been called yet)."""
    return logging.getLogger('chico')


# ─── I/O ──────────────────────────────────────────────────────────────────────

def load_dataset(pkl_path: str) -> dict:
    """
    Load a pickle dataset and verify required keys.

    Args:
        pkl_path: Path to the .pkl file containing 'targets_human',
                  'targets_robot', and 'preds'.

    Returns:
        Dictionary with dataset arrays.

    Raises:
        FileNotFoundError: If the file does not exist.
        KeyError: If required keys are missing.
    """
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"Dataset not found: {pkl_path}")
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    required = {'targets_human', 'targets_robot', 'preds'}
    missing = required - set(data.keys())
    if missing:
        raise KeyError(f"Missing keys in dataset '{pkl_path}': {missing}")
    return data


def validate_offline_artifacts(artifacts: dict, use_velocity_features: bool = True) -> None:
    """
    Verify that offline_artifacts contains all required keys and that the
    dimensionality of X_knn_scaled matches the use_velocity_features flag.

    use_velocity_features=True  → expects N_KNN_FEATURES=38 (distances + velocities)
    use_velocity_features=False → expects N_JOINTS=15 (distances only)

    Args:
        artifacts:             Dictionary produced by process_offline_data().
        use_velocity_features: If True, checks that X_knn_scaled has F=38.

    Raises:
        KeyError:   If required keys are missing.
        ValueError: If X_knn_scaled shape does not match the flag.
    """
    required = {'scaler', 'storici_residui', 'sigma_global', 'X_knn_scaled'}
    missing = required - set(artifacts.keys())
    if missing:
        raise KeyError(f"offline_artifacts: missing keys {missing}")
    expected = N_KNN_FEATURES if use_velocity_features else N_JOINTS
    n_feat = artifacts['X_knn_scaled'].shape[1]
    if n_feat != expected:
        ws_file = 'offline_workspace_vel.pkl' if use_velocity_features else 'offline_workspace.pkl'
        raise ValueError(
            f"X_knn_scaled has {n_feat} columns, expected {expected} "
            f"(use_velocity_features={use_velocity_features}). "
            f"Delete '{ws_file}' to regenerate it with the correct features."
        )


# ─── FEATURE ENGINEERING ──────────────────────────────────────────────────────

def knn_torch_batched(
    X_query: np.ndarray,
    X_ref: np.ndarray,
    k: int,
    batch_size: int = 8000,
) -> np.ndarray:
    """
    Exact k-NN search via batched torch.cdist on GPU (CPU fallback).

    Replaces sklearn BallTree for finding the k nearest neighbours in L2 norm.
    Advantages over BallTree:
      - GPU: ~15 ms for 60k queries against 30k refs (F=38) vs ~60 ms with BallTree
      - No auxiliary structure to build or serialise
      - Scales linearly with N_ref; optimal when k/N >= 5 % (BallTree degrades)

    GPU memory per chunk (batch_size=8000, N_ref=30k):
      8000 × 30000 × 4 bytes = 960 MB — safe on 16 GB VRAM.

    Args:
        X_query:    Query features, shape (N_query, F). Numpy float32/64.
        X_ref:      Reference features (calibration set), shape (N_ref, F).
        k:          Number of neighbours to return.
        batch_size: Queries per GPU iteration. Reduce if OOM (default 8000).

    Returns:
        indices: k nearest-neighbour indices for each query,
                 shape (N_query, k), dtype int64.
    """
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    X_ref_t = torch.tensor(X_ref, dtype=torch.float32, device=device)
    N = len(X_query)
    indices = np.empty((N, k), dtype=np.int64)

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        X_q_t = torch.tensor(X_query[start:end], dtype=torch.float32, device=device)
        D = torch.cdist(X_q_t, X_ref_t)                          # (batch, N_ref)
        _, idx = torch.topk(D, k=k, largest=False, dim=1)        # k smallest
        indices[start:end] = idx.cpu().numpy()

    del X_ref_t
    try:
        import torch as _torch
        if _torch.cuda.is_available():
            _torch.cuda.empty_cache()
    except Exception:
        pass

    return indices


def build_feature_matrix(
    X_scaled: np.ndarray,
    h: int,
    scores: dict,
    group: list,
    use_distances: bool,
    use_time_feature: bool,
    past_window: int,
) -> np.ndarray:
    """
    Build the feature matrix for the regressor at time horizon h.

    Centralises the identical feature-engineering logic shared between
    train_regressor.py and test_inference.py.

    Args:
        X_scaled:         Scaled KNN features, shape (N, N_KNN_FEATURES=38).
                          Contains 15 distances + 15 human velocities + 8 robot velocities.
        h:                Current time horizon (1-indexed, range 1..25).
        scores:           Non-conformity scores dict: scores[j][h] → array(N).
        group:            Joint indices belonging to the kinematic group of the current joint.
        use_distances:    If True, include X_scaled as features.
        use_time_feature: If True, append h as a scalar feature.
        past_window:      Number of past steps to include as context (0 = none).

    Returns:
        X_h: Feature matrix, shape (N, n_features).
    """
    N = X_scaled.shape[0]

    X_h = X_scaled if use_distances else np.empty((N, 0))

    if use_time_feature:
        X_h = np.hstack([X_h, np.full((N, 1), h)])

    if past_window > 0:
        context_features = []
        for pw in range(1, past_window + 1):
            past_h = h - pw
            if past_h >= 1:
                group_scores = np.column_stack([scores[g][past_h] for g in group])
            else:
                group_scores = np.zeros((N, len(group)))
            context_features.append(group_scores)
        X_h = np.hstack([X_h] + context_features)

    return X_h


# ─── SVD OPERATIONS ───────────────────────────────────────────────────────────

def svd_pseudoinverse(sig: np.ndarray, threshold: float = SVD_EPSILON) -> np.ndarray:
    """
    Compute the pseudo-inverse of a 3×3 covariance matrix via SVD.

    Eigenvalues below threshold are zeroed for numerical stability.

    Args:
        sig:       Covariance matrix, shape (3, 3).
        threshold: Regularisation threshold for eigenvalues.

    Returns:
        sig_inv: Pseudo-inverse, shape (3, 3).
    """
    U, S, Vh = np.linalg.svd(sig)
    S_inv = np.where(S >= threshold, 1.0 / S, 0.0)
    return Vh.T @ np.diag(S_inv) @ U.T


def compute_mahalanobis_scores_batch(
    residuals: np.ndarray,
    sig: np.ndarray,
    threshold: float = SVD_EPSILON,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Mahalanobis scores and covariance diagonals in a vectorised fashion,
    optimised for the case where sig is constant across all samples (use_knn=False).

    Performs a single SVD on sig instead of N repeated SVDs, reducing cost from
    O(N * 3³) to O(3³) + O(N * 3).

    Args:
        residuals: Residuals, shape (N, 3).
        sig:       Shared covariance matrix, shape (3, 3).
        threshold: SVD regularisation threshold.

    Returns:
        scores: Mahalanobis scores, shape (N,).
        diags:  Covariance matrix diagonals, shape (N, 3).
                (Identical for all N in this constant-sigma case.)
    """
    sig_inv = svd_pseudoinverse(sig, threshold)
    scores = np.sum((residuals @ sig_inv) * residuals, axis=1)
    diags = np.tile(np.diag(sig), (residuals.shape[0], 1))
    return scores, diags
