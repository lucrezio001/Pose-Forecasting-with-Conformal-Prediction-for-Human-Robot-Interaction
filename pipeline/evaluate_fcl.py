import csv
import os
import pickle
import numpy as np
import fcl
from tqdm import tqdm
from joblib import Parallel, delayed
from .pipeline_utils import get_logger, FRAME_RATE_S

SOGLIA_COLLISIONE = 130.0  # mm — minimum body-robot distance below which a collision is declared

HUMAN_ATLAS_RADII = {
    "head": 0.10, "torso": 0.18, "upper_arm": 0.06,
    "lower_arm": 0.05, "upper_leg": 0.08, "lower_leg": 0.07,
}

# Human skeletal connections (joint-index pairs defining bone segments).
# Indices follow the CHICO-15 convention: 0=Pelvis, 1=R_Hip, 2=R_Knee, 3=R_Ankle,
# 4=L_Hip, 5=L_Knee, 6=L_Ankle, 7=Head, 8=Neck, 9=R_Shoulder, 10=R_Elbow,
# 11=R_Wrist, 12=L_Shoulder, 13=L_Elbow, 14=L_Wrist.
CONN_HUMAN = [
    (0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6),
    (4, 12), (0, 8), (12, 8), (8, 7),
    (12, 13), (13, 14), (11, 10), (10, 9), (8, 9), (9, 1)
]
# Robot connections: sequential links from base (0) to end-effector (8).
CONN_ROBOT = [(i, i + 1) for i in range(8)]
# Approximate radius of collaborative robot links (mm).
# Conservative empirical value for circular-arm industrial cobots (~4 cm).
RAGGIO_ROBOT = 40.0  # mm


def get_human_radius(joint_a: int, joint_b: int) -> float:
    """Return the anatomical radius in millimetres for a bone segment."""
    joint_mapping = {
        "head": [(8, 7)],
        "torso": [(0, 1), (0, 4), (0, 8), (12, 8), (8, 9), (4, 12), (9, 1)],
        "upper_arm": [(12, 13), (10, 9)],
        "lower_arm": [(13, 14), (11, 10)],
        "upper_leg": [(1, 2), (4, 5)],
        "lower_leg": [(2, 3), (5, 6)]
    }
    part_name = "torso"
    for part, connections in joint_mapping.items():
        if (joint_a, joint_b) in connections or (joint_b, joint_a) in connections:
            part_name = part
            break
    return HUMAN_ATLAS_RADII[part_name] * 1000.0


def get_joint_radius(joint_idx: int) -> float:
    """Return the maximum anatomical radius across all segments connected to a joint."""
    raggi = []
    for (a, b) in CONN_HUMAN:
        if joint_idx == a or joint_idx == b:
            raggi.append(get_human_radius(a, b))
    if not raggi:
        return 50.0
    return max(raggi)


# Precomputed lookup: JOINT_RADII[j] = max anatomical radius for joint j (mm).
JOINT_RADII = {j: get_joint_radius(j) for j in range(15)}

# Precomputed lookup: SEGMENT_RADII[(a,b)] = anatomical radius of bone segment (mm).
# Avoids calling get_human_radius() inside inner loops.
SEGMENT_RADII = {(a, b): get_human_radius(a, b) for a, b in CONN_HUMAN}
_MAX_ANAT_RADIUS = max(SEGMENT_RADII.values())

# NumPy arrays for vectorised robot link centre computation.
_CONN_ROBOT_A = np.array([a for a, b in CONN_ROBOT])
_CONN_ROBOT_B = np.array([b for a, b in CONN_ROBOT])

# NumPy arrays for vectorised human segment computation (used in precompute_dynamic_tensors).
_SEG_A = np.array([a for a, b in CONN_HUMAN])  # (16,) — joint-A index for each segment
_SEG_B = np.array([b for a, b in CONN_HUMAN])  # (16,) — joint-B index for each segment

# Fixed AABB margin for check_collision_gt(): no conformal expansion.
_GT_MAX_MARGIN = SOGLIA_COLLISIONE + _MAX_ANAT_RADIUS + RAGGIO_ROBOT


def crea_cilindro(p1: np.ndarray, p2: np.ndarray, raggio: float) -> fcl.CollisionObject:
    """Create a physics cylinder oriented between p1 and p2 with the given radius (mm)."""
    v_diff = p2 - p1
    lunghezza = np.linalg.norm(v_diff)
    if lunghezza < 1e-6:
        return fcl.CollisionObject(fcl.Cylinder(raggio, 0.001), fcl.Transform(np.eye(3), p1))
    direzione = v_diff / lunghezza
    centro = (p1 + p2) / 2.0
    z_axis = np.array([0.0, 0.0, 1.0])
    v = np.cross(z_axis, direzione)
    c = np.dot(z_axis, direzione)
    if c < -0.9999:
        R = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
    else:
        v_skew = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + v_skew + np.dot(v_skew, v_skew) * (1 / (1 + c))
    return fcl.CollisionObject(fcl.Cylinder(raggio, lunghezza), fcl.Transform(R, centro))


def crea_ellissoide_statistico(centro: np.ndarray, cov_matrix: np.ndarray, s_hat: float) -> fcl.CollisionObject:
    """
    Create an FCL ellipsoid oriented along the SVD decomposition of the covariance matrix.

    Semi-axes: sqrt(s_hat * lambda_i) where lambda_i are the eigenvalues of cov_matrix.
    Represents the conformal uncertainty region at level s_hat.
    """
    U, S, Vh = np.linalg.svd(cov_matrix)

    # Semi-axes: sqrt(threshold * eigenvalue). 1e-3 added for FCL numerical stability.
    a = np.sqrt(s_hat * S[0]) + 1e-3
    b = np.sqrt(s_hat * S[1]) + 1e-3
    c = np.sqrt(s_hat * S[2]) + 1e-3

    # Determinant correction (FCL requires a proper rotation matrix, det=+1).
    if np.linalg.det(U) < 0:
        U[:, 2] *= -1

    return fcl.CollisionObject(fcl.Ellipsoid(a, b, c), fcl.Transform(U, centro))


def check_collision_gt(pose_umano: np.ndarray, pose_robot: np.ndarray) -> bool:
    """
    GROUND TRUTH: check collision via bone segments (cylinders) vs robot links (cylinders).

    Collision = d(human_cylinder, robot_cylinder) < SOGLIA_COLLISIONE in any frame.

    Args:
        pose_umano: Shape (T, 15, 3) — human joint positions for T frames.
        pose_robot: Shape (T, 9, 3)  — robot joint positions for T frames.

    Returns:
        True if at least one frame contains a collision.
    """
    num_frames = pose_umano.shape[0]
    req, res = fcl.DistanceRequest(), fcl.DistanceResult()
    for t in range(num_frames):
        if _frame_quick_reject(pose_umano[t], pose_robot[t], _GT_MAX_MARGIN):
            continue
        robot_objs = [crea_cilindro(pose_robot[t, a], pose_robot[t, b], RAGGIO_ROBOT) for a, b in CONN_ROBOT]
        for (a, b) in CONN_HUMAN:
            human_obj = crea_cilindro(pose_umano[t, a], pose_umano[t, b], SEGMENT_RADII[(a, b)])
            for r_obj in robot_objs:
                if fcl.distance(human_obj, r_obj, req, res) <= SOGLIA_COLLISIONE:
                    return True
    return False


def check_collision_pred_conformal(
    pose_umano_pred: np.ndarray,
    pose_robot: np.ndarray,
    W_clip: np.ndarray,
    Cov_clip: np.ndarray,
) -> bool:
    """
    STANDARD PREDICTION: joints as statistical ellipsoids vs robot links as cylinders.

    Collision = d(ellipsoid_j, robot_cylinder) < 130mm + r_anat,j in any frame.

    Args:
        pose_umano_pred: Shape (T, 15, 3) — predicted human joint positions.
        pose_robot:      Shape (T, 9, 3)  — robot ground-truth positions.
        W_clip:          Shape (T, 15)    — predicted Mahalanobis thresholds (Q_hat).
        Cov_clip:        Shape (T, 15, 3, 3) — per-joint covariance matrices.

    Returns:
        True if at least one frame/joint triggers a proximity alarm.
    """
    num_frames = pose_umano_pred.shape[0]
    # Pre-compute AABB margins for all frames: conservative bound including conformal expansion.
    # Vectorised SVD over (T, 15, 3, 3) to get lambda_max without a Python loop.
    sv_all = np.linalg.svd(Cov_clip, compute_uv=False)           # (T, 15, 3)
    r_cp_max = np.sqrt(np.maximum(W_clip, 0.0) * sv_all[..., 0]) # (T, 15)
    max_margins = SOGLIA_COLLISIONE + _MAX_ANAT_RADIUS + RAGGIO_ROBOT + r_cp_max.max(axis=1)  # (T,)
    req, res = fcl.DistanceRequest(), fcl.DistanceResult()
    for t in range(num_frames):
        if _frame_quick_reject(pose_umano_pred[t], pose_robot[t], float(max_margins[t])):
            continue
        robot_objs = [crea_cilindro(pose_robot[t, a], pose_robot[t, b], RAGGIO_ROBOT) for a, b in CONN_ROBOT]
        for j in range(15):
            s_hat = max(W_clip[t, j], 0.0)
            human_obj = crea_ellissoide_statistico(pose_umano_pred[t, j], Cov_clip[t, j], s_hat)
            soglia_dinamica = SOGLIA_COLLISIONE + JOINT_RADII[j]
            for r_obj in robot_objs:
                if fcl.distance(human_obj, r_obj, req, res) <= soglia_dinamica:
                    return True
    return False


def _build_robot_objects(targets_r_frame: np.ndarray) -> list:
    """Build FCL objects for robot links at a single frame. Input shape: (9, 3)."""
    return [crea_cilindro(targets_r_frame[a], targets_r_frame[b], RAGGIO_ROBOT) for a, b in CONN_ROBOT]


def _frame_quick_reject(preds_h_frame: np.ndarray, targets_r_frame: np.ndarray, max_margin: float) -> bool:
    """
    Conservative AABB pre-filter. Returns True if no collision is geometrically
    possible in this frame, allowing all FCL checks to be skipped.

    max_margin must be a guaranteed upper bound on any detection radius, so the
    filter can never produce false negatives (missed collisions).
    """
    h_min = preds_h_frame.min(axis=0) - max_margin
    h_max = preds_h_frame.max(axis=0) + max_margin
    r_min = targets_r_frame.min(axis=0)
    r_max = targets_r_frame.max(axis=0)
    return bool(np.any(h_min > r_max) or np.any(h_max < r_min))


def check_collision_conformal_frame(pose_h_frame, W_frame, Cov_frame, robot_objs):
    """
    Stage 1 — Attention mechanism (single frame).

    Checks whether at least one conformal ellipsoid for joint j comes within the
    threshold of a robot link: d(ellipsoid_j, cyl_robot) < 130mm + r_anat,j.
    Uses pre-built robot_objs to avoid re-allocating FCL objects.
    """
    req, res = fcl.DistanceRequest(), fcl.DistanceResult()
    for j in range(15):
        s_hat = max(W_frame[j], 0.0)
        human_obj = crea_ellissoide_statistico(pose_h_frame[j], Cov_frame[j], s_hat)
        soglia_j = SOGLIA_COLLISIONE + JOINT_RADII[j]
        for r_obj in robot_objs:
            if fcl.distance(human_obj, r_obj, req, res) <= soglia_j:
                return True
    return False


def check_collision_dynamic_frame(
    preds_h_frame, preds_h_prev,
    targets_r_frame, targets_r_prev,
    W_frame, Cov_frame,
    robot_objs, allarme_conformal,
    m_base_mm, tau
):
    """
    Stage 2 — Collision with soft-clipped inflated cylinder (single frame).

    Formula (all quantities in mm and mm/s):

        R_cp,j   = sqrt(W[j] * lambda_max(Cov[j]))       # CP ellipsoid major semi-axis
        V_rel    = ||V_human_seg - V_robot_link||         # 3D relative velocity (specific pair)
        m_t      = m_base + tau * V_rel                   # dynamic physical threshold
        R_soft   = m_t * tanh(R_cp / m_t)                # soft-clipping (Catoni-Giulini)
        R_umano  = r_anat + R_soft                        # final FCL capsule radius

    Collision: fcl.distance(human_capsule, cyl_robot) <= 130mm.
    If allarme_conformal=False, only r_anat is used (no inflation).

    Guaranteed property: R_soft <= R_cp (tanh(x) <= x for x >= 0),
    so the AABB pre-filter margin is always conservative.
    """
    # Precompute R_cp per joint: sqrt(W[j] * lambda_max(Cov[j]))
    # lambda_max is the first singular value (SVD of PSD matrix = eigenvalues)
    R_cp = np.array([
        np.sqrt(max(W_frame[j], 0.0) * np.linalg.svd(Cov_frame[j], compute_uv=False)[0])
        for j in range(15)
    ])  # mm

    # AABB pre-filter: safe skip if bounding boxes are clearly separated.
    # max_margin = maximum possible detection distance for any pair.
    # Since R_soft <= R_cp (tanh property), use R_cp.max() as the upper bound.
    max_margin = SOGLIA_COLLISIONE + _MAX_ANAT_RADIUS + RAGGIO_ROBOT + float(R_cp.max())
    if _frame_quick_reject(preds_h_frame, targets_r_frame, max_margin):
        return False

    # Human joint velocities: 3D vectors (mm/s)
    if preds_h_prev is not None:
        vel_human = (preds_h_frame - preds_h_prev) / FRAME_RATE_S  # (15, 3)
    else:
        vel_human = np.zeros((15, 3))

    # Robot link-centre velocities: (8, 3) mm/s
    # Uses _CONN_ROBOT_A/B for vectorised computation without a Python loop.
    if targets_r_prev is not None:
        r_curr = 0.5 * (targets_r_frame[_CONN_ROBOT_A] + targets_r_frame[_CONN_ROBOT_B])
        r_prev = 0.5 * (targets_r_prev[_CONN_ROBOT_A] + targets_r_prev[_CONN_ROBOT_B])
        vel_robot = (r_curr - r_prev) / FRAME_RATE_S  # (8, 3)
    else:
        vel_robot = np.zeros((8, 3))

    req = fcl.DistanceRequest()

    for a, b in CONN_HUMAN:
        r_anat = SEGMENT_RADII[(a, b)]

        if allarme_conformal:
            # R_cp for this segment: max over the two endpoint joints
            R_cp_seg = max(R_cp[a], R_cp[b])
            # Velocity of the segment centre (3D vector)
            v_h = 0.5 * (vel_human[a] + vel_human[b])

        for rob_idx, rob_obj in enumerate(robot_objs):
            if allarme_conformal:
                # V_rel: relative velocity between human segment and specific robot link
                V_rel = np.linalg.norm(v_h - vel_robot[rob_idx])
                m_t = m_base_mm + tau * V_rel
                # Asymptotic soft-clipping: R_soft → R_cp for R_cp << m_t (linear),
                # R_soft → m_t for R_cp >> m_t (saturation). Always R_soft <= R_cp.
                R_soft = m_t * np.tanh(R_cp_seg / m_t) if m_t > 1e-9 else 0.0
                r_test = r_anat + R_soft
            else:
                r_test = r_anat

            hum_cyl = crea_cilindro(preds_h_frame[a], preds_h_frame[b], r_test)
            res = fcl.DistanceResult()
            if fcl.distance(hum_cyl, rob_obj, req, res) <= SOGLIA_COLLISIONE:
                return True

    return False


def precompute_dynamic_tensors(
    preds_h_c: np.ndarray,
    targets_r_c: np.ndarray,
    W_c: np.ndarray,
    Cov_c: np.ndarray,
    tanh_k: float = 1.0,
) -> dict:
    """
    Vectorised pre-computation of quantities used by the dynamic method across all
    25 frames simultaneously, exploiting the simultaneous availability of:
      - network predictions: preds_h_c (25, 15, 3)
      - robot GT:            targets_r_c (25, 9, 3) — known, zero data leakage

    Returns a dict with:
        'vel_h':    (25, 15, 3)  — per-joint human velocity (from predictions)
        'vel_r':    (25, 8, 3)   — per-link robot velocity (from GT)
        'R_cp':     (25, 15)     — conformal radius per joint
        'R_cp_seg': (25, 16)     — conformal radius per segment (max over endpoint joints)
        'V_rel':    (25, 16, 8)  — relative velocity segment × link
    """
    T = preds_h_c.shape[0]  # 25

    # --- Human velocities (from network predictions) ---
    # Frame 0: no previous frame → zero velocity
    vel_h = np.zeros((T, 15, 3))
    vel_h[1:] = np.diff(preds_h_c, axis=0) / FRAME_RATE_S  # (T-1, 15, 3)

    # --- Robot velocities (from GT — known, no data leakage) ---
    r_centers = 0.5 * (targets_r_c[:, _CONN_ROBOT_A] + targets_r_c[:, _CONN_ROBOT_B])  # (T, 8, 3)
    vel_r = np.zeros((T, 8, 3))
    vel_r[1:] = np.diff(r_centers, axis=0) / FRAME_RATE_S  # (T-1, 8, 3)

    # --- R_cp per joint: sqrt(W[h,j] * lambda_max(Cov[h,j])) — vectorised SVD ---
    sv_all = np.linalg.svd(Cov_c, compute_uv=False)   # (T, 15, 3)
    lambda_max_all = sv_all[..., 0]                     # (T, 15)
    R_cp = np.sqrt(np.maximum(W_c, 0.0) * lambda_max_all)  # (T, 15)

    # --- R_cp per segment: max over the two endpoint joints ---
    R_cp_seg = np.maximum(R_cp[:, _SEG_A], R_cp[:, _SEG_B])  # (T, 16)

    # --- Velocity per human segment: mean of joints A and B ---
    v_seg = 0.5 * (vel_h[:, _SEG_A] + vel_h[:, _SEG_B])  # (T, 16, 3)

    # --- V_rel for (frame, segment, robot_link): broadcasting ---
    # v_seg:  (T, 16, 3) → (T, 16, 1, 3)
    # vel_r:  (T, 8, 3)  → (T, 1, 8, 3)
    v_diff = v_seg[:, :, np.newaxis, :] - vel_r[:, np.newaxis, :, :]  # (T, 16, 8, 3)
    V_rel = np.linalg.norm(v_diff, axis=-1)  # (T, 16, 8)

    # --- Kinematic convergence gate: v_rel · d_vec (used by dynamic2) ---
    # d_vec: direction vector from human segment centre to robot link centre
    centro_h_seg = 0.5 * (preds_h_c[:, _SEG_A] + preds_h_c[:, _SEG_B])  # (T, 16, 3)
    # r_centers already computed above: (T, 8, 3)
    d_diff = r_centers[:, np.newaxis, :, :] - centro_h_seg[:, :, np.newaxis, :]  # (T, 16, 8, 3)
    convergenza = np.sum(v_diff * d_diff, axis=-1)  # (T, 16, 8) — >0 if approaching

    # --- Vectorised AABB pre-filter for all frames ---
    # max_margin[h] is a guaranteed upper bound on the maximum detection distance.
    # With tanh_k=1: R_soft <= R_cp (tanh(x) <= x property).
    # With tanh_k>1: R_soft <= tanh_k * R_cp (asymptotic bound: m*tanh(k*R_cp/m) -> k*R_cp).
    # _MAX_ANAT_RADIUS and RAGGIO_ROBOT also cover Stage 1 (conformal ellipsoids).
    max_margins = SOGLIA_COLLISIONE + _MAX_ANAT_RADIUS + RAGGIO_ROBOT + tanh_k * R_cp.max(axis=1)  # (T,)
    h_min = preds_h_c.min(axis=1) - max_margins[:, np.newaxis]   # (T, 3)
    h_max = preds_h_c.max(axis=1) + max_margins[:, np.newaxis]   # (T, 3)
    r_min = targets_r_c.min(axis=1)                               # (T, 3)
    r_max = targets_r_c.max(axis=1)                               # (T, 3)
    skip_frames = np.any(h_min > r_max, axis=1) | np.any(h_max < r_min, axis=1)  # (T,)

    # --- Normalised cos_theta for dynamic3: continuous soft-gating ---
    # cos_theta = v_rel · d_vec / (|v_rel| * |d_vec|)  ∈ [-1, 1]
    #   +1 → human and robot approach each other head-on (full approach)
    #    0 → perpendicular motion (no radial component)
    #   <0 → diverging → clipped to 0 (no inflation)
    # V_rel is already the norm of v_diff, shape (T, 16, 8).
    norm_d_diff = np.linalg.norm(d_diff, axis=-1)  # (T, 16, 8)
    denom_cos = V_rel * norm_d_diff  # (T, 16, 8)
    # Replace denominator with 1.0 where it is ~0 before division:
    # np.where evaluates both branches, so dividing directly produces
    # NaN/RuntimeWarning even for discarded values. Using safe_denom
    # avoids division by zero and eliminates the warning.
    safe_denom = np.where(denom_cos > 1e-5, denom_cos, 1.0)
    cos_theta_raw = np.where(denom_cos > 1e-5, convergenza / safe_denom, 0.0)
    # dynamic3 uses cos_theta ∈ [0, 1]: negatives → 0 (no inflation during divergence)
    cos_theta      = np.clip(cos_theta_raw,  0.0, 1.0)   # (T, 16, 8)
    # dynamic4 uses cos_theta_full ∈ [-1, 1]: negatives → smooth deactivation of base margin
    cos_theta_full = np.clip(cos_theta_raw, -1.0, 1.0)   # (T, 16, 8)

    # Compute median U_cp for dynamic4_boost (adaptive uncertainty boost)
    U_cp_medio = np.median(R_cp_seg)  # scalar

    return {
        'vel_h':           vel_h,
        'vel_r':           vel_r,
        'R_cp':            R_cp,
        'R_cp_seg':        R_cp_seg,
        'V_rel':           V_rel,
        'convergenza':     convergenza,
        'cos_theta':       cos_theta,       # [0, 1] — for dynamic3
        'cos_theta_full':  cos_theta_full,  # [-1, 1] — for dynamic4
        'skip_frames':     skip_frames,
        'U_cp_medio':      U_cp_medio,
    }


def check_collision_dynamic_frame_v2(
    preds_h_frame: np.ndarray,
    targets_r_frame: np.ndarray,
    robot_objs: list,
    allarme_conformal: bool,
    m_base_mm: float,
    tau: float,
    R_cp_h: np.ndarray,
    R_cp_seg_h: np.ndarray,
    V_rel_h: np.ndarray,
) -> bool:
    """
    Stage 2 — Collision with soft-clipped inflated cylinder (single frame),
    optimised version using pre-computed quantities.

    Compared to check_collision_dynamic_frame():
      - Does not recompute velocities or R_cp (already provided by precompute_dynamic_tensors)
      - Executes only the strictly necessary scalar/FCL operations

    Args:
        preds_h_frame:   (15, 3) — predicted human joints at frame h
        targets_r_frame: (9, 3)  — robot GT positions at frame h
        robot_objs:      list    — FCL robot objects (pre-built)
        allarme_conformal: bool  — True if Stage 1 detected proximity
        m_base_mm:       float   — base threshold in mm
        tau:             float   — velocity gain
        R_cp_h:          (15,)   — R_cp per joint at frame h
        R_cp_seg_h:      (16,)   — R_cp per segment at frame h
        V_rel_h:         (16, 8) — relative velocity seg×link at frame h
    """
    # Note: the AABB pre-filter for this frame was already applied in valuta_clip
    # via precomp['skip_frames']. If we are here, the frame was not skipped.
    req = fcl.DistanceRequest()

    for seg_idx, (a, b) in enumerate(CONN_HUMAN):
        r_anat = SEGMENT_RADII[(a, b)]

        if not allarme_conformal:
            # r_test = r_anat constant across all robot links: build the cylinder ONCE
            hum_cyl = crea_cilindro(preds_h_frame[a], preds_h_frame[b], r_anat)
            for rob_obj in robot_objs:
                res = fcl.DistanceResult()
                if fcl.distance(hum_cyl, rob_obj, req, res) <= SOGLIA_COLLISIONE:
                    return True
        else:
            # r_test varies per robot link (different V_rel): separate cylinder per link
            R_cp_seg = R_cp_seg_h[seg_idx]
            for rob_idx, rob_obj in enumerate(robot_objs):
                V_rel = V_rel_h[seg_idx, rob_idx]
                m_t = m_base_mm + tau * V_rel
                R_soft = m_t * np.tanh(R_cp_seg / m_t) if m_t > 1e-9 else 0.0
                hum_cyl = crea_cilindro(preds_h_frame[a], preds_h_frame[b], r_anat + R_soft)
                res = fcl.DistanceResult()
                if fcl.distance(hum_cyl, rob_obj, req, res) <= SOGLIA_COLLISIONE:
                    return True

    return False


def check_collision_dynamic_frame_v3(
    preds_h_frame: np.ndarray,
    targets_r_frame: np.ndarray,
    robot_objs: list,
    allarme_conformal: bool,
    tau: float,
    R_cp_seg_h: np.ndarray,
    V_rel_h: np.ndarray,
    convergenza_h: np.ndarray,
) -> bool:
    """
    Stage 2 — Kinematic gating (single frame, dynamic2).

    Inflates the human capsule ONLY when human and robot are approaching:

        convergenza = v_rel · d_vec          # >0 ⟺ approaching
        m_t         = τ · V_rel              # m_base fixed at 0
        R_soft      = m_t · tanh(R_cp / m_t) if convergenza > 0, else 0
        r_test      = r_anat + R_soft

    Collision: d_FCL(Cyl(p_a, p_b, r_test), Cyl_robot) ≤ 130mm.
    If allarme_conformal=False, only r_anat is used (no inflation).

    Args:
        preds_h_frame:   (15, 3)
        targets_r_frame: (9, 3)
        robot_objs:      list — FCL robot objects (pre-built)
        allarme_conformal: bool
        tau:             float — velocity gain [s]
        R_cp_seg_h:      (16,) — R_cp per segment at frame h
        V_rel_h:         (16, 8) — relative velocity norm
        convergenza_h:   (16, 8) — dot product v_rel · d_vec
    """
    req = fcl.DistanceRequest()

    for seg_idx, (a, b) in enumerate(CONN_HUMAN):
        r_anat = SEGMENT_RADII[(a, b)]

        if not allarme_conformal:
            hum_cyl = crea_cilindro(preds_h_frame[a], preds_h_frame[b], r_anat)
            for rob_obj in robot_objs:
                res = fcl.DistanceResult()
                if fcl.distance(hum_cyl, rob_obj, req, res) <= SOGLIA_COLLISIONE:
                    return True
        else:
            R_cp_seg = R_cp_seg_h[seg_idx]
            for rob_idx, rob_obj in enumerate(robot_objs):
                if convergenza_h[seg_idx, rob_idx] > 0.0:
                    V_rel = V_rel_h[seg_idx, rob_idx]
                    m_t = tau * V_rel
                    R_soft = m_t * np.tanh(R_cp_seg / m_t) if m_t > 1e-9 else 0.0
                else:
                    R_soft = 0.0
                hum_cyl = crea_cilindro(preds_h_frame[a], preds_h_frame[b], r_anat + R_soft)
                res = fcl.DistanceResult()
                if fcl.distance(hum_cyl, rob_obj, req, res) <= SOGLIA_COLLISIONE:
                    return True

    return False


def check_collision_dynamic_frame_v4(
    preds_h_frame: np.ndarray,
    targets_r_frame: np.ndarray,
    robot_objs: list,
    allarme_conformal: bool,
    m_base_mm: float,
    tau: float,
    R_cp_seg_h: np.ndarray,
    V_rel_h: np.ndarray,
    cos_theta_h: np.ndarray,
) -> bool:
    """
    Stage 2 — Continuous soft-gating (single frame, dynamic3).

    Combines dynamic (m_base ≠ 0) and dynamic2 (directional gating), but uses
    cos_theta as a **continuous modulator** instead of a binary gate:

        cos_θ  = (v_rel · d_vec) / (|v_rel| · |d_vec|)   clipped to [0, 1]
        m_t    = (m_base + τ · V_rel) · cos_θ
        R_soft = m_t · tanh(R_cp / m_t)                   if cos_θ > 0, else 0
        r_test = r_anat + R_soft

    Properties:
    - cos_θ = 0 (perpendicular or diverging) → R_soft = 0, same as standard
    - cos_θ = 1 (direct approach)            → R_soft as in dynamic with full m_t
    - cos_θ ∈ (0,1) (oblique approach)       → proportional inflation

    Collision: d_FCL(Cyl(p_a, p_b, r_test), Cyl_robot) ≤ 130mm.

    Args:
        preds_h_frame:   (15, 3) — predicted human joints at frame h
        targets_r_frame: (9, 3)  — robot GT positions at frame h
        robot_objs:      list    — FCL robot objects (pre-built)
        allarme_conformal: bool  — True if Stage 1 detected proximity
        m_base_mm:       float   — base threshold in mm (m → mm conversion done by caller)
        tau:             float   — velocity gain [s]
        R_cp_seg_h:      (16,)   — R_cp per segment at frame h
        V_rel_h:         (16, 8) — relative velocity norm seg×link
        cos_theta_h:     (16, 8) — directional cosine ∈ [0, 1], already clipped
    """
    req = fcl.DistanceRequest()

    for seg_idx, (a, b) in enumerate(CONN_HUMAN):
        r_anat = SEGMENT_RADII[(a, b)]

        if not allarme_conformal:
            # No inflation: build the cylinder ONCE with r_anat
            hum_cyl = crea_cilindro(preds_h_frame[a], preds_h_frame[b], r_anat)
            for rob_obj in robot_objs:
                res = fcl.DistanceResult()
                if fcl.distance(hum_cyl, rob_obj, req, res) <= SOGLIA_COLLISIONE:
                    return True
        else:
            R_cp_seg = R_cp_seg_h[seg_idx]
            for rob_idx, rob_obj in enumerate(robot_objs):
                cos_t = cos_theta_h[seg_idx, rob_idx]  # ∈ [0, 1], already clipped
                if cos_t > 1e-9:
                    # Continuous soft-gating: m_t modulated by directional cosine
                    V_rel = V_rel_h[seg_idx, rob_idx]
                    m_t = (m_base_mm + tau * V_rel) * cos_t
                    R_soft = m_t * np.tanh(R_cp_seg / m_t) if m_t > 1e-9 else 0.0
                else:
                    # Perpendicular or diverging motion → no inflation
                    R_soft = 0.0
                hum_cyl = crea_cilindro(preds_h_frame[a], preds_h_frame[b], r_anat + R_soft)
                res = fcl.DistanceResult()
                if fcl.distance(hum_cyl, rob_obj, req, res) <= SOGLIA_COLLISIONE:
                    return True

    return False


def check_collision_dynamic_frame_v5(
    preds_h_frame: np.ndarray,
    targets_r_frame: np.ndarray,
    robot_objs: list,
    allarme_conformal: bool,
    tau: float,
    tanh_k: float,
    R_cp_seg_h: np.ndarray,
    V_rel_h: np.ndarray,
    cos_theta_full_h: np.ndarray,
) -> bool:
    """
    Stage 2 — Hemispherical mapping + scaled tanh (single frame, dynamic4).

    Formula (in mm and mm/s, no m_base):

        cos_θ  = (v_rel · d_vec) / (|v_rel| · |d_vec|)   ∈ [-1, 1]
        m_t    = τ · V_rel · (1 + cos_θ) / 2             ∈ [0, τ·V_rel]
        R_soft = m_t · tanh(k · R_cp / m_t)              # scaled tanh, k=tanh_k
        r_test = r_anat + R_soft

    Boundary behaviour:
        cos=+1 (direct approach):        m_t = τ·V_rel   (maximum)
        cos= 0 (perpendicular):          m_t = τ·V_rel/2 (half)
        cos=-1 (direct divergence):      m_t = 0          (off)

    (1+cos)/2 is the hemispherical function that maps [-1,1] → [0,1] continuously,
    without branches and without m_base. Difference from dynamic3 (v4): no m_base,
    unified formula, scaled tanh k>1 saturates R_soft to k·R_cp more aggressively.

    Args:
        preds_h_frame:    (15, 3) — predicted human joints at frame h
        targets_r_frame:  (9, 3)  — robot GT positions at frame h
        robot_objs:       list    — FCL robot objects (pre-built)
        allarme_conformal: bool   — True if Stage 1 detected proximity
        tau:              float   — velocity gain [s]
        tanh_k:           float   — tanh scale factor (default 1.5); R_soft <= tanh_k·R_cp
        R_cp_seg_h:       (16,)   — R_cp per segment at frame h
        V_rel_h:          (16, 8) — relative velocity norm seg×link
        cos_theta_full_h: (16, 8) — directional cosine ∈ [-1, 1]
    """
    req = fcl.DistanceRequest()

    for seg_idx, (a, b) in enumerate(CONN_HUMAN):
        r_anat = SEGMENT_RADII[(a, b)]

        if not allarme_conformal:
            hum_cyl = crea_cilindro(preds_h_frame[a], preds_h_frame[b], r_anat)
            for rob_obj in robot_objs:
                res = fcl.DistanceResult()
                if fcl.distance(hum_cyl, rob_obj, req, res) <= SOGLIA_COLLISIONE:
                    return True
        else:
            R_cp_seg = R_cp_seg_h[seg_idx]
            for rob_idx, rob_obj in enumerate(robot_objs):
                cos_t = cos_theta_full_h[seg_idx, rob_idx]          # ∈ [-1, 1]
                V_rel = V_rel_h[seg_idx, rob_idx]
                m_t   = tau * V_rel * ((1.0 + cos_t) / 2.0)        # hemispherical ∈ [0, tau*V_rel]
                R_soft = m_t * np.tanh(tanh_k * R_cp_seg / m_t) if m_t > 1e-5 else 0.0
                hum_cyl = crea_cilindro(preds_h_frame[a], preds_h_frame[b], r_anat + R_soft)
                res = fcl.DistanceResult()
                if fcl.distance(hum_cyl, rob_obj, req, res) <= SOGLIA_COLLISIONE:
                    return True

    return False


def check_collision_dynamic_frame_v5_pure(
    preds_h_frame: np.ndarray,
    targets_r_frame: np.ndarray,
    robot_objs: list,
    tau: float,
    V_rel_h: np.ndarray,
    cos_theta_full_h: np.ndarray,
) -> bool:
    """
    Pure dynamic4 ablation: kinematics ONLY, no conformal term.

    Formula (no R_cp, no tanh, no Stage 1):

        R_soft = tau * V_rel * (1 + cos_θ) / 2   ← directly m_t, unbounded
        r_test = r_anat + R_soft

    Comparison with dynamic4:
        dynamic4:         R_soft = m_t * tanh(k * R_cp / m_t)   ← bounded by R_cp
        dynamic4_no_conf: R_soft = m_t = tau * V_rel * (1+cos)/2 ← unbounded, no CP

    Inflation is always active (no Stage 1) and does not depend in any way
    on conformal uncertainty (no R_cp, no W, no Cov).
    Isolates the purely kinematic contribution of the method.

    Args:
        preds_h_frame:    (15, 3) — predicted human joints at frame h
        targets_r_frame:  (9, 3)  — robot GT positions at frame h
        robot_objs:       list    — FCL robot objects (pre-built)
        tau:              float   — velocity gain [s]
        V_rel_h:          (16, 8) — relative velocity norm seg × link
        cos_theta_full_h: (16, 8) — directional cosine ∈ [-1, 1]
    """
    req = fcl.DistanceRequest()

    for seg_idx, (a, b) in enumerate(CONN_HUMAN):
        r_anat = SEGMENT_RADII[(a, b)]
        for rob_idx, rob_obj in enumerate(robot_objs):
            cos_t  = cos_theta_full_h[seg_idx, rob_idx]
            V_rel  = V_rel_h[seg_idx, rob_idx]
            R_soft = tau * V_rel * ((1.0 + cos_t) / 2.0)   # pure: direct m_t, no tanh
            hum_cyl = crea_cilindro(preds_h_frame[a], preds_h_frame[b], r_anat + R_soft)
            res = fcl.DistanceResult()
            if fcl.distance(hum_cyl, rob_obj, req, res) <= SOGLIA_COLLISIONE:
                return True

    return False


def check_collision_dynamic_frame_v6(
    preds_h_frame: np.ndarray,
    targets_r_frame: np.ndarray,
    robot_objs: list,
    allarme_conformal: bool,
    tau_base: float,
    boost_factor: float,
    tanh_k: float,
    R_cp_seg_h: np.ndarray,
    V_rel_h: np.ndarray,
    cos_theta_full_h: np.ndarray,
    U_cp_medio: float,
) -> bool:
    """
    Stage 2 — Dynamic4 + Adaptive Boost (single frame, dynamic4_boost).

    Combines dynamic4 (proven base) with intelligent boosting on conformal uncertainty:
    - If conformal alarm is active and U_cp > U_cp_medio, increase tau
    - Otherwise use tau_base

    Formula:
        tau_effettivo = tau_base * (1.0 + boost_factor * U_cp_seg / U_cp_medio)
        m_t = tau_effettivo * V_rel * (1 + cos_theta) / 2
        R_soft = m_t * tanh(tanh_k * R_cp / m_t)

    Args:
        U_cp_medio: median of R_cp over all frames/segments (for normalisation)
    """
    req = fcl.DistanceRequest()

    for seg_idx, (a, b) in enumerate(CONN_HUMAN):
        r_anat = SEGMENT_RADII[(a, b)]

        if not allarme_conformal:
            hum_cyl = crea_cilindro(preds_h_frame[a], preds_h_frame[b], r_anat)
            for rob_obj in robot_objs:
                res = fcl.DistanceResult()
                if fcl.distance(hum_cyl, rob_obj, req, res) <= SOGLIA_COLLISIONE:
                    return True
        else:
            R_cp_seg = R_cp_seg_h[seg_idx]

            for rob_idx, rob_obj in enumerate(robot_objs):
                cos_t = cos_theta_full_h[seg_idx, rob_idx]
                V_rel = V_rel_h[seg_idx, rob_idx]

                # Adaptive boost: if U_cp_seg is large, increase tau
                if U_cp_medio > 1e-5:
                    tau_effettivo = tau_base * (1.0 + boost_factor * (R_cp_seg / U_cp_medio))
                else:
                    tau_effettivo = tau_base

                m_t = tau_effettivo * V_rel * ((1.0 + cos_t) / 2.0)
                R_soft = m_t * np.tanh(tanh_k * R_cp_seg / m_t) if m_t > 1e-5 else 0.0

                hum_cyl = crea_cilindro(preds_h_frame[a], preds_h_frame[b], r_anat + R_soft)
                res = fcl.DistanceResult()
                if fcl.distance(hum_cyl, rob_obj, req, res) <= SOGLIA_COLLISIONE:
                    return True

    return False


def valuta_clip(
    i: int,
    targets_h_c: np.ndarray,
    preds_h_c: np.ndarray,
    targets_r_c: np.ndarray,
    W_c: np.ndarray,
    Cov_c: np.ndarray,
    use_cache: bool,
    cache_gt: list | None,
    mode: str = "standard",
    m_base: float = 0.0,
    tau: float = 0.0,
    tanh_k: float = 1.5,
    boost_factor: float = 0.5,
) -> tuple[int, bool, bool]:
    gt_crash = cache_gt[i] if use_cache else check_collision_gt(targets_h_c, targets_r_c)

    pred_crash = False
    if mode == "standard":
        pred_crash = check_collision_pred_conformal(preds_h_c, targets_r_c, W_c, Cov_c)
    elif mode == "dynamic":
        m_base_mm = m_base * 1000.0
        # Vectorised pre-computation of velocities, R_cp, V_rel and skip_frames for all 25 frames
        precomp = precompute_dynamic_tensors(preds_h_c, targets_r_c, W_c, Cov_c)
        for h in range(25):
            # Skip frame if vectorised AABB rejects it (no collision possible)
            if precomp['skip_frames'][h]:
                continue
            # Robot objects built ONCE per frame, reused in Stage 1 and Stage 2
            robot_objs = _build_robot_objects(targets_r_c[h])
            allarme = check_collision_conformal_frame(preds_h_c[h], W_c[h], Cov_c[h], robot_objs)
            if check_collision_dynamic_frame_v2(
                preds_h_c[h], targets_r_c[h],
                robot_objs, allarme,
                m_base_mm, tau,
                R_cp_h=precomp['R_cp'][h],
                R_cp_seg_h=precomp['R_cp_seg'][h],
                V_rel_h=precomp['V_rel'][h],
            ):
                pred_crash = True
                break

    elif mode == "dynamic2":
        # Kinematic gating: inflate ONLY if v_rel · d_vec > 0 (approaching), m_base fixed at 0
        precomp = precompute_dynamic_tensors(preds_h_c, targets_r_c, W_c, Cov_c)
        for h in range(25):
            if precomp['skip_frames'][h]:
                continue
            robot_objs = _build_robot_objects(targets_r_c[h])
            allarme = check_collision_conformal_frame(preds_h_c[h], W_c[h], Cov_c[h], robot_objs)
            if check_collision_dynamic_frame_v3(
                preds_h_c[h], targets_r_c[h],
                robot_objs, allarme, tau,
                R_cp_seg_h=precomp['R_cp_seg'][h],
                V_rel_h=precomp['V_rel'][h],
                convergenza_h=precomp['convergenza'][h],
            ):
                pred_crash = True
                break

    elif mode == "dynamic3":
        # Continuous soft-gating: m_base ≠ 0 + cos_theta as proportional modulator.
        # Combines dynamic (m_base + tau*V_rel) with dynamic2 (directional gating)
        # but uses cos_theta ∈ [0,1] instead of a binary gate → inflation proportional
        # to the approach angle.
        m_base_mm = m_base * 1000.0
        precomp = precompute_dynamic_tensors(preds_h_c, targets_r_c, W_c, Cov_c)
        for h in range(25):
            if precomp['skip_frames'][h]:
                continue
            robot_objs = _build_robot_objects(targets_r_c[h])
            allarme = check_collision_conformal_frame(preds_h_c[h], W_c[h], Cov_c[h], robot_objs)
            if check_collision_dynamic_frame_v4(
                preds_h_c[h], targets_r_c[h],
                robot_objs, allarme,
                m_base_mm, tau,
                R_cp_seg_h=precomp['R_cp_seg'][h],
                V_rel_h=precomp['V_rel'][h],
                cos_theta_h=precomp['cos_theta'][h],
            ):
                pred_crash = True
                break

    elif mode == "dynamic4":
        # Hemispherical mapping + scaled tanh: m_t = tau * V_rel * (1+cos)/2.
        # No m_base: the margin depends entirely on relative velocity and angle.
        # tanh_k>1 makes the kernel more aggressive (saturates R_soft at tanh_k·R_cp).
        precomp = precompute_dynamic_tensors(preds_h_c, targets_r_c, W_c, Cov_c, tanh_k=tanh_k)
        for h in range(25):
            if precomp['skip_frames'][h]:
                continue
            robot_objs = _build_robot_objects(targets_r_c[h])
            allarme = check_collision_conformal_frame(preds_h_c[h], W_c[h], Cov_c[h], robot_objs)
            if check_collision_dynamic_frame_v5(
                preds_h_c[h], targets_r_c[h],
                robot_objs, allarme,
                tau, tanh_k,
                R_cp_seg_h=precomp['R_cp_seg'][h],
                V_rel_h=precomp['V_rel'][h],
                cos_theta_full_h=precomp['cos_theta_full'][h],
            ):
                pred_crash = True
                break

    elif mode == "dynamic4_no_conf":
        # Pure ablation: no Stage 1, no R_cp, no tanh.
        # R_soft = tau * V_rel * (1+cos)/2 — kinematics only, zero conformal.
        # Isolates exactly the contribution of conformal prediction
        # from the pure kinematic component.
        precomp = precompute_dynamic_tensors(preds_h_c, targets_r_c, W_c, Cov_c, tanh_k=tanh_k)
        for h in range(25):
            if precomp['skip_frames'][h]:
                continue
            robot_objs = _build_robot_objects(targets_r_c[h])
            if check_collision_dynamic_frame_v5_pure(
                preds_h_c[h], targets_r_c[h],
                robot_objs,
                tau=tau,
                V_rel_h=precomp['V_rel'][h],
                cos_theta_full_h=precomp['cos_theta_full'][h],
            ):
                pred_crash = True
                break

    elif mode == "dynamic4_boost":
        tau_base = tau  # reuse the tau parameter as tau_base

        precomp = precompute_dynamic_tensors(preds_h_c, targets_r_c, W_c, Cov_c, tanh_k=tanh_k)
        U_cp_medio = precomp['U_cp_medio']

        for h in range(25):
            if precomp['skip_frames'][h]:
                continue
            robot_objs = _build_robot_objects(targets_r_c[h])
            allarme = check_collision_conformal_frame(preds_h_c[h], W_c[h], Cov_c[h], robot_objs)
            if check_collision_dynamic_frame_v6(
                preds_h_c[h], targets_r_c[h],
                robot_objs, allarme,
                tau_base, boost_factor, tanh_k,
                R_cp_seg_h=precomp['R_cp_seg'][h],
                V_rel_h=precomp['V_rel'][h],
                cos_theta_full_h=precomp['cos_theta_full'][h],
                U_cp_medio=U_cp_medio,
            ):
                pred_crash = True
                break

    return (i, gt_crash, pred_crash)


def _save_grid_csv(exp_dir: str, mode: str, rows: list, fieldnames: list) -> None:
    """Save the full grid search results to a CSV file inside the experiment directory."""
    path = os.path.join(exp_dir, f'grid_search_{mode}.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    get_logger().info(f"Grid search CSV saved to: '{path}'")


def run_fcl_evaluation(results_file: str, config: dict = None, cache_file: str = 'gt_collisions_cache.pkl') -> None:
    """
    Phase 5: evaluate human-robot collisions via FCL and write the final report.

    Modes:
    - 'standard': uses check_collision_pred_conformal for each clip (fixed ellipsoids).
    - 'dynamic':  grid search over (m_base, tau) to find optimal parameters
                  for the method with dynamically inflated cylinders via soft-clipping.

    The GT cache stores check_collision_gt results to avoid recomputation.

    Args:
        results_file: Path to the pickle with 'targets_human', 'targets_robot',
                      'preds_human', 'predicted_thresholds_mah', 'covariances'.
        config:       Config with 'collision_tuning' (mode, m_bases, taus).
        cache_file:   Path to the GT collision cache file.
    """
    exp_dir = os.path.dirname(results_file)
    with open(results_file, 'rb') as f:
        data = pickle.load(f)

    targets_h = data['targets_human']
    targets_r = data['targets_robot']
    preds_h = data['preds_human']
    W = data['predicted_thresholds_mah']
    Cov = data['covariances']

    num_clips = targets_h.shape[0]

    use_cache = False
    cache_gt = None
    if os.path.exists(cache_file):
        use_cache = True
        with open(cache_file, 'rb') as f:
            cache_gt = pickle.load(f)

    log = get_logger()
    col_cfg = config.get('collision_tuning', {}) if config else {}
    mode = col_cfg.get('mode', 'standard')

    log.info(f"=== PHASE 5: FCL COLLISION EVALUATION ({mode.upper()}) ===")

    if mode == 'dynamic2':
        taus = col_cfg.get('taus', [0.1])
        miglior_f1 = 0.0
        migliori_params = None
        gt_collisions_np = None
        best_pred_collisions_np = None
        grid_results = []

        log.info(f"Grid search over {len(taus)} tau values (m_base fixed at 0)...")
        for tau in tqdm(taus, desc="      [dynamic2 grid]", unit="tau"):
            risultati = list(tqdm(
                Parallel(n_jobs=-1, return_as="generator")(
                    delayed(valuta_clip)(i, targets_h[i], preds_h[i], targets_r[i], W[i], Cov[i], use_cache, cache_gt, mode="dynamic2", m_base=0.0, tau=tau)
                    for i in range(num_clips)
                ),
                total=num_clips,
                desc=f"        τ={tau}",
                unit="clip",
                leave=False,
            ))
            risultati.sort(key=lambda x: x[0])

            if gt_collisions_np is None:
                gt_collisions_np = np.array([ris[1] for ris in risultati])
            current_pred = np.array([ris[2] for ris in risultati])

            TP = int(np.sum(gt_collisions_np & current_pred))
            FP = int(np.sum((~gt_collisions_np) & current_pred))
            FN = int(np.sum(gt_collisions_np & (~current_pred)))
            TN = int(np.sum((~gt_collisions_np) & (~current_pred)))

            precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
            recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

            log.info(f"[Grid dynamic2] tau={tau}s -> TP:{TP} FP:{FP} FN:{FN} TN:{TN} F1:{f1:.4f}")
            grid_results.append({'tau': tau, 'TP': TP, 'FP': FP, 'FN': FN, 'TN': TN,
                                  'precision': round(precision, 6), 'recall': round(recall, 6), 'f1': round(f1, 6)})

            if f1 >= miglior_f1:
                miglior_f1 = f1
                migliori_params = tau
                best_pred_collisions_np = current_pred.copy()

        log.info(f"Grid search complete. Winner: tau={migliori_params}s (F1: {miglior_f1:.4f})")
        _save_grid_csv(exp_dir, mode, grid_results, ['tau', 'TP', 'FP', 'FN', 'TN', 'precision', 'recall', 'f1'])

    if mode == 'dynamic4':
        # Grid search over taus (no m_base: hemispherical formula does not use it).
        # tanh_k is a fixed shape parameter, not part of the grid search.
        taus   = col_cfg.get('taus',   [0.05])
        tanh_k = float(col_cfg.get('tanh_k', 1.5))
        miglior_f1 = 0.0
        migliori_params = None
        gt_collisions_np = None
        best_pred_collisions_np = None
        grid_results = []

        log.info(f"Grid search over {len(taus)} tau values [dynamic4, tanh_k={tanh_k}]...")
        for tau in tqdm(taus, desc="      [dynamic4 grid]", unit="tau"):
            risultati = list(tqdm(
                Parallel(n_jobs=-1, return_as="generator")(
                    delayed(valuta_clip)(i, targets_h[i], preds_h[i], targets_r[i], W[i], Cov[i],
                                        use_cache, cache_gt, mode="dynamic4",
                                        m_base=0.0, tau=tau, tanh_k=tanh_k)
                    for i in range(num_clips)
                ),
                total=num_clips,
                desc=f"        τ={tau}",
                unit="clip",
                leave=False,
            ))
            risultati.sort(key=lambda x: x[0])

            if gt_collisions_np is None:
                gt_collisions_np = np.array([ris[1] for ris in risultati])
            current_pred = np.array([ris[2] for ris in risultati])

            TP = int(np.sum(gt_collisions_np & current_pred))
            FP = int(np.sum((~gt_collisions_np) & current_pred))
            FN = int(np.sum(gt_collisions_np & (~current_pred)))
            TN = int(np.sum((~gt_collisions_np) & (~current_pred)))

            precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
            recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
            f1        = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

            log.info(f"[Grid dynamic4] tau={tau}s -> TP:{TP} FP:{FP} FN:{FN} TN:{TN} F1:{f1:.4f}")
            grid_results.append({'tau': tau, 'tanh_k': tanh_k, 'TP': TP, 'FP': FP, 'FN': FN, 'TN': TN,
                                  'precision': round(precision, 6), 'recall': round(recall, 6), 'f1': round(f1, 6)})

            if f1 >= miglior_f1:
                miglior_f1 = f1
                migliori_params = tau
                best_pred_collisions_np = current_pred.copy()

        log.info(f"Grid search complete. Winner: tau={migliori_params}s (F1: {miglior_f1:.4f})")
        _save_grid_csv(exp_dir, mode, grid_results, ['tau', 'tanh_k', 'TP', 'FP', 'FN', 'TN', 'precision', 'recall', 'f1'])

    if mode == 'dynamic4_no_conf':
        # Ablation study: dynamic4 without conformal alarm (alarm always True).
        # Same tau grid as dynamic4 for direct comparison.
        taus   = col_cfg.get('taus',   [0.05])
        tanh_k = float(col_cfg.get('tanh_k', 1.5))
        miglior_f1 = 0.0
        migliori_params = None
        gt_collisions_np = None
        best_pred_collisions_np = None
        grid_results = []

        log.info(f"Grid search over {len(taus)} tau values [dynamic4_no_conf, tanh_k={tanh_k}]...")
        for tau in tqdm(taus, desc="      [dynamic4_no_conf grid]", unit="tau"):
            risultati = list(tqdm(
                Parallel(n_jobs=-1, return_as="generator")(
                    delayed(valuta_clip)(i, targets_h[i], preds_h[i], targets_r[i], W[i], Cov[i],
                                        use_cache, cache_gt, mode="dynamic4_no_conf",
                                        m_base=0.0, tau=tau, tanh_k=tanh_k)
                    for i in range(num_clips)
                ),
                total=num_clips,
                desc=f"        τ={tau}",
                unit="clip",
                leave=False,
            ))
            risultati.sort(key=lambda x: x[0])

            if gt_collisions_np is None:
                gt_collisions_np = np.array([ris[1] for ris in risultati])
            current_pred = np.array([ris[2] for ris in risultati])

            TP = int(np.sum(gt_collisions_np & current_pred))
            FP = int(np.sum((~gt_collisions_np) & current_pred))
            FN = int(np.sum(gt_collisions_np & (~current_pred)))
            TN = int(np.sum((~gt_collisions_np) & (~current_pred)))

            precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
            recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
            f1        = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

            log.info(f"[Grid dynamic4_no_conf] tau={tau}s -> TP:{TP} FP:{FP} FN:{FN} TN:{TN} F1:{f1:.4f}")
            grid_results.append({'tau': tau, 'tanh_k': tanh_k, 'TP': TP, 'FP': FP, 'FN': FN, 'TN': TN,
                                  'precision': round(precision, 6), 'recall': round(recall, 6), 'f1': round(f1, 6)})

            if f1 >= miglior_f1:
                miglior_f1 = f1
                migliori_params = tau
                best_pred_collisions_np = current_pred.copy()

        log.info(f"Grid search complete. Winner: tau={migliori_params}s (F1: {miglior_f1:.4f})")
        _save_grid_csv(exp_dir, mode, grid_results, ['tau', 'tanh_k', 'TP', 'FP', 'FN', 'TN', 'precision', 'recall', 'f1'])

    if mode == 'dynamic4_boost':
        # Dynamic4_boost: dynamic4 + adaptive boost on conformal uncertainty
        tau_bases = col_cfg.get('tau_bases', [0.05])
        boost_factors = col_cfg.get('boost_factors', [0.5])
        tanh_k = float(col_cfg.get('tanh_k', 1.5))

        miglior_f1 = 0.0
        migliori_params = None
        gt_collisions_np = None
        best_pred_collisions_np = None
        grid_results = []

        grid_pairs = [(t, b) for t in tau_bases for b in boost_factors]
        log.info(f"Grid search over {len(grid_pairs)} combinations (tau_base × boost_factor) [dynamic4_boost]...")

        for tau_base, boost_factor in tqdm(grid_pairs, desc="      [dynamic4_boost grid]", unit="config"):
            risultati = list(tqdm(
                Parallel(n_jobs=-1, return_as="generator")(
                    delayed(valuta_clip)(
                        i, targets_h[i], preds_h[i], targets_r[i], W[i], Cov[i],
                        use_cache, cache_gt,
                        mode="dynamic4_boost",
                        m_base=0.0, tau=tau_base, boost_factor=boost_factor, tanh_k=tanh_k
                    )
                    for i in range(num_clips)
                ),
                total=num_clips,
                desc=f"        τ={tau_base:.3f} boost={boost_factor:.2f}",
                unit="clip",
                leave=False,
            ))
            risultati.sort(key=lambda x: x[0])

            if gt_collisions_np is None:
                gt_collisions_np = np.array([ris[1] for ris in risultati])
            current_pred = np.array([ris[2] for ris in risultati])

            TP = int(np.sum(gt_collisions_np & current_pred))
            FP = int(np.sum((~gt_collisions_np) & current_pred))
            FN = int(np.sum(gt_collisions_np & (~current_pred)))
            TN = int(np.sum((~gt_collisions_np) & (~current_pred)))

            precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
            recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

            log.info(f"[dynamic4_boost] τ={tau_base:.3f}s boost={boost_factor:.2f} -> TP:{TP} FP:{FP} FN:{FN} TN:{TN} F1:{f1:.4f}")
            grid_results.append({'tau_base': tau_base, 'boost_factor': boost_factor, 'tanh_k': tanh_k,
                                  'TP': TP, 'FP': FP, 'FN': FN, 'TN': TN,
                                  'precision': round(precision, 6), 'recall': round(recall, 6), 'f1': round(f1, 6)})

            if f1 >= miglior_f1:
                miglior_f1 = f1
                migliori_params = (tau_base, boost_factor)
                best_pred_collisions_np = current_pred.copy()

        log.info(f"Grid search complete. Winner: tau_base={migliori_params[0]:.3f}s boost_factor={migliori_params[1]:.2f} (F1: {miglior_f1:.4f})")
        _save_grid_csv(exp_dir, mode, grid_results, ['tau_base', 'boost_factor', 'tanh_k', 'TP', 'FP', 'FN', 'TN', 'precision', 'recall', 'f1'])

    if mode == 'dynamic3':
        # Grid search (m_bases × taus) like dynamic, but with soft-gating on cos_theta
        m_bases = col_cfg.get('m_bases', [0.04])
        taus = col_cfg.get('taus', [0.05])
        miglior_f1 = 0.0
        migliori_params = None
        gt_collisions_np = None
        best_pred_collisions_np = None
        grid_results = []

        grid_pairs = [(m, t) for m in m_bases for t in taus]
        log.info(f"Grid search over {len(grid_pairs)} combinations (m_bases × taus) [soft-gating]...")
        for m_base, tau in tqdm(grid_pairs, desc="      [dynamic3 grid]", unit="config"):
            risultati = list(tqdm(
                Parallel(n_jobs=-1, return_as="generator")(
                    delayed(valuta_clip)(i, targets_h[i], preds_h[i], targets_r[i], W[i], Cov[i],
                                        use_cache, cache_gt, mode="dynamic3", m_base=m_base, tau=tau)
                    for i in range(num_clips)
                ),
                total=num_clips,
                desc=f"        m={m_base} τ={tau}",
                unit="clip",
                leave=False,
            ))
            risultati.sort(key=lambda x: x[0])

            if gt_collisions_np is None:
                gt_collisions_np = np.array([ris[1] for ris in risultati])
            current_pred = np.array([ris[2] for ris in risultati])

            TP = int(np.sum(gt_collisions_np & current_pred))
            FP = int(np.sum((~gt_collisions_np) & current_pred))
            FN = int(np.sum(gt_collisions_np & (~current_pred)))
            TN = int(np.sum((~gt_collisions_np) & (~current_pred)))

            precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
            recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
            f1        = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

            log.info(f"[Grid dynamic3] m_base={m_base}m, tau={tau}s -> TP:{TP} FP:{FP} FN:{FN} TN:{TN} F1:{f1:.4f}")
            grid_results.append({'m_base': m_base, 'tau': tau, 'TP': TP, 'FP': FP, 'FN': FN, 'TN': TN,
                                  'precision': round(precision, 6), 'recall': round(recall, 6), 'f1': round(f1, 6)})

            if f1 >= miglior_f1:
                miglior_f1 = f1
                migliori_params = (m_base, tau)
                best_pred_collisions_np = current_pred.copy()

        log.info(f"Grid search complete. Winner: m_base={migliori_params[0]}m, tau={migliori_params[1]}s (F1: {miglior_f1:.4f})")
        _save_grid_csv(exp_dir, mode, grid_results, ['m_base', 'tau', 'TP', 'FP', 'FN', 'TN', 'precision', 'recall', 'f1'])

    if mode == 'standard':
        log.info(f"Computing collisions for {num_clips} clips (parallel)...")
        risultati = Parallel(n_jobs=-1)(
            delayed(valuta_clip)(i, targets_h[i], preds_h[i], targets_r[i], W[i], Cov[i], use_cache, cache_gt, mode="standard")
            for i in tqdm(range(num_clips), desc="      [standard]")
        )
        risultati.sort(key=lambda x: x[0])
        gt_collisions_np = np.array([ris[1] for ris in risultati])
        best_pred_collisions_np = np.array([ris[2] for ris in risultati])

    elif mode == 'dynamic':
        m_bases = col_cfg.get('m_bases', [0.03])
        taus = col_cfg.get('taus', [0.1])
        miglior_f1 = 0.0
        migliori_params = None

        gt_collisions_np = None
        best_pred_collisions_np = None
        grid_results = []

        log.info(f"Grid search over {len(m_bases) * len(taus)} combinations (m_bases × taus)...")
        grid_pairs = [(m, t) for m in m_bases for t in taus]
        for m_base, tau in tqdm(grid_pairs, desc="      [dynamic grid]", unit="config"):
            risultati = list(tqdm(
                Parallel(n_jobs=-1, return_as="generator")(
                    delayed(valuta_clip)(i, targets_h[i], preds_h[i], targets_r[i], W[i], Cov[i], use_cache, cache_gt, mode="dynamic", m_base=m_base, tau=tau)
                    for i in range(num_clips)
                ),
                total=num_clips,
                desc=f"        m={m_base} τ={tau}",
                unit="clip",
                leave=False,
            ))
            risultati.sort(key=lambda x: x[0])

            if gt_collisions_np is None:
                gt_collisions_np = np.array([ris[1] for ris in risultati])
            current_pred = np.array([ris[2] for ris in risultati])

            TP = int(np.sum(gt_collisions_np & current_pred))
            FP = int(np.sum((~gt_collisions_np) & current_pred))
            FN = int(np.sum(gt_collisions_np & (~current_pred)))
            TN = int(np.sum((~gt_collisions_np) & (~current_pred)))

            precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
            recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

            log.info(f"[Grid] m_base={m_base}m, tau={tau}s -> TP:{TP} FP:{FP} FN:{FN} TN:{TN} F1:{f1:.4f}")
            grid_results.append({'m_base': m_base, 'tau': tau, 'TP': TP, 'FP': FP, 'FN': FN, 'TN': TN,
                                  'precision': round(precision, 6), 'recall': round(recall, 6), 'f1': round(f1, 6)})

            if f1 >= miglior_f1:
                miglior_f1 = f1
                migliori_params = (m_base, tau)
                best_pred_collisions_np = current_pred.copy()

        log.info(f"Grid search complete. Winner: m_base={migliori_params[0]}m, tau={migliori_params[1]}s (F1: {miglior_f1:.4f})")
        _save_grid_csv(exp_dir, mode, grid_results, ['m_base', 'tau', 'TP', 'FP', 'FN', 'TN', 'precision', 'recall', 'f1'])

    # Save GT cache (common to all modes)
    if not use_cache:
        with open(cache_file, 'wb') as f:
            pickle.dump(gt_collisions_np.tolist(), f)
        log.info(f"GT cache saved to '{cache_file}'.")

    TP = np.sum(gt_collisions_np & best_pred_collisions_np)
    FP = np.sum((~gt_collisions_np) & best_pred_collisions_np)
    FN = np.sum(gt_collisions_np & (~best_pred_collisions_np))
    TN = np.sum((~gt_collisions_np) & (~best_pred_collisions_np))

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    log.info(f"--- FINAL RESULTS ({mode.upper()}) ---")
    log.info(f"TP: {TP} | FP: {FP} | FN: {FN} | TN: {TN}")
    log.info(f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")

    with open(os.path.join(exp_dir, 'fcl_evaluation_results.txt'), 'w') as f:
        f.write(f"FCL Collision Evaluation Results ({mode})\n")
        if mode == 'dynamic':
            f.write(f"Best Parameters: m_base={migliori_params[0]}m, tau={migliori_params[1]}s\n")
        elif mode == 'dynamic2':
            f.write(f"Best Parameters: tau={migliori_params}s (m_base=0 fixed)\n")
        elif mode == 'dynamic3':
            f.write(f"Best Parameters: m_base={migliori_params[0]}m, tau={migliori_params[1]}s (soft-gating cos_theta)\n")
        elif mode == 'dynamic4_no_conf':
            f.write(f"Best Parameters: tau={migliori_params}s (ABLATION: no conformal alarm, inflation always active)\n")
        elif mode == 'dynamic4_boost':
            f.write(f"Best Parameters: tau_base={migliori_params[0]:.3f}s, boost_factor={migliori_params[1]:.2f} (dynamic4 + adaptive boost)\n")
        f.write("-----------------------------------\n")
        f.write(f"TP: {TP}\nFP: {FP}\nFN: {FN}\nTN: {TN}\n")
        f.write(f"Precision: {precision:.4f}\nRecall: {recall:.4f}\nF1 Score: {f1:.4f}\n")
