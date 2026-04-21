"""
visualize_collision_cases.py
============================
Trova i clip in cui Dynamic4 ha "salvato" una collisione
(GT=crash, Model-default=miss, Dynamic4=hit) e genera per ognuno:

  Model-default = cilindri anatomici sulle predizioni senza inflazione
                  (stesso check GT ma con preds invece di targets_human)
  Dynamic4      = formula emisferica con inflazione velocita' + conformal
  - 25 PNG per la modalita' GT  (scheletro GT + cilindri anatomici + robot)
  - 25 PNG per la modalita' Dynamic4 (scheletro predetto + cilindri gonfiati + robot)
  - gt.gif e dynamic4.gif

Usage:
    cd visualizations
    uv run visualize_collision_cases.py
    uv run visualize_collision_cases.py --tau 0.07 --max_cases 5
    uv run visualize_collision_cases.py --bundle input/test_results.pkl --tau 0.03
"""

import argparse
import os
import pickle
import sys
import warnings
from pathlib import Path

import fcl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Costanti geometriche (replicate da evaluate_fcl.py — nessun import incrociato)
# ---------------------------------------------------------------------------
SOGLIA_COLLISIONE = 130.0   # mm
RAGGIO_ROBOT      = 40.0    # mm

HUMAN_ATLAS_RADII = {
    "head": 0.10, "torso": 0.18, "upper_arm": 0.06,
    "lower_arm": 0.05, "upper_leg": 0.08, "lower_leg": 0.07,
}

CONN_HUMAN = [
    (0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6),
    (4, 12), (0, 8), (12, 8), (8, 7),
    (12, 13), (13, 14), (11, 10), (10, 9), (8, 9), (9, 1),
]
CONN_ROBOT = [(i, i + 1) for i in range(8)]

JOINT_NAMES = [
    "Pelvis", "R_Hip", "R_Knee", "R_Ankle",
    "L_Hip", "L_Knee", "L_Ankle", "Head", "Neck",
    "R_Shoulder", "R_Elbow", "R_Wrist",
    "L_Shoulder", "L_Elbow", "L_Wrist",
]

def _get_human_radius(a: int, b: int) -> float:
    mapping = {
        "head":      [(8, 7)],
        "torso":     [(0, 1), (0, 4), (0, 8), (12, 8), (8, 9), (4, 12), (9, 1)],
        "upper_arm": [(12, 13), (10, 9)],
        "lower_arm": [(13, 14), (11, 10)],
        "upper_leg": [(1, 2), (4, 5)],
        "lower_leg": [(2, 3), (5, 6)],
    }
    part = "torso"
    for name, conns in mapping.items():
        if (a, b) in conns or (b, a) in conns:
            part = name
            break
    return HUMAN_ATLAS_RADII[part] * 1000.0  # mm

SEGMENT_RADII = {(a, b): _get_human_radius(a, b) for a, b in CONN_HUMAN}
_MAX_ANAT_RADIUS = max(SEGMENT_RADII.values())

# Viste telecamere CHICO (calcolate dai parametri estrinseci in camera_calib_parameters.json)
# Coordinate sferiche matplotlib: elev = angolo sopra piano XY, azim = angolo nel piano XY
CAMERA_VIEWS = [
    {'name': 'cam03', 'elev': 39, 'azim':  82},   # 00_03: frontale-destra, elevata ~2.3m
    {'name': 'cam06', 'elev':  4, 'azim': 104},   # 00_06: laterale-sinistra, quasi a quota scena
    {'name': 'cam12', 'elev': 38, 'azim':  77},   # 00_12: frontale-destra, elevata ~2.5m
]

_SEG_A = np.array([a for a, b in CONN_HUMAN])
_SEG_B = np.array([b for a, b in CONN_HUMAN])


# ---------------------------------------------------------------------------
# Funzioni FCL (replicate fedelmente da evaluate_fcl.py)
# ---------------------------------------------------------------------------

def _crea_cilindro(p1, p2, raggio):
    v_diff   = p2 - p1
    lunghezza = np.linalg.norm(v_diff)
    if lunghezza < 1e-6:
        return fcl.CollisionObject(fcl.Cylinder(raggio, 0.001), fcl.Transform(np.eye(3), p1))
    direzione = v_diff / lunghezza
    centro    = (p1 + p2) / 2.0
    z_axis    = np.array([0.0, 0.0, 1.0])
    v         = np.cross(z_axis, direzione)
    c         = np.dot(z_axis, direzione)
    if c < -0.9999:
        R = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=float)
    else:
        v_skew = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R      = np.eye(3) + v_skew + v_skew @ v_skew * (1.0 / (1.0 + c))
    return fcl.CollisionObject(fcl.Cylinder(raggio, lunghezza), fcl.Transform(R, centro))


def _crea_ellissoide(centro, cov_matrix, s_hat):
    U, S, _ = np.linalg.svd(cov_matrix)
    a = np.sqrt(s_hat * S[0]) + 1e-3
    b = np.sqrt(s_hat * S[1]) + 1e-3
    c = np.sqrt(s_hat * S[2]) + 1e-3
    if np.linalg.det(U) < 0:
        U[:, 2] *= -1
    return fcl.CollisionObject(fcl.Ellipsoid(a, b, c), fcl.Transform(U, centro))


def _frame_aabb_skip(human_joints, robot_joints, max_margin):
    h_min = human_joints.min(axis=0) - max_margin
    h_max = human_joints.max(axis=0) + max_margin
    r_min = robot_joints.min(axis=0)
    r_max = robot_joints.max(axis=0)
    return np.any(h_min > r_max) or np.any(h_max < r_min)


def check_gt(targets_h, targets_r):
    """GT crash: cilindri anatomici su targets_h vs cilindri robot."""
    req, res = fcl.DistanceRequest(), fcl.DistanceResult()
    margin   = SOGLIA_COLLISIONE + _MAX_ANAT_RADIUS + RAGGIO_ROBOT
    for t in range(targets_h.shape[0]):
        if _frame_aabb_skip(targets_h[t], targets_r[t], margin):
            continue
        rob_objs = [_crea_cilindro(targets_r[t, a], targets_r[t, b], RAGGIO_ROBOT) for a, b in CONN_ROBOT]
        for a, b in CONN_HUMAN:
            hum = _crea_cilindro(targets_h[t, a], targets_h[t, b], SEGMENT_RADII[(a, b)])
            for robj in rob_objs:
                if fcl.distance(hum, robj, req, res) <= SOGLIA_COLLISIONE:
                    return True
    return False


def check_standard(preds_h, targets_r, W, Cov):
    """Standard crash: ellissoidi conformal su preds_h vs cilindri robot."""
    sv_all   = np.linalg.svd(Cov, compute_uv=False)
    r_cp_max = np.sqrt(np.maximum(W, 0.0) * sv_all[..., 0])
    margins  = SOGLIA_COLLISIONE + _MAX_ANAT_RADIUS + RAGGIO_ROBOT + r_cp_max.max(axis=1)
    req, res = fcl.DistanceRequest(), fcl.DistanceResult()
    joint_radii = {j: max(SEGMENT_RADII[(a, b)] for a, b in CONN_HUMAN if a == j or b == j)
                   for j in range(15)}
    for t in range(preds_h.shape[0]):
        if _frame_aabb_skip(preds_h[t], targets_r[t], float(margins[t])):
            continue
        rob_objs = [_crea_cilindro(targets_r[t, a], targets_r[t, b], RAGGIO_ROBOT) for a, b in CONN_ROBOT]
        for j in range(15):
            s_hat = max(float(W[t, j]), 0.0)
            ell   = _crea_ellissoide(preds_h[t, j], Cov[t, j], s_hat)
            soglia = SOGLIA_COLLISIONE + joint_radii[j]
            for robj in rob_objs:
                if fcl.distance(ell, robj, req, res) <= soglia:
                    return True
    return False


def _precompute_dyn4(preds_h, targets_r, W, Cov, tanh_k=1.5):
    """Precomputa tensori per dynamic4 (replica leggera di precompute_dynamic_tensors)."""
    T = preds_h.shape[0]
    # velocita' umana e robot (differenza finita, prima derivata)
    vel_h = np.zeros_like(preds_h)
    vel_h[1:] = preds_h[1:] - preds_h[:-1]
    r_centers  = 0.5 * (targets_r[:, _SEG_A[:8] if False else np.arange(8), :] +
                         targets_r[:, np.arange(1, 9), :])  # (T, 8, 3) centri link robot
    vel_r = np.zeros((T, 8, 3))
    vel_r[1:] = r_centers[1:] - r_centers[:-1]

    # R_cp per giunto
    sv = np.linalg.svd(Cov, compute_uv=False)       # (T, 15, 3)
    R_cp = np.sqrt(np.maximum(W, 0.0) * sv[..., 0]) # (T, 15)
    R_cp_seg = np.maximum(R_cp[:, _SEG_A], R_cp[:, _SEG_B])  # (T, 16)

    # V_rel per (seg, link)
    v_seg  = 0.5 * (vel_h[:, _SEG_A] + vel_h[:, _SEG_B])   # (T, 16, 3)
    v_diff = v_seg[:, :, np.newaxis, :] - vel_r[:, np.newaxis, :, :]  # (T, 16, 8, 3)
    V_rel  = np.linalg.norm(v_diff, axis=-1)                 # (T, 16, 8)

    # cos_theta_full in [-1, 1]
    centro_h = 0.5 * (preds_h[:, _SEG_A] + preds_h[:, _SEG_B])   # (T, 16, 3)
    d_diff   = r_centers[:, np.newaxis, :, :] - centro_h[:, :, np.newaxis, :]  # (T, 16, 8, 3)
    convergenza = np.sum(v_diff * d_diff, axis=-1)  # (T, 16, 8)
    norm_d   = np.linalg.norm(d_diff, axis=-1)      # (T, 16, 8)
    denom    = V_rel * norm_d
    safe     = np.where(denom > 1e-5, denom, 1.0)
    cos_full = np.where(denom > 1e-5, convergenza / safe, 0.0)
    cos_full = np.clip(cos_full, -1.0, 1.0)

    # AABB skip
    max_margins = SOGLIA_COLLISIONE + _MAX_ANAT_RADIUS + RAGGIO_ROBOT + tanh_k * R_cp.max(axis=1)
    h_min = preds_h.min(axis=1) - max_margins[:, np.newaxis]
    h_max = preds_h.max(axis=1) + max_margins[:, np.newaxis]
    r_min = targets_r.min(axis=1)
    r_max = targets_r.max(axis=1)
    skip  = np.any(h_min > r_max, axis=1) | np.any(h_max < r_min, axis=1)

    return {'R_cp_seg': R_cp_seg, 'V_rel': V_rel, 'cos_theta_full': cos_full, 'skip': skip}


def check_dynamic4(preds_h, targets_r, W, Cov, tau, tanh_k=1.5):
    """Dynamic4 crash: formula emisferica su preds_h."""
    precomp  = _precompute_dyn4(preds_h, targets_r, W, Cov, tanh_k)
    req      = fcl.DistanceRequest()
    for t in range(preds_h.shape[0]):
        if precomp['skip'][t]:
            continue
        rob_objs = [_crea_cilindro(targets_r[t, a], targets_r[t, b], RAGGIO_ROBOT) for a, b in CONN_ROBOT]
        # Stage 1: allarme conformal
        allarme = check_standard_frame(preds_h[t], targets_r[t], W[t], Cov[t], rob_objs)
        for seg_idx, (a, b) in enumerate(CONN_HUMAN):
            r_anat = SEGMENT_RADII[(a, b)]
            if not allarme:
                hum = _crea_cilindro(preds_h[t, a], preds_h[t, b], r_anat)
                for robj in rob_objs:
                    res = fcl.DistanceResult()
                    if fcl.distance(hum, robj, req, res) <= SOGLIA_COLLISIONE:
                        return True
            else:
                R_cp_seg = precomp['R_cp_seg'][t, seg_idx]
                for rob_idx, robj in enumerate(rob_objs):
                    cos_t  = precomp['cos_theta_full'][t, seg_idx, rob_idx]
                    V_rel  = precomp['V_rel'][t, seg_idx, rob_idx]
                    m_t    = tau * V_rel * ((1.0 + cos_t) / 2.0)
                    R_soft = m_t * np.tanh(tanh_k * R_cp_seg / m_t) if m_t > 1e-5 else 0.0
                    hum    = _crea_cilindro(preds_h[t, a], preds_h[t, b], r_anat + R_soft)
                    res    = fcl.DistanceResult()
                    if fcl.distance(hum, robj, req, res) <= SOGLIA_COLLISIONE:
                        return True
    return False


def check_standard_frame(preds_frame, robot_frame, W_frame, Cov_frame, rob_objs):
    """Stage 1: allarme conformal su un singolo frame."""
    req = fcl.DistanceRequest()
    joint_r = {j: max(SEGMENT_RADII[(a, b)] for a, b in CONN_HUMAN if a == j or b == j)
               for j in range(15)}
    for j in range(15):
        s_hat = max(float(W_frame[j]), 0.0)
        ell   = _crea_ellissoide(preds_frame[j], Cov_frame[j], s_hat)
        soglia = SOGLIA_COLLISIONE + joint_r[j]
        for robj in rob_objs:
            res = fcl.DistanceResult()
            if fcl.distance(ell, robj, req, res) <= soglia:
                return True
    return False


def compute_frame_seg_dists(joints_frame, robot_frame, radii_list):
    """Distanza minima (mm) di ogni segmento umano dal link robot più vicino.
    Restituisce array (n_segs,) con le distanze FCL.
    """
    req      = fcl.DistanceRequest()
    rob_objs = [_crea_cilindro(robot_frame[a], robot_frame[b], RAGGIO_ROBOT)
                for a, b in CONN_ROBOT]
    dists = np.full(len(CONN_HUMAN), np.inf)
    for seg_idx, (a, b) in enumerate(CONN_HUMAN):
        hum   = _crea_cilindro(joints_frame[a], joints_frame[b], radii_list[seg_idx])
        min_d = min(fcl.distance(hum, robj, req, fcl.DistanceResult()) for robj in rob_objs)
        dists[seg_idx] = min_d
    return dists


def _scan_clip(i, th, tp, tr, W, Cov, tau, tanh_k, use_cache, cache_gt):
    gt  = cache_gt[i] if use_cache else check_gt(th, tr)
    if not gt:
        return (i, False, False, False)
    # "model-default": cilindri anatomici sulle predizioni, nessuna inflazione
    default_pred = check_gt(tp, tr)
    dyn = check_dynamic4(tp, tr, W, Cov, tau, tanh_k)
    return (i, gt, default_pred, dyn)


# ---------------------------------------------------------------------------
# Rendering 3D
# ---------------------------------------------------------------------------

def _cylinder_surface(p1, p2, radius, n_theta=18, n_z=4):
    """Genera la superficie di un cilindro tra p1 e p2."""
    v     = p2 - p1
    L     = np.linalg.norm(v)
    if L < 1e-6:
        return None, None, None
    z_ax  = v / L
    # Trova un vettore perpendicolare
    ref   = np.array([1., 0., 0.]) if abs(z_ax[0]) < 0.9 else np.array([0., 1., 0.])
    x_ax  = np.cross(z_ax, ref); x_ax /= np.linalg.norm(x_ax)
    y_ax  = np.cross(z_ax, x_ax)
    theta = np.linspace(0, 2 * np.pi, n_theta)
    zz    = np.linspace(0, L, n_z)
    T, Z  = np.meshgrid(theta, zz)
    X = p1[0] + Z * z_ax[0] + radius * (np.cos(T) * x_ax[0] + np.sin(T) * y_ax[0])
    Y = p1[1] + Z * z_ax[1] + radius * (np.cos(T) * x_ax[1] + np.sin(T) * y_ax[1])
    Zc = p1[2] + Z * z_ax[2] + radius * (np.cos(T) * x_ax[2] + np.sin(T) * y_ax[2])
    return X, Y, Zc


def draw_skeleton(ax, joints, color, lw=2.0, label=None):
    """Disegna lo scheletro come segmenti 3D."""
    for idx, (a, b) in enumerate(CONN_HUMAN):
        ax.plot3D(
            [joints[a, 0], joints[b, 0]],
            [joints[a, 1], joints[b, 1]],
            [joints[a, 2], joints[b, 2]],
            color=color, lw=lw, label=label if idx == 0 else None
        )
    ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2],
               c=color, s=12, zorder=5)


def draw_collision_cylinders(ax, joints, seg_dists, radii_override=None, color='red', alpha=0.70):
    """Disegna SOLO i cilindri dei segmenti in collisione (dist <= SOGLIA_COLLISIONE).
    Se nessun segmento è in collisione non disegna nulla.
    """
    for seg_idx, (a, b) in enumerate(CONN_HUMAN):
        if seg_dists[seg_idx] > SOGLIA_COLLISIONE:
            continue
        r = radii_override[seg_idx] if radii_override is not None else SEGMENT_RADII[(a, b)]
        X, Y, Z = _cylinder_surface(joints[a], joints[b], r)
        if X is None:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ax.plot_surface(X, Y, Z, color=color, alpha=alpha, linewidth=0, antialiased=False)


def draw_robot(ax, robot_joints, color='crimson', alpha=0.55, lw=2.5):
    """Disegna il robot come sticks + cilindri."""
    for a, b in CONN_ROBOT:
        ax.plot3D(
            [robot_joints[a, 0], robot_joints[b, 0]],
            [robot_joints[a, 1], robot_joints[b, 1]],
            [robot_joints[a, 2], robot_joints[b, 2]],
            color=color, lw=lw
        )
        X, Y, Z = _cylinder_surface(robot_joints[a], robot_joints[b], RAGGIO_ROBOT)
        if X is None:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ax.plot_surface(X, Y, Z, color=color, alpha=alpha * 0.6, linewidth=0, antialiased=False)
    ax.scatter(robot_joints[:, 0], robot_joints[:, 1], robot_joints[:, 2],
               c=color, s=18, zorder=5)


def _compute_rsoft_per_seg(preds_h, targets_r, W, Cov, tau, tanh_k, frame_idx):
    """Calcola R_soft per ogni segmento al frame h (media sui link robot)."""
    precomp = _precompute_dyn4(preds_h, targets_r, W, Cov, tanh_k)
    t       = frame_idx
    r_soft  = np.zeros(len(CONN_HUMAN))
    for seg_idx in range(len(CONN_HUMAN)):
        R_cp_seg = precomp['R_cp_seg'][t, seg_idx]
        rs_vals  = []
        for rob_idx in range(8):
            cos_t = precomp['cos_theta_full'][t, seg_idx, rob_idx]
            V_rel = precomp['V_rel'][t, seg_idx, rob_idx]
            m_t   = tau * V_rel * ((1.0 + cos_t) / 2.0)
            rs    = m_t * np.tanh(tanh_k * R_cp_seg / m_t) if m_t > 1e-5 else 0.0
            rs_vals.append(rs)
        r_soft[seg_idx] = max(rs_vals)  # usa il max tra i link (conservativo per la viz)
    return r_soft


def render_frame(frame_h, joints, robot_joints, mode, title, bbox,
                 r_soft_seg=None, seg_dists=None, elev=39, azim=82, out_path=None):
    """
    Renderizza un singolo frame.
    mode: 'gt'           -> GT skeleton (blu) + cilindri anatomici
          'network_only' -> Pred skeleton (verde) + cilindri anatomici senza inflazione
          'dynamic4'     -> Pred skeleton (viola) + cilindri gonfiati (arancione)

    seg_dists: array (n_segs,) con distanze FCL per evidenziare i cilindri.
      - in collisione   -> rosso opaco
      - nearest (miss)  -> giallo semitrasparente
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig = plt.figure(figsize=(10, 8))
    ax  = fig.add_subplot(111, projection='3d')

    xmin, xmax, ymin, ymax, zmin, zmax = bbox
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_zlim(zmin, zmax)
    ax.set_xlabel('X (mm)', labelpad=6)
    ax.set_ylabel('Y (mm)', labelpad=6)
    ax.set_zlabel('Z (mm)', labelpad=6)
    ax.set_title(title, fontsize=11)
    ax.view_init(elev=elev, azim=azim)
    
    # Robot sempre rosso
    draw_robot(ax, robot_joints)

    if mode == 'gt':
        draw_skeleton(ax, joints, color='royalblue', lw=2.0)
        if seg_dists is not None:
            draw_collision_cylinders(ax, joints, seg_dists, radii_override=None,
                                     color='red', alpha=0.70)
        skel_label = 'GT skeleton'
        skel_color = 'royalblue'

    elif mode == 'network_only':
        draw_skeleton(ax, joints, color='seagreen', lw=2.0)
        # nessun cilindro: nessuna collisione rilevata dalla rete nuda
        skel_label = 'Pred skeleton (no inflation)'
        skel_color = 'seagreen'

    else:  # dynamic4
        draw_skeleton(ax, joints, color='mediumpurple', lw=2.0)
        if r_soft_seg is not None:
            radii = [SEGMENT_RADII[(a, b)] + r_soft_seg[si]
                     for si, (a, b) in enumerate(CONN_HUMAN)]
        else:
            radii = [SEGMENT_RADII[(a, b)] for a, b in CONN_HUMAN]
        if seg_dists is not None:
            draw_collision_cylinders(ax, joints, seg_dists, radii_override=radii,
                                     color='red', alpha=0.70)
        skel_label = 'Pred skeleton (Dynamic4)'
        skel_color = 'mediumpurple'

    # Legenda
    legend_elements = [
        Line2D([0], [0], color='crimson',  lw=2, label='Robot'),
        Line2D([0], [0], color=skel_color, lw=2, label=skel_label),
    ]
    if seg_dists is not None and np.any(seg_dists <= SOGLIA_COLLISIONE):
        legend_elements.append(Patch(facecolor='red', alpha=0.7, label='Collision segment'))
    ax.legend(handles=legend_elements, loc='upper left', fontsize=8)

    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=100, bbox_inches='tight')
    plt.close(fig)


def frames_to_gif(frame_dir, gif_path, fps=6):
    """Crea una GIF da tutti i frame PNG in frame_dir."""
    imgs = []
    for h in range(25):
        fpath = os.path.join(frame_dir, f'frame_{h:02d}.png')
        if os.path.exists(fpath):
            imgs.append(Image.open(fpath).convert('RGBA'))
    if not imgs:
        return
    duration_ms = int(1000 / fps)
    imgs[0].save(
        gif_path,
        save_all=True,
        append_images=imgs[1:],
        loop=0,
        duration=duration_ms,
        optimize=False,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Visualizza casi salvati da Dynamic4')
    parser.add_argument('--bundle',    default='input/test_results.pkl',
                        help='Path al bundle pkl (default: input/test_results.pkl)')
    parser.add_argument('--cache',     default='input/gt_collisions_cache.pkl',
                        help='Cache GT collisions (default: input/gt_collisions_cache.pkl)')
    parser.add_argument('--tau',       type=float, default=0.07,
                        help='Tau per Dynamic4 (default: 0.07)')
    parser.add_argument('--tanh_k',    type=float, default=1.5,
                        help='tanh_k per Dynamic4 (default: 1.5)')
    parser.add_argument('--max_cases', type=int,   default=5,
                        help='Numero massimo di casi da salvare (default: 5)')
    parser.add_argument('--fps',       type=int,   default=6,
                        help='FPS delle GIF (default: 6)')
    parser.add_argument('--jobs',      type=int,   default=-1,
                        help='Parallelismo joblib (default: -1)')
    parser.add_argument('--seed',      type=int,   default=42,
                        help='Seed per campionamento casi (default: 42)')
    args = parser.parse_args()

    # Risolve i path relativi alla cartella dello script
    script_dir  = Path(__file__).parent
    bundle_path = script_dir / args.bundle
    cache_path  = script_dir / args.cache
    out_root    = script_dir / 'output'
    out_root.mkdir(exist_ok=True)

    if not bundle_path.exists():
        print(f"[ERRORE] Bundle non trovato: {bundle_path}", file=sys.stderr)
        print("  Copia test_results.pkl in visualizations/input/")
        sys.exit(1)

    # ------------------------------------------------------------------
    print(f"Carico bundle: {bundle_path}")
    with open(bundle_path, 'rb') as f:
        data = pickle.load(f)

    targets_h = data['targets_human']                              # (N, 25, 15, 3)
    targets_r = data['targets_robot']                              # (N, 25, 9, 3)
    preds_h   = data['preds_human'] if 'preds_human' in data else data['preds']  # (N, 25, 15, 3)
    W         = data['predicted_thresholds_mah']                   # (N, 25, 15)
    Cov       = data['covariances']                                # (N, 25, 15, 3, 3)
    N         = targets_h.shape[0]
    print(f"Clip totali: {N}")

    # Cache GT
    use_cache = False
    cache_gt  = None
    if cache_path.exists():
        with open(cache_path, 'rb') as f:
            cache_gt = pickle.load(f)
        use_cache = True
        print(f"Cache GT caricata: {len(cache_gt)} entry")
    else:
        print("Cache GT non trovata — la ricalcolo durante lo scan.")

    # ------------------------------------------------------------------
    print(f"\nScan clip (tau={args.tau}, tanh_k={args.tanh_k})...")
    risultati = list(tqdm(
        Parallel(n_jobs=args.jobs, return_as='generator')(
            delayed(_scan_clip)(
                i, targets_h[i], preds_h[i], targets_r[i],
                W[i], Cov[i], args.tau, args.tanh_k,
                use_cache, cache_gt
            )
            for i in range(N)
        ),
        total=N, desc='  scan', unit='clip'
    ))
    risultati.sort(key=lambda x: x[0])

    # Salva cache GT se non esisteva
    if not use_cache:
        gt_list = [r[1] for r in risultati]
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump(gt_list, f)
        print(f"Cache GT salvata: {cache_path}")

    # Diagnostica
    n_gt        = sum(1 for r in risultati if r[1])
    n_default   = sum(1 for r in risultati if r[1] and r[2])
    n_dyn4      = sum(1 for r in risultati if r[1] and r[3])
    n_saved     = sum(1 for r in risultati if r[1] and not r[2] and r[3])
    print(f"\n--- Diagnostica (tau={args.tau}) ---")
    print(f"  GT crash totali          : {n_gt}")
    print(f"  Default pred (hit)       : {n_default}  (cilindri anatomici su preds, no inflazione)")
    print(f"  Dynamic4 (hit)           : {n_dyn4}")
    print(f"  Salvati [GT=T,Def=F,D4=T]: {n_saved}  <- casi di interesse")
    print(f"------------------------------------")

    # Filtra: GT=True, default_pred=False (miss), Dynamic4=True (hit)
    casi_salvati = [r[0] for r in risultati if r[1] and not r[2] and r[3]]
    print(f"\nCasi salvati trovati: {len(casi_salvati)} / {N}")
    if not casi_salvati:
        print("Nessun caso trovato. Prova a incrementare --tau o verifica il bundle.")
        sys.exit(0)

    import random
    rng = random.Random(args.seed)
    rng.shuffle(casi_salvati)
    casi_da_salvare = casi_salvati[:args.max_cases]
    print(f"Seed={args.seed} — campiono {len(casi_da_salvare)} casi su {len(casi_salvati)} disponibili.\n")

    # ------------------------------------------------------------------
    for clip_idx in casi_da_salvare:
        th_c = targets_h[clip_idx]   # (25, 15, 3)
        tp_c = preds_h[clip_idx]     # (25, 15, 3)
        tr_c = targets_r[clip_idx]   # (25, 9, 3)
        W_c  = W[clip_idx]           # (25, 15)
        Cov_c = Cov[clip_idx]        # (25, 15, 3, 3)

        case_dir = out_root / f'case_{clip_idx:05d}'
        case_dir.mkdir(parents=True, exist_ok=True)

        # Crea tutte le sottocartelle frame: {mode}_{cam_name}/
        MODES = ['gt', 'network_only', 'dynamic4']
        frame_dirs = {}
        for mode in MODES:
            for cv in CAMERA_VIEWS:
                key = f'{mode}_{cv["name"]}'
                d   = case_dir / key
                d.mkdir(exist_ok=True)
                frame_dirs[key] = d

        # Bounding box fisso per l'intero clip
        all_pts = np.concatenate([th_c.reshape(-1, 3), tp_c.reshape(-1, 3),
                                   tr_c.reshape(-1, 3)], axis=0)
        pad = 200.0
        bbox = (
            all_pts[:, 0].min() - pad, all_pts[:, 0].max() + pad,
            all_pts[:, 1].min() - pad, all_pts[:, 1].max() + pad,
            all_pts[:, 2].min() - pad, all_pts[:, 2].max() + pad,
        )

        print(f"  Clip {clip_idx:05d}:")
        precomp_full = _precompute_dyn4(tp_c, tr_c, W_c, Cov_c, args.tanh_k)
        anat_radii   = [SEGMENT_RADII[(a, b)] for a, b in CONN_HUMAN]

        for h in tqdm(range(25), desc='    frames', leave=False):
            # R_soft per questo frame
            r_soft = np.zeros(len(CONN_HUMAN))
            for seg_idx in range(len(CONN_HUMAN)):
                R_cp_seg = precomp_full['R_cp_seg'][h, seg_idx]
                rs_vals  = []
                for rob_idx in range(8):
                    cos_t = precomp_full['cos_theta_full'][h, seg_idx, rob_idx]
                    V_rel = precomp_full['V_rel'][h, seg_idx, rob_idx]
                    m_t   = args.tau * V_rel * ((1.0 + cos_t) / 2.0)
                    rs    = m_t * np.tanh(args.tanh_k * R_cp_seg / m_t) if m_t > 1e-5 else 0.0
                    rs_vals.append(rs)
                r_soft[seg_idx] = max(rs_vals)

            inflated_radii = [SEGMENT_RADII[(a, b)] + r_soft[si]
                              for si, (a, b) in enumerate(CONN_HUMAN)]

            gt_dists  = compute_frame_seg_dists(th_c[h], tr_c[h], anat_radii)
            net_dists = compute_frame_seg_dists(tp_c[h], tr_c[h], anat_radii)
            dyn_dists = compute_frame_seg_dists(tp_c[h], tr_c[h], inflated_radii)

            for cv in CAMERA_VIEWS:
                elev, azim, cname = cv['elev'], cv['azim'], cv['name']

                # 1. GT
                render_frame(
                    h, th_c[h], tr_c[h], mode='gt',
                    title=f'GT (crash) | {cname} | Clip {clip_idx} | Frame {h+1}/25',
                    bbox=bbox, seg_dists=gt_dists,
                    elev=elev, azim=azim,
                    out_path=str(frame_dirs[f'gt_{cname}'] / f'frame_{h:02d}.png')
                )
                # 2. Network-only
                render_frame(
                    h, tp_c[h], tr_c[h], mode='network_only',
                    title=f'Net-only (miss) | {cname} | Clip {clip_idx} | Frame {h+1}/25',
                    bbox=bbox, seg_dists=net_dists,
                    elev=elev, azim=azim,
                    out_path=str(frame_dirs[f'network_only_{cname}'] / f'frame_{h:02d}.png')
                )
                # 3. Dynamic4
                render_frame(
                    h, tp_c[h], tr_c[h], mode='dynamic4',
                    title=f'Dynamic4 tau={args.tau} (hit) | {cname} | Clip {clip_idx} | Frame {h+1}/25',
                    bbox=bbox, r_soft_seg=r_soft, seg_dists=dyn_dists,
                    elev=elev, azim=azim,
                    out_path=str(frame_dirs[f'dynamic4_{cname}'] / f'frame_{h:02d}.png')
                )

        # GIF — una per ogni (mode, camera), tutte nella cartella del caso
        print('    -> GIF...')
        for mode in MODES:
            for cv in CAMERA_VIEWS:
                key      = f'{mode}_{cv["name"]}'
                gif_path = str(case_dir / f'{key}.gif')
                frames_to_gif(str(frame_dirs[key]), gif_path, fps=args.fps)
        print(f'    -> Salvato in {case_dir}')

    print(f'\nFatto. Output in: {out_root}')


if __name__ == '__main__':
    main()
