"""Geometría de cancha, ViewTransformer, validación física y homografía en doble pasada."""

from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import numpy.typing as npt

from homography.pitch_config import (
    CONFIG,
    SoccerPitchConfiguration,
    VERTICAL_CHAINS,
)


class ViewTransformer:
    """Transformación de perspectiva entre cancha (cm) y frame (px)."""

    def __init__(
        self,
        source: npt.NDArray[np.float32],
        target: npt.NDArray[np.float32],
        method: int = 0,
        ransac_threshold: float = 3.0,
    ) -> None:
        src = np.asarray(source, dtype=np.float32)
        dst = np.asarray(target, dtype=np.float32)
        self.m, _ = cv2.findHomography(src, dst, method, ransac_threshold)
        if self.m is None:
            raise ValueError("Homography matrix could not be calculated.")

    @classmethod
    def from_matrix(cls, m: np.ndarray) -> "ViewTransformer":
        obj = cls.__new__(cls)
        obj.m = np.asarray(m, dtype=np.float64)
        return obj

    def inverse(self) -> "ViewTransformer":
        return ViewTransformer.from_matrix(np.linalg.inv(self.m))

    def transform_points(self, points: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        if points.size == 0:
            return points
        reshaped = points.reshape(-1, 1, 2).astype(np.float32)
        transformed = cv2.perspectiveTransform(reshaped, self.m)
        return transformed.reshape(-1, 2).astype(np.float32)


def sample_segment(p1, p2, n: int = 80) -> np.ndarray:
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) * np.asarray(p1, float) + t * np.asarray(p2, float)


def sample_arc(cx: float, cy: float, r: float, t0: float, t1: float, n: int = 120) -> np.ndarray:
    t = np.linspace(t0, t1, n)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1)


def pitch_polylines(c: SoccerPitchConfiguration) -> List[np.ndarray]:
    v = c.vertices
    lines = [sample_segment(v[a - 1], v[b - 1]) for a, b in c.edges]
    r = c.centre_circle_radius
    lines.append(sample_arc(c.length / 2.0, c.width / 2.0, r, 0.0, 2.0 * np.pi, 240))
    d = c.penalty_box_length - c.penalty_spot_distance
    if 0 < d < r:
        a = float(np.arccos(d / r))
        lines.append(sample_arc(c.penalty_spot_distance, c.width / 2.0, r, -a, a))
        lines.append(sample_arc(c.length - c.penalty_spot_distance, c.width / 2.0, r, np.pi - a, np.pi + a))
    cr = c.corner_arc_radius
    lines += [
        sample_arc(0.0, 0.0, cr, 0.0, np.pi / 2.0, 20),
        sample_arc(c.length, 0.0, cr, np.pi / 2.0, np.pi, 20),
        sample_arc(c.length, c.width, cr, np.pi, 1.5 * np.pi, 20),
        sample_arc(0.0, c.width, cr, 1.5 * np.pi, 2.0 * np.pi, 20),
    ]
    return lines


def pitch_spots(c: SoccerPitchConfiguration) -> np.ndarray:
    return np.array([
        (c.penalty_spot_distance, c.width / 2.0),
        (c.length / 2.0, c.width / 2.0),
        (c.length - c.penalty_spot_distance, c.width / 2.0),
    ], dtype=float)


def project_h(points: np.ndarray, m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    pts = np.hstack([points, np.ones((len(points), 1))]) @ m.T
    w = pts[:, 2]
    valid = w > 1e-9
    xy = np.full((len(points), 2), np.inf)
    xy[valid] = pts[valid, :2] / w[valid, None]
    return xy, valid


def _normalize_points_2d(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = pts.mean(axis=0)
    d = np.sqrt(((pts - mean) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2.0) / max(d, 1e-6)
    t = np.array([[s, 0.0, -s * mean[0]], [0.0, s, -s * mean[1]], [0.0, 0.0, 1.0]], dtype=np.float64)
    pts_h = np.hstack([pts, np.ones((len(pts), 1))]) @ t.T
    return pts_h[:, :2], t


def fit_weighted_homography(src: np.ndarray, dst: np.ndarray, weights: np.ndarray) -> Optional[np.ndarray]:
    """DLT normalizado y ponderado (mínimo 4 puntos)."""
    if len(src) < 4:
        return None
    if len(src) == 4:
        h = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
        return h.astype(np.float64) if h is not None else None

    src_n, t_src = _normalize_points_2d(src.astype(np.float64))
    dst_n, t_dst = _normalize_points_2d(dst.astype(np.float64))
    w_sqrt = np.sqrt(np.clip(weights, 1e-3, None))

    rows = []
    for (x, y), (u, v), ws in zip(src_n, dst_n, w_sqrt):
        rows.append([0, 0, 0, -x * ws, -y * ws, -ws, v * x * ws, v * y * ws, v * ws])
        rows.append([x * ws, y * ws, ws, 0, 0, 0, -u * x * ws, -u * y * ws, -u * ws])

    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=np.float64))
    h_n = vt[-1].reshape(3, 3)
    h = np.linalg.inv(t_dst) @ h_n @ t_src
    if abs(h[2, 2]) < 1e-9:
        return None
    return h / h[2, 2]


def is_valid_homography(
    h: Optional[np.ndarray],
    pitch_pts: np.ndarray,
    frame_pts: np.ndarray,
    fw: int,
    fh: int,
) -> bool:
    """Valida orientación, dispersión mínima y escala física coherente."""
    if h is None or not np.all(np.isfinite(h)) or abs(h[2, 2]) < 1e-9:
        return False
    try:
        h_inv = np.linalg.inv(h)
    except np.linalg.LinAlgError:
        return False

    pts_h = np.hstack([pitch_pts, np.ones((len(pitch_pts), 1))]) @ h.T
    if np.any(pts_h[:, 2] <= 1e-6):
        return False

    if np.ptp(frame_pts[:, 0]) < 80.0 or np.ptp(frame_pts[:, 1]) < 40.0:
        return False
    if np.ptp(pitch_pts[:, 0]) < 400.0 or np.ptp(pitch_pts[:, 1]) < 400.0:
        return False

    probe = np.array([
        [0.25 * fw, 0.45 * fh],
        [0.75 * fw, 0.45 * fh],
        [0.75 * fw, 0.85 * fh],
        [0.25 * fw, 0.85 * fh],
    ], dtype=np.float64)
    p_pitch, valid = project_h(probe, h_inv)
    if not np.all(valid):
        return False

    v1 = p_pitch[1] - p_pitch[0]
    v2 = p_pitch[3] - p_pitch[0]
    area = v1[0] * v2[1] - v1[1] * v2[0]
    if area <= 1e4:
        return False

    w_top = float(np.linalg.norm(p_pitch[1] - p_pitch[0]))
    w_bot = float(np.linalg.norm(p_pitch[2] - p_pitch[3]))
    h_left = float(np.linalg.norm(p_pitch[3] - p_pitch[0]))
    if not (500.0 <= w_top <= 20000.0 and 400.0 <= w_bot <= 16000.0 and 400.0 <= h_left <= 15000.0):
        return False
    if w_top < 0.7 * w_bot:
        return False
    return True


def _check_topology_on_inliers(
    labels: List[str],
    frame_pts: np.ndarray,
    confs: np.ndarray,
    mask: np.ndarray,
) -> Tuple[np.ndarray, Dict[int, str]]:
    """Valida simetría 14/19 y orden vertical sobre un subconjunto ya coherente."""
    out = mask.copy()
    reasons: Dict[int, str] = {}
    by_label = {l: i for i, l in enumerate(labels) if out[i]}

    mid_xs = [frame_pts[by_label[m], 0] for m in ("15", "16", "17", "18") if m in by_label]
    if mid_xs:
        mid_x = float(np.median(mid_xs))
        if "14" in by_label and frame_pts[by_label["14"], 0] >= mid_x - 5.0:
            i = by_label["14"]
            out[i] = False
            reasons[i] = "simetria_14_der"
        if "19" in by_label and frame_pts[by_label["19"], 0] <= mid_x + 5.0:
            i = by_label["19"]
            out[i] = False
            reasons[i] = "simetria_19_izq"

    if "14" in by_label and "19" in by_label and out[by_label["14"]] and out[by_label["19"]]:
        i14, i19 = by_label["14"], by_label["19"]
        if frame_pts[i14, 0] >= frame_pts[i19, 0]:
            drop = i14 if confs[i14] <= confs[i19] else i19
            out[drop] = False
            reasons[drop] = "cruce_14_19"

    for chain in VERTICAL_CHAINS:
        present = [by_label[l] for l in chain if l in by_label and out[by_label[l]]]
        for a, b in zip(present, present[1:]):
            if frame_pts[a, 1] >= frame_pts[b, 1]:
                drop = a if confs[a] < confs[b] else b
                out[drop] = False
                reasons[drop] = "orden_vertical"

    return out, reasons


def _run_two_pass_on_mask(
    labels: List[str],
    frame_pts: np.ndarray,
    pitch_pts: np.ndarray,
    confs: np.ndarray,
    cand_mask: np.ndarray,
    clean_mask: np.ndarray,
    fw: int,
    fh: int,
    ransac_thresh_px: float,
    pass2_primary_thresh_px: float,
    pass2_secondary_thresh_px: float,
    secondary_ids: set[str],
) -> Tuple[Optional[np.ndarray], np.ndarray, int, Dict[int, str]]:
    """Pasada 1 (LS global + RANSAC min 4 pts) + Pasada 2 (rescate brazo de palanca + DLT ponderado)."""
    n = len(labels)
    empty_used = np.zeros(n, dtype=bool)
    if cand_mask.sum() < 4:
        return None, empty_used, 0, {}

    is_primary = np.array([l not in secondary_ids for l in labels], dtype=bool)
    prim_cand = cand_mask & is_primary

    # --- PASADA 1: Hipótesis inicial H1 (mínimo 4 puntos) ---
    h1: Optional[np.ndarray] = None
    tiers = []
    if prim_cand.sum() >= 4:
        tiers.append((prim_cand, True))
    if not tiers or not np.array_equal(prim_cand, cand_mask):
        tiers.append((cand_mask, False))

    for tmask, primary_only in tiers:
        p_sub, f_sub = pitch_pts[tmask], frame_pts[tmask]

        # 1a) Ajuste directo sobre todo el subconjunto si encaja dentro del umbral
        h_ls, _ = cv2.findHomography(p_sub, f_sub, 0)
        if h_ls is not None:
            ls_xy, ls_ok = project_h(p_sub.astype(np.float64), h_ls)
            if np.all(ls_ok):
                ls_err = np.linalg.norm(f_sub - ls_xy, axis=1)
                if float(ls_err.max()) <= ransac_thresh_px and is_valid_homography(h_ls, p_sub, f_sub, fw, fh):
                    h1 = h_ls
                    break

        # 1b) Respaldo RANSAC si hay outliers dentro del subconjunto
        h_init, inl = cv2.findHomography(p_sub, f_sub, cv2.RANSAC, ransac_thresh_px)
        if h_init is None or inl is None:
            continue
        inl_b = inl.ravel().astype(bool)
        if inl_b.sum() < 4:
            continue

        if not primary_only:
            idx_sub = np.flatnonzero(tmask)
            dropped_high_prim = [
                idx_sub[j] for j, ok in enumerate(inl_b)
                if not ok and is_primary[idx_sub[j]] and confs[idx_sub[j]] >= 0.85
            ]
            if dropped_high_prim:
                continue

        if not is_valid_homography(h_init, p_sub[inl_b], f_sub[inl_b], fw, fh):
            continue
        h1 = h_init
        break

    if h1 is None:
        return None, empty_used, 0, {}

    # --- PASADA 2: Reproyección sobre todos los puntos limpios + rescate de brazo de palanca ---
    proj_xy, valid_p = project_h(pitch_pts.astype(np.float64), h1)
    res_mask = np.zeros(n, dtype=bool)
    cand_far: List[Tuple[float, int]] = []

    for i in range(n):
        if not clean_mask[i] or not valid_p[i]:
            continue
        err_px = float(np.hypot(frame_pts[i, 0] - proj_xy[i, 0], frame_pts[i, 1] - proj_xy[i, 1]))
        thresh = pass2_primary_thresh_px if is_primary[i] else pass2_secondary_thresh_px
        if err_px <= thresh:
            res_mask[i] = True
        elif err_px <= 100.0:
            cand_far.append((err_px, i))

    res_mask, topo_reasons = _check_topology_on_inliers(labels, frame_pts, confs, res_mask)
    if res_mask.sum() < 4:
        return None, empty_used, 0, topo_reasons

    for _, idx_far in sorted(cand_far):
        try_mask = res_mask.copy()
        try_mask[idx_far] = True
        try_mask_topo, _ = _check_topology_on_inliers(labels, frame_pts, confs, try_mask)
        if not try_mask_topo[idx_far]:
            continue
        h_try, _ = cv2.findHomography(pitch_pts[try_mask_topo], frame_pts[try_mask_topo], 0)
        if h_try is None:
            continue
        t_xy, t_ok = project_h(pitch_pts[try_mask_topo].astype(np.float64), h_try)
        if not np.all(t_ok):
            continue
        t_err = np.linalg.norm(frame_pts[try_mask_topo] - t_xy, axis=1)
        if float(t_err.max()) <= pass2_primary_thresh_px and is_valid_homography(
            h_try, pitch_pts[try_mask_topo], frame_pts[try_mask_topo], fw, fh
        ):
            res_mask = try_mask_topo

    # Guard anti-colineal / anti-swap (ej. 10,11,12 colineales + 17,19 alucinados)
    used_idx = np.flatnonzero(res_mask)
    x_cols = np.round(pitch_pts[res_mask, 0] / 100.0).astype(int)
    _, col_counts = np.unique(x_cols, return_counts=True)
    by_clean = {labels[i]: i for i in np.flatnonzero(clean_mask)}
    if "14" in by_clean and confs[by_clean["14"]] >= 0.95:
        x14 = float(frame_pts[by_clean["14"], 0])
        for k_lbl in ("17", "19"):
            if k_lbl in by_clean and res_mask[by_clean[k_lbl]] and frame_pts[by_clean[k_lbl], 0] <= x14:
                return None, empty_used, 0, topo_reasons

    dropped_hi = [i for i in np.flatnonzero(clean_mask & ~res_mask) if confs[i] >= 0.95]
    if res_mask.sum() <= 5 and int(col_counts.max()) >= 3 and len(dropped_hi) >= 2:
        return None, empty_used, 0, topo_reasons

    weights = np.array([
        float(confs[i]) * (1.0 if is_primary[i] else 0.35)
        for i in used_idx
    ], dtype=np.float64)
    h2 = fit_weighted_homography(pitch_pts[res_mask], frame_pts[res_mask], weights)
    if not is_valid_homography(h2, pitch_pts[res_mask], frame_pts[res_mask], fw, fh):
        return None, empty_used, 0, topo_reasons

    n_prim = int((res_mask & is_primary).sum())
    return h2, res_mask, n_prim, topo_reasons


def solve_homography_two_pass(
    labels: List[str],
    frame_pts: np.ndarray,
    pitch_pts: np.ndarray,
    confs: np.ndarray,
    fw: int,
    fh: int,
    h_gate: Optional[np.ndarray],
    lk_inliers: int,
    border_margin_px: float = 10.0,
    gating_radius_px: float = 90.0,
    ransac_thresh_px: float = 8.0,
    pass2_primary_thresh_px: float = 10.0,
    pass2_secondary_thresh_px: float = 6.0,
    secondary_ids: set[str] | None = None,
    min_lk_inliers: int = 12,
) -> Tuple[Optional[np.ndarray], np.ndarray, int, List[str]]:
    """Pre-filtro de borde + Doble Pasada con gating y auto-rescate controlado."""
    sec_ids = secondary_ids if secondary_ids is not None else set()
    n = len(labels)
    reasons = ["ok"] * n
    clean_mask = np.ones(n, dtype=bool)

    for i, (x, y) in enumerate(frame_pts):
        if x < border_margin_px or x > fw - border_margin_px or y < border_margin_px or y > fh - border_margin_px:
            clean_mask[i] = False
            reasons[i] = "borde_frame"

    if clean_mask.sum() < 4:
        return None, np.zeros(n, dtype=bool), 0, reasons

    h_gated = None
    mask_gated = np.zeros(n, dtype=bool)
    n_prim_gated = 0
    if h_gate is not None:
        gate_mask = clean_mask.copy()
        exp_xy, valid_g = project_h(pitch_pts.astype(np.float64), h_gate)
        for i in range(n):
            if not gate_mask[i] or not valid_g[i]:
                continue
            dist_px = float(np.hypot(frame_pts[i, 0] - exp_xy[i, 0], frame_pts[i, 1] - exp_xy[i, 1]))
            if dist_px > gating_radius_px:
                gate_mask[i] = False
                reasons[i] = f"gating_{dist_px:.0f}px"

        h_gated, mask_gated, n_prim_gated, topo_r = _run_two_pass_on_mask(
            labels, frame_pts, pitch_pts, confs, gate_mask, clean_mask, fw, fh,
            ransac_thresh_px, pass2_primary_thresh_px, pass2_secondary_thresh_px, sec_ids,
        )
        for idx, msg in topo_r.items():
            reasons[idx] = msg

        if h_gated is not None and n_prim_gated >= 4:
            return h_gated, mask_gated, n_prim_gated, reasons

    h_free, mask_free, n_prim_free, topo_free = _run_two_pass_on_mask(
        labels, frame_pts, pitch_pts, confs, clean_mask, clean_mask, fw, fh,
        ransac_thresh_px, pass2_primary_thresh_px, pass2_secondary_thresh_px, sec_ids,
    )

    if h_free is not None:
        is_cut = (h_gate is None) or (lk_inliers < min_lk_inliers)
        strong_recovery = (n_prim_free >= 5) and (n_prim_free >= n_prim_gated + 2)
        if is_cut or strong_recovery:
            reasons_free = [reasons[i] if not clean_mask[i] else topo_free.get(i, "ok") for i in range(n)]
            return h_free, mask_free, n_prim_free, reasons_free

    if h_gated is not None:
        return h_gated, mask_gated, n_prim_gated, reasons

    return None, np.zeros(n, dtype=bool), 0, reasons


# ---------------------------------------------------------------------
# Helpers de compatibilidad con combined/pipeline.py (--task all)
# ---------------------------------------------------------------------
def compute_homography(
    source_px: np.ndarray,
    target_m: np.ndarray,
    ransac_thresh_m: float = 2.0,
    refine_inliers: bool = True,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Calcula H 3x3 de píxeles a metros en cancha (usado por combined/pipeline.py)."""
    if len(source_px) < 4 or source_px.shape != target_m.shape:
        return None, None

    src = source_px.astype(np.float32)
    dst = target_m.astype(np.float32)
    matrix, mask = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=ransac_thresh_m)
    if matrix is None:
        return None, None

    inliers = mask.ravel().astype(bool) if mask is not None else np.ones(len(src), dtype=bool)
    if int(inliers.sum()) < 4:
        return None, None

    if refine_inliers:
        refined, _ = cv2.findHomography(src[inliers], dst[inliers], method=0)
        if refined is not None and np.isfinite(refined).all() and abs(float(np.linalg.det(refined))) > 1e-12:
            matrix = refined

    if not np.isfinite(matrix).all() or abs(float(np.linalg.det(matrix))) < 1e-12:
        return None, None
    return matrix, inliers


def project_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Proyecta puntos 2D (N, 2) usando una homografía 3x3."""
    if len(points) == 0:
        return np.empty((0, 2), dtype=np.float32)
    reshaped = points.reshape(-1, 1, 2).astype(np.float32)
    transformed = cv2.perspectiveTransform(reshaped, matrix)
    return transformed.reshape(-1, 2).astype(np.float32)


def reproject_real_to_px(matrix_px_to_m: np.ndarray, real_m: np.ndarray) -> np.ndarray | None:
    if len(real_m) == 0:
        return np.empty((0, 2), dtype=np.float32)
    try:
        inv_h = np.linalg.inv(matrix_px_to_m)
    except np.linalg.LinAlgError:
        return None
    return project_points(inv_h, real_m)


def compute_distances_m(proj_m: np.ndarray, real_m: np.ndarray) -> np.ndarray:
    if len(proj_m) == 0:
        return np.empty((0,), dtype=np.float32)
    return np.linalg.norm(proj_m - real_m, axis=1).astype(np.float32)
