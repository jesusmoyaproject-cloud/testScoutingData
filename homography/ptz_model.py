"""Modelo proyectivo de cámara PTZ fija (3/4 DoF) y calibración en doble pasada."""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import least_squares

from homography.config import LineRefinementConfig, PTZConfig
from homography.geometry import project_h
from homography.line_refinement import sample_distance_map_bilinear


@dataclass(frozen=True)
class PTZFrameParams:
    """Parámetros dinámicos de cámara PTZ para un frame."""

    pan_deg: float
    tilt_deg: float
    focal_px: float
    roll_deg: float = 0.0
    valid: bool = True
    reproj_err_px: float = 0.0
    source: str = "opt"  # "opt", "lk_fallback", "interp", "invalid"


@dataclass(frozen=True)
class PTZCalibrationResult:
    """Resultado de la Pasada 1: posición 3D fija de la cámara en el estadio."""

    cam_pos_cm: np.ndarray  # (3,) -> (Xc, Yc, Zc)
    frame_params: dict[int, PTZFrameParams]
    calib_frame_indices: List[int]
    calib_rmse_px: float
    success: bool


def build_ptz_rotation(pan_deg: float, tilt_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """
    Construye R (3x3) mundo -> cámara para cámara broadcast en el lateral cercano (Yc > 6800).

    Convención FIFA (pitch_config.py):
      - +X: izquierda -> derecha del campo (0 .. 10500 cm) -> +u en imagen.
      - Y=0: banda superior (lejana en imagen); Y=6800: banda inferior (cercana a cámara).
      - +Z: altura sobre el césped (cámara en Zc > 0).
    pan=0 mira hacia -Y (desde banda cercana hacia banda lejana);
    pan>0 gira hacia +X (derecha); tilt>0 inclina hacia abajo (-Z);
    roll gira sobre el eje óptico.
    """
    psi = np.deg2rad(pan_deg)
    theta = np.deg2rad(tilt_deg)
    phi = np.deg2rad(roll_deg)

    cos_t, sin_t = np.cos(theta), np.sin(theta)
    cos_p, sin_p = np.cos(psi), np.sin(psi)

    # Eje óptico (hacia -Y cuando pan=0, inclinado -Z con tilt>0)
    f = np.array([cos_t * sin_p, -cos_t * cos_p, -sin_t], dtype=np.float64)
    # Eje derecho de imagen (+u): (+1, 0, 0) cuando pan=0
    r0 = np.array([cos_p, sin_p, 0.0], dtype=np.float64)
    # Eje inferior de imagen (+v): apunta hacia +Y (cerca) y -Z (abajo), ortogonal a f y r0
    d0 = np.array([-sin_t * sin_p, sin_t * cos_p, -cos_t], dtype=np.float64)

    cos_r, sin_r = np.cos(phi), np.sin(phi)
    r = cos_r * r0 + sin_r * d0
    d = -sin_r * r0 + cos_r * d0
    return np.vstack([r, d, f])


def ptz_to_homography(
    cam_pos_cm: np.ndarray,
    pan_deg: float,
    tilt_deg: float,
    focal_px: float,
    fw: int,
    fh: int,
    roll_deg: float = 0.0,
) -> np.ndarray:
    """Reconstruye la matriz H (3x3) cancha (cm) -> frame (px) desde parámetros PTZ."""
    r_mat = build_ptz_rotation(pan_deg, tilt_deg, roll_deg)
    t_vec = -r_mat @ np.asarray(cam_pos_cm, dtype=np.float64)
    k_mat = np.array(
        [
            [focal_px, 0.0, 0.5 * fw],
            [0.0, focal_px, 0.5 * fh],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rt_plane = np.column_stack([r_mat[:, 0], r_mat[:, 1], t_vec])
    h = k_mat @ rt_plane
    if abs(h[2, 2]) > 1e-9:
        h = h / h[2, 2]
    return h


def project_pitch_ptz(
    pitch_pts_cm: np.ndarray,
    cam_pos_cm: np.ndarray,
    pan_deg: float,
    tilt_deg: float,
    focal_px: float,
    fw: int,
    fh: int,
    roll_deg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Proyecta puntos 2D de la cancha (cm) al plano imagen (px) usando el modelo PTZ."""
    h = ptz_to_homography(cam_pos_cm, pan_deg, tilt_deg, focal_px, fw, fh, roll_deg)
    return project_h(pitch_pts_cm.astype(np.float64), h)


def _is_non_collinear(pitch_pts: np.ndarray, max_ratio: float) -> bool:
    if len(pitch_pts) < 4:
        return False
    centered = pitch_pts.astype(np.float64) - pitch_pts.mean(axis=0)
    _, s, _ = np.linalg.svd(centered, full_matrices=False)
    if s[1] < 1e-3:
        return False
    return float(s[0] / s[1]) <= max_ratio


def estimate_initial_ptz_for_frame(
    pitch_pts: np.ndarray,
    frame_pts: np.ndarray,
    cam_pos_cm: np.ndarray,
    fw: int,
    fh: int,
    cfg: PTZConfig,
) -> PTZFrameParams:
    """Estima (pan, tilt, focal) inicial a partir de la geometría básica de correspondencias."""
    if len(pitch_pts) == 0:
        return PTZFrameParams(pan_deg=0.0, tilt_deg=20.0, focal_px=float(fw), roll_deg=0.0)

    # Usar el centroide de los puntos de cancha vistos
    cx_m = float(np.median(pitch_pts[:, 0]))
    cy_m = float(np.median(pitch_pts[:, 1]))
    dx = cx_m - float(cam_pos_cm[0])
    dy = cy_m - float(cam_pos_cm[1])
    dz = float(cam_pos_cm[2])

    # Con cámara en Yc > 6800 mirando hacia -Y: sin(pan) ~ dx, cos(pan) ~ -dy
    pan_deg = float(np.rad2deg(np.arctan2(dx, max(-dy, 100.0))))
    horiz = float(np.hypot(dx, dy))
    tilt_deg = float(np.clip(np.rad2deg(np.arctan2(dz, max(horiz, 100.0))), cfg.min_tilt_deg, cfg.max_tilt_deg))

    # Estimar focal aproximada comparando dispersión angular 3D vs dispersión en píxeles
    focal_est = float(fw)
    if len(pitch_pts) >= 3:
        p3d = np.column_stack([pitch_pts[:, 0], pitch_pts[:, 1], np.zeros(len(pitch_pts))]) - cam_pos_cm
        r_mat = build_ptz_rotation(pan_deg, tilt_deg, 0.0)
        p_cam = (r_mat @ p3d.T).T
        ok = p_cam[:, 2] > 100.0
        if np.sum(ok) >= 2:
            nx = p_cam[ok, 0] / p_cam[ok, 2]
            ny = p_cam[ok, 1] / p_cam[ok, 2]
            ang_span = float(np.hypot(np.ptp(nx), np.ptp(ny)))
            px_span = float(np.hypot(np.ptp(frame_pts[ok, 0]), np.ptp(frame_pts[ok, 1])))
            if ang_span > 1e-3:
                focal_est = float(np.clip(px_span / ang_span, cfg.min_focal_px, cfg.max_focal_px))

    return PTZFrameParams(pan_deg=pan_deg, tilt_deg=tilt_deg, focal_px=focal_est, roll_deg=0.0)


def calibrate_global_stadium_ptz(
    frame_indices: Sequence[int],
    pitch_pts_list: Sequence[np.ndarray],
    frame_pts_list: Sequence[np.ndarray],
    confs_list: Sequence[np.ndarray],
    fw: int,
    fh: int,
    cfg: PTZConfig,
) -> PTZCalibrationResult:
    """
    Pasada 1: Selecciona los mejores frames no colineales de cámara principal y estima
    la posición 3D fija del trípode (Xc, Yc, Zc) junto con los PTZ de esos frames.
    """
    scored: List[Tuple[float, int, np.ndarray, np.ndarray, np.ndarray]] = []
    for f_idx, p_pts, f_pts, confs in zip(frame_indices, pitch_pts_list, frame_pts_list, confs_list):
        if len(p_pts) < cfg.calib_min_kpts:
            continue
        good = confs >= cfg.calib_min_kpt_conf
        if int(good.sum()) < cfg.calib_min_kpts:
            continue
        p_g, f_g, c_g = p_pts[good], f_pts[good], confs[good]
        if np.ptp(f_g[:, 0]) < cfg.calib_min_spread_x_px or np.ptp(f_g[:, 1]) < cfg.calib_min_spread_y_px:
            continue
        if not _is_non_collinear(p_g, cfg.calib_collinear_ratio_max):
            continue

        spread_score = float(np.ptp(f_g[:, 0]) * np.ptp(f_g[:, 1])) / float(max(fw * fh, 1))
        score = float(len(p_g)) * float(np.mean(c_g)) * (0.5 + spread_score)
        scored.append((score, f_idx, p_g.astype(np.float64), f_g.astype(np.float64), c_g.astype(np.float64)))

    if len(scored) < cfg.calib_min_frames:
        # Relajar filtro si el clip es corto o tiene pocos puntos
        for f_idx, p_pts, f_pts, confs in zip(frame_indices, pitch_pts_list, frame_pts_list, confs_list):
            if len(p_pts) >= 4 and _is_non_collinear(p_pts, cfg.calib_collinear_ratio_max * 1.5):
                if not any(item[1] == f_idx for item in scored):
                    scored.append((float(len(p_pts)), f_idx, p_pts.astype(np.float64), f_pts.astype(np.float64), confs.astype(np.float64)))

    scored.sort(key=lambda x: x[0], reverse=True)
    selected = scored[: cfg.calib_max_frames]

    if not selected:
        return PTZCalibrationResult(
            cam_pos_cm=np.array(cfg.default_cam_pos_cm, dtype=np.float64),
            frame_params={},
            calib_frame_indices=[],
            calib_rmse_px=float("inf"),
            success=False,
        )

    m_frames = len(selected)
    cam_init = np.array(cfg.default_cam_pos_cm, dtype=np.float64)
    init_ptz = [
        estimate_initial_ptz_for_frame(p_g, f_g, cam_init, fw, fh, cfg)
        for _, _, p_g, f_g, _ in selected
    ]

    # Vector de estado: [Xc, Yc, Zc, pan_0, tilt_0, focal_0, ..., pan_{M-1}, tilt_{M-1}, focal_{M-1}]
    x0 = np.empty(3 + 3 * m_frames, dtype=np.float64)
    x0[:3] = cam_init
    lb = np.empty_like(x0)
    ub = np.empty_like(x0)
    lb[:3] = np.array(cfg.cam_bounds_low_cm, dtype=np.float64)
    ub[:3] = np.array(cfg.cam_bounds_high_cm, dtype=np.float64)

    for k, p0 in enumerate(init_ptz):
        base = 3 + 3 * k
        x0[base : base + 3] = [p0.pan_deg, p0.tilt_deg, p0.focal_px]
        lb[base : base + 3] = [-175.0, cfg.min_tilt_deg, cfg.min_focal_px]
        ub[base : base + 3] = [175.0, cfg.max_tilt_deg, cfg.max_focal_px]

    # Escala característica para equilibrar derivadas de posición (cm), ángulos (deg) y focal (px)
    x_scale = np.ones_like(x0)
    x_scale[:3] = 500.0
    for k in range(m_frames):
        base = 3 + 3 * k
        x_scale[base : base + 3] = [5.0, 2.0, 200.0]

    def _residuals(vec: np.ndarray) -> np.ndarray:
        c_pos = vec[:3]
        res_list: List[np.ndarray] = []
        for k, (_, _, p_g, f_g, c_g) in enumerate(selected):
            base = 3 + 3 * k
            pan, tilt, focal = vec[base], vec[base + 1], vec[base + 2]
            proj, valid = project_pitch_ptz(p_g, c_pos, pan, tilt, focal, fw, fh, roll_deg=0.0)
            w = np.sqrt(np.clip(c_g, 0.2, 1.0))
            diff = np.empty_like(f_g)
            diff[valid] = (proj[valid] - f_g[valid]) * w[valid, None]
            diff[~valid] = 500.0
            res_list.append(diff.ravel())
        return np.concatenate(res_list)

    sol = least_squares(
        _residuals,
        x0,
        bounds=(lb, ub),
        loss=cfg.loss,
        f_scale=cfg.f_scale_px,
        x_scale=x_scale,
        max_nfev=cfg.max_nfev_pass1,
    )

    cam_opt = sol.x[:3]
    calib_map: dict[int, PTZFrameParams] = {}
    sq_errs: List[float] = []
    for k, (_, f_idx, p_g, f_g, _) in enumerate(selected):
        base = 3 + 3 * k
        pan, tilt, focal = float(sol.x[base]), float(sol.x[base + 1]), float(sol.x[base + 2])
        proj, valid = project_pitch_ptz(p_g, cam_opt, pan, tilt, focal, fw, fh, roll_deg=0.0)
        if np.all(valid):
            errs = np.linalg.norm(proj - f_g, axis=1)
            rmse = float(np.sqrt(np.mean(errs ** 2)))
            sq_errs.extend((errs ** 2).tolist())
        else:
            rmse = float("inf")
        calib_map[f_idx] = PTZFrameParams(
            pan_deg=pan,
            tilt_deg=tilt,
            focal_px=focal,
            roll_deg=0.0,
            valid=np.isfinite(rmse) and rmse <= cfg.max_reproj_err_px * 2.0,
            reproj_err_px=rmse,
            source="calib",
        )

    calib_rmse = float(np.sqrt(np.mean(sq_errs))) if sq_errs else float("inf")
    stage1 = PTZCalibrationResult(
        cam_pos_cm=cam_opt,
        frame_params=calib_map,
        calib_frame_indices=[item[1] for item in selected],
        calib_rmse_px=calib_rmse,
        success=bool(sol.success or calib_rmse < cfg.max_reproj_err_px * 2.0),
    )

    # Etapa 2 (recorte de outliers): re-calibrar usando solo frames limpios (rmse <= calib_trim_err_px)
    if calib_rmse > cfg.calib_trim_err_px and len(selected) >= cfg.calib_min_frames + 2:
        clean_sel = [
            item for item in selected
            if item[1] in calib_map and calib_map[item[1]].reproj_err_px <= cfg.calib_trim_err_px
        ]
        if len(clean_sel) >= cfg.calib_min_frames and len(clean_sel) < len(selected):
            m2 = len(clean_sel)
            x0_2 = np.empty(3 + 3 * m2, dtype=np.float64)
            x0_2[:3] = cam_opt
            lb_2 = np.empty_like(x0_2)
            ub_2 = np.empty_like(x0_2)
            lb_2[:3] = lb[:3]
            ub_2[:3] = ub[:3]
            xs_2 = np.ones_like(x0_2)
            xs_2[:3] = 500.0
            for k, (_, f_idx, _, _, _) in enumerate(clean_sel):
                base = 3 + 3 * k
                fp = calib_map[f_idx]
                x0_2[base : base + 3] = [fp.pan_deg, fp.tilt_deg, fp.focal_px]
                lb_2[base : base + 3] = [-175.0, cfg.min_tilt_deg, cfg.min_focal_px]
                ub_2[base : base + 3] = [175.0, cfg.max_tilt_deg, cfg.max_focal_px]
                xs_2[base : base + 3] = [5.0, 2.0, 200.0]

            def _residuals2(vec: np.ndarray) -> np.ndarray:
                c_pos = vec[:3]
                res_list: List[np.ndarray] = []
                for k, (_, _, p_g, f_g, c_g) in enumerate(clean_sel):
                    base = 3 + 3 * k
                    pan, tilt, focal = vec[base], vec[base + 1], vec[base + 2]
                    proj, valid = project_pitch_ptz(p_g, c_pos, pan, tilt, focal, fw, fh, roll_deg=0.0)
                    w = np.sqrt(np.clip(c_g, 0.2, 1.0))
                    diff = np.empty_like(f_g)
                    diff[valid] = (proj[valid] - f_g[valid]) * w[valid, None]
                    diff[~valid] = 500.0
                    res_list.append(diff.ravel())
                return np.concatenate(res_list)

            sol2 = least_squares(
                _residuals2,
                x0_2,
                bounds=(lb_2, ub_2),
                loss=cfg.loss,
                f_scale=cfg.f_scale_px,
                x_scale=xs_2,
                max_nfev=cfg.max_nfev_pass1,
            )
            cam_opt2 = sol2.x[:3]
            calib_map2: dict[int, PTZFrameParams] = {}
            sq_errs2: List[float] = []
            for k, (_, f_idx, p_g, f_g, _) in enumerate(clean_sel):
                base = 3 + 3 * k
                pan, tilt, focal = float(sol2.x[base]), float(sol2.x[base + 1]), float(sol2.x[base + 2])
                proj, valid = project_pitch_ptz(p_g, cam_opt2, pan, tilt, focal, fw, fh, roll_deg=0.0)
                if np.all(valid):
                    errs = np.linalg.norm(proj - f_g, axis=1)
                    rmse = float(np.sqrt(np.mean(errs ** 2)))
                    sq_errs2.extend((errs ** 2).tolist())
                else:
                    rmse = float("inf")
                calib_map2[f_idx] = PTZFrameParams(
                    pan_deg=pan, tilt_deg=tilt, focal_px=focal, roll_deg=0.0,
                    valid=np.isfinite(rmse) and rmse <= cfg.max_reproj_err_px * 2.0,
                    reproj_err_px=rmse, source="calib",
                )
            rmse2 = float(np.sqrt(np.mean(sq_errs2))) if sq_errs2 else float("inf")
            if rmse2 < calib_rmse:
                return PTZCalibrationResult(
                    cam_pos_cm=cam_opt2,
                    frame_params=calib_map2,
                    calib_frame_indices=[item[1] for item in clean_sel],
                    calib_rmse_px=rmse2,
                    success=True,
                )

    return stage1


def optimize_frame_ptz(
    cam_pos_cm: np.ndarray,
    pitch_pts: np.ndarray,
    frame_pts: np.ndarray,
    confs: np.ndarray,
    fw: int,
    fh: int,
    cfg: PTZConfig,
    prev_params: Optional[PTZFrameParams] = None,
    dist_map: Optional[np.ndarray] = None,
    line_samples_cm: Optional[np.ndarray] = None,
    line_cfg: Optional[LineRefinementConfig] = None,
) -> PTZFrameParams:
    """
    Pasada 2: Congela (Xc, Yc, Zc) y optimiza únicamente (pan, tilt, focal, [roll])
    para un frame con warm-start y refinamiento opcional por líneas blancas.
    """
    if len(pitch_pts) < 2 and (dist_map is None or prev_params is None):
        return PTZFrameParams(0.0, 20.0, float(fw), 0.0, valid=False, reproj_err_px=float("inf"), source="invalid")

    if prev_params is not None and prev_params.valid:
        init = prev_params
    else:
        init = estimate_initial_ptz_for_frame(pitch_pts, frame_pts, cam_pos_cm, fw, fh, cfg)

    use_lines = (
        dist_map is not None
        and line_samples_cm is not None
        and len(line_samples_cm) > 0
        and line_cfg is not None
        and line_cfg.enabled
        and line_cfg.weight > 0.0
        and len(pitch_pts) <= line_cfg.only_when_kpts_lte
    )

    if cfg.allow_roll:
        x0 = np.array([init.pan_deg, init.tilt_deg, init.focal_px, init.roll_deg], dtype=np.float64)
        lb = np.array([-175.0, cfg.min_tilt_deg, cfg.min_focal_px, -cfg.max_roll_deg], dtype=np.float64)
        ub = np.array([175.0, cfg.max_tilt_deg, cfg.max_focal_px, cfg.max_roll_deg], dtype=np.float64)
        x_scale = np.array([3.0, 1.5, 150.0, 0.5], dtype=np.float64)
    else:
        x0 = np.array([init.pan_deg, init.tilt_deg, init.focal_px], dtype=np.float64)
        lb = np.array([-175.0, cfg.min_tilt_deg, cfg.min_focal_px], dtype=np.float64)
        ub = np.array([175.0, cfg.max_tilt_deg, cfg.max_focal_px], dtype=np.float64)
        x_scale = np.array([3.0, 1.5, 150.0], dtype=np.float64)

    x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)
    p_f64 = pitch_pts.astype(np.float64)
    f_f64 = frame_pts.astype(np.float64)
    w_kpt = np.sqrt(np.clip(confs.astype(np.float64), 0.2, 1.0))

    # Gating espacial previo contra warm-start: descarta alucinaciones masivas de YOLO (ej. 300-500px)
    # antes de que entren al optimizador y distorsionen pan/focal.
    if prev_params is not None and prev_params.valid and len(p_f64) >= 3 and cfg.gating_radius_px > 0.0:
        pred_xy, pred_ok = project_pitch_ptz(
            p_f64,
            cam_pos_cm,
            prev_params.pan_deg,
            prev_params.tilt_deg,
            prev_params.focal_px,
            fw,
            fh,
            prev_params.roll_deg if cfg.allow_roll else 0.0,
        )
        gate_ok = np.zeros(len(p_f64), dtype=bool)
        if np.any(pred_ok):
            dists = np.linalg.norm(pred_xy[pred_ok] - f_f64[pred_ok], axis=1)
            idx_ok = np.flatnonzero(pred_ok)
            gate_ok[idx_ok[dists <= cfg.gating_radius_px]] = True
        if int(gate_ok.sum()) >= 3:
            p_f64 = p_f64[gate_ok]
            f_f64 = f_f64[gate_ok]
            w_kpt = w_kpt[gate_ok]

    line_w = float(line_cfg.weight) if (use_lines and line_cfg is not None) else 0.0
    max_line_d = float(line_cfg.max_dist_px) if (use_lines and line_cfg is not None) else 35.0
    dm_sx = float(dist_map.shape[1]) / float(max(fw, 1)) if dist_map is not None else 1.0
    dm_sy = float(dist_map.shape[0]) / float(max(fh, 1)) if dist_map is not None else 1.0
    dm_inv_scale = 1.0 / max(0.5 * (dm_sx + dm_sy), 1e-6)

    def _residuals(vec: np.ndarray) -> np.ndarray:
        pan, tilt, focal = vec[0], vec[1], vec[2]
        roll = vec[3] if cfg.allow_roll else 0.0
        parts: List[np.ndarray] = []

        if len(p_f64) > 0:
            proj, valid = project_pitch_ptz(p_f64, cam_pos_cm, pan, tilt, focal, fw, fh, roll)
            diff = np.empty_like(f_f64)
            diff[valid] = (proj[valid] - f_f64[valid]) * w_kpt[valid, None]
            diff[~valid] = 500.0
            parts.append(diff.ravel())

        if use_lines and dist_map is not None and line_samples_cm is not None:
            l_proj, l_valid = project_pitch_ptz(line_samples_cm, cam_pos_cm, pan, tilt, focal, fw, fh, roll)
            l_res = np.zeros(len(line_samples_cm), dtype=np.float64)
            n_vis = 0
            if np.any(l_valid):
                pts_dm = l_proj[l_valid].copy()
                if dm_sx != 1.0 or dm_sy != 1.0:
                    pts_dm[:, 0] *= dm_sx
                    pts_dm[:, 1] *= dm_sy
                vals, in_b = sample_distance_map_bilinear(dist_map, pts_dm)
                n_vis = int(np.sum(in_b))
                if n_vis > 0:
                    idx_v = np.flatnonzero(l_valid)
                    in_idx = idx_v[in_b]
                    l_res[in_idx] = np.minimum(vals[in_b] * dm_inv_scale, max_line_d)
            # Normalizar por sqrt(n_vis) para que las líneas nunca dominen sobre los keypoints YOLO
            norm_w = line_w / np.sqrt(float(max(n_vis, 1))) * np.sqrt(float(max(len(p_f64), 2)))
            parts.append(l_res * norm_w)

        # Regularización temporal suave sobre focal y tilt para evitar respiración ("se ancha y desancha")
        if prev_params is not None and prev_params.valid:
            reg_terms = []
            if cfg.focal_reg_weight > 0.0:
                reg_terms.append((focal - prev_params.focal_px) * cfg.focal_reg_weight)
            if cfg.tilt_reg_weight > 0.0:
                reg_terms.append((tilt - prev_params.tilt_deg) * cfg.tilt_reg_weight)
            if reg_terms:
                parts.append(np.array(reg_terms, dtype=np.float64))

        return np.concatenate(parts)

    sol = least_squares(
        _residuals,
        x0,
        bounds=(lb, ub),
        loss=cfg.loss,
        f_scale=cfg.f_scale_px,
        x_scale=x_scale,
        max_nfev=cfg.max_nfev_pass2,
    )

    pan_o, tilt_o, focal_o = float(sol.x[0]), float(sol.x[1]), float(sol.x[2])
    roll_o = float(sol.x[3]) if cfg.allow_roll else 0.0

    # Recorte iterativo de keypoints outliers en el frame (si hay >= 5 keypoints)
    if len(p_f64) >= 5:
        proj_chk, ok_chk = project_pitch_ptz(p_f64, cam_pos_cm, pan_o, tilt_o, focal_o, fw, fh, roll_o)
        if np.any(ok_chk):
            errs_chk = np.full(len(p_f64), np.inf, dtype=np.float64)
            errs_chk[ok_chk] = np.linalg.norm(proj_chk[ok_chk] - f_f64[ok_chk], axis=1)
            inl_mask = errs_chk <= cfg.outlier_kpt_thresh_px
            if 4 <= int(inl_mask.sum()) < len(p_f64):
                p_f64 = p_f64[inl_mask]
                f_f64 = f_f64[inl_mask]
                w_kpt = w_kpt[inl_mask]
                sol2 = least_squares(
                    _residuals,
                    sol.x,
                    bounds=(lb, ub),
                    loss=cfg.loss,
                    f_scale=cfg.f_scale_px,
                    x_scale=x_scale,
                    max_nfev=max(25, cfg.max_nfev_pass2 // 2),
                )
                pan_o, tilt_o, focal_o = float(sol2.x[0]), float(sol2.x[1]), float(sol2.x[2])
                roll_o = float(sol2.x[3]) if cfg.allow_roll else 0.0

    # Verificar salto brusco de zoom respecto al warm-start
    if prev_params is not None and prev_params.valid and prev_params.focal_px > 1.0:
        zoom_ratio = abs(focal_o - prev_params.focal_px) / prev_params.focal_px
        if zoom_ratio > cfg.zoom_jump_ratio_thresh and len(p_f64) < 5:
            # Reintentar manteniendo focal cercano al frame anterior
            focal_o = prev_params.focal_px

    reproj_err = 0.0
    valid_flag = True
    if len(p_f64) > 0:
        proj_o, ok_o = project_pitch_ptz(p_f64, cam_pos_cm, pan_o, tilt_o, focal_o, fw, fh, roll_o)
        if int(np.sum(ok_o)) < min(2, len(p_f64)):
            valid_flag = False
            reproj_err = float("inf")
        else:
            errs = np.linalg.norm(proj_o[ok_o] - f_f64[ok_o], axis=1)
            reproj_err = float(np.median(errs))
            if reproj_err > cfg.max_reproj_err_px:
                valid_flag = False

    return PTZFrameParams(
        pan_deg=pan_o,
        tilt_deg=tilt_o,
        focal_px=focal_o,
        roll_deg=roll_o,
        valid=valid_flag,
        reproj_err_px=reproj_err,
        source="opt" if valid_flag else "invalid",
    )
