"""Estabilización temporal para PTZ: flujo óptico LK de respaldo y suavizado bidireccional 1D."""

from typing import List, Optional, Sequence, Tuple
import cv2
import numpy as np
from scipy.signal import medfilt, savgol_filter

from homography.config import LineRefinementConfig, PTZConfig, ShotCutConfig, TemporalConfig
from homography.line_refinement import build_grass_and_player_mask
from homography.ptz_model import PTZFrameParams, ptz_to_homography
from homography.shot_cut import ShotSegment


def estimate_lk_ptz_delta(
    prev_gray_lk: np.ndarray,
    curr_gray_lk: np.ndarray,
    grass_mask_lk: np.ndarray,
    prev_params: PTZFrameParams,
    lk_sx: float,
    lk_sy: float,
    cfg: TemporalConfig,
) -> Tuple[Optional[PTZFrameParams], int]:
    """
    Estima el desplazamiento relativo (delta_pan, delta_tilt) entre t-1 y t usando
    Lucas-Kanade restringido al césped sin jugadores.
    """
    if prev_gray_lk.shape != curr_gray_lk.shape:
        return None, 0

    min_dist = max(8, int(round(24 * lk_sx)))
    p0 = cv2.goodFeaturesToTrack(
        prev_gray_lk,
        maxCorners=120,
        qualityLevel=0.01,
        minDistance=min_dist,
        mask=grass_mask_lk,
    )
    if p0 is None or len(p0) < 8:
        return None, 0

    p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray_lk, curr_gray_lk, p0, None, winSize=(15, 15), maxLevel=3)
    p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(curr_gray_lk, prev_gray_lk, p1, None, winSize=(15, 15), maxLevel=3)
    fb_err = np.linalg.norm((p0 - p0_back).reshape(-1, 2), axis=1)
    fb_thresh = max(0.8, 1.5 * lk_sx)
    ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < fb_thresh)
    if int(ok.sum()) < cfg.lk_min_inliers:
        return None, int(ok.sum())

    pts0 = p0[ok].reshape(-1, 2)
    pts1 = p1[ok].reshape(-1, 2)
    flow = pts1 - pts0

    # Filtrado robusto de outliers en el flujo mediante MAD
    med_flow = np.median(flow, axis=0)
    resid = np.linalg.norm(flow - med_flow, axis=1)
    inliers = resid <= max(2.0, 3.5 * lk_sx)
    n_inl = int(inliers.sum())
    if n_inl < cfg.lk_min_inliers:
        return None, n_inl

    dx_full = float(np.median(flow[inliers, 0])) / max(lk_sx, 1e-6)
    dy_full = float(np.median(flow[inliers, 1])) / max(lk_sy, 1e-6)
    if np.hypot(dx_full, dy_full) > cfg.lk_jump_thresh_px:
        return None, n_inl

    # Si el fondo se mueve +dx en imagen, la cámara rotó hacia -dx (pan -= atan(dx/f))
    f = max(prev_params.focal_px, 200.0)
    d_pan = -float(np.rad2deg(np.arctan2(dx_full, f)))
    d_tilt = -float(np.rad2deg(np.arctan2(dy_full, f)))

    return (
        PTZFrameParams(
            pan_deg=prev_params.pan_deg + d_pan,
            tilt_deg=prev_params.tilt_deg + d_tilt,
            focal_px=prev_params.focal_px,
            roll_deg=prev_params.roll_deg,
            valid=True,
            reproj_err_px=prev_params.reproj_err_px,
            source="lk_fallback",
        ),
        n_inl,
    )


def _savgol_smooth_1d(values: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    n = len(values)
    if n <= 3:
        return values.copy()
    win = min(window, n if n % 2 == 1 else n - 1)
    if win < 3:
        return values.copy()
    poly = min(polyorder, win - 1)
    return savgol_filter(values, window_length=win, polyorder=poly, mode="interp")


def _kalman_rts_smooth_1d(values: np.ndarray, q_proc: float, r_meas: float) -> np.ndarray:
    """Suavizador Kalman RTS (estado [x, v] con velocidad constante) sobre una serie 1D."""
    n = len(values)
    if n <= 2:
        return values.copy()

    f_mat = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    h_vec = np.array([[1.0, 0.0]], dtype=np.float64)
    q_mat = np.array([[0.25 * q_proc, 0.5 * q_proc], [0.5 * q_proc, q_proc]], dtype=np.float64)
    r_mat = np.array([[r_meas]], dtype=np.float64)

    x_filt = np.zeros((n, 2), dtype=np.float64)
    p_filt = np.zeros((n, 2, 2), dtype=np.float64)
    x_pred = np.zeros((n, 2), dtype=np.float64)
    p_pred = np.zeros((n, 2, 2), dtype=np.float64)

    x_filt[0] = [values[0], 0.0]
    p_filt[0] = np.diag([r_meas, 1.0])

    for k in range(1, n):
        xp = f_mat @ x_filt[k - 1]
        pp = f_mat @ p_filt[k - 1] @ f_mat.T + q_mat
        x_pred[k] = xp
        p_pred[k] = pp

        y = values[k] - (h_vec @ xp)[0]
        s = (h_vec @ pp @ h_vec.T + r_mat)[0, 0]
        k_gain = (pp @ h_vec.T)[:, 0] / max(s, 1e-9)
        x_filt[k] = xp + k_gain * y
        p_filt[k] = (np.eye(2) - np.outer(k_gain, h_vec[0])) @ pp

    x_smooth = np.copy(x_filt)
    for k in range(n - 2, -1, -1):
        c_gain = p_filt[k] @ f_mat.T @ np.linalg.inv(p_pred[k + 1] + 1e-9 * np.eye(2))
        x_smooth[k] = x_filt[k] + c_gain @ (x_smooth[k + 1] - x_pred[k + 1])

    return x_smooth[:, 0]


def smooth_ptz_segments(
    raw_params: Sequence[Optional[PTZFrameParams]],
    segments: Sequence[ShotSegment],
    cam_pos_cm: np.ndarray,
    fw: int,
    fh: int,
    ptz_cfg: PTZConfig,
    tmp_cfg: TemporalConfig,
) -> Tuple[List[Optional[PTZFrameParams]], List[Optional[np.ndarray]]]:
    """
    Aplica interpolación de huecos cortos + suavizado bidireccional 1D (Savitzky-Golay o
    Kalman RTS) dentro de cada toma continua de cámara principal. Nunca cruza un corte.
    """
    n = len(raw_params)
    smoothed_params: List[Optional[PTZFrameParams]] = [None] * n
    h_matrices: List[Optional[np.ndarray]] = [None] * n

    for seg in segments:
        if not seg.is_main_camera:
            continue

        s, e = seg.start_idx, seg.end_idx
        valid_rel = [
            i - s
            for i in range(s, e)
            if raw_params[i] is not None and raw_params[i].valid
        ]
        if not valid_rel:
            continue

        seg_len = e - s
        # Dividir en sub-segmentos si existe un hueco de frames inválidos > max_interp_gap_frames
        sub_runs: List[List[int]] = [[valid_rel[0]]]
        for vr in valid_rel[1:]:
            if vr - sub_runs[-1][-1] > tmp_cfg.max_interp_gap_frames:
                sub_runs.append([vr])
            else:
                sub_runs[-1].append(vr)

        for run_valid in sub_runs:
            r_start, r_end = run_valid[0], run_valid[-1] + 1
            run_len = r_end - r_start
            rel_idx = np.arange(r_start, r_end, dtype=np.float64)
            v_arr = np.array(run_valid, dtype=np.float64)

            pans = np.interp(rel_idx, v_arr, [raw_params[s + i].pan_deg for i in run_valid])  # type: ignore[union-attr]
            tilts = np.interp(rel_idx, v_arr, [raw_params[s + i].tilt_deg for i in run_valid])  # type: ignore[union-attr]
            focals = np.interp(rel_idx, v_arr, [raw_params[s + i].focal_px for i in run_valid])  # type: ignore[union-attr]
            rolls = np.interp(rel_idx, v_arr, [raw_params[s + i].roll_deg for i in run_valid])  # type: ignore[union-attr]

            # Filtro de mediana previo en focal para eliminar picos bruscos antes de suavizar
            if run_len >= 5 and tmp_cfg.focal_median_window >= 3:
                mw = min(tmp_cfg.focal_median_window, run_len if run_len % 2 == 1 else run_len - 1)
                if mw >= 3:
                    focals = medfilt(focals, kernel_size=mw)

            if tmp_cfg.smoother == "rts":
                pans_s = _kalman_rts_smooth_1d(pans, tmp_cfg.rts_process_noise_angle, tmp_cfg.rts_meas_noise_angle)
                tilts_s = _kalman_rts_smooth_1d(tilts, tmp_cfg.rts_process_noise_angle, tmp_cfg.rts_meas_noise_angle)
                focals_s = _kalman_rts_smooth_1d(focals, tmp_cfg.rts_process_noise_focal, tmp_cfg.rts_meas_noise_focal)
                rolls_s = _kalman_rts_smooth_1d(rolls, tmp_cfg.rts_process_noise_angle * 0.25, tmp_cfg.rts_meas_noise_angle)
            else:
                pans_s = _savgol_smooth_1d(pans, tmp_cfg.savgol_window, tmp_cfg.savgol_polyorder)
                tilts_s = _savgol_smooth_1d(tilts, tmp_cfg.savgol_window, tmp_cfg.savgol_polyorder)
                focals_s = _savgol_smooth_1d(focals, tmp_cfg.focal_savgol_window, tmp_cfg.savgol_polyorder)
                rolls_s = _savgol_smooth_1d(rolls, tmp_cfg.savgol_window, tmp_cfg.savgol_polyorder)

            tilts_s = np.clip(tilts_s, ptz_cfg.min_tilt_deg, ptz_cfg.max_tilt_deg)
            focals_s = np.clip(focals_s, ptz_cfg.min_focal_px, ptz_cfg.max_focal_px)
            if ptz_cfg.allow_roll:
                rolls_s = np.clip(rolls_s, -ptz_cfg.max_roll_deg, ptz_cfg.max_roll_deg)
            else:
                rolls_s[:] = 0.0

            for offset_in_run in range(run_len):
                idx = s + r_start + offset_in_run
                orig = raw_params[idx]
                src = orig.source if (orig is not None and orig.valid) else "interp"
                err = orig.reproj_err_px if (orig is not None and orig.valid) else 0.0
                p_obj = PTZFrameParams(
                    pan_deg=float(pans_s[offset_in_run]),
                    tilt_deg=float(tilts_s[offset_in_run]),
                    focal_px=float(focals_s[offset_in_run]),
                    roll_deg=float(rolls_s[offset_in_run]),
                    valid=True,
                    reproj_err_px=err,
                    source=src,
                )
                smoothed_params[idx] = p_obj
                h_matrices[idx] = ptz_to_homography(
                    cam_pos_cm=cam_pos_cm,
                    pan_deg=p_obj.pan_deg,
                    tilt_deg=p_obj.tilt_deg,
                    focal_px=p_obj.focal_px,
                    fw=fw,
                    fh=fh,
                    roll_deg=p_obj.roll_deg,
                )

    return smoothed_params, h_matrices


class MaskedLKTracker:
    """Helper de flujo óptico Lucas-Kanade sobre césped sin jugadores para el bucle por frame."""

    def __init__(self, fw: int, fh: int, tmp_cfg: TemporalConfig, shot_cfg: ShotCutConfig, line_cfg: LineRefinementConfig) -> None:
        self.fw = fw
        self.fh = fh
        self.tmp_cfg = tmp_cfg
        self.shot_cfg = shot_cfg
        self.line_cfg = line_cfg
        self.lk_w = min(fw, tmp_cfg.lk_max_width) if fw > tmp_cfg.lk_max_width else fw
        self.lk_sx = self.lk_w / float(max(fw, 1))
        self.lk_h = max(32, int(round(fh * self.lk_sx)))
        self.lk_sy = self.lk_h / float(max(fh, 1))
        self.prev_gray_lk: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.prev_gray_lk = None

    def step(
        self,
        frame_bgr: np.ndarray,
        prev_params: Optional[PTZFrameParams],
        player_bboxes_xyxy: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    ) -> Tuple[Optional[PTZFrameParams], int]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray_lk = cv2.resize(gray, (self.lk_w, self.lk_h), interpolation=cv2.INTER_AREA)

        if self.prev_gray_lk is None or prev_params is None or not prev_params.valid:
            self.prev_gray_lk = gray_lk
            return None, 0

        small_bgr = cv2.resize(frame_bgr, (self.lk_w, self.lk_h), interpolation=cv2.INTER_AREA)
        scaled_boxes = None
        if player_bboxes_xyxy:
            scaled_boxes = [
                (x1 * self.lk_sx, y1 * self.lk_sy, x2 * self.lk_sx, y2 * self.lk_sy)
                for x1, y1, x2, y2 in player_bboxes_xyxy
            ]
        grass_mask_lk = build_grass_and_player_mask(
            small_bgr,
            player_bboxes_xyxy=scaled_boxes,
            shot_cfg=self.shot_cfg,
            line_cfg=self.line_cfg,
        )
        pred, n_inl = estimate_lk_ptz_delta(
            self.prev_gray_lk,
            gray_lk,
            grass_mask_lk,
            prev_params,
            self.lk_sx,
            self.lk_sy,
            self.tmp_cfg,
        )
        self.prev_gray_lk = gray_lk
        return pred, n_inl
