"""Estabilización temporal con flujo óptico inter-frame + EMA geométrico sobre 4 anclas."""

from dataclasses import dataclass
from typing import Any, Optional, Tuple
import cv2
import numpy as np

from homography.geometry import (
    compute_distances_m,
    compute_homography,
    project_h,
    project_points,
    reproject_real_to_px,
)
from homography.pitch_config import CONFIG


class OpticalFlowEMAStabilizer:
    """Seguimiento inter-frame por flujo óptico (Lucas-Kanade) + EMA sobre 4 anclas del viewport."""

    def __init__(self, fw: int, fh: int, max_ema_alpha: float = 0.45, lk_max_width: int = 640) -> None:
        self.fw = fw
        self.fh = fh
        self.max_ema_alpha = max_ema_alpha
        self.prev_gray: Optional[np.ndarray] = None
        self.h_ema: Optional[np.ndarray] = None
        self.frames_since_yolo: int = 0
        self.consecutive_yolo_misses: int = 0
        self.last_lk_inliers: int = 0
        self.src_anchors = np.array([
            [0.25 * fw, 0.45 * fh],
            [0.75 * fw, 0.45 * fh],
            [0.75 * fw, 0.85 * fh],
            [0.25 * fw, 0.85 * fh],
        ], dtype=np.float32)
        self.lk_w = min(fw, lk_max_width) if fw > lk_max_width else fw
        self.lk_sx = self.lk_w / float(max(fw, 1))
        self.lk_h = max(32, int(round(fh * self.lk_sx)))
        self.lk_sy = self.lk_h / float(max(fh, 1))
        self.min_lk_inliers = max(8, int(round(12 * self.lk_sx)))
        self._s_full_to_lk = np.diag([self.lk_sx, self.lk_sy, 1.0]).astype(np.float64)
        self._s_lk_to_full = np.diag([1.0 / self.lk_sx, 1.0 / self.lk_sy, 1.0]).astype(np.float64)

    def track_step(self, gray: np.ndarray) -> Optional[np.ndarray]:
        """Propaga H_ema un frame usando flujo óptico sobre la máscara de cancha (escala reducida)."""
        gray_lk = (
            cv2.resize(gray, (self.lk_w, self.lk_h), interpolation=cv2.INTER_AREA)
            if (self.lk_w != self.fw or self.lk_h != self.fh)
            else gray
        )
        if self.prev_gray is None or self.h_ema is None:
            self.prev_gray = gray_lk
            return self.h_ema

        mask = np.zeros((self.lk_h, self.lk_w), dtype=np.uint8)
        corners = np.array([
            [0.0, 0.0],
            [float(CONFIG.length), 0.0],
            [float(CONFIG.length), float(CONFIG.width)],
            [0.0, float(CONFIG.width)],
        ], dtype=np.float64)
        h_lk = self._s_full_to_lk @ self.h_ema
        c_xy, c_ok = project_h(corners, h_lk)
        if np.all(c_ok):
            cv2.fillConvexPoly(mask, np.round(c_xy).astype(np.int32), 255)
        else:
            mask[:, int(0.15 * self.lk_h):] = 255

        self.last_lk_inliers = 0
        min_dist = max(8, int(round(25 * self.lk_sx)))
        p0 = cv2.goodFeaturesToTrack(
            self.prev_gray, maxCorners=120, qualityLevel=0.01, minDistance=min_dist, mask=mask
        )
        if p0 is not None and len(p0) >= 8:
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray_lk, p0, None, winSize=(15, 15), maxLevel=3
            )
            p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(
                gray_lk, self.prev_gray, p1, None, winSize=(15, 15), maxLevel=3
            )
            fb_err = np.linalg.norm((p0 - p0_back).reshape(-1, 2), axis=1)
            fb_thresh = max(0.8, 1.5 * self.lk_sx)
            ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < fb_thresh)
            if ok.sum() >= 6:
                delta_h_lk, inl = cv2.findHomography(
                    p0[ok].reshape(-1, 2), p1[ok].reshape(-1, 2), cv2.RANSAC, max(1.5, 2.5 * self.lk_sx)
                )
                if delta_h_lk is not None and inl is not None and inl.sum() >= 6:
                    delta_h = self._s_lk_to_full @ delta_h_lk @ self._s_full_to_lk
                    disp = np.linalg.norm(
                        cv2.perspectiveTransform(self.src_anchors.reshape(-1, 1, 2), delta_h).reshape(-1, 2)
                        - self.src_anchors,
                        axis=1,
                    ).max()
                    if disp < 45.0 and abs(delta_h[2, 0]) < 1e-4 and abs(delta_h[2, 1]) < 1e-4:
                        self.h_ema = delta_h @ self.h_ema
                        self.h_ema /= self.h_ema[2, 2]
                        self.last_lk_inliers = int(inl.sum())

        self.prev_gray = gray_lk
        self.frames_since_yolo += 1
        return self.h_ema

    def update_ema(
        self,
        h_meas: np.ndarray,
        n_inliers: int,
        n_primary: int,
        used_frame_pts: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, bool]:
        """Actualiza H_ema mezclando las 4 anclas internas con alpha adaptativo y soporte espacial."""
        self.frames_since_yolo = 0
        self.consecutive_yolo_misses = 0
        if self.h_ema is None:
            self.h_ema = h_meas / h_meas[2, 2]
            return self.h_ema, True

        try:
            h_corr = h_meas @ np.linalg.inv(self.h_ema)
        except np.linalg.LinAlgError:
            self.h_ema = h_meas / h_meas[2, 2]
            return self.h_ema, True

        dst_anchors = cv2.perspectiveTransform(self.src_anchors.reshape(-1, 1, 2), h_corr).reshape(-1, 2)
        shift = float(np.median(np.linalg.norm(dst_anchors - self.src_anchors, axis=1)))

        is_reset = (shift > 140.0) or (self.last_lk_inliers < self.min_lk_inliers)
        if is_reset:
            alphas = np.ones((4, 1), dtype=np.float32)
        else:
            alpha_base = 0.20 if n_inliers <= 4 else (0.32 if n_primary <= 4 else 0.40)
            alpha = float(np.clip(alpha_base * (0.7 + 0.03 * shift), 0.18, self.max_ema_alpha))
            if used_frame_pts is not None and len(used_frame_pts) > 0:
                min_x = float(used_frame_pts[:, 0].min())
                max_x = float(used_frame_pts[:, 0].max())
                per_anchor = []
                for ax, _ in self.src_anchors:
                    dist_out = max(0.0, min_x - float(ax), float(ax) - max_x)
                    if dist_out <= 0.10 * self.fw:
                        per_anchor.append(alpha)
                    else:
                        support = max(0.08, 1.0 - (dist_out - 0.10 * self.fw) / (0.18 * self.fw))
                        per_anchor.append(alpha * support)
                alphas = np.asarray(per_anchor, dtype=np.float32)[:, None]
            else:
                alphas = np.full((4, 1), alpha, dtype=np.float32)

        blended = ((1.0 - alphas) * self.src_anchors + alphas * dst_anchors).astype(np.float32)
        h_step = cv2.getPerspectiveTransform(self.src_anchors, blended)
        self.h_ema = h_step @ self.h_ema
        self.h_ema /= self.h_ema[2, 2]
        return self.h_ema, is_reset


# ---------------------------------------------------------------------
# Compatibilidad con combined/pipeline.py (--task all)
# ---------------------------------------------------------------------
@dataclass
class _KptTrackState:
    x_px: float
    y_px: float
    vx_px: float
    vy_px: float
    last_frame: int
    consecutive_hits: int
    last_conf: float


def _bidirectional_ema_1d(values: np.ndarray, alpha: float) -> np.ndarray:
    n = len(values)
    if n <= 1:
        return values.copy()
    fwd = np.empty_like(values, dtype=np.float64)
    fwd[0] = values[0]
    for i in range(1, n):
        fwd[i] = alpha * values[i] + (1.0 - alpha) * fwd[i - 1]
    bwd = np.empty_like(values, dtype=np.float64)
    bwd[-1] = fwd[-1]
    for i in range(n - 2, -1, -1):
        bwd[i] = alpha * fwd[i] + (1.0 - alpha) * bwd[i + 1]
    return bwd


def _bidirectional_ema_matrices(matrices: list[np.ndarray | None], alpha: float) -> list[np.ndarray | None]:
    n = len(matrices)
    if n == 0:
        return []
    out: list[np.ndarray | None] = [None] * n
    i = 0
    while i < n:
        if matrices[i] is None:
            i += 1
            continue
        j = i
        while j < n and matrices[j] is not None:
            j += 1
        seg = [m / (m[2, 2] if abs(m[2, 2]) > 1e-8 else 1.0) for m in matrices[i:j]]
        m_len = len(seg)
        if m_len == 1:
            out[i] = seg[0].astype(np.float32)
        else:
            fwd: list[np.ndarray] = [seg[0]]
            for k in range(1, m_len):
                blended = alpha * seg[k] + (1.0 - alpha) * fwd[-1]
                blended /= blended[2, 2] if abs(blended[2, 2]) > 1e-8 else 1.0
                fwd.append(blended)
            bwd: list[np.ndarray] = [fwd[-1]] * m_len
            for k in range(m_len - 2, -1, -1):
                blended = alpha * fwd[k] + (1.0 - alpha) * bwd[k + 1]
                blended /= blended[2, 2] if abs(blended[2, 2]) > 1e-8 else 1.0
                bwd[k] = blended
            for k in range(m_len):
                out[i + k] = bwd[k].astype(np.float32)
        i = j
    return out


class HomographyStabilizer:
    """Estabilizador usado por combined/pipeline.py (--task all)."""

    def __init__(
        self,
        max_jump_px: float = 45.0,
        max_geom_err_m: float = 2.5,
        ema_alpha_min: float = 0.25,
        ema_alpha_max: float = 0.70,
        speed_ref_px: float = 15.0,
        max_hold_frames: int = 2,
        h_ema_alpha: float = 0.45,
        kpt_ema_alpha: float = 0.45,
        max_h_center_jump_m: float = 15.0,
        scene_cut_diff_thresh: float = 22.0,
        frame_stride: int = 1,
    ) -> None:
        self.max_jump_px = max_jump_px
        self.max_geom_err_m = max_geom_err_m
        self.ema_alpha_min = ema_alpha_min
        self.ema_alpha_max = ema_alpha_max
        self.speed_ref_px = speed_ref_px
        self.max_hold_frames = max_hold_frames
        self.h_ema_alpha = h_ema_alpha
        self.kpt_ema_alpha = kpt_ema_alpha
        self.max_h_center_jump_m = max_h_center_jump_m
        self.scene_cut_diff_thresh = scene_cut_diff_thresh
        self.frame_stride = max(1, frame_stride)
        self._tracks: dict[int, _KptTrackState] = {}
        self._prev_gray_small: np.ndarray | None = None
        self._smooth_h: np.ndarray | None = None
        self._last_h_frame: int | None = None

    def reset(self) -> None:
        self._tracks.clear()
        self._smooth_h = None
        self._last_h_frame = None

    def detect_scene_cut(self, frame: np.ndarray) -> bool:
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        is_cut = False
        if self._prev_gray_small is not None:
            mad = float(np.mean(cv2.absdiff(gray, self._prev_gray_small)))
            if mad > self.scene_cut_diff_thresh:
                is_cut = True
                self.reset()
        self._prev_gray_small = gray
        return is_cut

    def update_keypoints(
        self,
        frame_idx: int,
        raw_records: list[dict[str, Any]],
        specs_by_idx: dict[int, Any],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if not raw_records:
            return [], []
        for rec in raw_records:
            rec["raw_x_px"] = float(rec["det_x_px"])
            rec["raw_y_px"] = float(rec["det_y_px"])
            rec["is_outlier"] = False
            rec["source"] = "detected"

        inlier_flags: list[bool] = [True] * len(raw_records)
        if len(raw_records) >= 4:
            src_all = np.array([[r["raw_x_px"], r["raw_y_px"]] for r in raw_records], dtype=np.float32)
            dst_all = np.array([[r["real_x_m"], r["real_y_m"]] for r in raw_records], dtype=np.float32)
            h_frame, inlier_mask = compute_homography(
                src_all, dst_all, ransac_thresh_m=self.max_geom_err_m, refine_inliers=True
            )
            if h_frame is not None and inlier_mask is not None and int(inlier_mask.sum()) >= 4:
                inlier_flags = [bool(v) for v in inlier_mask]

        active_records: list[dict[str, Any]] = []
        outlier_records: list[dict[str, Any]] = []
        for rec, is_geom_ok in zip(raw_records, inlier_flags):
            kpt_id = int(rec["keypoint_idx"])
            raw_x = rec["raw_x_px"]
            raw_y = rec["raw_y_px"]
            conf = float(rec["confidence"])
            if not is_geom_ok:
                rec["is_outlier"] = True
                rec["source"] = "rejected_geom"
                outlier_records.append(rec)
                continue

            prev = self._tracks.get(kpt_id)
            if prev is not None:
                dt = max(1, frame_idx - prev.last_frame)
                if dt <= max(6, 3 * self.frame_stride):
                    step_dt = dt / self.frame_stride
                    pred_x = prev.x_px + prev.vx_px * min(dt, 2 * self.frame_stride)
                    pred_y = prev.y_px + prev.vy_px * min(dt, 2 * self.frame_stride)
                    jump = float(np.hypot(raw_x - pred_x, raw_y - pred_y))
                    allowed_jump = self.max_jump_px * (1.0 + 0.5 * max(0.0, step_dt - 1.0))
                    if jump > allowed_jump and len(raw_records) > 4:
                        rec["is_outlier"] = True
                        rec["source"] = "rejected_jump"
                        outlier_records.append(rec)
                        continue
                    speed = float(np.hypot(raw_x - prev.x_px, raw_y - prev.y_px)) / dt
                    ratio = min(1.0, speed / max(1e-3, self.speed_ref_px))
                    alpha = self.ema_alpha_min + ratio * (self.ema_alpha_max - self.ema_alpha_min)
                    smooth_x = alpha * raw_x + (1.0 - alpha) * prev.x_px
                    smooth_y = alpha * raw_y + (1.0 - alpha) * prev.y_px
                    vx = (smooth_x - prev.x_px) / dt
                    vy = (smooth_y - prev.y_px) / dt
                    hits = prev.consecutive_hits + 1
                else:
                    smooth_x, smooth_y, vx, vy, hits = raw_x, raw_y, 0.0, 0.0, 1
            else:
                smooth_x, smooth_y, vx, vy, hits = raw_x, raw_y, 0.0, 0.0, 1

            self._tracks[kpt_id] = _KptTrackState(
                x_px=smooth_x, y_px=smooth_y, vx_px=vx, vy_px=vy,
                last_frame=frame_idx, consecutive_hits=hits, last_conf=conf,
            )
            rec["det_x_px"] = smooth_x
            rec["det_y_px"] = smooth_y
            active_records.append(rec)
        return active_records, outlier_records

    def stabilize_homography(
        self,
        frame_idx: int,
        candidate_h: np.ndarray | None,
        frame_shape: tuple[int, int],
    ) -> np.ndarray | None:
        if candidate_h is None:
            if self._smooth_h is not None and self._last_h_frame is not None:
                if frame_idx - self._last_h_frame <= max(self.max_hold_frames, 2 * self.frame_stride):
                    return self._smooth_h.copy()
            return None
        cand_norm = candidate_h / (candidate_h[2, 2] if abs(candidate_h[2, 2]) > 1e-8 else 1.0)
        if self._smooth_h is not None and self._last_h_frame is not None and (frame_idx - self._last_h_frame) <= max(5, 2 * self.frame_stride):
            blended = self.h_ema_alpha * cand_norm + (1.0 - self.h_ema_alpha) * self._smooth_h
            blended /= blended[2, 2] if abs(blended[2, 2]) > 1e-8 else 1.0
            self._smooth_h = blended
        else:
            self._smooth_h = cand_norm
        self._last_h_frame = frame_idx
        return self._smooth_h.copy()

    def apply_double_pass_ema(
        self,
        frames_data: list[dict[str, Any]],
        specs_by_idx: dict[int, Any],
        ransac_thresh_m: float = 2.0,
    ) -> None:
        n = len(frames_data)
        if n == 0:
            return
        segments: list[tuple[int, int]] = []
        seg_start = 0
        for i, fd in enumerate(frames_data):
            if i > 0 and fd.get("scene_cut", False):
                segments.append((seg_start, i))
                seg_start = i
        segments.append((seg_start, n))

        for s_idx, e_idx in segments:
            cand_hs: list[np.ndarray | None] = []
            for i in range(s_idx, e_idx):
                active = frames_data[i]["active_records"]
                if len(active) >= 4:
                    src_px = np.array([[r["det_x_px"], r["det_y_px"]] for r in active], dtype=np.float32)
                    dst_m = np.array([[r["real_x_m"], r["real_y_m"]] for r in active], dtype=np.float32)
                    hc, _ = compute_homography(src_px, dst_m, ransac_thresh_m=ransac_thresh_m, refine_inliers=True)
                    cand_hs.append(hc)
                else:
                    cand_hs.append(None)

            smooth_hs = _bidirectional_ema_matrices(cand_hs, alpha=self.h_ema_alpha)
            for offset, h_mat in enumerate(smooth_hs):
                fd = frames_data[s_idx + offset]
                fd["h_matrix"] = h_mat
                active = fd["active_records"]
                if h_mat is not None and len(active) > 0:
                    src_px = np.array([[r["det_x_px"], r["det_y_px"]] for r in active], dtype=np.float32)
                    dst_m = np.array([[r["real_x_m"], r["real_y_m"]] for r in active], dtype=np.float32)
                    proj_m = project_points(h_mat, src_px)
                    dists_m = compute_distances_m(proj_m, dst_m)
                    reproj_px = reproject_real_to_px(h_mat, dst_m)
                    for i_r, (r, (px_m, py_m), d_m) in enumerate(zip(active, proj_m, dists_m)):
                        r["proj_x_m"] = float(px_m)
                        r["proj_y_m"] = float(py_m)
                        r["dist_m"] = float(d_m)
                        r["is_inlier"] = bool(d_m <= ransac_thresh_m)
                        r["is_outlier"] = not r["is_inlier"]
                        if reproj_px is not None:
                            r["real_x_px"] = float(reproj_px[i_r, 0])
                            r["real_y_px"] = float(reproj_px[i_r, 1])
