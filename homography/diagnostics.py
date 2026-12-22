"""Métricas cuantitativas y exportación de videos de diagnóstico / comparación (RANSAC vs. PTZ)."""

from pathlib import Path
from typing import Any, List, Optional, Sequence
import cv2
import numpy as np

from homography.geometry import ViewTransformer, project_h
from homography.pitch_config import CONFIG
from homography.ptz_model import PTZFrameParams
from homography.visualizer import _FAST_POLYLINES, draw_projected_polylines


def evaluate_homography_sequence(
    h_matrices: Sequence[Optional[np.ndarray]],
    pitch_pts_by_frame: Sequence[Optional[np.ndarray]],
    frame_pts_by_frame: Sequence[Optional[np.ndarray]],
    fw: int,
    fh: int,
    ptz_params: Optional[Sequence[Optional[PTZFrameParams]]] = None,
) -> dict[str, Any]:
    """
    Calcula métricas cuantitativas de precisión y estabilidad temporal:
    - Error de reproyección en píxeles y metros (media, mediana, P95).
    - Tasa de frames válidos.
    - Estabilidad temporal (std de la segunda derivada de esquinas proyectadas y PTZ).
    """
    n = len(h_matrices)
    valid_count = 0
    errs_px: List[float] = []
    errs_m: List[float] = []

    probe = np.array(
        [
            [0.15 * fw, 0.35 * fh],
            [0.85 * fw, 0.35 * fh],
            [0.85 * fw, 0.90 * fh],
            [0.15 * fw, 0.90 * fh],
        ],
        dtype=np.float64,
    )
    projected_corners: List[Optional[np.ndarray]] = [None] * n

    for idx, h in enumerate(h_matrices):
        if h is None or not np.all(np.isfinite(h)):
            continue
        valid_count += 1

        try:
            h_inv = np.linalg.inv(h)
            c_cm, c_ok = project_h(probe, h_inv)
            if np.all(c_ok):
                projected_corners[idx] = c_cm / 100.0  # metros
        except np.linalg.LinAlgError:
            pass

        p_pts = pitch_pts_by_frame[idx] if idx < len(pitch_pts_by_frame) else None
        f_pts = frame_pts_by_frame[idx] if idx < len(frame_pts_by_frame) else None
        if p_pts is not None and f_pts is not None and len(p_pts) > 0:
            proj_px, ok_px = project_h(p_pts.astype(np.float64), h)
            if np.any(ok_px):
                d_px = np.linalg.norm(proj_px[ok_px] - f_pts[ok_px], axis=1)
                errs_px.extend(d_px.tolist())
            try:
                vt_inv = ViewTransformer.from_matrix(h).inverse()
                est_cm = vt_inv.transform_points(f_pts.astype(np.float32))
                d_m = np.linalg.norm((est_cm - p_pts) / 100.0, axis=1)
                errs_m.extend(d_m[np.isfinite(d_m)].tolist())
            except np.linalg.LinAlgError:
                pass

    # Segunda derivada de esquinas proyectadas (mide parpadeo / aceleración espuria)
    corner_d2: List[float] = []
    for i in range(1, n - 1):
        c_prev, c_curr, c_next = projected_corners[i - 1], projected_corners[i], projected_corners[i + 1]
        if c_prev is not None and c_curr is not None and c_next is not None:
            d2 = c_next - 2.0 * c_curr + c_prev
            corner_d2.extend(np.linalg.norm(d2, axis=1).tolist())

    ptz_pan_d2: List[float] = []
    ptz_tilt_d2: List[float] = []
    if ptz_params is not None:
        for i in range(1, min(n, len(ptz_params)) - 1):
            p0, p1, p2 = ptz_params[i - 1], ptz_params[i], ptz_params[i + 1]
            if p0 is not None and p1 is not None and p2 is not None and p0.valid and p1.valid and p2.valid:
                ptz_pan_d2.append(float(p2.pan_deg - 2.0 * p1.pan_deg + p0.pan_deg))
                ptz_tilt_d2.append(float(p2.tilt_deg - 2.0 * p1.tilt_deg + p0.tilt_deg))

    def _stats(vals: List[float]) -> tuple[Optional[float], Optional[float], Optional[float]]:
        if not vals:
            return None, None, None
        arr = np.asarray(vals, dtype=np.float64)
        return round(float(np.mean(arr)), 4), round(float(np.median(arr)), 4), round(float(np.percentile(arr, 95)), 4)

    mean_px, med_px, p95_px = _stats(errs_px)
    mean_m, med_m, p95_m = _stats(errs_m)

    return {
        "total_frames": n,
        "valid_frames": valid_count,
        "valid_rate": round(valid_count / float(n), 4) if n > 0 else 0.0,
        "mean_reproj_err_px": mean_px,
        "median_reproj_err_px": med_px,
        "p95_reproj_err_px": p95_px,
        "mean_reproj_err_m": mean_m,
        "median_reproj_err_m": med_m,
        "p95_reproj_err_m": p95_m,
        "corner_d2_std_m": round(float(np.std(corner_d2)), 4) if corner_d2 else None,
        "ptz_pan_d2_std_deg": round(float(np.std(ptz_pan_d2)), 5) if ptz_pan_d2 else None,
        "ptz_tilt_d2_std_deg": round(float(np.std(ptz_tilt_d2)), 5) if ptz_tilt_d2 else None,
    }


def _draw_overlay(
    frame_bgr: np.ndarray,
    h: Optional[np.ndarray],
    title: str,
    color_bgr: tuple[int, int, int],
) -> np.ndarray:
    vis = frame_bgr.copy()
    if h is not None and np.all(np.isfinite(h)):
        draw_projected_polylines(vis, _FAST_POLYLINES, h, color_bgr, 2)
        status = "OK"
    else:
        status = "NO_VALID_H"
    label = f"{title} | {status}"
    cv2.rectangle(vis, (8, 8), (16 + len(label) * 11, 38), (0, 0, 0), -1)
    cv2.putText(vis, label, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def export_comparison_video(
    frames_bgr: Sequence[np.ndarray],
    h_legacy: Sequence[Optional[np.ndarray]],
    h_ptz: Sequence[Optional[np.ndarray]],
    output_path: Path,
    fps: float = 30.0,
    max_height: int = 540,
) -> Optional[str]:
    """Exporta video comparativo lado a lado: RANSAC libre (izquierda) vs. PTZ estabilizado (derecha)."""
    if not frames_bgr:
        return None
    fh, fw = frames_bgr[0].shape[:2]
    out_h = min(fh, max_height) if max_height > 0 else fh
    out_w = int(round(fw * (out_h / float(fh)))) if out_h != fh else fw

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w * 2, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"No se pudo abrir VideoWriter comparativo en {output_path}")

    try:
        for i, frame in enumerate(frames_bgr):
            hl = h_legacy[i] if i < len(h_legacy) else None
            hp = h_ptz[i] if i < len(h_ptz) else None
            left = _draw_overlay(frame, hl, f"RANSAC #{i}", (0, 140, 255))
            right = _draw_overlay(frame, hp, f"PTZ #{i}", (255, 191, 0))
            if out_h != fh:
                left = cv2.resize(left, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
                right = cv2.resize(right, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            writer.write(np.hstack([left, right]))
    finally:
        writer.release()

    return str(output_path)
