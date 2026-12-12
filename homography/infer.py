"""Pipeline de inferencia de homografía: Doble Pasada + Flujo Óptico LK + EMA."""

import csv
import queue
import threading
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple
import cv2
import numpy as np
import supervision as sv
import torch
from ultralytics import YOLO

from common.video_reader import ThreadedOpenCVReader
from homography.geometry import ViewTransformer, project_h, solve_homography_two_pass
from homography.pitch_config import CONFIG, KEYPOINT_DICT, MODEL_KEYPOINT_LABELS, MODEL_VERTICES
from homography.stabilizer import OpticalFlowEMAStabilizer
from homography.visualizer import PitchPanelRenderer, annotate_video_frame

SECONDARY_KPT_IDS: set[str] = set()


def infer_model_format(model_path: str, explicit_format: Optional[str] = None) -> str:
    """Determina el formato de ejecución ('pt', 'engine' u 'openvino')."""
    if explicit_format and explicit_format.lower() != "auto":
        return explicit_format.lower()
    p = Path(model_path)
    suffix = p.suffix.lower()
    if suffix == ".engine":
        return "engine"
    if suffix == ".pt":
        return "pt"
    if p.is_dir() or "openvino" in p.name.lower():
        return "openvino"
    return "pt"


def resolve_execution_device(device: Any, model_format: str) -> Any:
    """Valida y resuelve el dispositivo según el formato (.pt / .engine / openvino)."""
    cuda_ok = torch.cuda.is_available()
    wants_cuda = isinstance(device, int) or (
        isinstance(device, str) and (device.isdigit() or "cuda" in device.lower() or "gpu" in device.lower())
    )
    if model_format == "engine":
        if not cuda_ok:
            raise RuntimeError(
                "El modelo TensorRT (.engine) requiere GPU CUDA disponible, pero torch.cuda.is_available() es False."
            )
        if isinstance(device, str) and device.lower() == "cpu":
            return 0
        return device

    if model_format == "pt" and wants_cuda and not cuda_ok:
        print("[HOMOGRAPHY][WARN] CUDA no disponible; ejecutando modelo .pt en CPU.")
        return "cpu"
    return device


def _to_numpy(arr: Any) -> Optional[np.ndarray]:
    if arr is None:
        return None
    if hasattr(arr, "detach"):
        arr = arr.detach()
    if hasattr(arr, "cpu"):
        arr = arr.cpu()
    if hasattr(arr, "numpy"):
        arr = arr.numpy()
    return np.asarray(arr)


def _extract_first_keypoints(result: Any, max_kpts: int) -> Tuple[np.ndarray, np.ndarray]:
    """Extrae (xy, conf) del primer objeto detectado, compatible con cualquier versión de supervision/ultralytics."""
    raw_kpts = getattr(result, "keypoints", None)
    if raw_kpts is not None:
        xy_np = _to_numpy(getattr(raw_kpts, "xy", None))
        if xy_np is None or xy_np.ndim < 3 or xy_np.shape[0] == 0 or xy_np.shape[1] == 0:
            return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32)
        n_kpts = min(int(xy_np.shape[1]), max_kpts)
        xy_all = xy_np[0, :n_kpts, :2].astype(np.float32)

        conf_np = _to_numpy(getattr(raw_kpts, "conf", None))
        if conf_np is not None and conf_np.ndim >= 2 and conf_np.shape[0] > 0:
            conf_all = conf_np[0, :n_kpts].astype(np.float32)
        else:
            conf_all = np.ones(n_kpts, dtype=np.float32)
        return xy_all, conf_all

    kp = sv.KeyPoints.from_ultralytics(result)
    if len(kp.xy) == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32)

    xy_all = np.asarray(kp.xy[0], dtype=np.float32)
    n_kpts = min(len(xy_all), max_kpts)
    xy_all = xy_all[:n_kpts]
    kp_conf = getattr(kp, "confidence", None)
    if kp_conf is None:
        kp_conf = getattr(kp, "conf", None)
    if kp_conf is None and hasattr(kp, "data") and isinstance(kp.data, dict):
        kp_conf = kp.data.get("confidence")

    if kp_conf is not None and len(kp_conf) > 0:
        conf_all = np.asarray(kp_conf[0][:n_kpts], dtype=np.float32)
    else:
        conf_all = np.ones(n_kpts, dtype=np.float32)
    return xy_all, conf_all


class ThreadedVideoWriter:
    """Escritor MP4 asíncrono para no bloquear la inferencia ni el flujo óptico."""

    def __init__(self, path: str, fps: float, size: Tuple[int, int], queue_size: int = 32) -> None:
        self._writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self._writer.isOpened():
            raise RuntimeError(f"No se pudo abrir VideoWriter en {path}")
        self._queue: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=queue_size)
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                self._writer.write(item)
        except BaseException as exc:  # pragma: no cover
            self._error = exc
        finally:
            self._writer.release()

    def write_frame(self, frame: np.ndarray) -> None:
        if self._error is not None:
            raise self._error
        self._queue.put(frame)

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join()
        if self._error is not None:
            raise self._error


def _safe_median_p95_max(values: List[float]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if not values:
        return None, None, None
    arr = np.asarray(values, dtype=np.float64)
    return float(np.median(arr)), float(np.percentile(arr, 95)), float(np.max(arr))


def run_homography_inference(cfg: dict[str, Any]) -> dict[str, Any]:
    """Ejecuta homografía estabilizada (LK + EMA + Doble Pasada) y genera video + 2 CSVs."""
    video_path = str(cfg["video"])
    model_path = str(cfg["model"])
    model_format = infer_model_format(model_path, cfg.get("model_format"))
    device = resolve_execution_device(cfg.get("device", 0), model_format)

    out_dir = Path(cfg["task_output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    videos_dir = Path(cfg.get("videos_output_dir", out_dir))
    videos_dir.mkdir(parents=True, exist_ok=True)

    inf_cfg = cfg.get("inference", {})
    homo_cfg = cfg.get("homography", {})

    imgsz = int(inf_cfg.get("imgsz", 1280))
    yolo_conf = float(homo_cfg.get("conf", 0.5))
    kpt_conf_thresh = float(homo_cfg.get("kpt_conf", yolo_conf))
    max_frames = inf_cfg.get("max_frames")
    if max_frames is not None and int(max_frames) < 0:
        max_frames = None
    yolo_stride = max(1, int(homo_cfg.get("yolo_stride", inf_cfg.get("frame_stride", 3))))
    write_video = bool(homo_cfg.get("write_video", True))
    log_interval = max(1, int(inf_cfg.get("log_interval", 20)))

    border_margin_px = float(homo_cfg.get("border_margin_px", 10.0))
    gating_radius_px = float(homo_cfg.get("gating_radius_px", 90.0))
    ransac_thresh_px = float(homo_cfg.get("ransac_thresh_px", 8.0))
    pass2_primary_thresh_px = float(homo_cfg.get("pass2_primary_thresh_px", 10.0))
    pass2_secondary_thresh_px = float(homo_cfg.get("pass2_secondary_thresh_px", 6.0))
    max_ema_alpha = float(homo_cfg.get("max_ema_alpha", 0.45))
    max_consecutive_misses = int(homo_cfg.get("max_consecutive_misses", 15))
    max_video_height = int(homo_cfg.get("max_video_height", 720))

    profile_name = cfg.get("name", model_format)
    csv_metrics_path = out_dir / "keypoints_metrics.csv"
    csv_corrected_path = out_dir / "keypoints_pasada2_corregidos.csv"
    video_output_path = videos_dir / f"homography_{profile_name}.mp4"

    print(
        f"[HOMOGRAPHY] Modelo={model_path} ({model_format}) | Device={device} | "
        f"YOLO cada {yolo_stride} frames | conf={yolo_conf:.2f} | kpt_conf={kpt_conf_thresh:.2f} | "
        f"max_frames={max_frames}"
    )

    model = YOLO(model_path, task="pose")
    video_info = sv.VideoInfo.from_video_path(video_path)
    fw, fh = video_info.width, video_info.height
    total_frames = video_info.total_frames
    if max_frames is not None:
        total_frames = min(total_frames, max_frames) if total_frames else max_frames

    # Panel izquierdo = cancha 2D proporcional + panel derecho = video anotado (tope de altura para fluidez)
    out_h = min(fh, max_video_height) if max_video_height > 0 else fh
    out_rw = int(round(fw * (out_h / float(fh)))) if out_h != fh else fw
    canvas_w = int(CONFIG.length * 0.1) + 100
    canvas_h = int(CONFIG.width * 0.1) + 100
    out_panel_w = int(round(out_h * canvas_w / canvas_h))
    panel_size = (out_panel_w, out_h)

    all_vertices = np.array(CONFIG.vertices, dtype=np.float32)
    panel_renderer = PitchPanelRenderer(panel_size=panel_size, all_vertices=all_vertices) if write_video else None

    sink = (
        ThreadedVideoWriter(
            str(video_output_path),
            fps=float(video_info.fps or 30),
            size=(out_panel_w + out_rw, out_h),
        )
        if write_video
        else None
    )

    stabilizer = OpticalFlowEMAStabilizer(fw=fw, fh=fh, max_ema_alpha=max_ema_alpha)

    processed_frames = 0
    yolo_eval_frames = 0
    valid_homographies = 0
    ema_resets = 0
    last_yolo_frame: Optional[int] = None
    last_accepted_labels: List[str] = []
    last_accepted_pts_pitch: Optional[np.ndarray] = None
    all_dist_raw_m: List[float] = []
    all_dist_ema_m: List[float] = []
    start_time = time.perf_counter()

    try:
        # stride=1 es obligatorio para mantener el flujo óptico Lucas-Kanade cuadro a cuadro
        with (
            ThreadedOpenCVReader(video_path, max_frames=max_frames, stride=1) as reader,
            open(csv_metrics_path, mode="w", newline="", encoding="utf-8") as f_metrics,
            open(csv_corrected_path, mode="w", newline="", encoding="utf-8") as f_corr,
        ):
            w_metrics = csv.writer(f_metrics)
            w_metrics.writerow([
                "frame", "kpt_id", "det_px_x", "det_px_y", "proj_px_x", "proj_px_y",
                "kpt_conf", "real_m_x", "real_m_y", "est_m_x", "est_m_y", "dist_m",
            ])

            w_corr = csv.writer(f_corr)
            w_corr.writerow([
                "frame", "kpt_id", "estado", "motivo", "usado_h", "kpt_conf",
                "det_px_x", "det_px_y", "ema_px_x", "ema_px_y", "diff_px",
                "real_m_x", "real_m_y", "ema_m_x", "ema_m_y", "dist_ema_m",
                "n_inliers_h", "ema_reset",
            ])

            for frame_idx, frame in reader:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                stabilizer.track_step(gray)

                pitch_to_frame: Optional[ViewTransformer] = None
                frame_to_pitch: Optional[ViewTransformer] = None

                if frame_idx % yolo_stride == 0:
                    yolo_eval_frames += 1
                    last_yolo_frame = frame_idx

                    result = model(
                        frame,
                        imgsz=imgsz,
                        conf=yolo_conf,
                        device=device,
                        verbose=False,
                    )[0]
                    xy_all, conf_all = _extract_first_keypoints(result, len(MODEL_VERTICES))
                    mask = conf_all > kpt_conf_thresh if len(xy_all) > 0 else np.zeros((0,), dtype=bool)

                    if mask.any():
                        det_idx = np.flatnonzero(mask)
                        frame_pts = xy_all[det_idx]
                        pitch_pts = MODEL_VERTICES[det_idx]
                        confs = conf_all[det_idx]
                        labels = [MODEL_KEYPOINT_LABELS[i] for i in det_idx]

                        use_gate = (
                            stabilizer.h_ema is not None
                            and stabilizer.frames_since_yolo <= 60
                            and stabilizer.consecutive_yolo_misses < (
                                10 if stabilizer.last_lk_inliers >= stabilizer.min_lk_inliers else 3
                            )
                        )
                        h_meas, used_mask, n_prim, reasons = solve_homography_two_pass(
                            labels=labels,
                            frame_pts=frame_pts,
                            pitch_pts=pitch_pts,
                            confs=confs,
                            fw=fw,
                            fh=fh,
                            h_gate=stabilizer.h_ema if use_gate else None,
                            lk_inliers=stabilizer.last_lk_inliers,
                            border_margin_px=border_margin_px,
                            gating_radius_px=gating_radius_px,
                            ransac_thresh_px=ransac_thresh_px,
                            pass2_primary_thresh_px=pass2_primary_thresh_px,
                            pass2_secondary_thresh_px=pass2_secondary_thresh_px,
                            secondary_ids=SECONDARY_KPT_IDS,
                            min_lk_inliers=stabilizer.min_lk_inliers,
                        )

                        if h_meas is not None:
                            h_ema, is_reset = stabilizer.update_ema(
                                h_meas, int(used_mask.sum()), n_prim, used_frame_pts=frame_pts[used_mask]
                            )
                            valid_homographies += 1
                            if is_reset:
                                ema_resets += 1

                            last_accepted_labels = [l for l, u in zip(labels, used_mask) if u]
                            last_accepted_pts_pitch = (
                                np.array([KEYPOINT_DICT[l] for l in last_accepted_labels], dtype=np.float32)
                                if last_accepted_labels
                                else None
                            )

                            pitch_to_frame = ViewTransformer.from_matrix(h_ema)
                            frame_to_pitch = pitch_to_frame.inverse()

                            meas_p2f = ViewTransformer.from_matrix(h_meas)
                            meas_f2p = meas_p2f.inverse()

                            proj_raw_px = meas_p2f.transform_points(pitch_pts)
                            est_raw_cm = meas_f2p.transform_points(frame_pts)

                            ema_px = pitch_to_frame.transform_points(pitch_pts)
                            ema_cm = frame_to_pitch.transform_points(frame_pts)

                            n_inl_h = int(used_mask.sum())
                            reset_flag = 1 if is_reset else 0

                            for i, kpt_id in enumerate(labels):
                                rx_m, ry_m = pitch_pts[i, 0] / 100.0, pitch_pts[i, 1] / 100.0
                                erx_m, ery_m = est_raw_cm[i, 0] / 100.0, est_raw_cm[i, 1] / 100.0
                                dist_raw_m = float(np.hypot(rx_m - erx_m, ry_m - ery_m))
                                all_dist_raw_m.append(dist_raw_m)

                                w_metrics.writerow([
                                    frame_idx, kpt_id,
                                    f"{frame_pts[i, 0]:.2f}", f"{frame_pts[i, 1]:.2f}",
                                    f"{proj_raw_px[i, 0]:.2f}", f"{proj_raw_px[i, 1]:.2f}",
                                    f"{confs[i]:.4f}",
                                    f"{rx_m:.3f}", f"{ry_m:.3f}",
                                    f"{erx_m:.3f}", f"{ery_m:.3f}",
                                    f"{dist_raw_m:.3f}",
                                ])

                                emx_m, emy_m = ema_cm[i, 0] / 100.0, ema_cm[i, 1] / 100.0
                                diff_px = float(np.hypot(frame_pts[i, 0] - ema_px[i, 0], frame_pts[i, 1] - ema_px[i, 1]))
                                dist_ema_m = float(np.hypot(rx_m - emx_m, ry_m - emy_m))
                                is_used = bool(used_mask[i])
                                estado = "aceptado" if is_used else "rechazado"
                                motivo = reasons[i] if not is_used else "ok"
                                if is_used:
                                    all_dist_ema_m.append(dist_ema_m)

                                w_corr.writerow([
                                    frame_idx, kpt_id, estado, motivo, 1 if is_used else 0,
                                    f"{confs[i]:.4f}",
                                    f"{frame_pts[i, 0]:.2f}", f"{frame_pts[i, 1]:.2f}",
                                    f"{ema_px[i, 0]:.2f}", f"{ema_px[i, 1]:.2f}",
                                    f"{diff_px:.2f}",
                                    f"{rx_m:.3f}", f"{ry_m:.3f}",
                                    f"{emx_m:.3f}", f"{emy_m:.3f}",
                                    f"{dist_ema_m:.3f}",
                                    n_inl_h, reset_flag,
                                ])
                        else:
                            stabilizer.consecutive_yolo_misses += 1
                            if stabilizer.consecutive_yolo_misses > max_consecutive_misses:
                                stabilizer.h_ema = None
                                last_accepted_labels = []
                                last_accepted_pts_pitch = None

                            # Registrar keypoints rechazados en el CSV de diagnóstico si hay EMA previo
                            if stabilizer.h_ema is not None:
                                fallback_p2f = ViewTransformer.from_matrix(stabilizer.h_ema)
                                fallback_f2p = fallback_p2f.inverse()
                                ema_px = fallback_p2f.transform_points(pitch_pts)
                                ema_cm = fallback_f2p.transform_points(frame_pts)
                                for i, kpt_id in enumerate(labels):
                                    rx_m, ry_m = pitch_pts[i, 0] / 100.0, pitch_pts[i, 1] / 100.0
                                    emx_m, emy_m = ema_cm[i, 0] / 100.0, ema_cm[i, 1] / 100.0
                                    diff_px = float(np.hypot(frame_pts[i, 0] - ema_px[i, 0], frame_pts[i, 1] - ema_px[i, 1]))
                                    dist_ema_m = float(np.hypot(rx_m - emx_m, ry_m - emy_m))
                                    w_corr.writerow([
                                        frame_idx, kpt_id, "rechazado", "sin_homografia", 0,
                                        f"{confs[i]:.4f}",
                                        f"{frame_pts[i, 0]:.2f}", f"{frame_pts[i, 1]:.2f}",
                                        f"{ema_px[i, 0]:.2f}", f"{ema_px[i, 1]:.2f}",
                                        f"{diff_px:.2f}",
                                        f"{rx_m:.3f}", f"{ry_m:.3f}",
                                        f"{emx_m:.3f}", f"{emy_m:.3f}",
                                        f"{dist_ema_m:.3f}",
                                        0, 0,
                                    ])
                    else:
                        stabilizer.consecutive_yolo_misses += 1
                        if stabilizer.consecutive_yolo_misses > max_consecutive_misses:
                            stabilizer.h_ema = None
                            last_accepted_labels = []
                            last_accepted_pts_pitch = None

                # Usar EMA propagado por Optical Flow en cualquier frame (YOLO o intermedio)
                if pitch_to_frame is None and stabilizer.h_ema is not None:
                    try:
                        pitch_to_frame = ViewTransformer.from_matrix(stabilizer.h_ema)
                        frame_to_pitch = pitch_to_frame.inverse()
                    except np.linalg.LinAlgError:
                        pitch_to_frame = None
                        frame_to_pitch = None

                if sink is not None and panel_renderer is not None:
                    vis_pts: Optional[np.ndarray] = None
                    vis_labels: List[str] = []
                    if pitch_to_frame is not None and last_accepted_pts_pitch is not None and len(last_accepted_pts_pitch) > 0:
                        proj_vis = pitch_to_frame.transform_points(last_accepted_pts_pitch)
                        in_b = (
                            (proj_vis[:, 0] >= 0)
                            & (proj_vis[:, 0] < fw)
                            & (proj_vis[:, 1] >= 0)
                            & (proj_vis[:, 1] < fh)
                        )
                        if in_b.any():
                            vis_pts = proj_vis[in_b]
                            vis_labels = [l for l, ok in zip(last_accepted_labels, in_b) if ok]

                    left_panel = panel_renderer.render(
                        frame=frame,
                        frame_to_pitch=frame_to_pitch,
                        detected_frame_pts=vis_pts,
                    )
                    right_panel = annotate_video_frame(
                        frame=frame,
                        frame_idx=frame_idx,
                        last_yolo_frame=last_yolo_frame,
                        all_vertices=all_vertices,
                        pitch_to_frame=pitch_to_frame,
                        detected_frame_pts=vis_pts,
                        detected_labels=vis_labels,
                    )
                    if out_h != fh:
                        right_panel = cv2.resize(right_panel, (out_rw, out_h), interpolation=cv2.INTER_LINEAR)
                    combined = np.hstack([left_panel, right_panel])
                    sink.write_frame(combined)

                processed_frames += 1
                if processed_frames % log_interval == 0 or (total_frames and frame_idx + 1 >= total_frames):
                    elapsed = time.perf_counter() - start_time
                    fps = processed_frames / elapsed if elapsed > 0 else 0.0
                    pct = ((frame_idx + 1) / total_frames) * 100 if total_frames else 0.0
                    print(
                        f"[HOMOGRAPHY] Frame {frame_idx + 1}/{total_frames} ({pct:.1f}%) "
                        f"| {fps:.2f} FPS | H válidas: {valid_homographies}/{yolo_eval_frames}"
                    )
    finally:
        if sink is not None:
            sink.close()

    elapsed = time.perf_counter() - start_time
    fps = processed_frames / elapsed if elapsed > 0 else 0.0
    med_raw, p95_raw, max_raw = _safe_median_p95_max(all_dist_raw_m)
    med_ema, p95_ema, max_ema = _safe_median_p95_max(all_dist_ema_m)

    metrics: dict[str, Any] = {
        "task": "homography",
        "profile": profile_name,
        "model_format": model_format,
        "model": model_path,
        "device": str(device),
        "processed_frames": processed_frames,
        "yolo_eval_frames": yolo_eval_frames,
        "yolo_stride": yolo_stride,
        "valid_homographies": valid_homographies,
        "homography_rate": round(valid_homographies / yolo_eval_frames, 4) if yolo_eval_frames else 0.0,
        "ema_resets": ema_resets,
        "raw_median_dist_m": round(med_raw, 4) if med_raw is not None else None,
        "raw_p95_dist_m": round(p95_raw, 4) if p95_raw is not None else None,
        "raw_max_dist_m": round(max_raw, 4) if max_raw is not None else None,
        "ema_median_dist_m": round(med_ema, 4) if med_ema is not None else None,
        "ema_p95_dist_m": round(p95_ema, 4) if p95_ema is not None else None,
        "ema_max_dist_m": round(max_ema, 4) if max_ema is not None else None,
        "elapsed_s": round(elapsed, 2),
        "fps": round(fps, 2),
        "csv_homography": str(csv_metrics_path),
        "csv_corrected": str(csv_corrected_path),
        "video_homography": str(video_output_path) if write_video else None,
    }
    return metrics
