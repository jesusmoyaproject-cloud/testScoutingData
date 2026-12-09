"""Pipeline combinado de 3 modelos (balón, jugadores, homografía) proyectados en plano 2D.

Mantiene las 2 pasadas para los 3 módulos:
- Pasada 1: lectura única acelerada con ThreadedOpenCVReader + inferencia YOLO (ball, player, homography).
- Pasada 2: postprocesamiento de balón (Kalman+Viterbi+PCHIP), jugadores (Kalman+Hungarian+PCHIP)
  y homografía (EMA doble pasado forward+backward), seguido de proyección en plano 2D con supervision.
"""

import argparse
import copy
import csv
import json
import time
from collections import deque
from pathlib import Path
from typing import Any
import cv2
import numpy as np
import supervision as sv
import torch
from ultralytics import YOLO
from ball.postprocess import run_ball_postprocess
from common.config_loader import load_config
from common.video_reader import ThreadedOpenCVReader
from homography.geometry import compute_homography, project_points
from homography.pitch_config import (
    SoccerPitchConfiguration,
    build_edges_for_model,
    build_keypoint_dictionary,
)
from homography.stabilizer import HomographyStabilizer
from player.postprocess import run_player_postprocess


def _resolve_device(requested_device: Any) -> Any:
    """Resuelve dispositivo CUDA o hace fallback automático a CPU si no hay GPU."""
    if requested_device == "cpu":
        return "cpu"
    if isinstance(requested_device, int) or str(requested_device).startswith("cuda") or str(requested_device).isdigit():
        if not torch.cuda.is_available():
            print(f"[COMBINED] CUDA no disponible; usando 'cpu' en lugar de '{requested_device}'.", flush=True)
            return "cpu"
    return requested_device


def _draw_pitch_2d(
    canvas_w: int,
    canvas_h: int,
    margin_x: int,
    margin_top: int,
    margin_bot: int,
    pitch_cfg: SoccerPitchConfiguration,
) -> np.ndarray:
    """Dibuja una cancha 2D a escala métrica exacta (120m x 70m)."""
    img = np.full((canvas_h, canvas_w, 3), (26, 72, 30), dtype=np.uint8)
    length_m = pitch_cfg.length / 100.0
    width_m = pitch_cfg.width / 100.0
    pw = canvas_w - 2 * margin_x
    ph = canvas_h - margin_top - margin_bot
    sx = pw / length_m
    sy = ph / width_m

    def to_px(xm: float, ym: float) -> tuple[int, int]:
        return (int(round(margin_x + xm * sx)), int(round(margin_top + ym * sy)))

    # Franjas de césped
    num_stripes = 10
    stripe_w = pw / num_stripes
    for i in range(num_stripes):
        if i % 2 == 0:
            x1 = int(round(margin_x + i * stripe_w))
            x2 = int(round(margin_x + (i + 1) * stripe_w))
            cv2.rectangle(img, (x1, margin_top), (x2, margin_top + ph), (32, 86, 36), -1)

    line_col = (225, 238, 225)
    # Contorno y línea media
    cv2.rectangle(img, to_px(0.0, 0.0), to_px(length_m, width_m), line_col, 2)
    cv2.line(img, to_px(length_m / 2.0, 0.0), to_px(length_m / 2.0, width_m), line_col, 2)

    # Círculo central y punto central
    center_px = to_px(length_m / 2.0, width_m / 2.0)
    r_px = int(round((pitch_cfg.centre_circle_radius / 100.0) * sx))
    cv2.circle(img, center_px, r_px, line_col, 2, cv2.LINE_AA)
    cv2.circle(img, center_px, 3, line_col, -1)

    # Áreas grandes, áreas chicas y puntos penales
    pb_l = pitch_cfg.penalty_box_length / 100.0
    pb_w = pitch_cfg.penalty_box_width / 100.0
    gb_l = pitch_cfg.goal_box_length / 100.0
    gb_w = pitch_cfg.goal_box_width / 100.0
    ps_d = pitch_cfg.penalty_spot_distance / 100.0

    cv2.rectangle(img, to_px(0.0, (width_m - pb_w) / 2.0), to_px(pb_l, (width_m + pb_w) / 2.0), line_col, 2)
    cv2.rectangle(img, to_px(length_m - pb_l, (width_m - pb_w) / 2.0), to_px(length_m, (width_m + pb_w) / 2.0), line_col, 2)
    cv2.rectangle(img, to_px(0.0, (width_m - gb_w) / 2.0), to_px(gb_l, (width_m + gb_w) / 2.0), line_col, 2)
    cv2.rectangle(img, to_px(length_m - gb_l, (width_m - gb_w) / 2.0), to_px(length_m, (width_m + gb_w) / 2.0), line_col, 2)
    cv2.circle(img, to_px(ps_d, width_m / 2.0), 3, line_col, -1)
    cv2.circle(img, to_px(length_m - ps_d, width_m / 2.0), 3, line_col, -1)

    # Barra superior HUD
    cv2.rectangle(img, (0, 0), (canvas_w, margin_top - 10), (16, 20, 24), -1)
    return img


def _color_for_player(class_id: int, track_id: int) -> tuple[int, int, int]:
    """Color consistente BGR según rol (portero/árbitro) o track_id."""
    if class_id == 1:
        return (0, 215, 255)   # Portero: amarillo
    if class_id == 3:
        return (0, 140, 255)   # Árbitro: naranja
    hue = (track_id * 47) % 180
    hsv = np.uint8([[[hue, 220, 235]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


def _load_clean_players(csv_path: Path) -> dict[int, list[dict[str, Any]]]:
    by_frame: dict[int, list[dict[str, Any]]] = {}
    with open(csv_path, mode="r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fr = int(row["frame"])
            by_frame.setdefault(fr, []).append({
                "track_id": int(row["track_id"]),
                "class_id": int(row["class_id"]),
                "source": row["source"],
                "confidence": float(row["confidence"]),
                "x1": float(row["x1"]),
                "y1": float(row["y1"]),
                "x2": float(row["x2"]),
                "y2": float(row["y2"]),
                "cx": float(row["cx"]),
                "cy": float(row["cy"]),
                "foot_y": float(row["y2"]),
            })
    return by_frame


def _detect_aerial_arcs(
    ball_by_f: dict[int, dict[str, Any]],
    min_rise_px: float = 45.0,
    min_vert_speed: float = 0.45,
    min_dur: int = 20,
    max_dur: int = 500,
) -> list[tuple[int, int]]:
    """Detecta parábolas aéreas en (cx, cy) para proyectar el balón en línea recta al suelo 2D."""
    if len(ball_by_f) < min_dur:
        return []

    frames = sorted(ball_by_f.keys())
    f_arr = np.array(frames, dtype=np.float64)
    cy_arr = np.array([ball_by_f[f]["cy"] for f in frames], dtype=np.float64)

    all_f = np.arange(frames[0], frames[-1] + 1, dtype=np.float64)
    cy_full = np.interp(all_f, f_arr, cy_arr)
    kernel = np.ones(9, dtype=np.float64) / 9.0
    cy_smooth = np.convolve(np.pad(cy_full, 4, mode="edge"), kernel, mode="valid")

    n = len(all_f)
    win = 15
    arcs: list[tuple[int, int]] = []
    i = win
    while i < n - win:
        if cy_smooth[i] <= np.min(cy_smooth[i - win : i + win + 1]):
            s = i - 1
            while s > 0 and (i - s) < max_dur // 2:
                if cy_smooth[s - 1] < cy_smooth[s] - 0.5 and (cy_smooth[s] - cy_smooth[i]) >= min_rise_px:
                    look = max(0, s - 12)
                    if np.max(cy_smooth[look:s]) <= cy_smooth[s] + 4.0:
                        break
                s -= 1

            e = i + 1
            while e < n - 1 and (e - i) < max_dur // 2:
                if cy_smooth[e + 1] < cy_smooth[e] - 0.5 and (cy_smooth[e] - cy_smooth[i]) >= min_rise_px:
                    look = min(n, e + 13)
                    if np.max(cy_smooth[e + 1 : look]) <= cy_smooth[e] + 4.0:
                        break
                e += 1

            f_start, f_apex, f_end = int(all_f[s]), int(all_f[i]), int(all_f[e])
            dur = f_end - f_start
            rise_up = float(cy_smooth[s] - cy_smooth[i])
            drop_down = float(cy_smooth[e] - cy_smooth[i])
            if (
                min_dur <= dur <= max_dur
                and rise_up >= min_rise_px
                and drop_down >= min_rise_px
                and (rise_up / max(1, f_apex - f_start)) >= min_vert_speed
                and (drop_down / max(1, f_end - f_apex)) >= min_vert_speed
            ):
                near_s = min(frames, key=lambda fr: abs(fr - f_start))
                near_e = min(frames, key=lambda fr: abs(fr - f_end))
                if near_e > near_s and (not arcs or near_s >= arcs[-1][1]):
                    arcs.append((near_s, near_e))
                    i = e + win
                    continue
        i += 1
    return arcs


def _flatten_ball_for_2d(
    ball_by_f: dict[int, dict[str, Any]],
    h_by_frame: dict[int, np.ndarray | None],
) -> tuple[dict[int, dict[str, Any]], list[tuple[int, int]]]:
    """Proyecta parábolas aéreas en línea recta sobre el plano 2D (en metros si hay H)."""
    arcs = _detect_aerial_arcs(ball_by_f)
    proj: dict[int, dict[str, Any]] = {f: dict(v, z_norm=0.0, pitch_m=None) for f, v in ball_by_f.items()}

    for f_start, f_end in arcs:
        b0, b1 = ball_by_f[f_start], ball_by_f[f_end]
        h0, h1 = h_by_frame.get(f_start), h_by_frame.get(f_end)
        p0_m = project_points(h0, np.array([[b0["cx"], b0["cy"]]], dtype=np.float32))[0] if h0 is not None else None
        p1_m = project_points(h1, np.array([[b1["cx"], b1["cy"]]], dtype=np.float32))[0] if h1 is not None else None
        both_m_valid = (
            p0_m is not None
            and p1_m is not None
            and bool(np.all(np.isfinite(p0_m)))
            and bool(np.all(np.isfinite(p1_m)))
        )

        span = max(1, f_end - f_start)
        for f in range(f_start, f_end + 1):
            u = (f - f_start) / span
            z_norm = 4.0 * u * (1.0 - u)
            base_b = ball_by_f.get(f, b0)
            entry = dict(base_b, source="aerial_proj", z_norm=z_norm, pitch_m=None)
            if both_m_valid:
                xm = float(p0_m[0] + u * (p1_m[0] - p0_m[0]))
                ym = float(p0_m[1] + u * (p1_m[1] - p0_m[1]))
                entry["pitch_m"] = (xm, ym)
            else:
                entry["cx"] = float(b0["cx"] + u * (b1["cx"] - b0["cx"]))
                entry["cy"] = float(b0["cy"] + u * (b1["cy"] - b0["cy"]))
            proj[f] = entry

    return proj, arcs


def _load_clean_ball(csv_path: Path) -> dict[int, dict[str, Any]]:
    by_frame: dict[int, dict[str, Any]] = {}
    with open(csv_path, mode="r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fr = int(row["frame"])
            by_frame[fr] = {
                "source": row["source"],
                "confidence": float(row["confidence"]),
                "x1": float(row["x1"]),
                "y1": float(row["y1"]),
                "x2": float(row["x2"]),
                "y2": float(row["y2"]),
                "cx": float(row["cx"]),
                "cy": float(row["cy"]),
            }
    return by_frame


def _annotate_left_panel_sv(
    frame: np.ndarray,
    frame_idx: int,
    players: list[dict[str, Any]],
    ball: dict[str, Any] | None,
    box_annotator: sv.BoxAnnotator,
    label_annotator: sv.LabelAnnotator,
    h_matrix: np.ndarray | None,
    specs: list[Any],
    edges: list[tuple[int, int]],
    vid_w: int,
    vid_h: int,
) -> np.ndarray:
    """Anota el frame original usando supervision (BoxAnnotator + LabelAnnotator)."""
    annotated = frame.copy()
    h_src, w_src = frame.shape[:2]

    # Wireframe sutil de cancha si hay homografía válida
    if h_matrix is not None:
        try:
            inv_h = np.linalg.inv(h_matrix)
            real_pts_m = np.array([[s.x_m, s.y_m] for s in specs], dtype=np.float32)
            reproj_px = project_points(inv_h, real_pts_m)
            for a_idx, b_idx in edges:
                pa, pb = reproj_px[a_idx], reproj_px[b_idx]
                if (
                    -w_src < pa[0] < 2 * w_src
                    and -h_src < pa[1] < 2 * h_src
                    and -w_src < pb[0] < 2 * w_src
                    and -h_src < pb[1] < 2 * h_src
                ):
                    cv2.line(
                        annotated,
                        (int(round(pa[0])), int(round(pa[1]))),
                        (int(round(pb[0])), int(round(pb[1]))),
                        (255, 220, 80),
                        1,
                        cv2.LINE_AA,
                    )
        except np.linalg.LinAlgError:
            pass

    xyxy_list: list[list[float]] = []
    class_ids: list[int] = []
    tracker_ids: list[int] = []
    labels: list[str] = []

    for p in players:
        xyxy_list.append([p["x1"], p["y1"], p["x2"], p["y2"]])
        class_ids.append(p["class_id"])
        tracker_ids.append(p["track_id"])
        role = {1: "GK", 2: "P", 3: "REF"}.get(p["class_id"], "P")
        labels.append(f"{role}#{p['track_id']}")

    if ball is not None:
        xyxy_list.append([ball["x1"], ball["y1"], ball["x2"], ball["y2"]])
        class_ids.append(0)
        tracker_ids.append(0)
        labels.append("BALL")

    if xyxy_list:
        dets = sv.Detections(
            xyxy=np.array(xyxy_list, dtype=np.float32),
            class_id=np.array(class_ids, dtype=int),
            tracker_id=np.array(tracker_ids, dtype=int),
        )
        annotated = box_annotator.annotate(scene=annotated, detections=dets)
        annotated = label_annotator.annotate(scene=annotated, detections=dets, labels=labels)

    resized = cv2.resize(annotated, (vid_w, vid_h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(resized, (10, 10), (195, 40), (16, 20, 24), -1)
    cv2.putText(resized, f"Frame: {frame_idx}", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return resized


def run_combined_2d_pipeline(cfg: dict[str, Any]) -> dict[str, Any]:
    """Ejecuta los 3 modelos en 2 pasadas y proyecta jugadores + balón en el plano 2D."""
    video_path = cfg["video"]
    device = _resolve_device(cfg.get("device", 0))
    base_out = Path(cfg.get("base_output_dir", cfg.get("output_dir", "outputs")))
    combined_dir = Path(cfg["task_output_dir"])
    combined_dir.mkdir(parents=True, exist_ok=True)

    ball_dir = base_out / "ball"
    player_dir = base_out / "player"
    homo_dir = base_out / "homography"
    for d in (ball_dir, player_dir, homo_dir):
        d.mkdir(parents=True, exist_ok=True)

    inf_cfg = cfg.get("inference", {})
    ball_cfg = cfg.get("ball", {})
    player_cfg = cfg.get("player", {})
    homo_cfg = cfg.get("homography", {})

    imgsz = int(inf_cfg.get("imgsz", 1280))
    base_conf = float(inf_cfg.get("conf", 0.25))
    max_frames = inf_cfg.get("max_frames")
    stride = int(inf_cfg.get("frame_stride", 1))
    log_interval = int(inf_cfg.get("log_interval", 50))

    ball_class_id = int(ball_cfg.get("class_id", 0))
    player_classes = player_cfg.get("classes")
    player_exclude = {int(c) for c in player_cfg.get("exclude_classes", [0])}
    player_conf = float(player_cfg.get("conf", base_conf))

    homo_conf = float(homo_cfg.get("conf", base_conf))
    kpt_conf_thresh = float(homo_cfg.get("kpt_conf", 0.35))
    ransac_thresh_m = float(homo_cfg.get("ransac_thresh_m", 2.0))

    models_cfg = cfg["models"]
    ball_model = YOLO(models_cfg["ball"], task="detect")
    player_model = YOLO(models_cfg["player"], task="detect")
    homo_model = YOLO(models_cfg["homography"], task="pose")

    kpt_shape = getattr(homo_model.model, "kpt_shape", None)
    num_model_kpts = int(kpt_shape[0]) if kpt_shape else 30
    pitch_cfg = SoccerPitchConfiguration()
    specs = build_keypoint_dictionary(num_keypoints=num_model_kpts, config=pitch_cfg)
    specs_by_idx = {s.model_idx: s for s in specs}
    edges = build_edges_for_model(specs, config=pitch_cfg)

    stabilizer = HomographyStabilizer(
        max_jump_px=float(homo_cfg.get("max_jump_px", 35.0)),
        max_geom_err_m=float(homo_cfg.get("max_geom_err_m", 2.5)),
        max_hold_frames=int(homo_cfg.get("max_hold_frames", 2)),
        h_ema_alpha=float(homo_cfg.get("h_ema_alpha", 0.45)),
        kpt_ema_alpha=float(homo_cfg.get("kpt_ema_alpha", 0.45)),
        frame_stride=stride,
    )

    video_info = sv.VideoInfo.from_video_path(video_path)
    total_frames = (
        min(video_info.total_frames, max_frames)
        if (max_frames and video_info.total_frames)
        else (max_frames or video_info.total_frames)
    )

    ball_raw_csv = ball_dir / "detections_raw.csv"
    player_raw_csv = player_dir / "detections_player.csv"
    homo_csv = homo_dir / "keypoints_homography.csv"
    proj_csv = combined_dir / "projections_2d.csv"

    frames_data: list[dict[str, Any]] = []
    start_t = time.perf_counter()

    # =========================================================================
    # PASADA 1: Lectura única acelerada (ThreadedOpenCVReader) + 3 modelos YOLO
    # =========================================================================
    print("[COMBINED Pasada 1/2] Inferencia conjunta (ball + player + homography)...", flush=True)
    with ThreadedOpenCVReader(video_path, max_frames=max_frames, stride=stride) as reader, open(
        ball_raw_csv, mode="w", newline="", encoding="utf-8"
    ) as f_ball, open(player_raw_csv, mode="w", newline="", encoding="utf-8") as f_player:
        w_ball = csv.writer(f_ball)
        w_ball.writerow(["frame", "class_id", "confidence", "x1", "y1", "x2", "y2", "cx", "cy", "width", "height"])
        w_player = csv.writer(f_player)
        w_player.writerow(["frame", "class_id", "confidence", "x1", "y1", "x2", "y2", "cx", "cy", "width", "height"])

        for frame_idx, frame in reader:
            scene_cut = stabilizer.detect_scene_cut(frame)

            # 1) Ball
            res_b = ball_model(frame, imgsz=imgsz, conf=base_conf, classes=[ball_class_id], device=device, verbose=False)[0]
            det_b = sv.Detections.from_ultralytics(res_b)
            for i, (x1, y1, x2, y2) in enumerate(det_b.xyxy):
                cls_id = int(det_b.class_id[i]) if det_b.class_id is not None else ball_class_id
                conf = float(det_b.confidence[i]) if det_b.confidence is not None else 0.0
                w_ball.writerow([
                    frame_idx, cls_id, f"{conf:.4f}",
                    f"{x1:.2f}", f"{y1:.2f}", f"{x2:.2f}", f"{y2:.2f}",
                    f"{(x1 + x2) / 2.0:.2f}", f"{(y1 + y2) / 2.0:.2f}",
                    f"{x2 - x1:.2f}", f"{y2 - y1:.2f}",
                ])

            # 2) Player
            res_p = player_model(frame, imgsz=imgsz, conf=player_conf, classes=player_classes, device=device, verbose=False)[0]
            det_p = sv.Detections.from_ultralytics(res_p)
            for i, (x1, y1, x2, y2) in enumerate(det_p.xyxy):
                cls_id = int(det_p.class_id[i]) if det_p.class_id is not None else -1
                if cls_id in player_exclude:
                    continue
                conf = float(det_p.confidence[i]) if det_p.confidence is not None else 0.0
                w_player.writerow([
                    frame_idx, cls_id, f"{conf:.4f}",
                    f"{x1:.2f}", f"{y1:.2f}", f"{x2:.2f}", f"{y2:.2f}",
                    f"{(x1 + x2) / 2.0:.2f}", f"{(y1 + y2) / 2.0:.2f}",
                    f"{x2 - x1:.2f}", f"{y2 - y1:.2f}",
                ])

            # 3) Homography
            res_h = homo_model(frame, imgsz=imgsz, conf=homo_conf, device=device, verbose=False)[0]
            raw_kpts: list[dict[str, Any]] = []
            if res_h.keypoints is not None and len(res_h.keypoints.data) > 0:
                kpts_data = res_h.keypoints.data[0].cpu().numpy()
                for idx, (x_px, y_px, k_conf) in enumerate(kpts_data):
                    if idx >= len(specs) or float(k_conf) < kpt_conf_thresh:
                        continue
                    spec = specs[idx]
                    raw_kpts.append({
                        "keypoint_idx": spec.model_idx,
                        "roboflow_id": spec.roboflow_id,
                        "keypoint_name": spec.name,
                        "confidence": float(k_conf),
                        "det_x_px": float(x_px),
                        "det_y_px": float(y_px),
                        "raw_x_px": float(x_px),
                        "raw_y_px": float(y_px),
                        "real_x_m": spec.x_m,
                        "real_y_m": spec.y_m,
                        "proj_x_m": None,
                        "proj_y_m": None,
                        "real_x_px": None,
                        "real_y_px": None,
                        "dist_m": None,
                        "is_inlier": False,
                        "is_outlier": False,
                        "source": "detected",
                        "color_bgr": spec.color_bgr,
                    })

            active_kpts, outlier_kpts = stabilizer.update_keypoints(frame_idx, raw_kpts, specs_by_idx)
            if len(active_kpts) >= 4:
                src_px = np.array([[r["det_x_px"], r["det_y_px"]] for r in active_kpts], dtype=np.float32)
                dst_m = np.array([[r["real_x_m"], r["real_y_m"]] for r in active_kpts], dtype=np.float32)
                h_cand, _ = compute_homography(src_px, dst_m, ransac_thresh_m=ransac_thresh_m, refine_inliers=True)
                stabilizer.stabilize_homography(frame_idx, h_cand, frame.shape[:2])

            frames_data.append({
                "frame_idx": frame_idx,
                "scene_cut": scene_cut,
                "active_records": active_kpts,
                "outlier_records": outlier_kpts,
                "h_matrix": None,
            })

            processed = len(frames_data)
            if processed % log_interval == 0 or (total_frames and frame_idx + 1 >= total_frames):
                elapsed = time.perf_counter() - start_t
                fps = processed / elapsed if elapsed > 0 else 0.0
                pct = ((frame_idx + 1) / total_frames) * 100 if total_frames else 0.0
                print(f"[COMBINED Pasada 1/2] Frame {frame_idx + 1}/{total_frames} ({pct:.1f}%) | {fps:.2f} FPS", flush=True)

    # =========================================================================
    # PASADA 2: Postprocesamiento de los 3 modelos
    # =========================================================================
    print("[COMBINED Pasada 2/2] Postprocesando balón, jugadores y homografía (EMA doble pasado)...", flush=True)

    # 1) Ball postprocess (sin render individual)
    cfg_ball_pp = copy.deepcopy(cfg)
    cfg_ball_pp["task_output_dir"] = str(ball_dir)
    cfg_ball_pp.setdefault("ball", {}).setdefault("postprocess", {})["render_video"] = False
    ball_pp_metrics = run_ball_postprocess(cfg_ball_pp, ball_raw_csv)

    # 2) Player postprocess (sin render individual)
    cfg_player_pp = copy.deepcopy(cfg)
    cfg_player_pp["task_output_dir"] = str(player_dir)
    cfg_player_pp.setdefault("player", {}).setdefault("postprocess", {})["render_video"] = False
    player_pp_metrics = run_player_postprocess(cfg_player_pp, player_raw_csv)

    # 3) Homography double-pass EMA + CSV
    stabilizer.apply_double_pass_ema(frames_data, specs_by_idx, ransac_thresh_m=ransac_thresh_m)

    h_by_frame: dict[int, np.ndarray | None] = {}
    last_valid_h: np.ndarray | None = None
    last_valid_idx = -999
    with open(homo_csv, mode="w", newline="", encoding="utf-8") as f_h:
        w_h = csv.writer(f_h)
        w_h.writerow([
            "frame", "keypoint_idx", "roboflow_id", "keypoint_name", "confidence",
            "det_x_px", "det_y_px", "real_x_m", "real_y_m", "proj_x_m", "proj_y_m",
            "dist_m", "homography_valid", "num_kpts_frame", "raw_x_px", "raw_y_px",
            "real_x_px", "real_y_px", "is_inlier", "is_outlier", "source",
        ])
        for fd in frames_data:
            fr = fd["frame_idx"]
            if fd["scene_cut"]:
                last_valid_h = None
            h_mat = fd["h_matrix"]
            if h_mat is not None:
                last_valid_h = h_mat
                last_valid_idx = fr
            elif last_valid_h is not None and (fr - last_valid_idx) <= max(6, 3 * stride):
                h_mat = last_valid_h
            h_by_frame[fr] = h_mat
            h_valid = h_mat is not None
            n_k = len(fd["active_records"])
            for r in fd["active_records"] + fd["outlier_records"]:
                w_h.writerow([
                    fr, r["keypoint_idx"], r["roboflow_id"], r["keypoint_name"], f"{r['confidence']:.4f}",
                    f"{r['det_x_px']:.2f}", f"{r['det_y_px']:.2f}", f"{r['real_x_m']:.2f}", f"{r['real_y_m']:.2f}",
                    f"{r['proj_x_m']:.2f}" if r["proj_x_m"] is not None else "",
                    f"{r['proj_y_m']:.2f}" if r["proj_y_m"] is not None else "",
                    f"{r['dist_m']:.4f}" if r["dist_m"] is not None else "",
                    h_valid, n_k, f"{r['raw_x_px']:.2f}", f"{r['raw_y_px']:.2f}",
                    f"{r['real_x_px']:.2f}" if r.get("real_x_px") is not None else "",
                    f"{r['real_y_px']:.2f}" if r.get("real_y_px") is not None else "",
                    r.get("is_inlier", False), r.get("is_outlier", False), r.get("source", "detected"),
                ])

    # =========================================================================
    # PROYECCIÓN 2D + RENDER FINAL (ThreadedOpenCVReader + supervision)
    # =========================================================================
    players_by_f = _load_clean_players(Path(player_pp_metrics["csv_clean"]))
    ball_by_f = _load_clean_ball(Path(ball_pp_metrics["csv_clean"]))
    ball_2d_by_f, detected_arcs = _flatten_ball_for_2d(ball_by_f, h_by_frame)
    print(f"[COMBINED] Parábolas aéreas proyectadas al suelo 2D ({len(detected_arcs)}): {detected_arcs}", flush=True)

    vid_w, vid_h = 960, 540
    canvas_w, canvas_h = 840, 540
    margin_x, margin_top, margin_bot = 35, 55, 25
    pitch_w = canvas_w - 2 * margin_x
    pitch_h = canvas_h - margin_top - margin_bot
    length_m = pitch_cfg.length / 100.0
    width_m = pitch_cfg.width / 100.0
    base_pitch = _draw_pitch_2d(canvas_w, canvas_h, margin_x, margin_top, margin_bot, pitch_cfg)

    profile_name = cfg.get("name", "run")
    videos_dir = Path(cfg.get("videos_output_dir", combined_dir))
    videos_dir.mkdir(parents=True, exist_ok=True)
    video_output = videos_dir / f"combined_2d_{profile_name}.mp4"

    out_info = sv.VideoInfo(
        width=vid_w + canvas_w,
        height=canvas_h,
        fps=max(1, round(video_info.fps / stride)) if video_info.fps else 30,
        total_frames=len(frames_data),
    )

    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_scale=0.45, text_thickness=1, text_padding=3)
    ball_trail: deque[tuple[int, int]] = deque(maxlen=15)

    projected_players = 0
    projected_balls = 0
    frames_with_h = 0

    print(f"[COMBINED] Proyectando en plano 2D y renderizando en {video_output}...", flush=True)
    with ThreadedOpenCVReader(video_path, max_frames=max_frames, stride=stride) as reader, sv.VideoSink(
        str(video_output), video_info=out_info
    ) as sink, open(proj_csv, mode="w", newline="", encoding="utf-8") as f_proj:
        w_proj = csv.writer(f_proj)
        w_proj.writerow([
            "frame", "entity_type", "track_id", "class_id", "source",
            "confidence", "det_x_px", "det_y_px", "pitch_x_m", "pitch_y_m", "homography_valid",
        ])

        for frame_idx, frame in reader:
            p_list = players_by_f.get(frame_idx, [])
            b = ball_by_f.get(frame_idx)
            h_mat = h_by_frame.get(frame_idx)
            h_valid = h_mat is not None
            if h_valid:
                frames_with_h += 1

            panel = base_pitch.copy()

            # Proyectar jugadores (pies: cx, y2) al plano 2D
            if h_valid and p_list:
                feet_px = np.array([[p["cx"], p["foot_y"]] for p in p_list], dtype=np.float32)
                pts_m = project_points(h_mat, feet_px)
                for p, (xm, ym) in zip(p_list, pts_m):
                    if not (np.isfinite(xm) and np.isfinite(ym)):
                        continue
                    projected_players += 1
                    w_proj.writerow([
                        frame_idx, "player", p["track_id"], p["class_id"], p["source"],
                        f"{p['confidence']:.4f}", f"{p['cx']:.2f}", f"{p['foot_y']:.2f}",
                        f"{xm:.2f}", f"{ym:.2f}", True,
                    ])
                    nx = float(np.clip(xm / length_m, 0.0, 1.0))
                    ny = float(np.clip(ym / width_m, 0.0, 1.0))
                    px = int(round(margin_x + nx * pitch_w))
                    py = int(round(margin_top + ny * pitch_h))
                    col = _color_for_player(p["class_id"], p["track_id"])
                    cv2.circle(panel, (px, py), 7, col, -1, cv2.LINE_AA)
                    cv2.circle(panel, (px, py), 7, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.putText(panel, str(p["track_id"]), (px + 8, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 240, 240), 1, cv2.LINE_AA)

            # Proyectar balón al plano 2D (usando trayectoria aplanada en parábolas)
            b_2d = ball_2d_by_f.get(frame_idx)
            ball_status = "MISSING"
            ball_hud_col = (0, 0, 255)
            ball_drawn = False
            if b_2d is not None:
                ball_status = b_2d["source"]
                ball_hud_col = (0, 200, 255) if ball_status == "aerial_proj" else (
                    (0, 255, 0) if ball_status in ("observed", "rescued_low_conf") else (0, 220, 255)
                )
                b_m = None
                if b_2d.get("pitch_m") is not None:
                    b_m = np.array(b_2d["pitch_m"], dtype=np.float32)
                elif h_valid:
                    cand_m = project_points(h_mat, np.array([[b_2d["cx"], b_2d["cy"]]], dtype=np.float32))[0]
                    if np.all(np.isfinite(cand_m)):
                        b_m = cand_m

                if b_m is not None:
                    projected_balls += 1
                    w_proj.writerow([
                        frame_idx, "ball", 0, 0, b_2d["source"],
                        f"{b_2d['confidence']:.4f}", f"{b_2d['cx']:.2f}", f"{b_2d['cy']:.2f}",
                        f"{b_m[0]:.2f}", f"{b_m[1]:.2f}", h_valid,
                    ])
                    bx = int(round(margin_x + float(np.clip(b_m[0] / length_m, 0.0, 1.0)) * pitch_w))
                    by = int(round(margin_top + float(np.clip(b_m[1] / width_m, 0.0, 1.0)) * pitch_h))
                    ball_trail.append((bx, by))
                    ball_drawn = True

            for i in range(1, len(ball_trail)):
                alpha = i / len(ball_trail)
                cv2.line(panel, ball_trail[i - 1], ball_trail[i], (int(60 * alpha), int(210 * alpha), int(255 * alpha)), 2, cv2.LINE_AA)
            if ball_trail and ball_drawn:
                z_norm = float(b_2d.get("z_norm", 0.0)) if b_2d is not None else 0.0
                radius = int(round(5 + 4 * z_norm))
                b_col = (0, 200, 255) if ball_status == "aerial_proj" else (255, 255, 255)
                cv2.circle(panel, ball_trail[-1], radius, b_col, -1, cv2.LINE_AA)
                cv2.circle(panel, ball_trail[-1], radius + 1, (0, 0, 0), 1, cv2.LINE_AA)

            h_txt = "H: OK" if h_valid else "H: N/A"
            cv2.putText(panel, f"Jugadores: {len(p_list)} | Balon: {ball_status} | {h_txt}", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.54, ball_hud_col, 2, cv2.LINE_AA)
            cv2.putText(panel, "Plano 2D (105m x 68m)", (canvas_w - 190, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 190, 200), 1, cv2.LINE_AA)

            left = _annotate_left_panel_sv(
                frame=frame,
                frame_idx=frame_idx,
                players=p_list,
                ball=b,
                box_annotator=box_annotator,
                label_annotator=label_annotator,
                h_matrix=h_mat,
                specs=specs,
                edges=edges,
                vid_w=vid_w,
                vid_h=vid_h,
            )
            sink.write_frame(np.hstack([left, panel]))

    elapsed_total = time.perf_counter() - start_t
    return {
        "video_2d_combined": str(video_output),
        "csv_projections_2d": str(proj_csv),
        "csv_homography": str(homo_csv),
        "processed_frames": len(frames_data),
        "frames_with_valid_homography": frames_with_h,
        "projected_players": projected_players,
        "projected_balls": projected_balls,
        "ball_postprocess": ball_pp_metrics,
        "player_postprocess": player_pp_metrics,
        "elapsed_s": round(elapsed_total, 2),
        "fps": round(len(frames_data) / elapsed_total, 2) if elapsed_total > 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline combinado 2D (ball + player + homography)")
    parser.add_argument("--config", required=True, help="Ruta al YAML (pt.yaml, engine.yaml, openvino.yaml)")
    parser.add_argument("--video", default=None, help="Override ruta del video")
    parser.add_argument("--output-dir", default=None, help="Override directorio de salida")
    parser.add_argument("--max-frames", type=int, default=None, help="Límite de frames (-1 para todo)")
    parser.add_argument("--frame-stride", "--stride", dest="frame_stride", type=int, default=None, help="Cada N frames")
    parser.add_argument("--device", default=None, help="Dispositivo (0, cpu, etc.)")
    args = parser.parse_args()

    cfg = load_config(
        config_path=args.config,
        task="all",
        video_override=args.video,
        output_dir_override=args.output_dir,
        max_frames_override=args.max_frames,
        device_override=args.device,
        frame_stride_override=args.frame_stride,
    )
    metrics = run_combined_2d_pipeline(cfg)
    metrics_path = Path(cfg["task_output_dir"]) / "metrics.json"
    with open(metrics_path, mode="w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
