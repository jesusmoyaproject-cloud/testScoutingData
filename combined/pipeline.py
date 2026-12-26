"""Pipeline combinado de 3 modelos (balón, jugadores, homografía) proyectados en plano 2D.

Mantiene las 2 pasadas para los 3 módulos con umbrales independientes por proyecto:
- Pasada 1: lectura única acelerada con ThreadedOpenCVReader + inferencia YOLO (ball, player, homography)
  con homografía estabilizada en tiempo real mediante Doble Pasada + Flujo Óptico LK + EMA.
- Pasada 2: postprocesamiento de balón (Kalman+Viterbi+PCHIP) y jugadores (Kalman+Hungarian+PCHIP),
  seguido de proyección de jugadores y balón en plano 2D FIFA (105m x 68m) + video y CSVs unificados.
"""

import argparse
import copy
import csv
import json
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from scipy.signal import medfilt, savgol_filter
import supervision as sv
from ultralytics import YOLO

from ball.postprocess import run_ball_postprocess
from common.config_loader import load_config
from common.video_reader import ThreadedOpenCVReader
from homography.config import HomographyConfig
from homography.geometry import (
    ViewTransformer,
    pitch_polylines,
    project_h,
    solve_homography_two_pass,
)
from homography.infer import (
    SECONDARY_KPT_IDS,
    ThreadedVideoWriter,
    _extract_first_keypoints,
    infer_model_format,
    resolve_execution_device,
)
from homography.pitch_config import (
    CONFIG,
    KEYPOINT_DICT,
    MODEL_KEYPOINT_LABELS,
    MODEL_VERTICES,
    SoccerPitchConfiguration,
)
from homography.ptz_pipeline import FrameKeypointDetections, solve_ptz_homography_sequence
from homography.stabilizer import OpticalFlowEMAStabilizer
from homography.visualizer import ExpandedPerspectiveRenderer
from player.postprocess import run_player_postprocess
from player.team_classifier import TeamColorClassifier, fit_team_classifier_from_video


def _draw_pitch_lines_2d(
    img: np.ndarray,
    margin_x: int,
    margin_top: int,
    pitch_w: int,
    pitch_h: int,
    pitch_cfg: SoccerPitchConfiguration,
    line_col: tuple[int, int, int] = (165, 165, 165),
    thickness: int = 1,
) -> None:
    """Dibuja únicamente las líneas FIFA sobre un lienzo 2D existente."""
    length_m = pitch_cfg.length / 100.0
    width_m = pitch_cfg.width / 100.0
    sx = pitch_w / length_m
    sy = pitch_h / width_m

    def to_px(xm: float, ym: float) -> tuple[int, int]:
        return (int(round(margin_x + xm * sx)), int(round(margin_top + ym * sy)))

    # Contorno y línea media
    cv2.rectangle(img, to_px(0.0, 0.0), to_px(length_m, width_m), line_col, thickness, cv2.LINE_AA)
    cv2.line(img, to_px(length_m / 2.0, 0.0), to_px(length_m / 2.0, width_m), line_col, thickness, cv2.LINE_AA)

    # Círculo central y punto central
    center_px = to_px(length_m / 2.0, width_m / 2.0)
    r_px_x = int(round((pitch_cfg.centre_circle_radius / 100.0) * sx))
    r_px_y = int(round((pitch_cfg.centre_circle_radius / 100.0) * sy))
    cv2.ellipse(img, center_px, (r_px_x, r_px_y), 0, 0, 360, line_col, thickness, cv2.LINE_AA)
    cv2.circle(img, center_px, 2, line_col, -1, cv2.LINE_AA)

    # Áreas grandes, áreas chicas, puntos penales y arcos D
    pb_l = pitch_cfg.penalty_box_length / 100.0
    pb_w = pitch_cfg.penalty_box_width / 100.0
    gb_l = pitch_cfg.goal_box_length / 100.0
    gb_w = pitch_cfg.goal_box_width / 100.0
    ps_d = pitch_cfg.penalty_spot_distance / 100.0
    r_m = pitch_cfg.centre_circle_radius / 100.0

    cv2.rectangle(img, to_px(0.0, (width_m - pb_w) / 2.0), to_px(pb_l, (width_m + pb_w) / 2.0), line_col, thickness, cv2.LINE_AA)
    cv2.rectangle(img, to_px(length_m - pb_l, (width_m - pb_w) / 2.0), to_px(length_m, (width_m + pb_w) / 2.0), line_col, thickness, cv2.LINE_AA)
    cv2.rectangle(img, to_px(0.0, (width_m - gb_w) / 2.0), to_px(gb_l, (width_m + gb_w) / 2.0), line_col, thickness, cv2.LINE_AA)
    cv2.rectangle(img, to_px(length_m - gb_l, (width_m - gb_w) / 2.0), to_px(length_m, (width_m + gb_w) / 2.0), line_col, thickness, cv2.LINE_AA)
    cv2.circle(img, to_px(ps_d, width_m / 2.0), 2, line_col, -1, cv2.LINE_AA)
    cv2.circle(img, to_px(length_m - ps_d, width_m / 2.0), 2, line_col, -1, cv2.LINE_AA)

    d_diff = pb_l - ps_d
    if 0.0 < d_diff < r_m:
        ang_deg = float(np.degrees(np.arccos(d_diff / r_m)))
        cv2.ellipse(img, to_px(ps_d, width_m / 2.0), (r_px_x, r_px_y), 0, -ang_deg, ang_deg, line_col, thickness, cv2.LINE_AA)
        cv2.ellipse(
            img,
            to_px(length_m - ps_d, width_m / 2.0),
            (r_px_x, r_px_y),
            0,
            180.0 - ang_deg,
            180.0 + ang_deg,
            line_col,
            thickness,
            cv2.LINE_AA,
        )


def _draw_pitch_2d(
    canvas_w: int,
    canvas_h: int,
    margin_x: int,
    margin_top: int,
    margin_bot: int,
    pitch_cfg: SoccerPitchConfiguration,
) -> np.ndarray:
    """Dibuja una cancha 2D estilo táctico limpio (fondo blanco, líneas grises FIFA 105m x 68m)."""
    img = np.full((canvas_h, canvas_w, 3), (255, 255, 255), dtype=np.uint8)
    pw = canvas_w - 2 * margin_x
    ph = canvas_h - margin_top - margin_bot

    # Interior de cancha blanco ligeramente cálido
    cv2.rectangle(img, (margin_x, margin_top), (margin_x + pw, margin_top + ph), (251, 252, 250), -1)

    _draw_pitch_lines_2d(img, margin_x, margin_top, pw, ph, pitch_cfg, line_col=(165, 165, 165), thickness=1)

    # Barra superior HUD clara y minimalista
    cv2.rectangle(img, (0, 0), (canvas_w, margin_top - 10), (246, 247, 249), -1)
    cv2.line(img, (0, margin_top - 10), (canvas_w, margin_top - 10), (220, 222, 226), 1)
    return img


def _color_for_player(class_id: int, track_id: int) -> tuple[int, int, int]:
    """Color consistente BGR según rol (portero/árbitro) o track_id."""
    if class_id == 1:
        return (0, 215, 255)   # Portero: amarillo
    if class_id == 3:
        return (0, 140, 255)   # Árbitro: naranja
    hue = (abs(track_id) * 47) % 180
    hsv = np.uint8([[[hue, 220, 235]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


def _load_players_csv(csv_path: Path, is_clean: bool) -> dict[int, list[dict[str, Any]]]:
    by_frame: dict[int, list[dict[str, Any]]] = {}
    with open(csv_path, mode="r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fr = int(row["frame"])
            by_frame.setdefault(fr, []).append({
                "track_id": int(row["track_id"]) if is_clean else -1,
                "class_id": int(row["class_id"]),
                "source": row["source"] if is_clean else "raw",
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


def _load_ball_csv(csv_path: Path, is_clean: bool) -> dict[int, dict[str, Any]]:
    by_frame: dict[int, dict[str, Any]] = {}
    with open(csv_path, mode="r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fr = int(row["frame"])
            conf = float(row["confidence"])
            if not is_clean and fr in by_frame and conf <= by_frame[fr]["confidence"]:
                continue
            by_frame[fr] = {
                "source": row["source"] if is_clean else "raw",
                "confidence": conf,
                "x1": float(row["x1"]),
                "y1": float(row["y1"]),
                "x2": float(row["x2"]),
                "y2": float(row["y2"]),
                "cx": float(row["cx"]),
                "cy": float(row["cy"]),
            }
    return by_frame


def _detect_aerial_arcs(
    ball_by_f: dict[int, dict[str, Any]],
    f2p_by_frame: Optional[dict[int, Optional[ViewTransformer]]] = None,
    fps: float = 30.0,
    min_rise_px: float = 28.0,
    min_vert_speed_px_s: float = 28.0,
    min_total_speed_px_s: float = 50.0,
    min_dur_s: float = 0.30,
    max_dur_s: float = 7.5,
    min_parabola_r2: float = 0.62,
    min_pitch_dist_m: float = 5.0,
    min_pitch_bow_y_m: float = 2.5,
) -> list[tuple[int, int, str]]:
    """
    Detecta trayectorias aéreas reales del balón para proyectarlas en línea recta en 2D:
      0) Parábolas divididas en el ápice (`stitched_parabola`): cuando el balón sube hacia
         las gradas, se pierde temporalmente y reaparece cayendo; une despegue -> aterrizaje
         en una sola línea recta 2D sin arquear hacia la banda superior.
      1) Parábolas cerradas dentro de un tramo continuo (`closed`) validadas por ajuste
         parabólico gravitacional (a > 0, R² >= min_parabola_r2) y arqueo 2D.
      2) Remates/despejes ascendentes abiertos (`open_shot`) que salen del campo sin caer.
    """
    if len(ball_by_f) < 15:
        return []

    eff_fps = max(float(fps), 15.0)
    min_dur = max(10, int(round(min_dur_s * eff_fps)))
    max_dur = max(60, int(round(max_dur_s * eff_fps)))
    max_half = max(40, int(round(4.0 * eff_fps)))
    max_open_dur = max(30, int(round(2.5 * eff_fps)))
    max_stitch_gap = max(25, int(round(2.5 * eff_fps)))
    min_vert_speed = min_vert_speed_px_s / eff_fps
    min_total_speed = min_total_speed_px_s / eff_fps
    win = max(7, int(round(0.25 * eff_fps)))
    max_run_gap = max(12, int(round(0.35 * eff_fps)))

    frames = sorted(ball_by_f.keys())
    runs: list[list[int]] = [[frames[0]]]
    for fr in frames[1:]:
        if fr - runs[-1][-1] > max_run_gap:
            runs.append([fr])
        else:
            runs[-1].append(fr)

    kernel = np.ones(9, dtype=np.float64) / 9.0
    run_info: list[tuple[list[int], np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]] = []
    for run in runs:
        f_arr = np.array(run, dtype=np.float64)
        cx_arr = np.array([ball_by_f[f]["cx"] for f in run], dtype=np.float64)
        cy_arr = np.array([ball_by_f[f]["cy"] for f in run], dtype=np.float64)
        all_f = np.arange(run[0], run[-1] + 1, dtype=np.float64)
        cx_full = np.interp(all_f, f_arr, cx_arr)
        cy_full = np.interp(all_f, f_arr, cy_arr)
        cx_smooth = np.convolve(np.pad(cx_full, 4, mode="edge"), kernel, mode="valid")
        cy_smooth = np.convolve(np.pad(cy_full, 4, mode="edge"), kernel, mode="valid")

        px_m_full: Optional[np.ndarray] = None
        py_m_full: Optional[np.ndarray] = None
        if f2p_by_frame is not None:
            valid_f_m: list[float] = []
            valid_x_m: list[float] = []
            valid_y_m: list[float] = []
            for f in run:
                pm = _project_px_to_m(f2p_by_frame.get(f), ball_by_f[f]["cx"], ball_by_f[f]["cy"])
                if pm is not None:
                    valid_f_m.append(float(f))
                    valid_x_m.append(float(pm[0]))
                    valid_y_m.append(float(pm[1]))
            if len(valid_f_m) >= 5:
                px_m_full = np.interp(all_f, np.array(valid_f_m), np.array(valid_x_m))
                py_m_full = np.interp(all_f, np.array(valid_f_m), np.array(valid_y_m))

        run_info.append((run, all_f, cx_smooth, cy_smooth, px_m_full, py_m_full))

    arcs: list[tuple[int, int, str]] = []

    # 0) Unir parábolas partidas en el ápice (tramo k termina subiendo -> hueco -> tramo k+1 empieza cayendo)
    for r_i in range(len(run_info) - 1):
        run1, af1, _, cy1, _, _ = run_info[r_i]
        run2, af2, _, cy2, _, _ = run_info[r_i + 1]
        gap = int(run2[0] - run1[-1])
        if gap > max_stitch_gap or len(af1) < min_dur or len(af2) < min_dur:
            continue

        n1 = len(af1)
        s1 = n1 - 1
        while s1 > 0 and (n1 - 1 - s1) < max_half:
            if cy1[s1 - 1] < cy1[s1] - 0.15 and (cy1[s1] - cy1[-1]) >= 45.0:
                break
            s1 -= 1
        rise1 = float(cy1[s1] - cy1[-1])

        n2 = len(af2)
        e2 = 0
        while e2 < n2 - 1 and e2 < max_half:
            if cy2[e2 + 1] < cy2[e2] - 0.15 and (cy2[e2] - cy2[0]) >= 45.0:
                break
            e2 += 1
        drop2 = float(cy2[e2] - cy2[0])

        if rise1 >= 45.0 and drop2 >= 45.0:
            v1 = rise1 / max(1, n1 - 1 - s1)
            v2 = drop2 / max(1, e2)
            if v1 >= min_vert_speed and v2 >= min_vert_speed:
                fs = min(run1, key=lambda fr: abs(fr - int(af1[s1])))
                fe = min(run2, key=lambda fr: abs(fr - int(af2[e2])))
                if fe > fs and not any(not (fe < a[0] or fs > a[1]) for a in arcs):
                    arcs.append((fs, fe, "stitched_parabola"))

    # 1) Parábolas cerradas y remates abiertos dentro de cada tramo continuo
    for run, all_f, cx_smooth, cy_smooth, px_m_full, py_m_full in run_info:
        n = len(all_f)
        if n < min_dur:
            continue

        i = win
        while i < n - win:
            if cy_smooth[i] <= np.min(cy_smooth[i - win : i + win + 1]):
                s = i - 1
                while s > 0 and (i - s) < max_half:
                    if cy_smooth[s - 1] < cy_smooth[s] - 0.15 and (cy_smooth[s] - cy_smooth[i]) >= min_rise_px:
                        break
                    s -= 1

                e = i + 1
                while e < n - 1 and (e - i) < max_half:
                    if cy_smooth[e + 1] < cy_smooth[e] - 0.15 and (cy_smooth[e] - cy_smooth[i]) >= min_rise_px:
                        break
                    e += 1

                dur = e - s
                rise_up = float(cy_smooth[s] - cy_smooth[i])
                drop_down = float(cy_smooth[e] - cy_smooth[i])
                if (
                    min_dur <= dur <= max_dur
                    and rise_up >= min_rise_px
                    and drop_down >= min_rise_px
                    and (rise_up / max(1, i - s)) >= min_vert_speed
                    and (drop_down / max(1, e - i)) >= min_vert_speed
                ):
                    t = np.arange(dur + 1, dtype=np.float64)
                    seg_y = cy_smooth[s : e + 1]
                    coeffs = np.polyfit(t, seg_y, 2)
                    pred_y = np.polyval(coeffs, t)
                    ss_res = float(np.sum((seg_y - pred_y) ** 2))
                    ss_tot = float(np.sum((seg_y - np.mean(seg_y)) ** 2))
                    r2 = 1.0 - ss_res / max(ss_tot, 1e-6)
                    med_spd = float(np.median(np.hypot(np.diff(cx_smooth[s : e + 1]), np.diff(cy_smooth[s : e + 1]))))

                    pitch_ok = True
                    if px_m_full is not None and py_m_full is not None:
                        dist_m = float(np.hypot(px_m_full[e] - px_m_full[s], py_m_full[e] - py_m_full[s]))
                        u = t / float(dur)
                        lin_y = py_m_full[s] + u * (py_m_full[e] - py_m_full[s])
                        bow_y_m = float(np.min(py_m_full[s : e + 1] - lin_y))
                        pitch_ok = (dist_m >= min_pitch_dist_m) and (bow_y_m <= -min_pitch_bow_y_m)

                    if coeffs[0] > 0.0 and r2 >= min_parabola_r2 and med_spd >= min_total_speed and pitch_ok:
                        f_start, f_end = int(all_f[s]), int(all_f[e])
                        near_s = min(run, key=lambda fr: abs(fr - f_start))
                        near_e = min(run, key=lambda fr: abs(fr - f_end))
                        if near_e > near_s and not any(not (near_e < a[0] or near_s > a[1]) for a in arcs):
                            arcs.append((near_s, near_e, "closed"))
                            i = e + win
                            continue
            i += 1

        # 2) Remates/despejes ascendentes abiertos al final del segmento (salen por encima del arco/campo)
        end_idx = n - 1
        s = end_idx - 1
        while s > 0 and (end_idx - s) < max_open_dur:
            step_dy = cy_smooth[s] - cy_smooth[s + 1]
            step_spd = float(np.hypot(cx_smooth[s + 1] - cx_smooth[s], cy_smooth[s + 1] - cy_smooth[s]))
            if step_dy < -0.5 or (step_spd < min_total_speed * 0.5 and (cy_smooth[s] - cy_smooth[end_idx]) >= 60.0):
                break
            s -= 1

        dur_open = end_idx - s
        rise_open = float(cy_smooth[s] - cy_smooth[end_idx])
        if min_dur <= dur_open <= max_open_dur and rise_open >= 60.0:
            v_up = rise_open / max(1, dur_open)
            med_spd = float(np.median(np.hypot(np.diff(cx_smooth[s : end_idx + 1]), np.diff(cy_smooth[s : end_idx + 1]))))
            if v_up >= (50.0 / eff_fps) and med_spd >= (130.0 / eff_fps):
                f_start, f_end = int(all_f[s]), int(all_f[end_idx])
                near_s = min(run, key=lambda fr: abs(fr - f_start))
                near_e = min(run, key=lambda fr: abs(fr - f_end))
                if near_e > near_s and not any(not (near_e < a[0] or near_s > a[1]) for a in arcs):
                    arcs.append((near_s, near_e, "open_shot"))

    arcs.sort(key=lambda item: item[0])
    return arcs


def _project_px_to_m(vt_f2p: Optional[ViewTransformer], x_px: float, y_px: float) -> Optional[np.ndarray]:
    if vt_f2p is None:
        return None
    pt_cm = vt_f2p.transform_points(np.array([[x_px, y_px]], dtype=np.float32))[0]
    if not np.all(np.isfinite(pt_cm)):
        return None
    return (pt_cm / 100.0).astype(np.float32)


def _smooth_player_2d_tracks(
    players_by_f: dict[int, list[dict[str, Any]]],
    f2p_by_frame: dict[int, Optional[ViewTransformer]],
    fps: float = 30.0,
    min_track_frames: int = 12,
) -> dict[tuple[int, int], tuple[float, float]]:
    """
    Pre-proyecta a todos los jugadores al plano 2D (metros) y aplica suavizado bidireccional
    (mediana 5 + Savitzky-Golay) por `track_id` para eliminar el parpadeo y vibración de pies.
    Retorna un mapa `(frame_idx, track_id) -> (xm_smooth, ym_smooth)`.
    """
    raw_tracks: dict[int, list[tuple[int, float, float]]] = {}
    for fr, p_list in players_by_f.items():
        vt = f2p_by_frame.get(fr)
        if vt is None or not p_list:
            continue
        feet_px = np.array([[p["cx"], p["foot_y"]] for p in p_list], dtype=np.float32)
        pts_m = vt.transform_points(feet_px) / 100.0
        for p, (xm, ym) in zip(p_list, pts_m):
            tid = int(p["track_id"])
            if tid >= 0 and np.isfinite(xm) and np.isfinite(ym):
                raw_tracks.setdefault(tid, []).append((fr, float(xm), float(ym)))

    eff_fps = max(float(fps), 15.0)
    sg_win = max(11, int(round(0.32 * eff_fps)) | 1)
    max_gap = max(8, int(round(0.30 * eff_fps)))
    smoothed: dict[tuple[int, int], tuple[float, float]] = {}

    for tid, pts in raw_tracks.items():
        if len(pts) < min_track_frames:
            continue
        pts.sort(key=lambda item: item[0])
        # Dividir en sub-tramos continuos si hay hueco temporal > max_gap
        runs: list[list[tuple[int, float, float]]] = [[pts[0]]]
        for item in pts[1:]:
            if item[0] - runs[-1][-1][0] > max_gap:
                runs.append([item])
            else:
                runs[-1].append(item)

        for run in runs:
            n = len(run)
            frs = [r[0] for r in run]
            xs = np.array([r[1] for r in run], dtype=np.float64)
            ys = np.array([r[2] for r in run], dtype=np.float64)

            if n >= 5:
                xs = medfilt(xs, kernel_size=5)
                ys = medfilt(ys, kernel_size=5)

            win = min(sg_win, n if n % 2 == 1 else n - 1)
            if win >= 5:
                xs = savgol_filter(xs, window_length=win, polyorder=2, mode="interp")
                ys = savgol_filter(ys, window_length=win, polyorder=2, mode="interp")

            for fr, xm_s, ym_s in zip(frs, xs, ys):
                smoothed[(fr, tid)] = (float(xm_s), float(ym_s))

    return smoothed


def _flatten_ball_for_2d(
    ball_by_f: dict[int, dict[str, Any]],
    f2p_by_frame: dict[int, Optional[ViewTransformer]],
    fps: float = 30.0,
    cam_pos_cm: Optional[np.ndarray] = None,
    approx_focal_px: float = 1500.0,
) -> tuple[dict[int, dict[str, Any]], list[tuple[int, int, str]]]:
    """
    Proyecta parábolas aéreas (cerradas, partidas en ápice y remates abiertos) en línea recta 2D.
    Para `open_shot`, corrige el paralaje de altura Z > 0 usando la posición 3D de cámara (Xc, Yc, Zc)
    para que la trayectoria 2D apunte hacia la dirección real (ej. el arco) y no hacia el córner.
    """
    arcs = _detect_aerial_arcs(ball_by_f, f2p_by_frame=f2p_by_frame, fps=fps)
    proj: dict[int, dict[str, Any]] = {f: dict(v, z_norm=0.0, pitch_m=None, arc_id=-1) for f, v in ball_by_f.items()}

    cam_m = (np.asarray(cam_pos_cm, dtype=np.float64) / 100.0) if cam_pos_cm is not None else np.array([52.5, 105.0, 20.0])

    for arc_idx, (f_start, f_end, arc_kind) in enumerate(arcs):
        b0, b1 = ball_by_f[f_start], ball_by_f[f_end]
        p0_m = _project_px_to_m(f2p_by_frame.get(f_start), b0["cx"], b0["cy"])
        p1_m = _project_px_to_m(f2p_by_frame.get(f_end), b1["cx"], b1["cy"])

        # En remates abiertos (open_shot), el balón en f_end sigue alto (Z > 0):
        # compensar el paralaje de altura proyectando el rayo de vuelta a la altura física Z_end.
        if arc_kind == "open_shot" and p0_m is not None and p1_m is not None and cam_m[2] > 3.0:
            rise_px = max(0.0, float(b0["cy"]) - float(b1["cy"]))
            dist_cam_m = float(np.linalg.norm([float(p0_m[0]) - cam_m[0], float(p0_m[1]) - cam_m[1], -cam_m[2]]))
            z_est_m = float(np.clip(rise_px * dist_cam_m / max(approx_focal_px, 400.0), 2.0, min(9.5, 0.42 * cam_m[2])))
            alpha = z_est_m / float(cam_m[2])
            p1_corr = np.array(
                [
                    (1.0 - alpha) * float(p1_m[0]) + alpha * float(cam_m[0]),
                    (1.0 - alpha) * float(p1_m[1]) + alpha * float(cam_m[1]),
                ],
                dtype=np.float32,
            )
            p1_m = p1_corr

        both_m_valid = p0_m is not None and p1_m is not None

        span = max(1, f_end - f_start)
        for f in range(f_start, f_end + 1):
            u = (f - f_start) / span
            z_norm = float(u) if arc_kind == "open_shot" else float(4.0 * u * (1.0 - u))
            base_b = ball_by_f.get(f, b0)
            entry = dict(base_b, source="aerial_proj", z_norm=z_norm, pitch_m=None, arc_id=arc_idx)
            if both_m_valid:
                xm = float(p0_m[0] + u * (p1_m[0] - p0_m[0]))
                ym = float(p0_m[1] + u * (p1_m[1] - p0_m[1]))
                entry["pitch_m"] = (xm, ym)
            else:
                entry["cx"] = float(b0["cx"] + u * (b1["cx"] - b0["cx"]))
                entry["cy"] = float(b0["cy"] + u * (b1["cy"] - b0["cy"]))
            proj[f] = entry

    return proj, arcs


def _draw_aerial_drop_lines(
    annotated: np.ndarray,
    aerial_trail_px: list[tuple[tuple[float, float], tuple[float, float]]],
) -> None:
    """Dibuja líneas verticales verdes desde el balón aéreo hasta su sombra en el césped (estilo broadcast 3D)."""
    if not aerial_trail_px:
        return

    n = len(aerial_trail_px)
    # Dibujar estela espaciada de líneas verticales anteriores
    step = max(1, n // 14)
    indices = list(range(0, n - 1, step))
    for k in indices:
        (bx, by), (sx, sy) = aerial_trail_px[k]
        p_ball = (int(round(bx)), int(round(by)))
        p_shad = (int(round(sx)), int(round(sy)))
        alpha = 0.25 + 0.55 * (k / max(1, n - 1))
        col = (int(50 * alpha), int(235 * alpha), int(70 * alpha))
        cv2.line(annotated, p_ball, p_shad, col, 1, cv2.LINE_AA)
        cv2.circle(annotated, p_ball, 3, col, -1, cv2.LINE_AA)

    # Línea vertical principal actual + aro en el balón + retícula de sombra en el césped
    (bx, by), (sx, sy) = aerial_trail_px[-1]
    p_ball = (int(round(bx)), int(round(by)))
    p_shad = (int(round(sx)), int(round(sy)))
    neon_green = (70, 255, 70)
    cv2.line(annotated, p_ball, p_shad, neon_green, 2, cv2.LINE_AA)
    cv2.circle(annotated, p_ball, 7, neon_green, 2, cv2.LINE_AA)
    # Retícula táctica de sombra sobre el suelo (elipse en perspectiva + 4 marcas)
    cv2.ellipse(annotated, p_shad, (14, 6), 0, 0, 360, neon_green, 2, cv2.LINE_AA)
    cv2.line(annotated, (p_shad[0] - 18, p_shad[1]), (p_shad[0] - 10, p_shad[1]), neon_green, 2, cv2.LINE_AA)
    cv2.line(annotated, (p_shad[0] + 10, p_shad[1]), (p_shad[0] + 18, p_shad[1]), neon_green, 2, cv2.LINE_AA)
    cv2.line(annotated, (p_shad[0], p_shad[1] - 9), (p_shad[0], p_shad[1] - 4), neon_green, 2, cv2.LINE_AA)
    cv2.line(annotated, (p_shad[0], p_shad[1] + 4), (p_shad[0], p_shad[1] + 9), neon_green, 2, cv2.LINE_AA)


def _annotate_left_panel_sv(
    frame: np.ndarray,
    frame_idx: int,
    players: list[dict[str, Any]],
    ball: dict[str, Any] | None,
    box_annotator: sv.BoxAnnotator,
    label_annotator: sv.LabelAnnotator,
    h_p2f: np.ndarray | None,
    wireframe_lines: list[np.ndarray],
    vid_w: int,
    vid_h: int,
    aerial_trail_px: Optional[list[tuple[tuple[float, float], tuple[float, float]]]] = None,
) -> np.ndarray:
    """Anota el frame original usando supervision (BoxAnnotator + LabelAnnotator) + wireframe de cancha."""
    annotated = frame.copy()
    h_src, w_src = frame.shape[:2]

    if h_p2f is not None:
        bound = 2 * max(w_src, h_src)
        for line in wireframe_lines:
            xy, valid = project_h(line, h_p2f)
            valid &= (np.abs(xy[:, 0]) < bound) & (np.abs(xy[:, 1]) < bound)
            idx = np.flatnonzero(valid)
            if idx.size < 2:
                continue
            for seg in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
                if len(seg) >= 2:
                    cv2.polylines(
                        annotated,
                        [np.round(xy[seg]).astype(np.int32)],
                        False,
                        (255, 220, 80),
                        1,
                        cv2.LINE_AA,
                    )

    xyxy_list: list[list[float]] = []
    class_ids: list[int] = []
    tracker_ids: list[int] = []
    labels: list[str] = []

    for p in players:
        xyxy_list.append([p["x1"], p["y1"], p["x2"], p["y2"]])
        class_ids.append(p["class_id"])
        tracker_ids.append(p["track_id"])
        role = {1: "GK", 2: "P", 3: "REF"}.get(p["class_id"], "P")
        labels.append(f"{role}#{p['track_id']}" if p["track_id"] >= 0 else role)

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

    if aerial_trail_px:
        _draw_aerial_drop_lines(annotated, aerial_trail_px)

    resized = cv2.resize(annotated, (vid_w, vid_h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(resized, (10, 10), (250, 40), (16, 20, 24), -1)
    h_tag = "H: OK" if h_p2f is not None else "H: N/A"
    cv2.putText(
        resized,
        f"Frame: {frame_idx} | {h_tag}",
        (18, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return resized


def run_combined_2d_pipeline(cfg: dict[str, Any]) -> dict[str, Any]:
    """Ejecuta los 3 módulos con sus propios umbrales y proyecta jugadores + balón en el plano 2D."""
    video_path = str(cfg["video"])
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

    global_imgsz = int(inf_cfg.get("imgsz", 1280))
    global_conf = float(inf_cfg.get("conf", 0.25))
    max_frames = inf_cfg.get("max_frames")
    if max_frames is not None and int(max_frames) < 0:
        max_frames = None
    stride = max(1, int(inf_cfg.get("frame_stride", 1)))
    log_interval = max(1, int(inf_cfg.get("log_interval", 50)))

    # Umbrales independientes por proyecto
    ball_imgsz = int(ball_cfg.get("imgsz", global_imgsz))
    ball_conf = float(ball_cfg.get("conf", global_conf))
    ball_class_id = int(ball_cfg.get("class_id", 0))

    player_imgsz = int(player_cfg.get("imgsz", global_imgsz))
    player_conf = float(player_cfg.get("conf", global_conf))
    player_classes = player_cfg.get("classes")
    player_exclude = {int(c) for c in player_cfg.get("exclude_classes", [0])}

    homo_imgsz = int(homo_cfg.get("imgsz", global_imgsz))
    homo_conf = float(homo_cfg.get("conf", 0.5))
    kpt_conf_thresh = float(homo_cfg.get("kpt_conf", homo_conf))
    homo_yolo_stride = max(1, int(homo_cfg.get("yolo_stride", 3)))
    border_margin_px = float(homo_cfg.get("border_margin_px", 10.0))
    gating_radius_px = float(homo_cfg.get("gating_radius_px", 90.0))
    ransac_thresh_px = float(homo_cfg.get("ransac_thresh_px", 8.0))
    pass2_primary_thresh_px = float(homo_cfg.get("pass2_primary_thresh_px", 10.0))
    pass2_secondary_thresh_px = float(homo_cfg.get("pass2_secondary_thresh_px", 6.0))
    max_ema_alpha = float(homo_cfg.get("max_ema_alpha", 0.45))
    max_consecutive_misses = int(homo_cfg.get("max_consecutive_misses", 15))

    models_cfg = cfg["models"]
    explicit_fmt = cfg.get("model_format")
    req_device = cfg.get("device", 0)
    ball_device = resolve_execution_device(req_device, infer_model_format(str(models_cfg["ball"]), explicit_fmt))
    player_device = resolve_execution_device(req_device, infer_model_format(str(models_cfg["player"]), explicit_fmt))
    homo_device = resolve_execution_device(req_device, infer_model_format(str(models_cfg["homography"]), explicit_fmt))

    print(
        f"[COMBINED] Umbrales -> "
        f"Ball(imgsz={ball_imgsz}, conf={ball_conf:.2f}) | "
        f"Player(imgsz={player_imgsz}, conf={player_conf:.2f}) | "
        f"Homography(imgsz={homo_imgsz}, conf={homo_conf:.2f}, kpt_conf={kpt_conf_thresh:.2f}, yolo_stride={homo_yolo_stride})",
        flush=True,
    )

    ball_model = YOLO(models_cfg["ball"], task="detect")
    player_model = YOLO(models_cfg["player"], task="detect")
    homo_model = YOLO(models_cfg["homography"], task="pose")

    video_info = sv.VideoInfo.from_video_path(video_path)
    fw, fh = video_info.width, video_info.height
    total_frames = (
        min(video_info.total_frames, max_frames)
        if (max_frames and video_info.total_frames)
        else (max_frames or video_info.total_frames)
    )

    h_cfg = HomographyConfig.from_dict(cfg)
    use_ptz = h_cfg.method == "ptz"
    stabilizer = OpticalFlowEMAStabilizer(fw=fw, fh=fh, max_ema_alpha=max_ema_alpha)

    ball_raw_csv = ball_dir / "detections_raw.csv"
    player_raw_csv = player_dir / "detections_player.csv"
    homo_metrics_csv = homo_dir / "keypoints_metrics.csv"
    homo_corr_csv = homo_dir / "keypoints_pasada2_corregidos.csv"
    proj_csv = combined_dir / "projections_2d.csv"

    h_p2f_by_frame: dict[int, Optional[np.ndarray]] = {}
    kpt_dets_by_frame: dict[int, FrameKeypointDetections] = {}
    ptz_frames: list[np.ndarray] = []
    ptz_frame_indices: list[int] = []
    ptz_kpt_dets: list[Optional[FrameKeypointDetections]] = []
    ptz_player_boxes: list[list[tuple[float, float, float, float]]] = []
    processed_frames = 0
    yolo_eval_frames = 0
    valid_homographies = 0
    ema_resets = 0
    start_t = time.perf_counter()

    # =========================================================================
    # PASADA 1: Lectura única acelerada + 3 modelos + Homografía LK/EMA
    # =========================================================================
    print("[COMBINED Pasada 1/2] Inferencia conjunta (ball + player + homography LK+EMA)...", flush=True)
    with (
        ThreadedOpenCVReader(video_path, max_frames=max_frames, stride=stride) as reader,
        open(ball_raw_csv, mode="w", newline="", encoding="utf-8") as f_ball,
        open(player_raw_csv, mode="w", newline="", encoding="utf-8") as f_player,
        open(homo_metrics_csv, mode="w", newline="", encoding="utf-8") as f_h_metrics,
        open(homo_corr_csv, mode="w", newline="", encoding="utf-8") as f_h_corr,
    ):
        w_ball = csv.writer(f_ball)
        w_ball.writerow(["frame", "class_id", "confidence", "x1", "y1", "x2", "y2", "cx", "cy", "width", "height"])

        w_player = csv.writer(f_player)
        w_player.writerow(["frame", "class_id", "confidence", "x1", "y1", "x2", "y2", "cx", "cy", "width", "height"])

        w_h_metrics = csv.writer(f_h_metrics)
        w_h_metrics.writerow([
            "frame", "kpt_id", "det_px_x", "det_px_y", "proj_px_x", "proj_px_y",
            "kpt_conf", "real_m_x", "real_m_y", "est_m_x", "est_m_y", "dist_m",
        ])

        w_h_corr = csv.writer(f_h_corr)
        w_h_corr.writerow([
            "frame", "kpt_id", "estado", "motivo", "usado_h", "kpt_conf",
            "det_px_x", "det_px_y", "ema_px_x", "ema_px_y", "diff_px",
            "real_m_x", "real_m_y", "ema_m_x", "ema_m_y", "dist_ema_m",
            "n_inliers_h", "ema_reset",
        ])

        for frame_idx, frame in reader:
            # 1) Ball
            res_b = ball_model(
                frame, imgsz=ball_imgsz, conf=ball_conf, classes=[ball_class_id], device=ball_device, verbose=False
            )[0]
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
            res_p = player_model(
                frame, imgsz=player_imgsz, conf=player_conf, classes=player_classes, device=player_device, verbose=False
            )[0]
            det_p = sv.Detections.from_ultralytics(res_p)
            frame_p_boxes: list[tuple[float, float, float, float]] = []
            for i, (x1, y1, x2, y2) in enumerate(det_p.xyxy):
                cls_id = int(det_p.class_id[i]) if det_p.class_id is not None else -1
                if cls_id in player_exclude:
                    continue
                frame_p_boxes.append((float(x1), float(y1), float(x2), float(y2)))
                conf = float(det_p.confidence[i]) if det_p.confidence is not None else 0.0
                w_player.writerow([
                    frame_idx, cls_id, f"{conf:.4f}",
                    f"{x1:.2f}", f"{y1:.2f}", f"{x2:.2f}", f"{y2:.2f}",
                    f"{(x1 + x2) / 2.0:.2f}", f"{(y1 + y2) / 2.0:.2f}",
                    f"{x2 - x1:.2f}", f"{y2 - y1:.2f}",
                ])

            # 3) Homography
            if use_ptz:
                # Almacenar copia reducida (<=640px ancho) para evitar consumo excesivo de RAM en videos largos
                if fw > 640:
                    ptz_w = 640
                    ptz_h = max(32, int(round(fh * (640.0 / float(fw)))))
                    ptz_frames.append(cv2.resize(frame, (ptz_w, ptz_h), interpolation=cv2.INTER_AREA))
                else:
                    ptz_frames.append(frame)
                ptz_frame_indices.append(frame_idx)
                ptz_player_boxes.append(frame_p_boxes)
                if processed_frames % homo_yolo_stride == 0:
                    yolo_eval_frames += 1
                    res_h = homo_model(frame, imgsz=homo_imgsz, conf=homo_conf, device=homo_device, verbose=False)[0]
                    xy_all, conf_all = _extract_first_keypoints(res_h, len(MODEL_VERTICES))
                    mask = conf_all > kpt_conf_thresh if len(xy_all) > 0 else np.zeros((0,), dtype=bool)
                    if mask.any():
                        det_idx = np.flatnonzero(mask)
                        det_obj = FrameKeypointDetections(
                            pitch_pts=MODEL_VERTICES[det_idx],
                            frame_pts=xy_all[det_idx],
                            confs=conf_all[det_idx],
                            labels=[MODEL_KEYPOINT_LABELS[i] for i in det_idx],
                        )
                        ptz_kpt_dets.append(det_obj)
                        kpt_dets_by_frame[frame_idx] = det_obj
                    else:
                        ptz_kpt_dets.append(
                            FrameKeypointDetections(
                                pitch_pts=np.empty((0, 2), dtype=np.float32),
                                frame_pts=np.empty((0, 2), dtype=np.float32),
                                confs=np.empty((0,), dtype=np.float32),
                                labels=[],
                            )
                        )
                else:
                    ptz_kpt_dets.append(None)
                processed_frames += 1
                if processed_frames % log_interval == 0 or (total_frames and frame_idx + 1 >= total_frames):
                    elapsed = time.perf_counter() - start_t
                    fps = processed_frames / elapsed if elapsed > 0 else 0.0
                    pct = ((frame_idx + 1) / total_frames) * 100 if total_frames else 0.0
                    print(
                        f"[COMBINED Pasada 1/2][PTZ] Frame {frame_idx + 1}/{total_frames} ({pct:.1f}%) "
                        f"| {fps:.2f} FPS",
                        flush=True,
                    )
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            stabilizer.track_step(gray)

            if processed_frames % homo_yolo_stride == 0:
                yolo_eval_frames += 1
                res_h = homo_model(frame, imgsz=homo_imgsz, conf=homo_conf, device=homo_device, verbose=False)[0]
                xy_all, conf_all = _extract_first_keypoints(res_h, len(MODEL_VERTICES))
                mask = conf_all > kpt_conf_thresh if len(xy_all) > 0 else np.zeros((0,), dtype=bool)

                if mask.any():
                    det_idx = np.flatnonzero(mask)
                    frame_pts = xy_all[det_idx]
                    pitch_pts = MODEL_VERTICES[det_idx]
                    confs = conf_all[det_idx]
                    labels = [MODEL_KEYPOINT_LABELS[i] for i in det_idx]
                    kpt_dets_by_frame[frame_idx] = FrameKeypointDetections(
                        pitch_pts=pitch_pts,
                        frame_pts=frame_pts,
                        confs=confs,
                        labels=labels,
                    )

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

                        ema_p2f = ViewTransformer.from_matrix(h_ema)
                        ema_f2p = ema_p2f.inverse()
                        meas_p2f = ViewTransformer.from_matrix(h_meas)
                        meas_f2p = meas_p2f.inverse()

                        proj_raw_px = meas_p2f.transform_points(pitch_pts)
                        est_raw_cm = meas_f2p.transform_points(frame_pts)
                        ema_px = ema_p2f.transform_points(pitch_pts)
                        ema_cm = ema_f2p.transform_points(frame_pts)
                        n_inl_h = int(used_mask.sum())
                        reset_flag = 1 if is_reset else 0

                        for i, kpt_id in enumerate(labels):
                            rx_m, ry_m = pitch_pts[i, 0] / 100.0, pitch_pts[i, 1] / 100.0
                            erx_m, ery_m = est_raw_cm[i, 0] / 100.0, est_raw_cm[i, 1] / 100.0
                            dist_raw_m = float(np.hypot(rx_m - erx_m, ry_m - ery_m))
                            w_h_metrics.writerow([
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
                            w_h_corr.writerow([
                                frame_idx, kpt_id,
                                "aceptado" if is_used else "rechazado",
                                "ok" if is_used else reasons[i],
                                1 if is_used else 0,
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
                else:
                    stabilizer.consecutive_yolo_misses += 1
                    if stabilizer.consecutive_yolo_misses > max_consecutive_misses:
                        stabilizer.h_ema = None

            h_p2f_by_frame[frame_idx] = stabilizer.h_ema.copy() if stabilizer.h_ema is not None else None

            processed_frames += 1
            if processed_frames % log_interval == 0 or (total_frames and frame_idx + 1 >= total_frames):
                elapsed = time.perf_counter() - start_t
                fps = processed_frames / elapsed if elapsed > 0 else 0.0
                pct = ((frame_idx + 1) / total_frames) * 100 if total_frames else 0.0
                print(
                    f"[COMBINED Pasada 1/2] Frame {frame_idx + 1}/{total_frames} ({pct:.1f}%) "
                    f"| {fps:.2f} FPS | H válidas: {valid_homographies}/{yolo_eval_frames}",
                    flush=True,
                )

    cam_pos_est_cm: Optional[np.ndarray] = None
    approx_focal_px: float = float(fw) * 1.15
    if use_ptz and ptz_frames:
        print("[COMBINED][PTZ] Calibrando cámara fija y suavizando secuencia...", flush=True)
        ptz_res = solve_ptz_homography_sequence(
            frames_bgr=ptz_frames,
            detections_by_frame=ptz_kpt_dets,
            cfg=h_cfg,
            player_bboxes_by_frame=ptz_player_boxes,
            frame_size=(fw, fh),
        )
        cam_pos_est_cm = ptz_res.cam_pos_cm
        valid_focals = [p.focal_px for p in ptz_res.smooth_ptz_params if p is not None and p.valid]
        if valid_focals:
            approx_focal_px = float(np.median(valid_focals))
        n_valid_ptz = sum(1 for hm in ptz_res.h_matrices if hm is not None)
        print(
            f"[COMBINED][PTZ] Segmentos={len(ptz_res.segments)} | "
            f"Cámara principal={int(ptz_res.is_main_frame.sum())}/{len(ptz_frames)} | "
            f"cam_pos_cm={[round(float(v), 1) for v in ptz_res.cam_pos_cm]} | "
            f"calib_rmse_px={ptz_res.calib_rmse_px:.2f} | H válidas={n_valid_ptz}/{len(ptz_frames)}",
            flush=True,
        )
        ptz_frames.clear()
        with (
            open(homo_metrics_csv, mode="a", newline="", encoding="utf-8") as f_h_metrics,
            open(homo_corr_csv, mode="a", newline="", encoding="utf-8") as f_h_corr,
        ):
            w_h_metrics = csv.writer(f_h_metrics)
            w_h_corr = csv.writer(f_h_corr)
            for f_idx, det, h_mat in zip(ptz_frame_indices, ptz_kpt_dets, ptz_res.h_matrices):
                h_p2f_by_frame[f_idx] = h_mat
                if h_mat is not None:
                    valid_homographies += 1
                    if det is not None and len(det.frame_pts) > 0:
                        try:
                            p2f = ViewTransformer.from_matrix(h_mat)
                            f2p = p2f.inverse()
                            proj_px = p2f.transform_points(det.pitch_pts)
                            est_cm = f2p.transform_points(det.frame_pts)
                            n_kpts = len(det.labels)
                            for i, kpt_id in enumerate(det.labels):
                                rx_m, ry_m = det.pitch_pts[i, 0] / 100.0, det.pitch_pts[i, 1] / 100.0
                                ex_m, ey_m = est_cm[i, 0] / 100.0, est_cm[i, 1] / 100.0
                                dist_m = float(np.hypot(rx_m - ex_m, ry_m - ey_m))
                                diff_px = float(np.hypot(det.frame_pts[i, 0] - proj_px[i, 0], det.frame_pts[i, 1] - proj_px[i, 1]))
                                w_h_metrics.writerow([
                                    f_idx, kpt_id,
                                    f"{det.frame_pts[i, 0]:.2f}", f"{det.frame_pts[i, 1]:.2f}",
                                    f"{proj_px[i, 0]:.2f}", f"{proj_px[i, 1]:.2f}",
                                    f"{det.confs[i]:.4f}",
                                    f"{rx_m:.3f}", f"{ry_m:.3f}",
                                    f"{ex_m:.3f}", f"{ey_m:.3f}",
                                    f"{dist_m:.3f}",
                                ])
                                w_h_corr.writerow([
                                    f_idx, kpt_id, "aceptado", "ptz_ok", 1,
                                    f"{det.confs[i]:.4f}",
                                    f"{det.frame_pts[i, 0]:.2f}", f"{det.frame_pts[i, 1]:.2f}",
                                    f"{proj_px[i, 0]:.2f}", f"{proj_px[i, 1]:.2f}",
                                    f"{diff_px:.2f}",
                                    f"{rx_m:.3f}", f"{ry_m:.3f}",
                                    f"{ex_m:.3f}", f"{ey_m:.3f}",
                                    f"{dist_m:.3f}",
                                    n_kpts, 0,
                                ])
                        except np.linalg.LinAlgError:
                            pass

    # =========================================================================
    # PASADA 2: Postprocesamiento de balón y jugadores
    # =========================================================================
    print("[COMBINED Pasada 2/2] Postprocesando balón y jugadores...", flush=True)

    run_ball_pp = bool(ball_cfg.get("run_postprocess", True))
    if run_ball_pp:
        cfg_ball_pp = copy.deepcopy(cfg)
        cfg_ball_pp["task_output_dir"] = str(ball_dir)
        cfg_ball_pp.setdefault("ball", {}).setdefault("postprocess", {})["render_video"] = False
        ball_pp_metrics = run_ball_postprocess(cfg_ball_pp, ball_raw_csv)
        ball_by_f = _load_ball_csv(Path(ball_pp_metrics["csv_clean"]), is_clean=True)
    else:
        ball_pp_metrics = {"skipped": True, "csv_raw": str(ball_raw_csv)}
        ball_by_f = _load_ball_csv(ball_raw_csv, is_clean=False)

    run_player_pp = bool(player_cfg.get("run_postprocess", True))
    if run_player_pp:
        cfg_player_pp = copy.deepcopy(cfg)
        cfg_player_pp["task_output_dir"] = str(player_dir)
        cfg_player_pp.setdefault("player", {}).setdefault("postprocess", {})["render_video"] = False
        player_pp_metrics = run_player_postprocess(cfg_player_pp, player_raw_csv)
        players_by_f = _load_players_csv(Path(player_pp_metrics["csv_clean"]), is_clean=True)
    else:
        player_pp_metrics = {"skipped": True, "csv_raw": str(player_raw_csv)}
        players_by_f = _load_players_csv(player_raw_csv, is_clean=False)

    # Precomputar transformadores frame -> cancha (cm)
    f2p_by_frame: dict[int, Optional[ViewTransformer]] = {}
    for fr, h_p2f in h_p2f_by_frame.items():
        if h_p2f is not None:
            try:
                f2p_by_frame[fr] = ViewTransformer.from_matrix(h_p2f).inverse()
            except np.linalg.LinAlgError:
                f2p_by_frame[fr] = None
        else:
            f2p_by_frame[fr] = None

    eff_fps = float(max(1.0, (video_info.fps / stride) if video_info.fps else 30.0))
    ball_2d_by_f, detected_arcs = _flatten_ball_for_2d(
        ball_by_f,
        f2p_by_frame,
        fps=eff_fps,
        cam_pos_cm=cam_pos_est_cm,
        approx_focal_px=approx_focal_px,
    )
    print(f"[COMBINED] Parábolas aéreas proyectadas al suelo 2D ({len(detected_arcs)}): {detected_arcs}", flush=True)

    print("[COMBINED] Suavizando trayectorias 2D de jugadores (Savitzky-Golay)...", flush=True)
    smooth_players_2d = _smooth_player_2d_tracks(players_by_f, f2p_by_frame, fps=eff_fps, min_track_frames=12)

    print("[COMBINED] Clasificando equipos por color de camiseta (CIELAB + K-Means)...", flush=True)
    team_clf = fit_team_classifier_from_video(video_path, players_by_f, max_sample_frames=100)
    team_a_bgr, team_b_bgr = team_clf.get_team_colors()
    team_colors_log_path = player_dir / "team_colors_log.json"
    team_log = team_clf.export_color_log(team_colors_log_path)
    print(
        f"[COMBINED] Colores detectados (modo={team_log['clustering_mode']}, chroma_spread={team_log['chroma_spread']}): "
        f"Equipo A={team_a_bgr} ({team_log['teams']['TEAM_A']['display_hex']}, n={team_log['teams']['TEAM_A']['track_count']}) | "
        f"Equipo B={team_b_bgr} ({team_log['teams']['TEAM_B']['display_hex']}, n={team_log['teams']['TEAM_B']['track_count']}) | "
        f"Log={team_colors_log_path}",
        flush=True,
    )

    # =========================================================================
    # PROYECCIÓN 2D + RENDER FINAL (ThreadedOpenCVReader + ThreadedVideoWriter)
    # =========================================================================
    vid_w, vid_h = 960, 540
    canvas_w, canvas_h = 840, 540
    margin_x, margin_top, margin_bot = 35, 55, 25
    pitch_w = canvas_w - 2 * margin_x
    pitch_h = canvas_h - margin_top - margin_bot
    length_m = CONFIG.length / 100.0
    width_m = CONFIG.width / 100.0
    base_pitch = _draw_pitch_2d(canvas_w, canvas_h, margin_x, margin_top, margin_bot, CONFIG)
    wireframe_lines = pitch_polylines(CONFIG)

    profile_name = cfg.get("name", "run")
    videos_dir = Path(cfg.get("videos_output_dir", combined_dir))
    videos_dir.mkdir(parents=True, exist_ok=True)
    video_output = videos_dir / f"combined_2d_{profile_name}.mp4"
    out_fps = float(max(1, round(video_info.fps / stride)) if video_info.fps else 30)

    exp_mode = h_cfg.debug.expanded_view_mode
    exp_video_output: Optional[Path] = (
        videos_dir / f"expanded_{exp_mode}_{profile_name}.mp4"
        if h_cfg.debug.export_expanded_video
        else None
    )
    exp_renderer: Optional[ExpandedPerspectiveRenderer] = (
        ExpandedPerspectiveRenderer(
            cam_pos_cm=cam_pos_est_cm if cam_pos_est_cm is not None else np.array(h_cfg.ptz.default_cam_pos_cm),
            out_size=(1600, 760),
            mode=exp_mode,
            pitch_cfg=CONFIG,
        )
        if exp_video_output is not None
        else None
    )

    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_scale=0.45, text_thickness=1, text_padding=3)
    ball_trail: deque[tuple[int, int]] = deque(maxlen=15)

    projected_players = 0
    projected_balls = 0
    frames_with_h = 0

    print(f"[COMBINED] Proyectando en plano 2D y renderizando en {video_output}...", flush=True)
    sink = ThreadedVideoWriter(str(video_output), fps=out_fps, size=(vid_w + canvas_w, canvas_h))
    exp_sink = (
        ThreadedVideoWriter(str(exp_video_output), fps=out_fps, size=(1600, 760))
        if exp_video_output is not None
        else None
    )
    try:
        with (
            ThreadedOpenCVReader(video_path, max_frames=max_frames, stride=stride) as reader,
            open(proj_csv, mode="w", newline="", encoding="utf-8") as f_proj,
        ):
            w_proj = csv.writer(f_proj)
            w_proj.writerow([
                "frame", "entity_type", "track_id", "class_id", "source",
                "confidence", "det_x_px", "det_y_px", "pitch_x_m", "pitch_y_m", "homography_valid", "team_id",
            ])

            last_kpt_det: Optional[FrameKeypointDetections] = None
            last_kpt_frame: int = -999
            active_arc_id: int = -1
            aerial_trail_px: list[tuple[tuple[float, float], tuple[float, float]]] = []
            for frame_idx, frame in reader:
                p_list = players_by_f.get(frame_idx, [])
                b = ball_by_f.get(frame_idx)
                h_p2f = h_p2f_by_frame.get(frame_idx)
                vt_f2p = f2p_by_frame.get(frame_idx)
                h_valid = vt_f2p is not None
                if h_valid:
                    frames_with_h += 1

                if frame_idx in kpt_dets_by_frame:
                    last_kpt_det = kpt_dets_by_frame[frame_idx]
                    last_kpt_frame = frame_idx

                panel = base_pitch.copy()

                # Sombreado suave del campo de visión (FOV) de la cámara sobre la cancha 2D
                if vt_f2p is not None:
                    fov_corners_px = np.array(
                        [[0.0, 0.08 * fh], [float(fw), 0.08 * fh], [float(fw), float(fh)], [0.0, float(fh)]],
                        dtype=np.float32,
                    )
                    fov_m = vt_f2p.transform_points(fov_corners_px) / 100.0
                    if np.all(np.isfinite(fov_m)):
                        poly_pts = []
                        for xm_c, ym_c in fov_m:
                            cx_p = int(round(margin_x + float(np.clip(xm_c / length_m, 0.0, 1.0)) * pitch_w))
                            cy_p = int(round(margin_top + float(np.clip(ym_c / width_m, 0.0, 1.0)) * pitch_h))
                            poly_pts.append([cx_p, cy_p])
                        overlay = panel.copy()
                        cv2.fillPoly(overlay, [np.array(poly_pts, dtype=np.int32)], (236, 239, 233))
                        cv2.addWeighted(overlay, 0.55, panel, 0.45, 0.0, panel)
                        _draw_pitch_lines_2d(panel, margin_x, margin_top, pitch_w, pitch_h, CONFIG, line_col=(165, 165, 165), thickness=1)

                # Pintar keypoints en la cancha 2D: referencia REAL (azul) + keypoints SUAVIZADOS visibles (magenta)
                for vx_cm, vy_cm in MODEL_VERTICES:
                    rx_p = int(round(margin_x + float(np.clip((vx_cm / 100.0) / length_m, 0.0, 1.0)) * pitch_w))
                    ry_p = int(round(margin_top + float(np.clip((vy_cm / 100.0) / width_m, 0.0, 1.0)) * pitch_h))
                    cv2.circle(panel, (rx_p, ry_p), 4, (210, 155, 0), -1, cv2.LINE_AA)
                    cv2.circle(panel, (rx_p, ry_p), 4, (60, 60, 60), 1, cv2.LINE_AA)

                if h_p2f is not None and vt_f2p is not None:
                    proj_all_px, valid_all = project_h(MODEL_VERTICES.astype(np.float64), h_p2f)
                    in_frame = (
                        valid_all
                        & (proj_all_px[:, 0] >= 0.0)
                        & (proj_all_px[:, 0] < float(fw))
                        & (proj_all_px[:, 1] >= 0.0)
                        & (proj_all_px[:, 1] < float(fh))
                    )
                    if np.any(in_frame):
                        vis_idx = np.flatnonzero(in_frame)
                        smooth_cm_2d = vt_f2p.transform_points(proj_all_px[vis_idx].astype(np.float32))
                        for i_v, k_idx in enumerate(vis_idx):
                            sx_m = float(smooth_cm_2d[i_v, 0]) / 100.0
                            sy_m = float(smooth_cm_2d[i_v, 1]) / 100.0
                            if not (np.isfinite(sx_m) and np.isfinite(sy_m)):
                                continue
                            sx_p = int(round(margin_x + float(np.clip(sx_m / length_m, 0.0, 1.0)) * pitch_w))
                            sy_p = int(round(margin_top + float(np.clip(sy_m / width_m, 0.0, 1.0)) * pitch_h))
                            cv2.circle(panel, (sx_p, sy_p), 4, (110, 25, 220), -1, cv2.LINE_AA)
                            cv2.circle(panel, (sx_p, sy_p), 4, (40, 40, 40), 1, cv2.LINE_AA)
                            cv2.putText(
                                panel,
                                MODEL_KEYPOINT_LABELS[k_idx],
                                (sx_p + 5, sy_p - 4),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.32,
                                (95, 25, 165),
                                1,
                                cv2.LINE_AA,
                            )

                # Proyectar jugadores (pies: cx, y2) al plano 2D usando trayectorias suavizadas por track_id
                if vt_f2p is not None and p_list:
                    feet_px = np.array([[p["cx"], p["foot_y"]] for p in p_list], dtype=np.float32)
                    pts_m = vt_f2p.transform_points(feet_px) / 100.0
                    for p, (xm_raw, ym_raw) in zip(p_list, pts_m):
                        tid = int(p["track_id"])
                        if tid >= 0:
                            sm_pt = smooth_players_2d.get((frame_idx, tid))
                            if sm_pt is None:
                                # Track fantasma demasiado corto (< min_track_frames): omitir del plano 2D
                                continue
                            xm, ym = sm_pt
                        else:
                            xm, ym = float(xm_raw), float(ym_raw)
                        if not (np.isfinite(xm) and np.isfinite(ym)):
                            continue
                        projected_players += 1
                        assign = team_clf.classify_player(
                            track_id=int(p["track_id"]),
                            class_id=int(p["class_id"]),
                            frame_bgr=frame,
                            x1=float(p["x1"]),
                            y1=float(p["y1"]),
                            x2=float(p["x2"]),
                            y2=float(p["y2"]),
                        )
                        w_proj.writerow([
                            frame_idx, "player", p["track_id"], p["class_id"], p["source"],
                            f"{p['confidence']:.4f}", f"{p['cx']:.2f}", f"{p['foot_y']:.2f}",
                            f"{xm:.2f}", f"{ym:.2f}", True, assign.team_id,
                        ])
                        nx = float(np.clip(xm / length_m, 0.0, 1.0))
                        ny = float(np.clip(ym / width_m, 0.0, 1.0))
                        px = int(round(margin_x + nx * pitch_w))
                        py = int(round(margin_top + ny * pitch_h))
                        col = assign.color_bgr
                        cv2.circle(panel, (px, py), 9, col, -1, cv2.LINE_AA)
                        cv2.circle(panel, (px, py), 9, (50, 50, 50), 1, cv2.LINE_AA)
                        if p["track_id"] >= 0:
                            tid_str = str(p["track_id"])
                            (tw, th), _ = cv2.getTextSize(tid_str, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
                            lum = 0.114 * col[0] + 0.587 * col[1] + 0.299 * col[2]
                            txt_col = (25, 25, 25) if lum > 155 else (255, 255, 255)
                            cv2.putText(
                                panel,
                                tid_str,
                                (px - tw // 2, py + th // 2),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.34,
                                txt_col,
                                1,
                                cv2.LINE_AA,
                            )

                # Proyectar balón al plano 2D (usando trayectoria aplanada en parábolas)
                b_2d = ball_2d_by_f.get(frame_idx)
                ball_status = "MISSING"
                ball_hud_col = (0, 0, 255)
                ball_drawn = False
                if b_2d is not None:
                    ball_status = b_2d["source"]
                    ball_hud_col = (
                        (0, 200, 255)
                        if ball_status == "aerial_proj"
                        else ((0, 255, 0) if ball_status in ("observed", "rescued_low_conf") else (0, 220, 255))
                    )
                    b_m: Optional[np.ndarray] = None
                    if b_2d.get("pitch_m") is not None:
                        b_m = np.array(b_2d["pitch_m"], dtype=np.float32)
                    else:
                        b_m = _project_px_to_m(vt_f2p, b_2d["cx"], b_2d["cy"])

                    if b_m is not None:
                        projected_balls += 1
                        w_proj.writerow([
                            frame_idx, "ball", 0, 0, b_2d["source"],
                            f"{b_2d['confidence']:.4f}", f"{b_2d['cx']:.2f}", f"{b_2d['cy']:.2f}",
                            f"{b_m[0]:.2f}", f"{b_m[1]:.2f}", h_valid, -1,
                        ])
                        bx = int(round(margin_x + float(np.clip(b_m[0] / length_m, 0.0, 1.0)) * pitch_w))
                        by = int(round(margin_top + float(np.clip(b_m[1] / width_m, 0.0, 1.0)) * pitch_h))
                        ball_trail.append((bx, by))
                        ball_drawn = True

                for i in range(1, len(ball_trail)):
                    alpha = i / len(ball_trail)
                    cv2.line(
                        panel,
                        ball_trail[i - 1],
                        ball_trail[i],
                        (0, int(195 + 40 * alpha), 255),
                        2,
                        cv2.LINE_AA,
                    )
                if ball_trail and ball_drawn:
                    z_norm = float(b_2d.get("z_norm", 0.0)) if b_2d is not None else 0.0
                    radius = int(round(6 + 3 * z_norm))
                    # El balón se pinta siempre amarillo en el plano 2D con borde oscuro nítido
                    cv2.circle(panel, ball_trail[-1], radius, (0, 235, 255), -1, cv2.LINE_AA)
                    cv2.circle(panel, ball_trail[-1], radius, (30, 30, 30), 1, cv2.LINE_AA)

                h_txt = "H: OK" if h_valid else "H: N/A"
                cv2.putText(
                    panel,
                    f"Jugadores: {len(p_list)} | Balon: {ball_status} | {h_txt}",
                    (14, 27),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (40, 45, 52),
                    1,
                    cv2.LINE_AA,
                )
                # Leyenda compacta de equipos y keypoints en el encabezado
                cv2.circle(panel, (canvas_w - 355, 22), 5, team_a_bgr, -1, cv2.LINE_AA)
                cv2.circle(panel, (canvas_w - 355, 22), 5, (50, 50, 50), 1, cv2.LINE_AA)
                cv2.putText(panel, "Eq A", (canvas_w - 346, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (55, 60, 68), 1, cv2.LINE_AA)
                cv2.circle(panel, (canvas_w - 305, 22), 5, team_b_bgr, -1, cv2.LINE_AA)
                cv2.circle(panel, (canvas_w - 305, 22), 5, (50, 50, 50), 1, cv2.LINE_AA)
                cv2.putText(panel, "Eq B", (canvas_w - 296, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (55, 60, 68), 1, cv2.LINE_AA)
                cv2.circle(panel, (canvas_w - 245, 22), 4, (210, 155, 0), -1, cv2.LINE_AA)
                cv2.putText(panel, "KPT Real", (canvas_w - 236, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (55, 60, 68), 1, cv2.LINE_AA)
                cv2.circle(panel, (canvas_w - 160, 22), 4, (110, 25, 220), -1, cv2.LINE_AA)
                cv2.putText(panel, "KPT Suav", (canvas_w - 151, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (55, 60, 68), 1, cv2.LINE_AA)
                cv2.putText(
                    panel,
                    "105x68m",
                    (canvas_w - 72, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.36,
                    (120, 125, 132),
                    1,
                    cv2.LINE_AA,
                )

                # Actualizar estela de líneas verticales verdes sobre el video durante parábolas aéreas
                cur_arc_id = int(b_2d.get("arc_id", -1)) if b_2d is not None else -1
                if cur_arc_id >= 0 and h_p2f is not None and b_2d is not None and b_2d.get("pitch_m") is not None:
                    if cur_arc_id != active_arc_id:
                        active_arc_id = cur_arc_id
                        aerial_trail_px.clear()
                    # Proyectar sombra en el suelo 2D de vuelta al plano imagen del video
                    sm = b_2d["pitch_m"]
                    shad_xy, shad_ok = project_h(np.array([[sm[0] * 100.0, sm[1] * 100.0]], dtype=np.float64), h_p2f)
                    if bool(shad_ok[0]):
                        ball_px = (float(b["cx"]), float(b["cy"])) if b is not None else (float(b_2d["cx"]), float(b_2d["cy"]))
                        aerial_trail_px.append((ball_px, (float(shad_xy[0, 0]), float(shad_xy[0, 1]))))
                else:
                    if active_arc_id != -1:
                        active_arc_id = -1
                        aerial_trail_px.clear()

                left = _annotate_left_panel_sv(
                    frame=frame,
                    frame_idx=frame_idx,
                    players=p_list,
                    ball=b,
                    box_annotator=box_annotator,
                    label_annotator=label_annotator,
                    h_p2f=h_p2f,
                    wireframe_lines=wireframe_lines,
                    vid_w=vid_w,
                    vid_h=vid_h,
                    aerial_trail_px=aerial_trail_px if aerial_trail_px else None,
                )
                sink.write_frame(np.hstack([left, panel]))
                if exp_sink is not None and exp_renderer is not None:
                    exp_sink.write_frame(exp_renderer.render(frame, h_p2f, frame_idx=frame_idx))
    finally:
        sink.close()
        if exp_sink is not None:
            exp_sink.close()

    elapsed_total = time.perf_counter() - start_t
    return {
        "video_2d_combined": str(video_output),
        "video_expanded_perspective": str(exp_video_output) if exp_video_output is not None else None,
        "csv_projections_2d": str(proj_csv),
        "csv_ball_raw": str(ball_raw_csv),
        "csv_ball_clean": ball_pp_metrics.get("csv_clean"),
        "csv_player_raw": str(player_raw_csv),
        "csv_player_clean": player_pp_metrics.get("csv_clean"),
        "team_colors_log": str(team_colors_log_path),
        "team_colors": {
            "clustering_mode": team_log.get("clustering_mode"),
            "chroma_spread": team_log.get("chroma_spread"),
            "TEAM_A": {
                "display_hex": team_log["teams"]["TEAM_A"]["display_hex"],
                "display_bgr": team_log["teams"]["TEAM_A"]["display_bgr"],
                "raw_hex": team_log["teams"]["TEAM_A"]["raw_hex"],
                "track_count": team_log["teams"]["TEAM_A"]["track_count"],
            },
            "TEAM_B": {
                "display_hex": team_log["teams"]["TEAM_B"]["display_hex"],
                "display_bgr": team_log["teams"]["TEAM_B"]["display_bgr"],
                "raw_hex": team_log["teams"]["TEAM_B"]["raw_hex"],
                "track_count": team_log["teams"]["TEAM_B"]["track_count"],
            },
        },
        "csv_homography_metrics": str(homo_metrics_csv),
        "csv_homography_corrected": str(homo_corr_csv),
        "processed_frames": processed_frames,
        "yolo_eval_frames_homography": yolo_eval_frames,
        "valid_homographies": valid_homographies,
        "ema_resets": ema_resets,
        "frames_with_valid_homography": frames_with_h,
        "projected_players": projected_players,
        "projected_balls": projected_balls,
        "ball_postprocess": ball_pp_metrics,
        "player_postprocess": player_pp_metrics,
        "elapsed_s": round(elapsed_total, 2),
        "fps": round(processed_frames / elapsed_total, 2) if elapsed_total > 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline combinado 2D (ball + player + homography)")
    parser.add_argument("--config", required=True, help="Ruta al YAML (pt.yaml, engine.yaml, openvino.yaml)")
    parser.add_argument("--video", default=None, help="Override ruta del video")
    parser.add_argument("--ball-model", default=None, help="Override modelo de balón")
    parser.add_argument("--player-model", default=None, help="Override modelo de jugadores")
    parser.add_argument("--homography-model", default=None, help="Override modelo de homografía")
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
        ball_model_override=args.ball_model,
        player_model_override=args.player_model,
        homography_model_override=args.homography_model,
    )
    metrics = run_combined_2d_pipeline(cfg)
    metrics_path = Path(cfg["task_output_dir"]) / "metrics.json"
    with open(metrics_path, mode="w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
