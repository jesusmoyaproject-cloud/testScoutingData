"""Renderizado de cancha 2D (panel izquierdo) y anotación de video (panel derecho)."""

from typing import List, Optional, Tuple
import cv2
import numpy as np
import supervision as sv

from homography.geometry import ViewTransformer, pitch_polylines, pitch_spots, project_h, sample_arc, sample_segment
from homography.pitch_config import CONFIG, SoccerPitchConfiguration

LINE_COLOR = (255, 191, 0)      # BGR (#00BFFF)
OBSERVED_COLOR = (0, 215, 255)  # BGR contorno zona observada


def _build_fast_polylines(c: SoccerPitchConfiguration) -> List[np.ndarray]:
    """Muestreo ligero cacheado para proyección rápida por frame."""
    v = c.vertices
    lines = [sample_segment(v[a - 1], v[b - 1], n=16) for a, b in c.edges]
    r = c.centre_circle_radius
    lines.append(sample_arc(c.length / 2.0, c.width / 2.0, r, 0.0, 2.0 * np.pi, 96))
    d = c.penalty_box_length - c.penalty_spot_distance
    if 0 < d < r:
        a = float(np.arccos(d / r))
        lines.append(sample_arc(c.penalty_spot_distance, c.width / 2.0, r, -a, a, 48))
        lines.append(sample_arc(c.length - c.penalty_spot_distance, c.width / 2.0, r, np.pi - a, np.pi + a, 48))
    cr = c.corner_arc_radius
    lines += [
        sample_arc(0.0, 0.0, cr, 0.0, np.pi / 2.0, 12),
        sample_arc(c.length, 0.0, cr, np.pi / 2.0, np.pi, 12),
        sample_arc(c.length, c.width, cr, np.pi, 1.5 * np.pi, 12),
        sample_arc(0.0, c.width, cr, 1.5 * np.pi, 2.0 * np.pi, 12),
    ]
    return lines


_FAST_POLYLINES = _build_fast_polylines(CONFIG)
_PITCH_SPOTS = pitch_spots(CONFIG)


def pitch_to_canvas_matrix(scale: float, padding: int) -> np.ndarray:
    return np.array([[scale, 0, padding], [0, scale, padding], [0, 0, 1]], dtype=np.float64)


def draw_projected_polylines(
    image: np.ndarray,
    polylines: List[np.ndarray],
    m: np.ndarray,
    color: Tuple[int, int, int],
    thickness: int,
) -> np.ndarray:
    h, w = image.shape[:2]
    bound = 4 * max(h, w)
    for line in polylines:
        xy, valid = project_h(line, m)
        valid &= (np.abs(xy[:, 0]) < bound) & (np.abs(xy[:, 1]) < bound)
        idx = np.flatnonzero(valid)
        if idx.size < 2:
            continue
        for seg in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
            if len(seg) >= 2:
                cv2.polylines(image, [np.round(xy[seg]).astype(np.int32)], False, color, thickness, cv2.LINE_AA)
    return image


def draw_projected_spots(image: np.ndarray, m: np.ndarray, color, radius: int) -> np.ndarray:
    xy, valid = project_h(pitch_spots(CONFIG), m)
    h, w = image.shape[:2]
    for (x, y), ok in zip(xy, valid):
        if ok and 0 <= x < w and 0 <= y < h:
            cv2.circle(image, (int(x), int(y)), radius, color, -1, cv2.LINE_AA)
    return image


def draw_pitch(
    config: SoccerPitchConfiguration,
    background_color: sv.Color = sv.Color(255, 255, 255),
    line_color: sv.Color = sv.Color(165, 165, 165),
    padding: int = 50,
    line_thickness: int = 2,
    point_radius: int = 5,
    scale: float = 0.1,
) -> np.ndarray:
    w = int(config.length * scale) + 2 * padding
    h = int(config.width * scale) + 2 * padding
    pitch_image = np.ones((h, w, 3), dtype=np.uint8) * np.array(background_color.as_bgr(), dtype=np.uint8)
    m = pitch_to_canvas_matrix(scale, padding)
    draw_projected_polylines(pitch_image, pitch_polylines(config), m, line_color.as_bgr(), line_thickness)
    draw_projected_spots(pitch_image, m, line_color.as_bgr(), point_radius)
    return pitch_image


def draw_points_on_pitch(
    xy: np.ndarray,
    face_color: sv.Color,
    edge_color: sv.Color,
    radius: int,
    thickness: int,
    pitch: np.ndarray,
    padding: int = 50,
    scale: float = 0.1,
) -> np.ndarray:
    ph, pw = pitch.shape[:2]
    for point in xy:
        sx = int(round(point[0] * scale)) + padding
        sy = int(round(point[1] * scale)) + padding
        if 0 <= sx < pw and 0 <= sy < ph:
            cv2.circle(pitch, (sx, sy), radius, face_color.as_bgr(), -1)
            cv2.circle(pitch, (sx, sy), radius, edge_color.as_bgr(), thickness)
    return pitch


class PitchPanelRenderer:
    """Cachea la plantilla 2D y la grilla de píxeles para renderizar rápido cada frame."""

    def __init__(
        self,
        panel_size: Tuple[int, int],
        all_vertices: np.ndarray,
        padding: int = 50,
        scale: float = 0.1,
    ) -> None:
        self.panel_size = panel_size
        self.all_vertices = all_vertices
        self.padding = padding
        self.scale = scale
        self.s = pitch_to_canvas_matrix(scale, padding)
        self.polylines = _FAST_POLYLINES
        self.base_pitch = draw_pitch(CONFIG, padding=padding, scale=scale)
        self.ph, self.pw = self.base_pitch.shape[:2]

        # Pre-cachear máscara de líneas blancas estáticas para no recalcular polilíneas por frame
        lines_u8 = np.zeros((self.ph, self.pw), dtype=np.uint8)
        for line in self.polylines:
            xy, valid = project_h(line, self.s)
            idx = np.flatnonzero(valid)
            if idx.size >= 2:
                for seg in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
                    if len(seg) >= 2:
                        cv2.polylines(lines_u8, [np.round(xy[seg]).astype(np.int32)], False, 255, 2, cv2.LINE_AA)
        self._lines_mask_u8 = lines_u8
        self._white_canvas = np.full((self.ph, self.pw, 3), 255, dtype=np.uint8)

        # Máscara ligera (160x90) para hallar el área observada vía warpPerspective en C++
        self._src_w, self._src_h = 160, 90
        self._frame_white_mask = np.full((self._src_h, self._src_w), 255, dtype=np.uint8)
        self._cached_src_shape: Optional[Tuple[int, int]] = None
        self._scale_small_to_frame: Optional[np.ndarray] = None

    def render(
        self,
        frame: Optional[np.ndarray] = None,
        frame_to_pitch: Optional[ViewTransformer] = None,
        detected_frame_pts: Optional[np.ndarray] = None,
        detected_real_pitch_pts: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        pitch = self.base_pitch.copy()
        if frame is not None and frame_to_pitch is not None:
            fh, fw = frame.shape[:2]
            if self._cached_src_shape != (fh, fw):
                self._cached_src_shape = (fh, fw)
                self._scale_small_to_frame = np.diag(
                    [fw / float(self._src_w), fh / float(self._src_h), 1.0]
                ).astype(np.float64)

            m = self.s @ frame_to_pitch.m
            mask_u8 = cv2.warpPerspective(
                self._frame_white_mask,
                m @ self._scale_small_to_frame,
                (self.pw, self.ph),
                flags=cv2.INTER_NEAREST,
            )
            if cv2.countNonZero(mask_u8) > 0:
                x, y, rw, rh = cv2.boundingRect(mask_u8)
                roi_mask_u8 = mask_u8[y:y + rh, x:x + rw]
                roi_pitch = pitch[y:y + rh, x:x + rw]
                fov_tint = np.full_like(roi_pitch, (236, 239, 233))
                blended = cv2.addWeighted(fov_tint, 0.55, roi_pitch, 0.45, 0)
                cv2.copyTo(blended, roi_mask_u8, roi_pitch)
                draw_projected_polylines(pitch, self.polylines, self.s, (165, 165, 165), 2)

        # Posiciones REALES de todos los keypoints FIFA (azul/cian)
        draw_points_on_pitch(
            self.all_vertices, sv.Color.from_hex("#009BD6"), sv.Color(60, 60, 60),
            6, 1, pitch, self.padding, self.scale,
        )
        # Posiciones DETECTADAS proyectadas (magenta) + segmento de error contra posición real
        if frame_to_pitch is not None and detected_frame_pts is not None and len(detected_frame_pts) > 0:
            det_pitch = frame_to_pitch.transform_points(detected_frame_pts)
            if detected_real_pitch_pts is not None and len(detected_real_pitch_pts) == len(det_pitch):
                for (rx, ry), (dx, dy) in zip(detected_real_pitch_pts, det_pitch):
                    p_r = (int(round(rx * self.scale)) + self.padding, int(round(ry * self.scale)) + self.padding)
                    p_d = (int(round(dx * self.scale)) + self.padding, int(round(dy * self.scale)) + self.padding)
                    cv2.line(pitch, p_r, p_d, (150, 120, 210), 2, cv2.LINE_AA)
            draw_points_on_pitch(
                det_pitch,
                sv.Color.from_hex("#DC196E"), sv.Color(40, 40, 40),
                7, 1, pitch, self.padding, self.scale,
            )
        if (self.pw, self.ph) == self.panel_size:
            return pitch
        return cv2.resize(pitch, self.panel_size, interpolation=cv2.INTER_LINEAR)


def draw_labels(image: np.ndarray, xy: np.ndarray, labels: List[str]) -> np.ndarray:
    for (x, y), label in zip(xy.astype(int), labels):
        cv2.putText(image, label, (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, label, (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return image


def annotate_video_frame(
    frame: np.ndarray,
    frame_idx: int,
    last_yolo_frame: Optional[int],
    all_vertices: np.ndarray,
    pitch_to_frame: Optional[ViewTransformer],
    detected_frame_pts: Optional[np.ndarray],
    detected_labels: List[str],
    vertex_detected: Optional[sv.VertexAnnotator] = None,
    vertex_projected: Optional[sv.VertexAnnotator] = None,
) -> np.ndarray:
    """Anota el panel derecho con wireframe, puntos proyectados, detectados y HUD."""
    annotated = frame.copy()
    fh, fw = annotated.shape[:2]

    if pitch_to_frame is not None:
        draw_projected_polylines(annotated, _FAST_POLYLINES, pitch_to_frame.m, LINE_COLOR, 2)
        spots_xy, spots_ok = project_h(_PITCH_SPOTS, pitch_to_frame.m)
        for (sx, sy), ok in zip(spots_xy, spots_ok):
            if ok and 0 <= sx < fw and 0 <= sy < fh:
                cv2.circle(annotated, (int(round(sx)), int(round(sy))), 5, LINE_COLOR, -1, cv2.LINE_AA)
        all_xy, valid = project_h(all_vertices, pitch_to_frame.m)
        valid &= (all_xy[:, 0] >= 0) & (all_xy[:, 0] < fw) & (all_xy[:, 1] >= 0) & (all_xy[:, 1] < fh)
        for px, py in np.round(all_xy[valid]).astype(int):
            cv2.circle(annotated, (int(px), int(py)), 5, (255, 191, 0), -1, cv2.LINE_AA)

    if detected_frame_pts is not None and len(detected_frame_pts) > 0:
        for px, py in np.round(detected_frame_pts).astype(int):
            cv2.circle(annotated, (int(px), int(py)), 8, (147, 20, 255), -1, cv2.LINE_AA)
        annotated = draw_labels(annotated, detected_frame_pts, detected_labels)

    proc_str = str(last_yolo_frame) if last_yolo_frame is not None else "-"
    hud = f"Frame: {frame_idx} | Proc: {proc_str}"
    (tw, th), baseline = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    x0, y0 = 12, fh - 16
    cv2.rectangle(annotated, (x0 - 6, y0 - th - 6), (x0 + tw + 6, y0 + baseline + 4), (0, 0, 0), -1)
    cv2.putText(annotated, hud, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return annotated


class ExpandedPerspectiveRenderer:
    """
    Renderiza el video dentro de la cancha completa en perspectiva 3D sobre fondo blanco:
      - mode='stadium': cancha 105x68m completa fija en perspectiva gran angular desde
        la posición 3D calibrada de la cámara (el video se proyecta moviéndose sobre ella).
      - mode='centered': video centrado en lienzo blanco con las líneas de la cancha
        continuando fuera de los bordes del encuadre.
    """

    def __init__(
        self,
        cam_pos_cm: Optional[np.ndarray] = None,
        out_size: Tuple[int, int] = (1600, 760),
        mode: str = "stadium",
        pitch_cfg: SoccerPitchConfiguration = CONFIG,
    ) -> None:
        self.out_w, self.out_h = out_size
        self.mode = mode if mode in ("stadium", "centered") else "stadium"
        self.pitch_cfg = pitch_cfg
        self.polylines = _FAST_POLYLINES
        self.cam_pos_cm = (
            np.asarray(cam_pos_cm, dtype=np.float64)
            if cam_pos_cm is not None
            else np.array([5250.0, 11300.0, 1800.0], dtype=np.float64)
        )
        self.h_wide = self._build_wide_stadium_homography()
        self.base_canvas = np.full((self.out_h, self.out_w, 3), 255, dtype=np.uint8)
        if self.mode == "stadium":
            draw_projected_polylines(self.base_canvas, self.polylines, self.h_wide, (35, 35, 35), 2)
            draw_projected_spots(self.base_canvas, self.h_wide, (35, 35, 35), 3)

    def _build_wide_stadium_homography(self) -> np.ndarray:
        """Calcula una homografía virtual gran angular fija donde cabe toda la cancha 105x68m."""
        from homography.ptz_model import ptz_to_homography

        # Apuntar al centro de la cancha desde la posición fija calibrada de cámara
        dx = self.pitch_cfg.length / 2.0 - float(self.cam_pos_cm[0])
        dy = self.pitch_cfg.width / 2.0 - float(self.cam_pos_cm[1])
        dz = float(self.cam_pos_cm[2])
        pan_deg = float(np.rad2deg(np.arctan2(dx, max(-dy, 100.0))))
        tilt_deg = float(np.clip(np.rad2deg(np.arctan2(dz, max(float(np.hypot(dx, dy)), 100.0))), 8.0, 55.0))

        corners = np.array(
            [
                [0.0, 0.0],
                [float(self.pitch_cfg.length), 0.0],
                [float(self.pitch_cfg.length), float(self.pitch_cfg.width)],
                [0.0, float(self.pitch_cfg.width)],
            ],
            dtype=np.float64,
        )
        # Proyectar con focal unitaria y ajustar escala + centrado exacto para llenar ~90% del lienzo
        h_unit = ptz_to_homography(self.cam_pos_cm, pan_deg, tilt_deg, focal_px=1000.0, fw=self.out_w, fh=self.out_h)
        c_xy, ok = project_h(corners, h_unit)
        if not np.all(ok):
            return h_unit

        min_x, min_y = float(c_xy[:, 0].min()), float(c_xy[:, 1].min())
        max_x, max_y = float(c_xy[:, 0].max()), float(c_xy[:, 1].max())
        span_x = max(max_x - min_x, 1.0)
        span_y = max(max_y - min_y, 1.0)
        pad_x = 0.05 * self.out_w
        pad_y = 0.07 * self.out_h
        scale = min((self.out_w - 2.0 * pad_x) / span_x, (self.out_h - 2.0 * pad_y) / span_y)
        cx_src = 0.5 * (min_x + max_x)
        cy_src = 0.5 * (min_y + max_y)
        t_fit = np.array(
            [
                [scale, 0.0, 0.5 * self.out_w - scale * cx_src],
                [0.0, scale, 0.5 * self.out_h - scale * cy_src],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        h_wide = t_fit @ h_unit
        if abs(h_wide[2, 2]) > 1e-9:
            h_wide /= h_wide[2, 2]
        return h_wide

    def render(
        self,
        frame_bgr: np.ndarray,
        h_p2f: Optional[np.ndarray],
        frame_idx: int = 0,
    ) -> np.ndarray:
        fh, fw = frame_bgr.shape[:2]
        if self.mode == "centered":
            canvas = np.full((self.out_h, self.out_w, 3), 255, dtype=np.uint8)
            s = min(0.55 * self.out_w / float(fw), 0.62 * self.out_h / float(fh))
            nw, nh = int(round(fw * s)), int(round(fh * s))
            ox = (self.out_w - nw) // 2
            oy = int(round(0.10 * self.out_h))
            resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
            canvas[oy : oy + nh, ox : ox + nw] = resized
            if h_p2f is not None and np.all(np.isfinite(h_p2f)):
                t_can = np.array([[s, 0.0, float(ox)], [0.0, s, float(oy)], [0.0, 0.0, 1.0]], dtype=np.float64)
                h_can = t_can @ h_p2f
                draw_projected_polylines(canvas, self.polylines, h_can, (35, 35, 35), 2)
            return canvas

        # Mode 'stadium': cancha completa fija en perspectiva gran angular + video proyectado encima
        canvas = self.base_canvas.copy()
        if h_p2f is not None and np.all(np.isfinite(h_p2f)):
            try:
                h_f2p = np.linalg.inv(h_p2f)
                m_vid_to_wide = self.h_wide @ h_f2p
                warped = cv2.warpPerspective(
                    frame_bgr,
                    m_vid_to_wide,
                    (self.out_w, self.out_h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(255, 255, 255),
                )
                src_mask = np.full((fh, fw), 255, dtype=np.uint8)
                warped_mask = cv2.warpPerspective(
                    src_mask,
                    m_vid_to_wide,
                    (self.out_w, self.out_h),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                cv2.copyTo(warped, warped_mask, canvas)
                # Redibujar líneas nítidas encima para validar alineación exacta
                draw_projected_polylines(canvas, self.polylines, self.h_wide, (35, 35, 35), 1)
            except np.linalg.LinAlgError:
                pass

        hud = f"Frame: {frame_idx} | Estadio 3D ({'H: OK' if h_p2f is not None else 'H: N/A'})"
        cv2.putText(canvas, hud, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (45, 50, 55), 2, cv2.LINE_AA)
        return canvas
