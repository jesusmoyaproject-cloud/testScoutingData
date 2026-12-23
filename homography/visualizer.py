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
