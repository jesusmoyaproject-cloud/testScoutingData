"""Renderizado de cancha 2D (panel izquierdo) y anotación de video (panel derecho)."""

from typing import List, Optional, Tuple
import cv2
import numpy as np
import supervision as sv

from homography.geometry import ViewTransformer, pitch_polylines, pitch_spots, project_h
from homography.pitch_config import CONFIG, SoccerPitchConfiguration

LINE_COLOR = (255, 191, 0)      # BGR (#00BFFF)
OBSERVED_COLOR = (0, 215, 255)  # BGR contorno zona observada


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
    background_color: sv.Color = sv.Color(34, 139, 34),
    line_color: sv.Color = sv.Color.WHITE,
    padding: int = 50,
    line_thickness: int = 4,
    point_radius: int = 8,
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
        self.polylines = pitch_polylines(CONFIG)
        self.base_pitch = draw_pitch(CONFIG, padding=padding, scale=scale)
        self.ph, self.pw = self.base_pitch.shape[:2]
        gx, gy = np.meshgrid(np.arange(self.pw), np.arange(self.ph))
        self.grid = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64)

    def render(
        self,
        frame: Optional[np.ndarray] = None,
        frame_to_pitch: Optional[ViewTransformer] = None,
        detected_frame_pts: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        pitch = self.base_pitch.copy()
        if frame is not None and frame_to_pitch is not None:
            fh, fw = frame.shape[:2]
            m = self.s @ frame_to_pitch.m
            try:
                m_inv = np.linalg.inv(m)
            except np.linalg.LinAlgError:
                m_inv = None
            if m_inv is not None:
                warped = cv2.warpPerspective(frame, m, (self.pw, self.ph))
                src, valid = project_h(self.grid, m_inv)
                valid &= (src[:, 0] >= 0) & (src[:, 0] < fw) & (src[:, 1] >= 0) & (src[:, 1] < fh)
                mask = valid.reshape(self.ph, self.pw)
                pitch[mask] = cv2.addWeighted(warped, 0.75, pitch, 0.25, 0)[mask]
                draw_projected_polylines(pitch, self.polylines, self.s, (255, 255, 255), 2)
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(pitch, contours, -1, OBSERVED_COLOR, 3, cv2.LINE_AA)

        draw_points_on_pitch(
            self.all_vertices, sv.Color.from_hex("#00BFFF"), sv.Color.BLACK,
            6, 1, pitch, self.padding, self.scale,
        )
        if frame_to_pitch is not None and detected_frame_pts is not None and len(detected_frame_pts) > 0:
            draw_points_on_pitch(
                frame_to_pitch.transform_points(detected_frame_pts),
                sv.Color.from_hex("#FF1493"), sv.Color.BLACK,
                8, 2, pitch, self.padding, self.scale,
            )
        return cv2.resize(pitch, self.panel_size, interpolation=cv2.INTER_AREA)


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
    vertex_detected: sv.VertexAnnotator,
    vertex_projected: sv.VertexAnnotator,
) -> np.ndarray:
    """Anota el panel derecho con wireframe, puntos proyectados, detectados y HUD."""
    annotated = frame.copy()
    fh, fw = annotated.shape[:2]

    if pitch_to_frame is not None:
        draw_projected_polylines(annotated, pitch_polylines(CONFIG), pitch_to_frame.m, LINE_COLOR, 2)
        draw_projected_spots(annotated, pitch_to_frame.m, LINE_COLOR, 5)
        all_xy, valid = project_h(all_vertices, pitch_to_frame.m)
        valid &= (all_xy[:, 0] >= 0) & (all_xy[:, 0] < fw) & (all_xy[:, 1] >= 0) & (all_xy[:, 1] < fh)
        if valid.any():
            annotated = vertex_projected.annotate(annotated, sv.KeyPoints(xy=all_xy[valid][np.newaxis].astype(np.float32)))

    if detected_frame_pts is not None and len(detected_frame_pts) > 0:
        annotated = vertex_detected.annotate(annotated, sv.KeyPoints(xy=detected_frame_pts[np.newaxis]))
        annotated = draw_labels(annotated, detected_frame_pts, detected_labels)

    proc_str = str(last_yolo_frame) if last_yolo_frame is not None else "-"
    hud = f"Frame: {frame_idx} | Proc: {proc_str}"
    (tw, th), baseline = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    x0, y0 = 12, fh - 16
    cv2.rectangle(annotated, (x0 - 6, y0 - th - 6), (x0 + tw + 6, y0 + baseline + 4), (0, 0, 0), -1)
    cv2.putText(annotated, hud, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return annotated
