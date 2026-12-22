"""Refinamiento híbrido por líneas blancas del campo mediante Distance Transform."""

from typing import Optional, Sequence, Tuple
import cv2
import numpy as np

from homography.config import LineRefinementConfig, ShotCutConfig
from homography.geometry import pitch_polylines
from homography.pitch_config import CONFIG, SoccerPitchConfiguration


def build_pitch_line_samples(
    pitch_cfg: SoccerPitchConfiguration = CONFIG,
    step_cm: float = 120.0,
) -> np.ndarray:
    """Muestrea puntos 2D (en cm) sobre todas las líneas y arcos teóricos de la cancha."""
    polylines = pitch_polylines(pitch_cfg)
    sampled: list[np.ndarray] = []
    for line in polylines:
        if len(line) < 2:
            continue
        diffs = np.linalg.norm(np.diff(line, axis=0), axis=1)
        total_len = float(diffs.sum())
        n_pts = max(2, int(round(total_len / max(step_cm, 20.0))) + 1)
        cum = np.concatenate([[0.0], np.cumsum(diffs)])
        if cum[-1] <= 1e-6:
            continue
        targets = np.linspace(0.0, cum[-1], n_pts)
        xs = np.interp(targets, cum, line[:, 0])
        ys = np.interp(targets, cum, line[:, 1])
        sampled.append(np.stack([xs, ys], axis=1))

    if not sampled:
        return np.empty((0, 2), dtype=np.float64)
    return np.vstack(sampled).astype(np.float64)


def build_grass_and_player_mask(
    frame_bgr: np.ndarray,
    player_bboxes_xyxy: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    shot_cfg: Optional[ShotCutConfig] = None,
    line_cfg: Optional[LineRefinementConfig] = None,
) -> np.ndarray:
    """
    Construye una máscara booleana (uint8 0/255) del césped excluyendo jugadores.

    Si `player_bboxes_xyxy` está disponible, enmascara esas cajas dilatadas; en caso
    contrario, usa cierre morfológico para rellenar huecos internos pequeños (líneas)
    y descartar blobs no verdes grandes.
    """
    sc = shot_cfg or ShotCutConfig()
    lc = line_cfg or LineRefinementConfig()
    fh, fw = frame_bgr.shape[:2]

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(
        hsv,
        np.array(sc.hsv_green_low, dtype=np.uint8),
        np.array(sc.hsv_green_high, dtype=np.uint8),
    )

    # Cierre morfológico para incluir las líneas blancas finas rodeadas de césped
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    grass_closed = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, close_k)

    if lc.grass_erode_px > 0:
        er_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * lc.grass_erode_px + 1, 2 * lc.grass_erode_px + 1))
        grass_closed = cv2.erode(grass_closed, er_k)

    if player_bboxes_xyxy:
        pad = lc.player_dilate_px
        for x1, y1, x2, y2 in player_bboxes_xyxy:
            ix1 = max(0, int(np.floor(x1 - pad)))
            iy1 = max(0, int(np.floor(y1 - pad)))
            ix2 = min(fw, int(np.ceil(x2 + pad)))
            iy2 = min(fh, int(np.ceil(y2 + pad)))
            if ix2 > ix1 and iy2 > iy1:
                grass_closed[iy1:iy2, ix1:ix2] = 0
    else:
        # Sin detector de jugadores: suprimir regiones no verdes altas/verticales dentro del césped
        non_grass = cv2.bitwise_not(grass)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(non_grass, connectivity=8)
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            # Jugadores suelen tener área media y relación de aspecto vertical/compacta
            if 60 <= area <= 15000 and bh >= 12 and bw <= 160:
                x, y = int(stats[lbl, cv2.CC_STAT_LEFT]), int(stats[lbl, cv2.CC_STAT_TOP])
                pad = max(2, lc.player_dilate_px // 2)
                grass_closed[max(0, y - pad):min(fh, y + bh + pad), max(0, x - pad):min(fw, x + bw + pad)] = 0

    return grass_closed


def compute_line_distance_map(
    frame_bgr: np.ndarray,
    player_bboxes_xyxy: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    line_cfg: Optional[LineRefinementConfig] = None,
    shot_cfg: Optional[ShotCutConfig] = None,
) -> Optional[np.ndarray]:
    """
    Aísla las líneas blancas dentro del césped y calcula el mapa de distancia `cv2.distanceTransform`.

    Retorna un array float32 (H, W) con distancias saturadas a `max_dist_px`, o None si
    no hay suficientes píxeles de línea detectados.
    """
    lc = line_cfg or LineRefinementConfig()
    grass_mask = build_grass_and_player_mask(
        frame_bgr,
        player_bboxes_xyxy=player_bboxes_xyxy,
        shot_cfg=shot_cfg,
        line_cfg=lc,
    )
    if np.count_nonzero(grass_mask) < 500:
        return None

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0]

    k_size = max(3, int(lc.tophat_kernel_size) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))
    tophat = cv2.morphologyEx(l_chan, cv2.MORPH_TOPHAT, kernel)

    _, white_bin = cv2.threshold(tophat, lc.white_thresh, 255, cv2.THRESH_BINARY)
    lines_mask = cv2.bitwise_and(white_bin, grass_mask)

    # Limpiar ruido aislado
    open_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    lines_mask = cv2.morphologyEx(lines_mask, cv2.MORPH_OPEN, open_k)

    if int(np.count_nonzero(lines_mask)) < lc.min_line_pixels:
        return None

    # distanceTransform mide distancia al cero más cercano -> invertimos lines_mask
    inv_mask = cv2.bitwise_not(lines_mask)
    dist_map = cv2.distanceTransform(inv_mask, cv2.DIST_L2, 3)
    np.clip(dist_map, 0.0, float(lc.max_dist_px), out=dist_map)
    return dist_map.astype(np.float32)


def sample_distance_map_bilinear(dist_map: np.ndarray, pts_xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Evalúa bilinealmente el mapa de distancia en coordenadas (x, y) continuas dentro del frame."""
    fh, fw = dist_map.shape[:2]
    x = pts_xy[:, 0]
    y = pts_xy[:, 1]
    in_bounds = (x >= 0.0) & (x <= float(fw - 1)) & (y >= 0.0) & (y <= float(fh - 1))
    vals = np.zeros(len(pts_xy), dtype=np.float64)
    if not np.any(in_bounds):
        return vals, in_bounds

    xb = x[in_bounds]
    yb = y[in_bounds]
    x0 = np.floor(xb).astype(np.int32)
    y0 = np.floor(yb).astype(np.int32)
    x1 = np.minimum(x0 + 1, fw - 1)
    y1 = np.minimum(y0 + 1, fh - 1)
    wx = xb - x0
    wy = yb - y0

    v00 = dist_map[y0, x0]
    v10 = dist_map[y0, x1]
    v01 = dist_map[y1, x0]
    v11 = dist_map[y1, x1]
    vals[in_bounds] = (
        (1.0 - wx) * (1.0 - wy) * v00
        + wx * (1.0 - wy) * v10
        + (1.0 - wx) * wy * v01
        + wx * wy * v11
    )
    return vals, in_bounds
