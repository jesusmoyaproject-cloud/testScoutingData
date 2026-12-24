"""Módulo de clasificación de equipos por color dominante de camiseta (CIELAB + K-Means)."""

from dataclasses import dataclass
from typing import Any, Optional, Sequence
import cv2
import numpy as np


@dataclass(frozen=True)
class TeamAssignment:
    """Asignación de equipo y color BGR de visualización para un jugador/track."""

    team_id: int  # 0 = Equipo A, 1 = Equipo B, 2 = Portero (GK), 3 = Árbitro (REF)
    team_label: str
    color_bgr: tuple[int, int, int]


def extract_jersey_lab(
    frame_bgr: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    hsv_green_low: tuple[int, int, int] = (30, 40, 35),
    hsv_green_high: tuple[int, int, int] = (92, 255, 255),
) -> Optional[np.ndarray]:
    """
    Extrae el vector CIELAB mediano del torso del jugador excluyendo píxeles de césped.
    Retorna un array float32 de forma (3,) = [L, a, b], o None si el recorte es inválido.
    """
    fh, fw = frame_bgr.shape[:2]
    bw = x2 - x1
    bh = y2 - y1
    if bw < 6.0 or bh < 12.0:
        return None

    # ROI del torso (evita cabeza, pantalón/piernas y bordes laterales con césped)
    tx1 = max(0, int(round(x1 + 0.24 * bw)))
    tx2 = min(fw, int(round(x2 - 0.24 * bw)))
    ty1 = max(0, int(round(y1 + 0.16 * bh)))
    ty2 = min(fh, int(round(y1 + 0.54 * bh)))
    if tx2 - tx1 < 3 or ty2 - ty1 < 3:
        return None

    crop = frame_bgr[ty1:ty2, tx1:tx2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    grass_mask = cv2.inRange(
        hsv,
        np.array(hsv_green_low, dtype=np.uint8),
        np.array(hsv_green_high, dtype=np.uint8),
    )
    keep = grass_mask == 0
    if int(np.count_nonzero(keep)) < 6:
        # Si la camiseta misma es verde (ej. equipo verde), usar el centro estricto del torso
        ch, cw = crop.shape[:2]
        inner = crop[ch // 4 : max(ch // 4 + 1, 3 * ch // 4), cw // 4 : max(cw // 4 + 1, 3 * cw // 4)]
        lab_inner = cv2.cvtColor(inner, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        return np.median(lab_inner, axis=0).astype(np.float32)

    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    pixels = lab[keep].astype(np.float32)
    return np.median(pixels, axis=0).astype(np.float32)


def _lab_to_display_bgr(lab_vec: np.ndarray) -> tuple[int, int, int]:
    """Convierte un centroide CIELAB a BGR nítido para renderizado en cancha 2D blanca."""
    lab_u8 = np.clip(np.round(lab_vec), 0, 255).astype(np.uint8).reshape(1, 1, 3)
    bgr = cv2.cvtColor(lab_u8, cv2.COLOR_LAB2BGR)[0, 0]
    # Si es un color muy pálido/blanco, dejarlo blanco limpio para contraste con borde oscuro
    hsv = cv2.cvtColor(bgr.reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0]
    if hsv[1] < 38 and hsv[2] > 165:
        return (248, 248, 248)
    # Realzar ligeramente saturación para distinguir claramente los equipos en 2D
    if hsv[1] >= 38:
        hsv_boost = np.array([[[hsv[0], min(255, int(hsv[1] * 1.25)), min(245, max(70, int(hsv[2] * 1.05)))]]], dtype=np.uint8)
        bgr = cv2.cvtColor(hsv_boost, cv2.COLOR_HSV2BGR)[0, 0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


class TeamColorClassifier:
    """Agrupa jugadores de campo en 2 equipos por color de camiseta y asigna color estable por track_id."""

    def __init__(self, max_samples_per_track: int = 25) -> None:
        self.max_samples_per_track = max_samples_per_track
        self._track_samples: dict[int, list[np.ndarray]] = {}
        self._track_class: dict[int, int] = {}
        self._centroids_feat: Optional[np.ndarray] = None  # (2, 3) en espacio ponderado
        self._team_colors_bgr: dict[int, tuple[int, int, int]] = {
            0: (60, 40, 200),    # Fallback Equipo A
            1: (248, 248, 248),  # Fallback Equipo B
        }
        self._assignments: dict[int, TeamAssignment] = {}

    @staticmethod
    def _to_feature(lab_vec: np.ndarray) -> np.ndarray:
        # Ponderar más croma (a, b) y ligeramente menos luminancia (L) para robustez ante sombras
        return np.array([0.65 * lab_vec[0], lab_vec[1], lab_vec[2]], dtype=np.float32)

    def add_observation(
        self,
        track_id: int,
        class_id: int,
        frame_bgr: np.ndarray,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
    ) -> None:
        if track_id < 0:
            return
        self._track_class[track_id] = class_id
        if class_id != 2:
            return
        buf = self._track_samples.setdefault(track_id, [])
        if len(buf) >= self.max_samples_per_track:
            return
        lab = extract_jersey_lab(frame_bgr, x1, y1, x2, y2)
        if lab is not None:
            buf.append(lab)

    def fit(self) -> dict[int, TeamAssignment]:
        """Ajusta K-Means (K=2) sobre los colores medianos por track y fija las asignaciones."""
        track_ids: list[int] = []
        med_labs: list[np.ndarray] = []
        feats: list[np.ndarray] = []

        for tid, samples in self._track_samples.items():
            if not samples:
                continue
            med = np.median(np.stack(samples, axis=0), axis=0).astype(np.float32)
            track_ids.append(tid)
            med_labs.append(med)
            feats.append(self._to_feature(med))

        if len(feats) >= 2:
            data = np.stack(feats, axis=0).astype(np.float32)
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
            _, labels, centers = cv2.kmeans(data, 2, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
            labels_flat = labels.ravel()

            # Orden estable: equipo 0 = centroide más oscuro/saturado, equipo 1 = más claro
            c0_lab = np.median(np.stack([med_labs[i] for i in range(len(med_labs)) if labels_flat[i] == 0], axis=0), axis=0)
            c1_lab = np.median(np.stack([med_labs[i] for i in range(len(med_labs)) if labels_flat[i] == 1], axis=0), axis=0)
            if float(c0_lab[0]) > float(c1_lab[0]):
                labels_flat = 1 - labels_flat
                centers = centers[[1, 0]]
                c0_lab, c1_lab = c1_lab, c0_lab

            self._centroids_feat = centers.astype(np.float32)
            self._team_colors_bgr[0] = _lab_to_display_bgr(c0_lab)
            self._team_colors_bgr[1] = _lab_to_display_bgr(c1_lab)

            for tid, lbl in zip(track_ids, labels_flat):
                t_id = int(lbl)
                self._assignments[tid] = TeamAssignment(
                    team_id=t_id,
                    team_label="TEAM_A" if t_id == 0 else "TEAM_B",
                    color_bgr=self._team_colors_bgr[t_id],
                )

        # Porteros y árbitros mantienen rol/color propio
        for tid, cls_id in self._track_class.items():
            if cls_id == 1:
                self._assignments[tid] = TeamAssignment(team_id=2, team_label="GK", color_bgr=(215, 165, 0))
            elif cls_id == 3:
                self._assignments[tid] = TeamAssignment(team_id=3, team_label="REF", color_bgr=(45, 45, 45))

        return dict(self._assignments)

    def get_team_colors(self) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        return self._team_colors_bgr[0], self._team_colors_bgr[1]

    def classify_player(
        self,
        track_id: int,
        class_id: int,
        frame_bgr: np.ndarray,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
    ) -> TeamAssignment:
        """Devuelve la asignación de equipo cacheada o clasifica al vuelo si es un track nuevo."""
        if class_id == 1:
            return TeamAssignment(team_id=2, team_label="GK", color_bgr=(215, 165, 0))
        if class_id == 3:
            return TeamAssignment(team_id=3, team_label="REF", color_bgr=(45, 45, 45))
        if track_id in self._assignments:
            return self._assignments[track_id]

        t_id = 0
        if self._centroids_feat is not None:
            lab = extract_jersey_lab(frame_bgr, x1, y1, x2, y2)
            if lab is not None:
                feat = self._to_feature(lab)
                dists = np.linalg.norm(self._centroids_feat - feat[None, :], axis=1)
                t_id = int(np.argmin(dists))
        assign = TeamAssignment(
            team_id=t_id,
            team_label="TEAM_A" if t_id == 0 else "TEAM_B",
            color_bgr=self._team_colors_bgr[t_id],
        )
        if track_id >= 0:
            self._assignments[track_id] = assign
        return assign


def fit_team_classifier_from_video(
    video_path: str,
    players_by_f: dict[int, list[dict[str, Any]]],
    max_sample_frames: int = 80,
) -> TeamColorClassifier:
    """Muestrea frames espaciados del video para entrenar el clasificador de camisetas en <1s."""
    clf = TeamColorClassifier()
    if not players_by_f:
        return clf

    all_frames = sorted(players_by_f.keys())
    step = max(1, len(all_frames) // max(1, max_sample_frames))
    sample_frames = all_frames[::step]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return clf
    try:
        for fr in sample_frames:
            p_list = players_by_f.get(fr)
            if not p_list:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            for p in p_list:
                clf.add_observation(
                    track_id=int(p["track_id"]),
                    class_id=int(p["class_id"]),
                    frame_bgr=frame,
                    x1=float(p["x1"]),
                    y1=float(p["y1"]),
                    x2=float(p["x2"]),
                    y2=float(p["y2"]),
                )
    finally:
        cap.release()

    clf.fit()
    return clf
