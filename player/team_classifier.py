"""Módulo de clasificación de equipos por color dominante de camiseta (CIELAB + resta local de césped + K-Means)."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Optional
import cv2
import numpy as np


@dataclass(frozen=True)
class TeamAssignment:
    """Asignación de equipo y color BGR de visualización para un jugador/track."""

    team_id: int  # 0 = Equipo A, 1 = Equipo B, 2 = Portero (GK), 3 = Árbitro (REF)
    team_label: str
    color_bgr: tuple[int, int, int]


def _sample_local_grass_lab(
    frame_bgr: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    ty1: int,
    ty2: int,
) -> Optional[np.ndarray]:
    """Estima el color CIELAB del césped local a izquierda y derecha del torso del jugador."""
    fh, fw = frame_bgr.shape[:2]
    patches: list[np.ndarray] = []
    gx1, gx2 = max(0, int(round(x1)) - 7), max(0, int(round(x1)) - 2)
    gx3, gx4 = min(fw, int(round(x2)) + 2), min(fw, int(round(x2)) + 7)
    if gx2 > gx1 and ty2 > ty1:
        patches.append(frame_bgr[ty1:ty2, gx1:gx2])
    if gx4 > gx3 and ty2 > ty1:
        patches.append(frame_bgr[ty1:ty2, gx3:gx4])
    if not patches:
        return None
    lab_all = np.vstack(
        [cv2.cvtColor(p, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32) for p in patches if p.size > 0]
    )
    if len(lab_all) < 4:
        return None
    return np.median(lab_all, axis=0).astype(np.float32)


def extract_jersey_lab(
    frame_bgr: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> Optional[np.ndarray]:
    """
    Extrae el vector CIELAB dominante de la camiseta del jugador usando resta adaptativa
    del césped local (funciona incluso cuando un equipo viste verde o hay sombras fuertes).
    """
    fh, fw = frame_bgr.shape[:2]
    bw = x2 - x1
    bh = y2 - y1
    if bw < 6.0 or bh < 12.0:
        return None

    # ROI estrecho del torso superior (evita cabeza, pantalón, medias y bordes con césped)
    tx1 = max(0, int(round(x1 + 0.25 * bw)))
    tx2 = min(fw, int(round(x2 - 0.25 * bw)))
    ty1 = max(0, int(round(y1 + 0.15 * bh)))
    ty2 = min(fh, int(round(y1 + 0.48 * bh)))
    if tx2 - tx1 < 3 or ty2 - ty1 < 3:
        return None

    crop = frame_bgr[ty1:ty2, tx1:tx2]
    lab_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    if len(lab_crop) < 4:
        return None

    grass_lab = _sample_local_grass_lab(frame_bgr, x1, y1, x2, y2, ty1, ty2)
    if grass_lab is not None:
        # Conservar el 45% de píxeles más alejados del césped local (núcleo más puro de camiseta)
        d_grass = np.linalg.norm(lab_crop - grass_lab[None, :], axis=1)
        order = np.argsort(d_grass)[::-1]
        k_keep = max(4, int(round(0.45 * len(order))))
        core = lab_crop[order[:k_keep]]
        return np.median(core, axis=0).astype(np.float32)

    return np.median(lab_crop, axis=0).astype(np.float32)


def _lab_to_display_bgr(lab_vec: np.ndarray) -> tuple[int, int, int]:
    """Convierte un centroide CIELAB a un color BGR nítido y legible sobre cancha 2D blanca."""
    lab_u8 = np.clip(np.round(lab_vec), 0, 255).astype(np.uint8).reshape(1, 1, 3)
    bgr = cv2.cvtColor(lab_u8, cv2.COLOR_LAB2BGR)[0, 0]
    hsv = cv2.cvtColor(bgr.reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0]
    # Camiseta blanca/muy clara -> blanco limpio (destaca con borde oscuro sobre cancha blanca)
    if hsv[1] < 36 and hsv[2] > 160:
        return (248, 248, 248)
    # Camiseta negra/muy oscura
    if hsv[2] < 55:
        return (35, 35, 35)
    # Realzar saturación para que el tono real de la camiseta sea inconfundible en 2D
    sat = min(255, max(135, int(hsv[1] * 1.6)))
    val = min(235, max(95, int(hsv[2] * 1.05)))
    hsv_boost = np.array([[[int(hsv[0]), sat, val]]], dtype=np.uint8)
    bgr_out = cv2.cvtColor(hsv_boost, cv2.COLOR_HSV2BGR)[0, 0]
    return (int(bgr_out[0]), int(bgr_out[1]), int(bgr_out[2]))


def _ensure_distinct_display_colors(
    c0_lab: np.ndarray,
    c1_lab: np.ndarray,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Convierte los dos centroides a BGR y garantiza contraste visual claro entre Equipo A y Equipo B."""
    bgr0 = _lab_to_display_bgr(c0_lab)
    bgr1 = _lab_to_display_bgr(c1_lab)

    l0 = cv2.cvtColor(np.array([[bgr0]], dtype=np.uint8), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    l1 = cv2.cvtColor(np.array([[bgr1]], dtype=np.uint8), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    if float(np.linalg.norm(l0 - l1)) >= 40.0:
        return bgr0, bgr1

    # Si tras compresión de video ambos quedaron demasiado parecidos, separar preservando el más cromático
    # y llevando el otro hacia su contraste real (ej. blanco/claro o tono complementario)
    chroma0 = float(np.hypot(c0_lab[1] - 128.0, c0_lab[2] - 128.0))
    chroma1 = float(np.hypot(c1_lab[1] - 128.0, c1_lab[2] - 128.0))
    if abs(float(c0_lab[0]) - float(c1_lab[0])) >= 18.0:
        if float(c0_lab[0]) < float(c1_lab[0]):
            return bgr0, (248, 248, 248)
        return (248, 248, 248), bgr1
    # Si uno tiene más componente roja (a > 128) y el otro más verde/azul (a <= 128)
    if float(c0_lab[1]) > float(c1_lab[1]) + 4.0:
        return (40, 35, 215), (65, 165, 65)
    if float(c1_lab[1]) > float(c0_lab[1]) + 4.0:
        return (65, 165, 65), (40, 35, 215)
    return ((40, 35, 215), (248, 248, 248)) if chroma0 >= chroma1 else ((248, 248, 248), (40, 35, 215))


class TeamColorClassifier:
    """Agrupa jugadores de campo en 2 equipos por color de camiseta y asigna color estable por track_id."""

    def __init__(self, max_samples_per_track: int = 30) -> None:
        self.max_samples_per_track = max_samples_per_track
        self._track_samples: dict[int, list[np.ndarray]] = {}
        self._track_class: dict[int, int] = {}
        self._track_median_lab: dict[int, np.ndarray] = {}
        self._use_chroma_mode: bool = True
        self._chroma_spread: float = 0.0
        self._centroids_lab: dict[int, np.ndarray] = {}
        self._centroids_feat: Optional[np.ndarray] = None  # (2, 3)
        self._team_colors_bgr: dict[int, tuple[int, int, int]] = {
            0: (40, 35, 215),    # Fallback Equipo A (rojo)
            1: (248, 248, 248),  # Fallback Equipo B (blanco)
        }
        self._assignments: dict[int, TeamAssignment] = {}

    def _to_feature(self, lab_vec: np.ndarray) -> np.ndarray:
        if self._use_chroma_mode:
            # Priorizar croma (a, b) sobre luminancia (L) para ser inmune a sombras del estadio
            return np.array(
                [0.20 * lab_vec[0], 1.8 * (lab_vec[1] - 128.0), 1.8 * (lab_vec[2] - 128.0)],
                dtype=np.float32,
            )
        # Modo acromático (ej. blanco vs negro/gris)
        return np.array(
            [1.5 * lab_vec[0], 0.8 * (lab_vec[1] - 128.0), 0.8 * (lab_vec[2] - 128.0)],
            dtype=np.float32,
        )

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

        for tid, samples in self._track_samples.items():
            if not samples:
                continue
            med = np.median(np.stack(samples, axis=0), axis=0).astype(np.float32)
            self._track_median_lab[tid] = med
            track_ids.append(tid)
            med_labs.append(med)

        if len(med_labs) >= 2:
            lab_arr = np.stack(med_labs, axis=0)
            chroma_spread = float(np.std(lab_arr[:, 1]) + np.std(lab_arr[:, 2]))
            self._chroma_spread = chroma_spread
            self._use_chroma_mode = chroma_spread >= 5.5

            feats = np.stack([self._to_feature(m) for m in med_labs], axis=0).astype(np.float32)
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.25)
            _, labels, centers = cv2.kmeans(feats, 2, None, criteria, 15, cv2.KMEANS_PP_CENTERS)
            labels_flat = labels.ravel()

            idx0 = [i for i in range(len(med_labs)) if labels_flat[i] == 0]
            idx1 = [i for i in range(len(med_labs)) if labels_flat[i] == 1]
            c0_lab = np.median(lab_arr[idx0], axis=0) if idx0 else lab_arr[0]
            c1_lab = np.median(lab_arr[idx1], axis=0) if idx1 else lab_arr[-1]

            # Orden determinista: Equipo 0 = mayor componente 'a' (o más oscuro si acromático)
            if (self._use_chroma_mode and float(c0_lab[1]) < float(c1_lab[1])) or (
                not self._use_chroma_mode and float(c0_lab[0]) > float(c1_lab[0])
            ):
                labels_flat = 1 - labels_flat
                centers = centers[[1, 0]]
                c0_lab, c1_lab = c1_lab, c0_lab

            self._centroids_feat = centers.astype(np.float32)
            self._centroids_lab = {0: c0_lab.astype(np.float32), 1: c1_lab.astype(np.float32)}
            bgr0, bgr1 = _ensure_distinct_display_colors(c0_lab, c1_lab)
            self._team_colors_bgr[0] = bgr0
            self._team_colors_bgr[1] = bgr1

            for tid, lbl in zip(track_ids, labels_flat):
                t_id = int(lbl)
                self._assignments[tid] = TeamAssignment(
                    team_id=t_id,
                    team_label="TEAM_A" if t_id == 0 else "TEAM_B",
                    color_bgr=self._team_colors_bgr[t_id],
                )

        # Porteros (celeste) y árbitros (negro) mantienen su color de rol
        for tid, cls_id in self._track_class.items():
            if cls_id == 1:
                self._assignments[tid] = TeamAssignment(team_id=2, team_label="GK", color_bgr=(215, 165, 0))
            elif cls_id == 3:
                self._assignments[tid] = TeamAssignment(team_id=3, team_label="REF", color_bgr=(35, 35, 35))

        return dict(self._assignments)

    def get_team_colors(self) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        return self._team_colors_bgr[0], self._team_colors_bgr[1]

    @staticmethod
    def _bgr_to_hex(bgr: tuple[int, int, int]) -> str:
        return f"#{int(bgr[2]):02X}{int(bgr[1]):02X}{int(bgr[0]):02X}"

    def export_color_log(self, output_path: Path) -> dict[str, Any]:
        """Exporta un log JSON detallado con los colores Lab/BGR/HEX detectados por equipo y por track_id."""
        teams_summary: dict[str, Any] = {}
        for t_id, t_name in ((0, "TEAM_A"), (1, "TEAM_B")):
            t_tracks = sorted(tid for tid, a in self._assignments.items() if a.team_id == t_id)
            c_lab = self._centroids_lab.get(t_id)
            raw_bgr = None
            if c_lab is not None:
                bgr_arr = cv2.cvtColor(np.clip(np.round(c_lab), 0, 255).astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_LAB2BGR)[0, 0]
                raw_bgr = [int(bgr_arr[0]), int(bgr_arr[1]), int(bgr_arr[2])]
            disp_bgr = self._team_colors_bgr[t_id]
            teams_summary[t_name] = {
                "team_id": t_id,
                "track_count": len(t_tracks),
                "track_ids": t_tracks,
                "centroid_lab": [round(float(v), 2) for v in c_lab] if c_lab is not None else None,
                "raw_bgr": raw_bgr,
                "raw_hex": self._bgr_to_hex(tuple(raw_bgr)) if raw_bgr is not None else None,  # type: ignore[arg-type]
                "display_bgr": list(disp_bgr),
                "display_hex": self._bgr_to_hex(disp_bgr),
            }

        per_track: list[dict[str, Any]] = []
        for tid in sorted(self._assignments.keys()):
            a = self._assignments[tid]
            med_lab = self._track_median_lab.get(tid)
            raw_bgr = None
            d_a = None
            d_b = None
            if med_lab is not None:
                bgr_arr = cv2.cvtColor(np.clip(np.round(med_lab), 0, 255).astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_LAB2BGR)[0, 0]
                raw_bgr = [int(bgr_arr[0]), int(bgr_arr[1]), int(bgr_arr[2])]
                if self._centroids_feat is not None:
                    feat = self._to_feature(med_lab)
                    d_a = round(float(np.linalg.norm(self._centroids_feat[0] - feat)), 2)
                    d_b = round(float(np.linalg.norm(self._centroids_feat[1] - feat)), 2)
            per_track.append({
                "track_id": tid,
                "class_id": int(self._track_class.get(tid, -1)),
                "team_id": a.team_id,
                "team_label": a.team_label,
                "n_samples": len(self._track_samples.get(tid, [])),
                "median_lab": [round(float(v), 2) for v in med_lab] if med_lab is not None else None,
                "raw_bgr": raw_bgr,
                "raw_hex": self._bgr_to_hex(tuple(raw_bgr)) if raw_bgr is not None else None,  # type: ignore[arg-type]
                "display_bgr": list(a.color_bgr),
                "display_hex": self._bgr_to_hex(a.color_bgr),
                "dist_to_team_a": d_a,
                "dist_to_team_b": d_b,
            })

        payload: dict[str, Any] = {
            "clustering_mode": "chroma" if self._use_chroma_mode else "luminance",
            "chroma_spread": round(self._chroma_spread, 3),
            "total_tracks_classified": len(self._assignments),
            "teams": teams_summary,
            "tracks": per_track,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return payload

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
            return TeamAssignment(team_id=3, team_label="REF", color_bgr=(35, 35, 35))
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
    max_sample_frames: int = 100,
) -> TeamColorClassifier:
    """
    Muestrea frames espaciados de forma SECUENCIAL (`cap.grab()` + `cap.retrieve()`)
    para evitar el desfase de búsqueda H.264 (`CAP_PROP_POS_FRAMES`) que hacía muestrear césped vacío.
    """
    clf = TeamColorClassifier()
    if not players_by_f:
        return clf

    all_frames = sorted(players_by_f.keys())
    step = max(1, len(all_frames) // max(1, max_sample_frames))
    sample_set = set(all_frames[::step])
    max_target_frame = max(sample_set)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return clf
    try:
        cur_frame = 0
        while cur_frame <= max_target_frame:
            if cur_frame in sample_set:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                p_list = players_by_f.get(cur_frame)
                if p_list:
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
            else:
                if not cap.grab():
                    break
            cur_frame += 1
    finally:
        cap.release()

    clf.fit()
    return clf
