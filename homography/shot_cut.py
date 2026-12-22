"""Segmentación de tomas (Shot-Cut Detection) y clasificación de cámara principal."""

from dataclasses import dataclass
from typing import List, Optional, Sequence
import cv2
import numpy as np

from homography.config import ShotCutConfig


@dataclass(frozen=True)
class ShotSegment:
    """Representa una toma continua entre cortes de cámara."""

    segment_id: int
    start_idx: int
    end_idx: int  # exclusivo
    is_main_camera: bool
    mean_grass_ratio: float
    valid_kpt_rate: float
    reason: str

    @property
    def length(self) -> int:
        return self.end_idx - self.start_idx


@dataclass(frozen=True)
class FrameSignature:
    """Firma compacta (160x90) de un frame para detección de cortes sin retener frames HD en RAM."""

    gray_small: np.ndarray
    hs_hist: np.ndarray
    grass_ratio: float


def compute_frame_signature(frame_bgr: np.ndarray, cfg: Optional[ShotCutConfig] = None) -> FrameSignature:
    """Extrae firma compacta (gris 160x90, histograma H-S y proporción de césped)."""
    sc_cfg = cfg or ShotCutConfig()
    small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    grass_mask = cv2.inRange(
        hsv,
        np.array(sc_cfg.hsv_green_low, dtype=np.uint8),
        np.array(sc_cfg.hsv_green_high, dtype=np.uint8),
    )
    grass_ratio = float(np.count_nonzero(grass_mask)) / float(grass_mask.size)
    return FrameSignature(gray_small=gray, hs_hist=hist.flatten(), grass_ratio=grass_ratio)


def detect_shot_cuts_from_signatures(
    signatures: Sequence[FrameSignature],
    kpt_counts_per_frame: Optional[Sequence[Optional[int]]] = None,
    cfg: Optional[ShotCutConfig] = None,
) -> tuple[List[ShotSegment], np.ndarray]:
    """Detecta cortes de cámara a partir de firmas compactas y clasifica cada toma."""
    sc_cfg = cfg or ShotCutConfig()
    n = len(signatures)
    if n == 0:
        return [], np.zeros((0,), dtype=bool)

    cut_indices: List[int] = [0]
    grass_ratios = np.array([s.grass_ratio for s in signatures], dtype=np.float32)

    for i in range(1, n):
        prev_s = signatures[i - 1]
        curr_s = signatures[i]
        mad = float(np.mean(cv2.absdiff(curr_s.gray_small, prev_s.gray_small)))
        hist_dist = float(cv2.compareHist(prev_s.hs_hist, curr_s.hs_hist, cv2.HISTCMP_BHATTACHARYYA))
        if (hist_dist > sc_cfg.hist_diff_thresh) or (
            mad > sc_cfg.mad_thresh and hist_dist > 0.55 * sc_cfg.hist_diff_thresh
        ):
            if i - cut_indices[-1] >= 1:
                cut_indices.append(i)

    cut_indices.append(n)

    segments: List[ShotSegment] = []
    is_main_frame = np.zeros(n, dtype=bool)

    for seg_id, (start, end) in enumerate(zip(cut_indices[:-1], cut_indices[1:])):
        seg_len = end - start
        mean_grass = float(np.mean(grass_ratios[start:end]))

        if kpt_counts_per_frame is not None:
            evaluated = [kpt_counts_per_frame[idx] for idx in range(start, end) if kpt_counts_per_frame[idx] is not None]
            if evaluated:
                valid_kpt_rate = float(sum(1 for c in evaluated if c >= sc_cfg.min_kpts_per_valid_frame)) / float(len(evaluated))
            else:
                valid_kpt_rate = 0.0
        else:
            valid_kpt_rate = 1.0

        reasons: List[str] = []
        if seg_len < sc_cfg.min_segment_frames:
            reasons.append(f"corto({seg_len}<{sc_cfg.min_segment_frames})")
        if mean_grass < sc_cfg.min_grass_ratio:
            reasons.append(f"cesped_bajo({mean_grass:.2f}<{sc_cfg.min_grass_ratio:.2f})")
        if kpt_counts_per_frame is not None and valid_kpt_rate < sc_cfg.min_valid_kpt_rate:
            reasons.append(f"kpts_bajos({valid_kpt_rate:.2f}<{sc_cfg.min_valid_kpt_rate:.2f})")

        is_main = len(reasons) == 0
        reason_str = "camara_principal" if is_main else ";".join(reasons)
        segments.append(
            ShotSegment(
                segment_id=seg_id,
                start_idx=start,
                end_idx=end,
                is_main_camera=is_main,
                mean_grass_ratio=mean_grass,
                valid_kpt_rate=valid_kpt_rate,
                reason=reason_str,
            )
        )
        if is_main:
            is_main_frame[start:end] = True

    return segments, is_main_frame


def detect_shot_cuts(
    frames_bgr: Sequence[np.ndarray],
    kpt_counts_per_frame: Optional[Sequence[Optional[int]]] = None,
    cfg: Optional[ShotCutConfig] = None,
) -> tuple[List[ShotSegment], np.ndarray]:
    """Wrapper de conveniencia sobre frames BGR completos."""
    sc_cfg = cfg or ShotCutConfig()
    sigs = [compute_frame_signature(f, sc_cfg) for f in frames_bgr]
    return detect_shot_cuts_from_signatures(sigs, kpt_counts_per_frame=kpt_counts_per_frame, cfg=sc_cfg)
