"""Módulo de homografía estabilizada (RANSAC + LK/EMA y PTZ Fija + Distance Transform)."""

from homography.config import HomographyConfig
from homography.diagnostics import evaluate_homography_sequence, export_comparison_video
from homography.geometry import ViewTransformer, solve_homography_two_pass
from homography.infer import infer_model_format, run_homography_inference
from homography.pitch_config import CONFIG, KEYPOINT_DICT, MODEL_KEYPOINT_LABELS, MODEL_VERTICES
from homography.ptz_model import PTZFrameParams, ptz_to_homography
from homography.ptz_pipeline import FrameKeypointDetections, PTZPipelineResult, solve_ptz_homography_sequence
from homography.shot_cut import ShotSegment, detect_shot_cuts
from homography.stabilizer import HomographyStabilizer, OpticalFlowEMAStabilizer

__all__ = [
    "CONFIG",
    "KEYPOINT_DICT",
    "MODEL_KEYPOINT_LABELS",
    "MODEL_VERTICES",
    "FrameKeypointDetections",
    "HomographyConfig",
    "HomographyStabilizer",
    "OpticalFlowEMAStabilizer",
    "PTZFrameParams",
    "PTZPipelineResult",
    "ShotSegment",
    "ViewTransformer",
    "detect_shot_cuts",
    "evaluate_homography_sequence",
    "export_comparison_video",
    "infer_model_format",
    "ptz_to_homography",
    "run_homography_inference",
    "solve_homography_two_pass",
    "solve_ptz_homography_sequence",
]
