"""Esquema de configuración tipado para el pipeline de homografía (RANSAC vs. PTZ estabilizado)."""

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class ShotCutConfig:
    """Parámetros de detección de cortes de cámara y validación de cámara principal."""

    hist_diff_thresh: float = 0.42
    mad_thresh: float = 24.0
    min_segment_frames: int = 12
    min_grass_ratio: float = 0.22
    min_valid_kpt_rate: float = 0.25
    min_kpts_per_valid_frame: int = 4
    hsv_green_low: tuple[int, int, int] = (30, 35, 35)
    hsv_green_high: tuple[int, int, int] = (92, 255, 255)


@dataclass(frozen=True)
class PTZConfig:
    """Parámetros del modelo proyectivo PTZ con cámara de trípode fija."""

    # Calibración global (Pasada 1)
    calib_max_frames: int = 45
    calib_min_frames: int = 5
    calib_min_kpts: int = 5
    calib_min_kpt_conf: float = 0.55
    calib_collinear_ratio_max: float = 18.0
    calib_min_spread_x_px: float = 180.0
    calib_min_spread_y_px: float = 90.0
    # Posición inicial por defecto en cm (lateral cercano de transmisión FIFA 10500 x 6800 cm)
    # En pitch_config.py: Y=0 es banda superior (lejana) y Y=6800 es banda inferior (cercana).
    default_cam_pos_cm: tuple[float, float, float] = (5250.0, 11300.0, 1800.0)
    cam_bounds_low_cm: tuple[float, float, float] = (-4000.0, 7200.0, 400.0)
    cam_bounds_high_cm: tuple[float, float, float] = (14500.0, 22000.0, 6500.0)

    # Optimización por frame (Pasada 2)
    loss: Literal["soft_l1", "huber", "cauchy", "arctan", "linear"] = "cauchy"
    f_scale_px: float = 5.0
    allow_roll: bool = False
    max_roll_deg: float = 2.0
    min_focal_px: float = 400.0
    max_focal_px: float = 8000.0
    min_tilt_deg: float = 3.0
    max_tilt_deg: float = 75.0
    max_nfev_pass1: int = 120
    max_nfev_pass2: int = 60
    max_reproj_err_px: float = 20.0
    zoom_jump_ratio_thresh: float = 0.15
    calib_trim_err_px: float = 12.0
    outlier_kpt_thresh_px: float = 20.0
    gating_radius_px: float = 85.0
    focal_reg_weight: float = 0.25
    tilt_reg_weight: float = 4.0


@dataclass(frozen=True)
class LineRefinementConfig:
    """Parámetros del refinamiento híbrido por líneas blancas (Distance Transform)."""

    enabled: bool = True
    weight: float = 0.15
    only_when_kpts_lte: int = 6
    max_dist_px: float = 35.0
    tophat_kernel_size: int = 15
    white_thresh: int = 24
    grass_erode_px: int = 5
    player_dilate_px: int = 12
    sample_step_cm: float = 120.0
    min_line_pixels: int = 80


@dataclass(frozen=True)
class TemporalConfig:
    """Parámetros de flujo óptico de respaldo y suavizado bidireccional 1D."""

    lk_enabled: bool = True
    lk_max_width: int = 640
    lk_min_inliers: int = 10
    lk_jump_thresh_px: float = 45.0
    min_reliable_kpts: int = 3
    smoother: Literal["savgol", "rts"] = "savgol"
    savgol_window: int = 25
    savgol_polyorder: int = 2
    focal_median_window: int = 11
    focal_savgol_window: int = 55
    max_interp_gap_frames: int = 30
    rts_process_noise_angle: float = 0.08
    rts_process_noise_focal: float = 4.0
    rts_meas_noise_angle: float = 0.35
    rts_meas_noise_focal: float = 80.0


@dataclass(frozen=True)
class DebugConfig:
    """Parámetros de diagnóstico visual y comparación cuantitativa."""

    enabled: bool = False
    compare_with_legacy: bool = False
    export_diagnostic_video: bool = False
    export_comparison_video: bool = False
    export_expanded_video: bool = True
    expanded_view_mode: Literal["stadium", "centered"] = "stadium"


@dataclass(frozen=True)
class HomographyConfig:
    """Configuración unificada del módulo de homografía."""

    method: Literal["ransac", "ptz"] = "ptz"
    imgsz: int = 1280
    conf: float = 0.5
    kpt_conf: float = 0.5
    yolo_stride: int = 3
    write_video: bool = True
    max_video_height: int = 720
    # Parámetros legacy (RANSAC libre)
    border_margin_px: float = 10.0
    gating_radius_px: float = 90.0
    ransac_thresh_px: float = 8.0
    pass2_primary_thresh_px: float = 10.0
    pass2_secondary_thresh_px: float = 6.0
    max_ema_alpha: float = 0.45
    max_consecutive_misses: int = 15
    # Sub-configuraciones del pipeline estabilizado PTZ
    shot_cut: ShotCutConfig = field(default_factory=ShotCutConfig)
    ptz: PTZConfig = field(default_factory=PTZConfig)
    line_refinement: LineRefinementConfig = field(default_factory=LineRefinementConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "HomographyConfig":
        """Construye HomographyConfig a partir de `cfg` completo o `cfg['homography']`."""
        inf = cfg.get("inference", {}) if "homography" in cfg else {}
        raw = cfg.get("homography", cfg)
        if not isinstance(raw, dict):
            raw = {}

        sc_raw = raw.get("shot_cut", {})
        ptz_raw = raw.get("ptz", {})
        lr_raw = raw.get("line_refinement", {})
        tmp_raw = raw.get("temporal", {})
        dbg_raw = raw.get("debug", {})

        shot_cut = ShotCutConfig(
            hist_diff_thresh=float(sc_raw.get("hist_diff_thresh", 0.42)),
            mad_thresh=float(sc_raw.get("mad_thresh", 24.0)),
            min_segment_frames=int(sc_raw.get("min_segment_frames", 12)),
            min_grass_ratio=float(sc_raw.get("min_grass_ratio", 0.22)),
            min_valid_kpt_rate=float(sc_raw.get("min_valid_kpt_rate", 0.25)),
            min_kpts_per_valid_frame=int(sc_raw.get("min_kpts_per_valid_frame", 4)),
            hsv_green_low=tuple(int(v) for v in sc_raw.get("hsv_green_low", (30, 35, 35))),  # type: ignore[arg-type]
            hsv_green_high=tuple(int(v) for v in sc_raw.get("hsv_green_high", (92, 255, 255))),  # type: ignore[arg-type]
        )

        ptz = PTZConfig(
            calib_max_frames=int(ptz_raw.get("calib_max_frames", 45)),
            calib_min_frames=int(ptz_raw.get("calib_min_frames", 5)),
            calib_min_kpts=int(ptz_raw.get("calib_min_kpts", 5)),
            calib_min_kpt_conf=float(ptz_raw.get("calib_min_kpt_conf", 0.55)),
            calib_collinear_ratio_max=float(ptz_raw.get("calib_collinear_ratio_max", 18.0)),
            calib_min_spread_x_px=float(ptz_raw.get("calib_min_spread_x_px", 180.0)),
            calib_min_spread_y_px=float(ptz_raw.get("calib_min_spread_y_px", 90.0)),
            default_cam_pos_cm=tuple(float(v) for v in ptz_raw.get("default_cam_pos_cm", (5250.0, 11300.0, 1800.0))),  # type: ignore[arg-type]
            cam_bounds_low_cm=tuple(float(v) for v in ptz_raw.get("cam_bounds_low_cm", (-4000.0, 7200.0, 400.0))),  # type: ignore[arg-type]
            cam_bounds_high_cm=tuple(float(v) for v in ptz_raw.get("cam_bounds_high_cm", (14500.0, 22000.0, 6500.0))),  # type: ignore[arg-type]
            loss=str(ptz_raw.get("loss", "cauchy")),  # type: ignore[arg-type]
            f_scale_px=float(ptz_raw.get("f_scale_px", 5.0)),
            allow_roll=bool(ptz_raw.get("allow_roll", False)),
            max_roll_deg=float(ptz_raw.get("max_roll_deg", 2.0)),
            min_focal_px=float(ptz_raw.get("min_focal_px", 400.0)),
            max_focal_px=float(ptz_raw.get("max_focal_px", 8000.0)),
            min_tilt_deg=float(ptz_raw.get("min_tilt_deg", 3.0)),
            max_tilt_deg=float(ptz_raw.get("max_tilt_deg", 75.0)),
            max_nfev_pass1=int(ptz_raw.get("max_nfev_pass1", 120)),
            max_nfev_pass2=int(ptz_raw.get("max_nfev_pass2", 60)),
            max_reproj_err_px=float(ptz_raw.get("max_reproj_err_px", 20.0)),
            zoom_jump_ratio_thresh=float(ptz_raw.get("zoom_jump_ratio_thresh", 0.15)),
            calib_trim_err_px=float(ptz_raw.get("calib_trim_err_px", 12.0)),
            outlier_kpt_thresh_px=float(ptz_raw.get("outlier_kpt_thresh_px", 20.0)),
            gating_radius_px=float(ptz_raw.get("gating_radius_px", 85.0)),
            focal_reg_weight=float(ptz_raw.get("focal_reg_weight", 0.25)),
            tilt_reg_weight=float(ptz_raw.get("tilt_reg_weight", 4.0)),
        )

        line_refinement = LineRefinementConfig(
            enabled=bool(lr_raw.get("enabled", True)),
            weight=float(lr_raw.get("weight", 0.15)),
            only_when_kpts_lte=int(lr_raw.get("only_when_kpts_lte", 6)),
            max_dist_px=float(lr_raw.get("max_dist_px", 35.0)),
            tophat_kernel_size=int(lr_raw.get("tophat_kernel_size", 15)),
            white_thresh=int(lr_raw.get("white_thresh", 24)),
            grass_erode_px=int(lr_raw.get("grass_erode_px", 5)),
            player_dilate_px=int(lr_raw.get("player_dilate_px", 12)),
            sample_step_cm=float(lr_raw.get("sample_step_cm", 120.0)),
            min_line_pixels=int(lr_raw.get("min_line_pixels", 80)),
        )

        temporal = TemporalConfig(
            lk_enabled=bool(tmp_raw.get("lk_enabled", True)),
            lk_max_width=int(tmp_raw.get("lk_max_width", 640)),
            lk_min_inliers=int(tmp_raw.get("lk_min_inliers", 10)),
            lk_jump_thresh_px=float(tmp_raw.get("lk_jump_thresh_px", 45.0)),
            min_reliable_kpts=int(tmp_raw.get("min_reliable_kpts", 3)),
            smoother=str(tmp_raw.get("smoother", "savgol")),  # type: ignore[arg-type]
            savgol_window=int(tmp_raw.get("savgol_window", 25)),
            savgol_polyorder=int(tmp_raw.get("savgol_polyorder", 2)),
            focal_median_window=int(tmp_raw.get("focal_median_window", 11)),
            focal_savgol_window=int(tmp_raw.get("focal_savgol_window", 55)),
            max_interp_gap_frames=int(tmp_raw.get("max_interp_gap_frames", 30)),
            rts_process_noise_angle=float(tmp_raw.get("rts_process_noise_angle", 0.08)),
            rts_process_noise_focal=float(tmp_raw.get("rts_process_noise_focal", 4.0)),
            rts_meas_noise_angle=float(tmp_raw.get("rts_meas_noise_angle", 0.35)),
            rts_meas_noise_focal=float(tmp_raw.get("rts_meas_noise_focal", 80.0)),
        )

        debug = DebugConfig(
            enabled=bool(dbg_raw.get("enabled", False)),
            compare_with_legacy=bool(dbg_raw.get("compare_with_legacy", False)),
            export_diagnostic_video=bool(dbg_raw.get("export_diagnostic_video", False)),
            export_comparison_video=bool(dbg_raw.get("export_comparison_video", False)),
            export_expanded_video=bool(dbg_raw.get("export_expanded_video", True)),
            expanded_view_mode=str(dbg_raw.get("expanded_view_mode", "stadium")),  # type: ignore[arg-type]
        )

        method = str(raw.get("method", "ptz")).lower()
        if method not in ("ransac", "ptz"):
            raise ValueError(f"Método de homografía no soportado: {method!r} (esperado 'ransac' o 'ptz').")

        yolo_conf = float(raw.get("conf", 0.5))
        return cls(
            method=method,  # type: ignore[arg-type]
            imgsz=int(raw.get("imgsz", inf.get("imgsz", 1280))),
            conf=yolo_conf,
            kpt_conf=float(raw.get("kpt_conf", yolo_conf)),
            yolo_stride=max(1, int(raw.get("yolo_stride", inf.get("frame_stride", 3)))),
            write_video=bool(raw.get("write_video", True)),
            max_video_height=int(raw.get("max_video_height", 720)),
            border_margin_px=float(raw.get("border_margin_px", 10.0)),
            gating_radius_px=float(raw.get("gating_radius_px", 90.0)),
            ransac_thresh_px=float(raw.get("ransac_thresh_px", 8.0)),
            pass2_primary_thresh_px=float(raw.get("pass2_primary_thresh_px", 10.0)),
            pass2_secondary_thresh_px=float(raw.get("pass2_secondary_thresh_px", 6.0)),
            max_ema_alpha=float(raw.get("max_ema_alpha", 0.45)),
            max_consecutive_misses=int(raw.get("max_consecutive_misses", 15)),
            shot_cut=shot_cut,
            ptz=ptz,
            line_refinement=line_refinement,
            temporal=temporal,
            debug=debug,
        )
