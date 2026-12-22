from pathlib import Path
from typing import Any
import yaml


def load_config(
    config_path: str,
    task: str,
    video_override: str | None = None,
    model_override: str | None = None,
    output_dir_override: str | None = None,
    max_frames_override: int | None = None,
    device_override: str | None = None,
    frame_stride_override: int | None = None,
    ball_model_override: str | None = None,
    player_model_override: str | None = None,
    homography_model_override: str | None = None,
) -> dict[str, Any]:
    """Carga un YAML de configuración y aplica overrides recibidos por CLI."""
    with open(config_path, mode="r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if video_override is not None:
        cfg["video"] = video_override

    models = cfg.setdefault("models", {})
    if model_override is not None and task != "all":
        models[task] = model_override
    if ball_model_override is not None:
        models["ball"] = ball_model_override
    if player_model_override is not None:
        models["player"] = player_model_override
    if homography_model_override is not None:
        models["homography"] = homography_model_override
    cfg["model"] = models.get(task)

    if task == "all":
        missing = [t for t in ("ball", "player", "homography") if not models.get(t)]
        if missing:
            raise ValueError(f"Para task='all' faltan rutas de modelo en YAML para: {missing}")
    elif not cfg.get("model"):
        raise ValueError(f"No se definió ruta de modelo para la tarea '{task}' ni se pasó --model.")

    base_out = Path(output_dir_override or cfg.get("output_dir", "outputs"))
    cfg["base_output_dir"] = str(base_out)
    task_out = base_out / task
    task_out.mkdir(parents=True, exist_ok=True)
    cfg["task_output_dir"] = str(task_out)

    videos_out = Path(cfg.get("videos_dir", "outputs/videos"))
    videos_out.mkdir(parents=True, exist_ok=True)
    cfg["videos_output_dir"] = str(videos_out)

    inf = cfg.setdefault("inference", {})
    if max_frames_override is not None:
        inf["max_frames"] = None if max_frames_override < 0 else max_frames_override
    if frame_stride_override is not None:
        stride_val = max(1, frame_stride_override)
        inf["frame_stride"] = stride_val
        if task == "homography":
            cfg.setdefault("homography", {})["yolo_stride"] = stride_val
    if device_override is not None:
        cfg["device"] = int(device_override) if device_override.isdigit() else device_override

    return cfg
