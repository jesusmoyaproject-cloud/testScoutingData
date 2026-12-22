"""CLI standalone para ejecutar únicamente el módulo de homografía estabilizada."""

import argparse
import json
from pathlib import Path
from typing import Any

from common.config_loader import load_config
from homography.infer import infer_model_format, run_homography_inference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Homografía de cancha (YOLO Pose + Doble Pasada + LK + EMA)")
    parser.add_argument("--config", default=None, help="YAML opcional de perfil (ej. configs/pt.yaml, configs/engine.yaml)")
    parser.add_argument("--video", default=None, help="Ruta al video de entrada")
    parser.add_argument("--model", default=None, help="Ruta al modelo de keypoints (.pt, .engine o OpenVINO)")
    parser.add_argument(
        "--format",
        choices=["auto", "pt", "engine", "openvino"],
        default="auto",
        help="Formato de ejecución (.pt, .engine, openvino). Por defecto se infiere de --model.",
    )
    parser.add_argument("--output-dir", default="outputs/homography", help="Directorio de salida")
    parser.add_argument("--max-frames", type=int, default=None, help="Cantidad máxima de frames (-1 = todo el video)")
    parser.add_argument(
        "--frame-stride",
        "--stride",
        dest="frame_stride",
        type=int,
        default=None,
        help="Intervalo de frames para inferencia YOLO (flujo óptico sigue corriendo cada frame)",
    )
    parser.add_argument("--imgsz", type=int, default=None, help="Resolución de entrada YOLO (ej. 1280)")
    parser.add_argument("--conf", type=float, default=None, help="Confianza mínima YOLO/keypoints (default: 0.5)")
    parser.add_argument("--kpt-conf", type=float, default=None, help="Umbral específico de keypoint (default: --conf)")
    parser.add_argument("--device", default=None, help="Dispositivo (ej. 0, cpu)")
    parser.add_argument("--no-video", action="store_true", help="Desactiva la escritura del video lado a lado")
    parser.add_argument("--video-height", type=int, default=None, help="Altura máxima del video de salida (default: 720, -1 = nativo)")
    parser.add_argument("--log-interval", type=int, default=None, help="Intervalo de logs en frames")
    parser.add_argument("--homo-method", choices=["ransac", "ptz"], default=None, help="Método de homografía ('ptz' o 'ransac')")
    parser.add_argument("--compare-homography", action="store_true", help="Compara RANSAC legacy vs PTZ estabilizado")
    parser.add_argument("--no-line-refinement", action="store_true", help="Desactiva el refinamiento por líneas blancas")
    return parser.parse_args()


def _build_standalone_config(args: argparse.Namespace) -> dict[str, Any]:
    if args.config:
        cfg = load_config(
            config_path=args.config,
            task="homography",
            video_override=args.video,
            model_override=args.model,
            output_dir_override=args.output_dir if args.output_dir != "outputs/homography" else None,
            max_frames_override=args.max_frames,
            frame_stride_override=args.frame_stride,
            device_override=args.device,
        )
    else:
        if not args.video or not args.model:
            raise SystemExit("Debes especificar --video y --model cuando no proporcionas --config.")
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fmt = infer_model_format(args.model, args.format)
        cfg = {
            "name": fmt,
            "model_format": fmt,
            "device": int(args.device) if args.device and args.device.isdigit() else (args.device or 0),
            "video": args.video,
            "model": args.model,
            "task_output_dir": str(out_dir),
            "videos_output_dir": str(out_dir),
            "inference": {
                "imgsz": args.imgsz if args.imgsz is not None else 1280,
                "max_frames": None if (args.max_frames is not None and args.max_frames < 0) else args.max_frames,
                "log_interval": args.log_interval if args.log_interval is not None else 20,
            },
            "homography": {
                "conf": args.conf if args.conf is not None else 0.5,
                "kpt_conf": args.kpt_conf if args.kpt_conf is not None else (args.conf if args.conf is not None else 0.5),
                "yolo_stride": max(1, args.frame_stride) if args.frame_stride is not None else 3,
                "write_video": not args.no_video,
            },
        }

    inf = cfg.setdefault("inference", {})
    homo = cfg.setdefault("homography", {})
    if args.imgsz is not None:
        inf["imgsz"] = args.imgsz
    if args.log_interval is not None:
        inf["log_interval"] = args.log_interval
    if args.conf is not None:
        homo["conf"] = args.conf
        if args.kpt_conf is None:
            homo["kpt_conf"] = args.conf
    if args.kpt_conf is not None:
        homo["kpt_conf"] = args.kpt_conf
    if args.no_video:
        homo["write_video"] = False
    if args.video_height is not None:
        homo["max_video_height"] = args.video_height
    if args.homo_method is not None:
        homo["method"] = args.homo_method
    if args.compare_homography:
        homo.setdefault("debug", {})["compare_with_legacy"] = True
        homo.setdefault("debug", {})["export_comparison_video"] = True
    if args.no_line_refinement:
        homo.setdefault("line_refinement", {})["enabled"] = False
    if args.format != "auto":
        cfg["model_format"] = args.format
    elif args.model:
        cfg["model_format"] = infer_model_format(str(cfg["model"]))

    return cfg


def main() -> None:
    args = parse_args()
    cfg = _build_standalone_config(args)
    metrics = run_homography_inference(cfg)
    metrics_path = Path(cfg["task_output_dir"]) / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
