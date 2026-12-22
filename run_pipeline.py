import argparse
import json
from pathlib import Path
from common.config_loader import load_config
from ball.infer import run_ball_inference
from ball.postprocess import run_ball_postprocess
from player.infer import run_player_inference
from player.postprocess import run_player_postprocess
from homography.infer import run_homography_inference
from combined.pipeline import run_combined_2d_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ScoutingData Video Inference Pipeline")
    parser.add_argument("--config", required=True, help="Ruta al archivo .yaml (openvino.yaml, pt.yaml, engine.yaml)")
    parser.add_argument("--task", required=True, choices=["ball", "player", "homography", "all"], help="Módulo a ejecutar ('all' combina los 3 en plano 2D)")
    parser.add_argument("--video", default=None, help="Sobreescribe la ruta del video definida en el YAML")
    parser.add_argument("--model", default=None, help="Sobreescribe la ruta del modelo definida en el YAML")
    parser.add_argument("--ball-model", default=None, help="Sobreescribe el modelo de balón (para --task all)")
    parser.add_argument("--player-model", default=None, help="Sobreescribe el modelo de jugadores (para --task all)")
    parser.add_argument("--homography-model", default=None, help="Sobreescribe el modelo de homografía (para --task all)")
    parser.add_argument("--output-dir", default=None, help="Sobreescribe el directorio de salida")
    parser.add_argument("--max-frames", type=int, default=None, help="Límite de frames (-1 para procesar todo el video)")
    parser.add_argument("--frame-stride", "--stride", dest="frame_stride", type=int, default=None, help="Procesar cada N frames (1 = todos)")
    parser.add_argument("--device", default=None, help="Sobreescribe device (ej. 0, cpu, intel:gpu)")
    parser.add_argument("--format", choices=["auto", "pt", "engine", "openvino"], default=None, help="Formato de modelo (.pt, .engine, openvino)")
    parser.add_argument("--homo-method", choices=["ransac", "ptz"], default=None, help="Método de homografía ('ptz' o 'ransac')")
    parser.add_argument("--compare-homography", action="store_true", help="Compara RANSAC legacy vs PTZ estabilizado")
    parser.add_argument("--no-line-refinement", action="store_true", help="Desactiva refinamiento por líneas blancas en PTZ")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(
        config_path=args.config,
        task=args.task,
        video_override=args.video,
        model_override=args.model,
        output_dir_override=args.output_dir,
        max_frames_override=args.max_frames,
        device_override=args.device,
        frame_stride_override=args.frame_stride,
        ball_model_override=args.ball_model,
        player_model_override=args.player_model,
        homography_model_override=args.homography_model,
    )
    homo_section = cfg.setdefault("homography", {})
    if args.homo_method is not None:
        homo_section["method"] = args.homo_method
    if args.compare_homography:
        homo_section.setdefault("debug", {})["compare_with_legacy"] = True
        homo_section.setdefault("debug", {})["export_comparison_video"] = True
    if args.no_line_refinement:
        homo_section.setdefault("line_refinement", {})["enabled"] = False

    print(f"=== Ejecutando task='{args.task}' | profile='{cfg.get('name')}' | device='{cfg.get('device')}' ===")
    print(f"Video: {cfg['video']}")
    print(f"Model: {cfg['model']}")

    if args.task == "ball":
        metrics = run_ball_inference(cfg)
        if cfg.get("ball", {}).get("run_postprocess", True):
            pp_metrics = run_ball_postprocess(cfg, Path(metrics["csv_raw"]))
            metrics["postprocess"] = pp_metrics
    elif args.task == "player":
        metrics = run_player_inference(cfg)
        if cfg.get("player", {}).get("run_postprocess", True):
            pp_metrics = run_player_postprocess(cfg, Path(metrics["csv_player"]))
            metrics["postprocess"] = pp_metrics
    elif args.task == "homography":
        if args.homography_model and not args.model:
            cfg["model"] = args.homography_model
        if args.format is not None:
            cfg["model_format"] = None if args.format == "auto" else args.format
        elif args.model or args.homography_model:
            from homography.infer import infer_model_format
            cfg["model_format"] = infer_model_format(str(cfg["model"]))
        metrics = run_homography_inference(cfg)
    else:
        if args.format is not None:
            cfg["model_format"] = None if args.format == "auto" else args.format
        metrics = run_combined_2d_pipeline(cfg)

    metrics["task"] = args.task
    metrics["profile"] = cfg.get("name")
    metrics["model_format"] = cfg.get("model_format")
    metrics["device"] = cfg.get("device")
    metrics["video"] = cfg["video"]
    metrics["model"] = cfg["model"] if cfg["model"] is not None else cfg.get("models")

    metrics_path = Path(cfg["task_output_dir"]) / "metrics.json"
    with open(metrics_path, mode="w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"\n=== Métricas guardadas en {metrics_path} ===")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
