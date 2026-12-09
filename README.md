# ScoutingData Video Inference

Pipeline modular para inferencia y benchmarking de **balón**, **jugadores** y **homografía** en videos de fútbol, parametrizado con perfiles YAML para **OpenVINO**, **PyTorch (`.pt`)** y **TensorRT (`.engine`)**.

## Estructura del proyecto

```text
scouringData_VideoInference/
├── configs/
│   ├── openvino.yaml      # Perfil local Intel (CPU / iGPU / NPU)
│   ├── pt.yaml            # Perfil PyTorch (.pt)
│   └── engine.yaml        # Perfil TensorRT (.engine) para Colab L4/T4
├── common/
│   ├── config_loader.py   # Carga YAML + overrides por CLI
│   └── video_reader.py    # ThreadedOpenCVReader compartido
├── ball/
│   ├── infer.py           # Inferencia de balón -> detections_raw.csv
│   └── postprocess.py     # Kalman + ByteTrack + Viterbi DP + PCHIP -> detections_clean.csv
├── player/
│   └── infer.py           # Inferencia de jugadores -> detections_player.csv
├── homography/
│   └── infer.py           # Inferencia de keypoints -> keypoints_homography.csv
└── run_pipeline.py        # Punto de entrada único con métricas en metrics.json
```

## Uso en local (OpenVINO)

```bash
pip install -r requirements.txt

python run_pipeline.py \
  --task ball \
  --config configs/openvino.yaml \
  --video "G:/Mi unidad/ScoutingData/videosPartidos/ccVSutc_liga1max_2026_clausura_st.mp4" \
  --model "G:/Mi unidad/ScoutingData/modelos/OpenVino/yolov11m-ball_openvino_model"
```

## Uso en Google Colab (L4 + `.engine`)

```bash
# 1. Clonar repositorio e instalar dependencias
!git clone <URL_DE_TU_REPO>
%cd scouringData_VideoInference
!pip install -r requirements.txt

# 2. Copiar video y modelo al disco local de Colab (/content/) para máximo I/O
# (Opcional) Exportar .pt a .engine directamente en la L4:
!yolo export model=/content/best.pt format=engine imgsz=1280 half=True

# 3. Ejecutar pipeline de balón (u otra tarea: player / homography)
!python run_pipeline.py \
  --task ball \
  --config configs/engine.yaml \
  --video /content/partido.mp4 \
  --model /content/best.engine \
  --output-dir /content/outputs/engine \
  --max-frames -1
```

## Salidas generadas por ejecución
Cada corrida guarda en `<output_dir>/<task>/`:
- `metrics.json`: FPS, tiempo total, frames procesados, cobertura y resumen de post-procesamiento para comparar `.pt` vs `openvino` vs `.engine`.
- `detections_raw.csv` y `detections_clean.csv` (en `--task ball`).
- `detections_player.csv` (en `--task player`).
- `keypoints_homography.csv` (en `--task homography`).


## Módulo `homography` (Estabilizado: Doble Pasada + Flujo Óptico LK + EMA)

El módulo `homography` implementa la calibración FIFA `105m x 68m` (incluyendo arco D para `11/12/21/22`), resolución de homografía en doble pasada (mínimo 4 puntos, rescate de brazo de palanca y guard anti-colinealidad), seguimiento cuadro a cuadro por flujo óptico Lucas-Kanade y suavizado EMA sobre 4 anclas del viewport.

### Ejecución vía `run_pipeline.py`

```bash
# Ejecutar con modelo PyTorch (.pt)
python run_pipeline.py --config configs/pt.yaml --task homography --video ruta/video.mp4 --model ruta/modelo.pt --max-frames 300 --frame-stride 3

# Ejecutar con modelo TensorRT (.engine)
python run_pipeline.py --config configs/engine.yaml --task homography --video ruta/video.mp4 --model ruta/modelo.engine --max-frames -1 --frame-stride 3

# Cambio explícito de formato aunque uses otro YAML base
python run_pipeline.py --config configs/pt.yaml --task homography --format engine --model ruta/modelo.engine --video ruta/video.mp4 --max-frames 500
```

### Ejecución standalone (`homography.pipeline`)

```bash
python -m homography.pipeline --video ruta/video.mp4 --model ruta/modelo.pt --format pt --max-frames 300 --frame-stride 3 --output-dir outputs/homography
python -m homography.pipeline --video ruta/video.mp4 --model ruta/modelo.engine --format engine --max-frames -1 --frame-stride 3 --output-dir outputs/homography
```

### Variables de entrada soportadas
- `--video`: Ruta al video de entrada.
- `--model`: Ruta al modelo YOLO Pose (`.pt`, `.engine` u OpenVINO).
- `--format`: Formato de ejecución (`auto`, `pt`, `engine`, `openvino`). Con `auto` se infiere de la extensión del modelo.
- `--max-frames`: Límite de frames a procesar (`-1` procesa todo el video).
- `--frame-stride` / `--stride`: Cada cuántos frames corre YOLO (el flujo óptico corre siempre cuadro a cuadro).
- `--device`: Dispositivo de inferencia (`0`, `cpu`, etc.).

### Salidas generadas
- `keypoints_metrics.csv`: Métricas por keypoint contra homografía medida.
- `keypoints_pasada2_corregidos.csv`: Diagnóstico por keypoint (pasada 2, aceptado/rechazado, motivo, corrección EMA y distancia en metros).
- `homography_<perfil>.mp4`: Video lado a lado (cancha 2D proyectada + frame anotado con HUD `Frame | Proc`).
- `metrics.json`: Resumen de ejecución (`homography_rate`, median/p95/max en metros, FPS).
