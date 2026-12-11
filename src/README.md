# Edge Inference Package (`src/`)

Lightweight Python package for running exported FP32 and INT8 YOLO26 ONNX defect detectors directly with **OpenCV** and **ONNX Runtime** (zero PyTorch or Ultralytics runtime dependency).

## Modules

| File | Responsibility |
| :--- | :--- |
| `__init__.py` | Package initialization. |
| `dataset_config.py` | `write_dataset_yaml()` — generates machine-local Ultralytics dataset YAML files with resolved paths so absolute machine paths are never hardcoded. |
| `edge_runtime.py` | Core `OnnxDefectDetector` class: aspect-ratio-preserving letterbox preprocessing, ONNX Runtime CPU session management, output decoding, coordinate rescaling, and `draw_detections()` bounding-box overlay helper. |
| `infer.py` | Command-line entrypoint (`python -m src.infer`) supporting single images, image directories, video files, and live USB camera streams (`--source 0`). |

## CLI Usage

```bash
python -m src.infer \
  --model models/best_fp32.onnx \
  --source dataset/images/test/bent_006.png \
  --output outputs/inference \
  --conf 0.25 \
  --threads 4
```

### Key Arguments

- `--model`: Path to `models/best_fp32.onnx` or `models/best_int8.onnx`
- `--source`: Image path, folder, video path, or integer webcam index (e.g., `0`)
- `--output`: Directory where annotated outputs are written (default: `outputs/inference`)
- `--conf`: Confidence threshold (default: `0.25`)
- `--threads`: ONNX Runtime intra-op CPU thread count (`0` lets runtime decide)
- `--show`: Display an interactive OpenCV preview window
