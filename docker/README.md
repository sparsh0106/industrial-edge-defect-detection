# Docker CPU Deployment (`docker/`)

Containerization files for deploying the MVTec `metal_nut` ONNX defect detector on Linux **AMD64** and **ARM64** CPU edge targets.

## Files

- `Dockerfile.cpu`: Slim `python:3.10-slim-bookworm` image installing only `libglib2.0-0`, `libgl1`, `numpy`, `opencv-python-headless`, and `onnxruntime`. Copies `src/` and both `models/best_fp32.onnx` and `models/best_int8.onnx` into `/app`, with `ENTRYPOINT ["python", "-m", "src.infer"]`.
- `requirements-inference.txt`: Minimal pinned CPU inference dependencies (`numpy==1.26.4`, `opencv-python-headless==4.10.0.84`, `onnxruntime==1.20.1`).

> Note: `../docker_context/inference_app.py` is a self-contained single-file variant written by [`../MVTec_Edge_AI.ipynb`](../MVTec_Edge_AI.ipynb) for standalone notebook demos.

## Build & Run

Run from the **repository root**:

```bash
# Build CPU inference container
docker build -f docker/Dockerfile.cpu -t metal-nut-defect-cpu .

# Run inference on a mounted test image
docker run --rm \
  -v "$(pwd)/dataset/images/test:/data:ro" \
  -v "$(pwd)/outputs:/app/outputs" \
  metal-nut-defect-cpu \
  --model /app/models/best_fp32.onnx \
  --source /data/bent_006.png \
  --output /app/outputs
```

For USB camera inference on Linux hosts, pass the video device through:

```bash
docker run --rm --device /dev/video0:/dev/video0 \
  -v "$(pwd)/outputs:/app/outputs" \
  metal-nut-defect-cpu \
  --model /app/models/best_int8.onnx \
  --source 0
```
