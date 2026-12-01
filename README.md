# MVTec Metal-Nut Defect Detection — Simplified Edge AI Project

A compact end-to-end computer-vision project for detecting defects in metal nuts and deploying the trained model through ONNX Runtime and Docker.

The project demonstrates:

1. Dataset preparation and YOLO annotation from pixel-level masks.
2. Transfer learning with YOLO26n.
3. FP32 ONNX export and static INT8 post-training quantization.
4. A small FP32-vs-INT8 accuracy and CPU-latency comparison.
5. Containerized image, video, and USB-camera inference.

## Important dataset correction

The uploaded project contained duplicated source images across its saved training, validation, and test folders. In the previous saved split, 11 defective source images overlapped between train and test, and 21 overlapped between train and validation. Some normal images were also duplicated between train and validation.

That makes the old test measurements unsuitable as an independent held-out result. This simplified project includes a rebuilt, deterministic dataset with no overlap:

| Split | Normal | Defective | Total |
|---|---:|---:|---:|
| Train | 176 | 65 | 241 |
| Validation | 44 | 14 | 58 |
| Test | 22 | 14 | 36 |

The model must be retrained on these clean splits. The previous `best.pt`, FP32/INT8 ONNX files, and their metrics are intentionally not copied over as final artifacts.

**Dataset protocol note:** MVTec AD is ordinarily an anomaly-detection benchmark with defect images in its test set. This project deliberately creates a supervised object-detection exercise by splitting those labelled defect examples into train, validation, and test subsets. Results should be described as a custom supervised split of `metal_nut`, not as a standard MVTec AD benchmark result.

## Repository layout

```text
MVTec-Edge-AI-Simplified/
├── dataset/
│   ├── images/{train,val,test}/
│   ├── labels/{train,val,test}/
│   └── data.yaml
├── models/
├── src/
│   ├── dataset_config.py
│   ├── edge_runtime.py
│   └── infer.py
├── docker/
│   ├── Dockerfile.cpu
│   └── requirements-inference.txt
├── configs/                 # Generated machine-local YAML files
├── outputs/                 # Generated metrics and predictions
├── prepare_dataset.py
├── train.py
├── export_models.py
├── evaluate.py
├── benchmark.py
├── requirements-training.txt
└── yolo26n.pt                # Pretrained starting weights
```

## 1. Environment setup

Training and export are intended to run on the development laptop or another machine with a supported PyTorch/Ultralytics environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-training.txt
```

For an NVIDIA GPU, install a PyTorch build compatible with the machine's installed NVIDIA driver/CUDA environment before installing the remaining requirements. Check that PyTorch sees the GPU:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

The bundled `dataset/` folder is already prepared, so the next step can be training. The `prepare_dataset.py` script is included to reproduce the preparation from a separately downloaded MVTec AD `metal_nut` directory.

## 2. Rebuild the dataset from the original MVTec files (optional)

Extract the official `metal_nut` category so it has this structure:

```text
metal_nut/
├── train/good/
├── test/good/
├── test/bent/
├── test/color/
├── test/flip/
├── test/scratch/
└── ground_truth/{bent,color,flip,scratch}/
```

Then run:

```bash
python prepare_dataset.py --source metal_nut --output dataset --overwrite --seed 42
```

`bent`, `color`, and `scratch` masks are converted into connected-component bounding boxes. `flip` uses one whole-mask bounding box because it represents an orientation defect over the nut rather than a set of independent local marks. Normal images receive empty YOLO label files.

The script checks that the final train/validation/test file names do not overlap. It also removes an existing output directory only when `--overwrite` is explicitly supplied.

## 3. Train YOLO26n

```bash
python train.py
```

The training script uses:

- Pretrained `yolo26n.pt` weights.
- One class: `defect`.
- 100 epochs, early stopping patience 20.
- 640-pixel training input.
- A fixed seed of 42.
- Batch size 16.
- GPU 0 when CUDA is available; otherwise CPU.

The best checkpoint is copied to `models/best.pt`.

## 4. Export FP32 and INT8 ONNX

```bash
python export_models.py
```

This creates:

```text
models/best_fp32.onnx
models/best_int8.onnx
```

Both exports use a fixed 256 × 256 input and `nms=False`, which gives YOLO26's NMS-free output layout. The INT8 model is produced using static post-training quantization and calibration images from the training split only. Test images are not used for calibration.

The training split contains 241 images, so this is a relatively small calibration set. Current Ultralytics guidance recommends at least 300 representative calibration images; our dataset does not provide that many training-only samples. Record this limitation when discussing quantization results, and do not assume INT8 will be faster on every processor. See the [ONNX export documentation](https://docs.ultralytics.com/integrations/onnx/).

## 5. Compare model accuracy

```bash
python evaluate.py
```

The script evaluates both ONNX models on the same held-out test split at the exported resolution and saves:

```text
outputs/accuracy_comparison.csv
```

Reported metrics:

- Precision
- Recall
- mAP@0.5
- mAP@0.5:0.95

## 6. Compare CPU latency and model size

```bash
python benchmark.py
```

The benchmark uses the same test images, CPU execution provider, confidence threshold, and input size for both models. It performs five warm-up predictions and reports only:

- Model size (MB)
- Average end-to-end inference pipeline latency (ms/image)
- Average throughput (FPS)

Results are saved to `outputs/benchmark_comparison.csv`.

## 7. Run local inference

Single image:

```bash
python -m src.infer \
  --model models/best_fp32.onnx \
  --source dataset/images/test/good_test_000.png
```

Use the quantized model instead:

```bash
python -m src.infer \
  --model models/best_int8.onnx \
  --source dataset/images/test/good_test_000.png
```

USB camera (camera index 0):

```bash
python -m src.infer --model models/best_int8.onnx --source 0 --show
```

For headless systems, omit `--show`. Camera/video inference is written to `outputs/inference/`. For a static image, the annotated image is saved in the same directory.

The small inference runtime uses OpenCV for image handling and ONNX Runtime's CPU execution provider. It expects the YOLO26 NMS-free `(N, 6)` output generated by `export_models.py`.

## 8. Docker deployment

The container packages the inference code and its runtime dependencies. The ONNX model and input/output folders are mounted at run time, so one image can be reused with either the FP32 or INT8 model.

Build locally:

```bash
docker build -f docker/Dockerfile.cpu -t mvtec-edge-ai:latest .
```

Run image inference:

```bash
docker run --rm \
  -v "$PWD/models:/app/models:ro" \
  -v "$PWD/dataset:/data:ro" \
  -v "$PWD/outputs:/app/outputs" \
  mvtec-edge-ai:latest \
  --model /app/models/best_int8.onnx \
  --source /data/images/test/good_test_000.png
```

Run USB-camera inference on a Linux host:

```bash
docker run --rm --device=/dev/video0 \
  -v "$PWD/models:/app/models:ro" \
  -v "$PWD/outputs:/app/outputs" \
  mvtec-edge-ai:latest \
  --model /app/models/best_int8.onnx \
  --source 0
```

### Build a multi-architecture image for AMD64 and ARM64

The CPU-only Dockerfile is based on a multi-architecture Python image. Build and publish a multi-platform manifest from a machine with Docker Buildx:

```bash
docker buildx inspect mvtec-builder >/dev/null 2>&1 || \
  docker buildx create --name mvtec-builder --driver docker-container

docker buildx use mvtec-builder
docker buildx inspect --bootstrap

docker buildx build \
  --platform linux/amd64,linux/arm64 \
  -f docker/Dockerfile.cpu \
  -t YOUR_DOCKERHUB_USERNAME/mvtec-edge-ai:latest \
  --push .
```

Then pull and run on a compatible target:

```bash
docker pull YOUR_DOCKERHUB_USERNAME/mvtec-edge-ai:latest
```

Docker selects the matching AMD64 or ARM64 image variant. The model is supplied as a mounted file, so it does not need to be baked into the container.

**Portability boundary:** Docker does not make a CUDA container universally compatible with every GPU. This first image deliberately uses CPU ONNX Runtime, avoiding CUDA, TensorRT, and JetPack-specific dependencies. It targets CPU-based AMD64/ARM64 Linux devices; the selected ONNX Runtime 1.20.1 and OpenCV 4.10.0.84 packages publish CPython 3.10 ARM64 wheels. It does not use the Jetson GPU. On your Jetson Nano, the first deployment target is therefore the ARM64 CPU container. A later GPU-accelerated Jetson image must match the board's JetPack/L4T release and use compatible NVIDIA runtime libraries. NVIDIA documents Jetson GPU containers through the NVIDIA Container Runtime and JetPack environment: [NVIDIA Jetson container guide](https://docs.nvidia.com/metropolis/deepstream-nvaie30/dev-guide/text/DS_docker_containers.html).

Docker's multi-platform manifest behavior is documented in the [Docker Buildx multi-platform guide](https://docs.docker.com/build/building/multi-platform/). The registry stores AMD64 and ARM64 variants under one tag, and Docker selects the variant matching the host architecture.

## 9. Final project deliverables

After the pipeline has been run, the key deliverables are:

```text
models/best.pt
models/best_fp32.onnx
models/best_int8.onnx
outputs/accuracy_comparison.csv
outputs/benchmark_comparison.csv
outputs/inference/
```

The final comparison should discuss the trade-off between FP32 and INT8 accuracy, model storage, and CPU latency. The smaller INT8 file is not automatically the faster model; the measured target-hardware result decides.
