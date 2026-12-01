"""Run a YOLO26 FP32 or INT8 ONNX defect detector on an image/video/camera."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from src.edge_runtime import OnnxDefectDetector, draw_detections


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MVTec metal-nut defect detection")
    parser.add_argument("--model", default="models/best_fp32.onnx", help="FP32 or INT8 ONNX model")
    parser.add_argument("--source", required=True, help="Image/video path or camera index, e.g. 0")
    parser.add_argument("--output", default="outputs/inference", help="Directory for annotated output")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--imgsz", type=int, default=None, help="Override ONNX input size")
    parser.add_argument("--threads", type=int, default=0, help="ONNX Runtime CPU threads; 0 lets runtime choose")
    parser.add_argument("--show", action="store_true", help="Display a live window (requires a display)")
    return parser.parse_args()


def process_frame(detector: OnnxDefectDetector, frame, confidence: float):
    start = time.perf_counter()
    detections = detector.predict(frame, confidence)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return draw_detections(frame, detections), detections, elapsed_ms


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    detector = OnnxDefectDetector(args.model, imgsz=args.imgsz, threads=args.threads)

    if args.source.isdigit():
        source = int(args.source)
        capture = cv2.VideoCapture(source)
        output_path = output_dir / "camera_output.mp4"
        source_label = f"camera {source}"
    else:
        source_path = Path(args.source)
        if not source_path.exists():
            raise FileNotFoundError(f"Input source not found: {source_path}")
        image = cv2.imread(str(source_path))
        if image is not None:
            annotated, detections, elapsed_ms = process_frame(detector, image, args.conf)
            output_path = output_dir / f"{source_path.stem}_predicted.png"
            if not cv2.imwrite(str(output_path), annotated):
                raise RuntimeError(f"Could not write output image: {output_path}")
            print(f"Input: {source_path}")
            print(f"Detections: {len(detections)}")
            print(f"Inference pipeline: {elapsed_ms:.2f} ms ({1000.0 / max(elapsed_ms, 1e-9):.2f} FPS)")
            print(f"Saved: {output_path}")
            return
        capture = cv2.VideoCapture(str(source_path))
        output_path = output_dir / f"{source_path.stem}_predicted.mp4"
        source_label = str(source_path)

    if not capture.isOpened():
        raise RuntimeError(f"Could not open source: {source_label}")

    writer = None
    frame_count = 0
    total_ms = 0.0
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 20.0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            annotated, detections, elapsed_ms = process_frame(detector, frame, args.conf)
            frame_count += 1
            total_ms += elapsed_ms

            if writer is None:
                height, width = annotated.shape[:2]
                writer = cv2.VideoWriter(
                    str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Could not create video output: {output_path}")

            writer.write(annotated)
            if args.show:
                cv2.imshow("MVTec Edge AI", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    if frame_count == 0:
        raise RuntimeError("No frames were received from the source")
    average_ms = total_ms / frame_count
    print(f"Source: {source_label}")
    print(f"Frames processed: {frame_count}")
    print(f"Average inference pipeline: {average_ms:.2f} ms/frame")
    print(f"Average throughput: {1000.0 / max(average_ms, 1e-9):.2f} FPS")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
