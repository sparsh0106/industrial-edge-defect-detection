import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


class OnnxDefectDetector:
    def __init__(self, model_path, threads=0):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(model_path)

        options = ort.SessionOptions()
        if threads > 0:
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        shape = model_input.shape
        if len(shape) != 4 or shape[1] != 3 or not isinstance(shape[2], int) or shape[2] != shape[3]:
            raise ValueError(f"Expected fixed [1,3,H,W] input, received {shape}")
        self.imgsz = shape[2]

    def predict(self, image, confidence=0.25):
        if image is None or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a valid BGR image")

        height, width = image.shape[:2]
        scale = min(self.imgsz / width, self.imgsz / height)
        resized_w = max(1, round(width * scale))
        resized_h = max(1, round(height * scale))
        resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        pad_left = (self.imgsz - resized_w) // 2
        pad_top = (self.imgsz - resized_h) // 2

        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        canvas[pad_top:pad_top + resized_h, pad_left:pad_left + resized_w] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0

        predictions = np.asarray(self.session.run(None, {self.input_name: tensor})[0])
        if predictions.ndim == 3:
            predictions = predictions[0]
        if predictions.ndim != 2:
            raise RuntimeError(f"Unexpected ONNX output shape: {predictions.shape}")
        if predictions.shape[-1] != 6 and predictions.shape[0] == 6:
            predictions = predictions.T
        if predictions.shape[-1] != 6:
            raise RuntimeError(f"Expected YOLO26 output [N,6], received {predictions.shape}")

        detections = []
        for x1, y1, x2, y2, score, class_id in predictions:
            if score < confidence or int(round(float(class_id))) != 0:
                continue
            box = {
                "x1": float(np.clip((x1 - pad_left) / scale, 0, width)),
                "y1": float(np.clip((y1 - pad_top) / scale, 0, height)),
                "x2": float(np.clip((x2 - pad_left) / scale, 0, width)),
                "y2": float(np.clip((y2 - pad_top) / scale, 0, height)),
                "confidence": float(score),
            }
            if box["x2"] > box["x1"] and box["y2"] > box["y1"]:
                detections.append(box)
        return detections


def draw_detections(image, detections):
    output = image.copy()
    for item in detections:
        x1, y1 = int(item["x1"]), int(item["y1"])
        x2, y2 = int(item["x2"]), int(item["y2"])
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(output, f"defect {item['confidence']:.2f}", (x1, max(18, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2, cv2.LINE_AA)
    return output


def main():
    parser = argparse.ArgumentParser(description="MVTec metal-nut ONNX inference")
    parser.add_argument("--model", required=True, help="FP32 or INT8 ONNX model")
    parser.add_argument("--source", required=True, help="Image path or camera index")
    parser.add_argument("--output", default="/app/outputs")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    detector = OnnxDefectDetector(args.model)

    if args.source.isdigit():
        capture = cv2.VideoCapture(int(args.source))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open camera {args.source}")
        writer, frame_count, total_ms = None, 0, 0.0
        fps = capture.get(cv2.CAP_PROP_FPS) or 20.0
        output_path = output_dir / "camera_output.mp4"
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                start = time.perf_counter()
                detections = detector.predict(frame, args.conf)
                total_ms += (time.perf_counter() - start) * 1000
                rendered = draw_detections(frame, detections)
                if writer is None:
                    h, w = rendered.shape[:2]
                    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not create video: {output_path}")
                writer.write(rendered)
                frame_count += 1
        finally:
            capture.release()
            if writer is not None:
                writer.release()
        if frame_count == 0:
            raise RuntimeError("No frames received from camera")
        average_ms = total_ms / frame_count
        print(f"Frames: {frame_count} | {average_ms:.2f} ms/frame | {1000 / average_ms:.2f} FPS")
    else:
        image = cv2.imread(args.source)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {args.source}")
        start = time.perf_counter()
        detections = detector.predict(image, args.conf)
        elapsed_ms = (time.perf_counter() - start) * 1000
        output_path = output_dir / f"{Path(args.source).stem}_prediction.png"
        if not cv2.imwrite(str(output_path), draw_detections(image, detections)):
            raise RuntimeError(f"Could not save {output_path}")
        print(f"Detections: {len(detections)} | {elapsed_ms:.2f} ms | {1000 / max(elapsed_ms, 1e-9):.2f} FPS")

    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
