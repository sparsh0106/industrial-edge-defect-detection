"""Small ONNX Runtime backend for YOLO26 exports made with nms=False."""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnxruntime as ort


class OnnxDefectDetector:
    def __init__(self, model_path: str | Path, imgsz: int | None = None, threads: int = 0):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        options = ort.SessionOptions()
        if threads > 0:
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        input_shape = model_input.shape
        if len(input_shape) != 4 or input_shape[1] != 3:
            raise ValueError(f"Expected ONNX input [1, 3, H, W], received {input_shape}")

        # Prefer the fixed model tensor dimensions over metadata when available.
        fixed_h, fixed_w = input_shape[2], input_shape[3]
        if isinstance(fixed_h, int) and isinstance(fixed_w, int):
            if fixed_h != fixed_w:
                raise ValueError(f"This project expects square ONNX inputs, received {fixed_h}x{fixed_w}")
            if imgsz is not None and imgsz != fixed_h:
                raise ValueError(f"--imgsz {imgsz} does not match the model input size {fixed_h}")
            self.imgsz = fixed_h
        else:
            self.imgsz = imgsz or self._read_imgsz()

    def _read_imgsz(self) -> int:
        metadata = self.session.get_modelmeta().custom_metadata_map
        if "imgsz" in metadata:
            try:
                size = ast.literal_eval(metadata["imgsz"])
                if isinstance(size, (tuple, list)):
                    return int(size[0])
                return int(size)
            except (ValueError, SyntaxError, TypeError):
                pass
        # The project exports all models at 256 x 256.
        return 256

    @staticmethod
    def preprocess(image: np.ndarray, imgsz: int) -> Tuple[np.ndarray, float, int, int]:
        if image is None or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a valid three-channel BGR image")

        height, width = image.shape[:2]
        scale = min(imgsz / width, imgsz / height)
        resized_w = max(1, int(round(width * scale)))
        resized_h = max(1, int(round(height * scale)))
        resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

        pad_w = imgsz - resized_w
        pad_h = imgsz - resized_h
        pad_left = pad_w // 2
        pad_top = pad_h // 2

        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        canvas[pad_top:pad_top + resized_h, pad_left:pad_left + resized_w] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        return tensor, scale, pad_left, pad_top

    def predict(self, image: np.ndarray, confidence: float = 0.25) -> List[Dict[str, float]]:
        tensor, scale, pad_left, pad_top = self.preprocess(image, self.imgsz)
        output = self.session.run(None, {self.input_name: tensor})[0]
        predictions = np.asarray(output)
        if predictions.ndim == 3:
            predictions = predictions[0]
        if predictions.ndim != 2:
            raise RuntimeError(f"Unexpected model output dimensions: {predictions.shape}")
        if predictions.shape[-1] != 6 and predictions.shape[0] == 6:
            predictions = predictions.T
        if predictions.shape[-1] != 6:
            raise RuntimeError(
                "This inference script expects YOLO26 ONNX output [N, 6]. "
                "Export the model with nms=False. Received " + str(predictions.shape)
            )

        height, width = image.shape[:2]
        detections: List[Dict[str, float]] = []
        for row in predictions:
            x1, y1, x2, y2, score, class_id = map(float, row[:6])
            if score < confidence or int(round(class_id)) != 0:
                continue

            # Undo letterbox padding and resizing.
            x1 = float(np.clip((x1 - pad_left) / scale, 0, width))
            y1 = float(np.clip((y1 - pad_top) / scale, 0, height))
            x2 = float(np.clip((x2 - pad_left) / scale, 0, width))
            y2 = float(np.clip((y2 - pad_top) / scale, 0, height))
            if x2 <= x1 or y2 <= y1:
                continue

            detections.append({
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "confidence": score,
            })
        return detections


def draw_detections(image: np.ndarray, detections: List[Dict[str, float]]) -> np.ndarray:
    rendered = image.copy()
    for detection in detections:
        x1, y1 = int(detection["x1"]), int(detection["y1"])
        x2, y2 = int(detection["x2"]), int(detection["y2"])
        score = detection["confidence"]
        cv2.rectangle(rendered, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(
            rendered, f"defect {score:.2f}", (x1, max(18, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2, cv2.LINE_AA,
        )
    return rendered
