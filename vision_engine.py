from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
from ultralytics import YOLO

from config import (
    CONFIDENCE_THRESHOLD,
    DISTANCE_STABILITY_DELTA,
    FOCAL_LENGTH_PIXELS,
    MODEL_PATH,
    REAL_OBJECT_WIDTH_METERS,
    TARGET_CLASSES,
    WARNING_DISTANCE,
)


class ADASDetector:
    """YOLOv8-based detector for bicycle and scooter classes."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        warning_distance: float = WARNING_DISTANCE,
        target_classes: set[str] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.warning_distance = warning_distance
        self.target_classes = {
            class_name.lower() for class_name in (target_classes or TARGET_CLASSES)
        }
        self.previous_distances: Dict[str, float] = {}

        try:
            self.model = YOLO(str(self.model_path))
        except Exception as exc:
            raise RuntimeError(f"Model could not be loaded: {self.model_path}") from exc

    @staticmethod
    def calculate_distance(
        bbox: Tuple[int, int, int, int],
        object_width: float = REAL_OBJECT_WIDTH_METERS,
        focal_length: int = FOCAL_LENGTH_PIXELS,
    ) -> float:
        """Estimates object distance using pinhole camera approximation."""
        bbox_width = bbox[2] - bbox[0]
        if bbox_width <= 0:
            return float("inf")

        return (object_width * focal_length) / bbox_width

    def process_frame(self, frame):
        """Runs inference, annotates frame, and returns detection metadata."""
        detections: List[dict] = []

        try:
            results = self.model(frame, stream=True)
        except Exception:
            return frame, detections

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                confidence = float(box.conf[0])
                if confidence < self.confidence_threshold:
                    continue

                class_id = int(box.cls[0])
                class_name = self.model.names[class_id]
                if class_name.lower() not in self.target_classes:
                    continue

                bbox = tuple(box.xyxy[0].cpu().numpy().astype(int))
                distance = self.calculate_distance(bbox)

                object_id = f"{bbox[0]}_{bbox[1]}_{bbox[2]}_{bbox[3]}"
                previous_distance = self.previous_distances.get(object_id)

                if (
                    previous_distance is not None
                    and abs(distance - previous_distance) < DISTANCE_STABILITY_DELTA
                ):
                    self.previous_distances[object_id] = distance
                    continue

                warning = distance < self.warning_distance
                self.previous_distances[object_id] = distance

                detections.append(
                    {
                        "class_name": class_name,
                        "confidence": confidence,
                        "distance": distance,
                        "bbox": bbox,
                        "warning": warning,
                    }
                )

                cv2.rectangle(
                    frame,
                    (bbox[0], bbox[1]),
                    (bbox[2], bbox[3]),
                    (0, 255, 0),
                    2,
                )
                label = (
                    f"{class_name} - Dist: {distance:.2f}m - Conf: {confidence:.2f}"
                )
                cv2.putText(
                    frame,
                    label,
                    (bbox[0], bbox[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )

        return frame, detections
