"""
importance.py — YOLO-based spatial importance mask generation.

Detects objects in a frame using YOLOv8 and produces a binary mask
that the encoder uses to apply finer quantization inside bounding boxes.
"""

from __future__ import annotations
import numpy as np
import cv2
from typing import Optional

_yolo_model = None


def load_yolo(model_path: str = "yolov8n.pt"):
    """Lazy-load the YOLO model singleton."""
    global _yolo_model
    if _yolo_model is None:
        from ultralytics import YOLO
        _yolo_model = YOLO(model_path)
    return _yolo_model


def get_importance_mask(
    frame: np.ndarray,
    model_path: str = "yolov8n.pt",
    conf_threshold: float = 0.25,
    dilation_px: int = 8,
) -> np.ndarray:
    """
    Generate a binary importance mask from YOLO detections.

    Args:
        frame:          (H, W, 3) BGR frame.
        model_path:     Path or name of the YOLO checkpoint.
        conf_threshold: Minimum confidence to accept a detection.
        dilation_px:    Dilate bounding boxes by this many pixels to
                        include context around detected objects.

    Returns:
        (H, W) uint8 mask: 1 inside detected objects, 0 elsewhere.
    """
    h, w = frame.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    model = load_yolo(model_path)
    results = model(frame, verbose=False, conf=conf_threshold)

    for box in results[0].boxes.xyxy:
        x1, y1, x2, y2 = map(int, box)
        x1 = max(0, x1 - dilation_px)
        y1 = max(0, y1 - dilation_px)
        x2 = min(w, x2 + dilation_px)
        y2 = min(h, y2 + dilation_px)
        mask[y1:y2, x1:x2] = 1

    return mask


def get_importance_mask_temporal(
    frame: np.ndarray,
    prev_mask: Optional[np.ndarray],
    frame_index: int,
    update_interval: int = 5,
    blend_alpha: float = 0.7,
    **kwargs,
) -> np.ndarray:
    """
    Temporally smoothed importance mask.

    Only runs YOLO every `update_interval` frames; blends new detections
    with the previous mask to reduce flicker at region boundaries.

    Args:
        blend_alpha: Weight of the new mask when blending (0–1).
    """
    if frame_index % update_interval == 0 or prev_mask is None:
        new_mask = get_importance_mask(frame, **kwargs).astype(np.float32)
        if prev_mask is not None:
            blended = blend_alpha * new_mask + (1 - blend_alpha) * prev_mask.astype(np.float32)
            return (blended > 0.5).astype(np.uint8)
        return new_mask.astype(np.uint8)

    return prev_mask
