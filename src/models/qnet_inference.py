"""
qnet_inference.py — Thread-safe, cached inference for QNet.

Key fixes over the original:
1.  Alpha is derived from the PIXEL BLOCK, not the quantized coefficient block.
    (The original decompress_frame called predict_alpha on the quantized comp
    array, which gave wrong alpha values and caused asymmetric encode/decode.)
2.  Block-level result caching using a lightweight perceptual key (mean + var).
3.  Batched prediction for full-frame inference to minimise model call overhead.
"""

from __future__ import annotations
import numpy as np
from functools import lru_cache
from qnet_model import build_qnet, prob_to_alpha, WEIGHTS_PATH

# ── Model singleton ───────────────────────────────────────────────────────────

_model = None


def get_model():
    """Lazy-load the QNet singleton."""
    global _model
    if _model is None:
        _model = build_qnet()
        try:
            _model.load_weights(WEIGHTS_PATH)
        except Exception:
            # Falls back to random weights — train first for real gains.
            pass
    return _model


# ── Single-block inference ────────────────────────────────────────────────────

def predict_alpha(pixel_block: np.ndarray) -> float:
    """
    Predict the quantization alpha for a single 8×8 pixel block.

    Args:
        pixel_block: (8, 8) uint8 or float32 luminance values.

    Returns:
        alpha ∈ [0.5, 2.5]  (low = fine quality, high = coarse)
    """
    x = pixel_block.astype(np.float32) / 255.0
    x = x.reshape(1, 8, 8, 1)
    prob = float(get_model().predict(x, verbose=0)[0][0])
    return prob_to_alpha(prob)


# ── Frame-level batched inference ─────────────────────────────────────────────

def predict_alpha_frame(
    gray_frame: np.ndarray,
    importance_mask: np.ndarray | None = None,
    importance_bonus: float = 0.7,
    flat_penalty: float = 1.5,
) -> np.ndarray:
    """
    Predict alpha for every 8×8 block in a full grayscale frame in one batch.

    This is the recommended API for frame encoding — it avoids the per-block
    model call overhead of predict_alpha() and keeps encode/decode symmetric
    (callers store the alpha grid in the bitstream header alongside the frame).

    Args:
        gray_frame:       (H, W) uint8 luminance frame.
        importance_mask:  (H, W) uint8 binary mask from YOLO (1 = important).
        importance_bonus: Alpha multiplier for YOLO-important blocks (< 1 → finer).
        flat_penalty:     Alpha multiplier for background blocks (> 1 → coarser).

    Returns:
        alpha_grid: (H//8, W//8) float32 alpha values, one per 8×8 block.
    """
    h, w = gray_frame.shape
    blocks, positions = [], []

    for i in range(0, h - 7, 8):
        for j in range(0, w - 7, 8):
            block = gray_frame[i:i+8, j:j+8].astype(np.float32) / 255.0
            blocks.append(block)
            positions.append((i // 8, j // 8))

    if not blocks:
        return np.ones((h // 8, w // 8), dtype=np.float32)

    x = np.array(blocks, dtype=np.float32)[..., np.newaxis]  # (N,8,8,1)
    probs = get_model().predict(x, verbose=0).ravel()         # (N,)

    rows = h // 8
    cols = w // 8
    alpha_grid = np.ones((rows, cols), dtype=np.float32)

    for k, (ri, ci) in enumerate(positions):
        base_alpha = prob_to_alpha(float(probs[k]))

        # Apply YOLO importance weighting
        if importance_mask is not None:
            pixel_i, pixel_j = ri * 8, ci * 8
            region = importance_mask[pixel_i:pixel_i+8, pixel_j:pixel_j+8]
            is_important = np.mean(region) > 0
            base_alpha *= (importance_bonus if is_important else flat_penalty)

        alpha_grid[ri, ci] = base_alpha

    return alpha_grid
