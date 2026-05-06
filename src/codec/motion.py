"""
motion.py — Block-matching motion estimation and compensation.

Uses Three-Step Search (TSS) instead of exhaustive full search,
reducing complexity from O(S²·N) to O(log₂(S)·N) per frame.
"""

from __future__ import annotations
import numpy as np
from typing import List, Tuple

MotionVector = Tuple[int, int, int, int]  # (block_x, block_y, dx, dy)


def _sad(a: np.ndarray, b: np.ndarray) -> float:
    """Sum of Absolute Differences between two blocks."""
    return float(np.sum(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def three_step_search(
    prev: np.ndarray,
    curr: np.ndarray,
    bx: int,
    by: int,
    block_size: int = 16,
    max_step: int = 4,
) -> Tuple[int, int]:
    """
    Three-Step Search for one (bx, by) block.

    Much faster than exhaustive search while retaining good quality.
    Complexity: O(9·log₂(max_step)) vs O(search_range² · 4).
    """
    h, w = prev.shape
    curr_block = curr[by:by+block_size, bx:bx+block_size]
    if curr_block.shape != (block_size, block_size):
        return 0, 0

    cx, cy = bx, by
    step = max_step

    while step >= 1:
        best_sad = float("inf")
        best_dx, best_dy = 0, 0

        for dy in (-step, 0, step):
            for dx in (-step, 0, step):
                ry, rx = cy + dy, cx + dx
                if 0 <= ry <= h - block_size and 0 <= rx <= w - block_size:
                    ref = prev[ry:ry+block_size, rx:rx+block_size]
                    s = _sad(curr_block, ref)
                    if s < best_sad:
                        best_sad = s
                        best_dx, best_dy = dx, dy

        cx += best_dx
        cy += best_dy
        step //= 2

    return cx - bx, cy - by


def motion_estimation(
    prev_frame: np.ndarray,
    curr_frame: np.ndarray,
    block_size: int = 16,
    max_step: int = 8,
) -> Tuple[List[MotionVector], np.ndarray]:
    """
    Estimate motion between two grayscale frames and compute the residual.

    Args:
        prev_frame: (H, W) uint8 reference frame.
        curr_frame: (H, W) uint8 current frame.
        block_size: Macroblock size in pixels (power of 2 recommended).
        max_step:   Initial TSS step size (controls search range).

    Returns:
        (motion_vectors, residual)
        residual is float32 in roughly [-255, 255].
    """
    h, w = curr_frame.shape
    prev_f = prev_frame.astype(np.float32)
    curr_f = curr_frame.astype(np.float32)

    vectors: List[MotionVector] = []
    residual = np.zeros_like(curr_f)

    for by in range(0, h - block_size + 1, block_size):
        for bx in range(0, w - block_size + 1, block_size):
            dx, dy = three_step_search(prev_frame, curr_frame, bx, by, block_size, max_step)

            ref_y = np.clip(by + dy, 0, h - block_size)
            ref_x = np.clip(bx + dx, 0, w - block_size)

            ref_block = prev_f[ref_y:ref_y+block_size, ref_x:ref_x+block_size]
            curr_block = curr_f[by:by+block_size, bx:bx+block_size]

            residual[by:by+block_size, bx:bx+block_size] = curr_block - ref_block
            vectors.append((bx, by, dx, dy))

    return vectors, residual


def motion_compensation(
    prev_frame: np.ndarray,
    motion_vectors: List[MotionVector],
    residual: np.ndarray,
    block_size: int = 16,
) -> np.ndarray:
    """
    Reconstruct a frame from reference + motion vectors + residual.

    Args:
        prev_frame:     (H, W) uint8 reference frame.
        motion_vectors: List of (bx, by, dx, dy).
        residual:       (H, W) float32 residual signal.
        block_size:     Must match the value used in motion_estimation.

    Returns:
        (H, W) uint8 reconstructed frame.
    """
    h, w = prev_frame.shape
    recon = np.zeros((h, w), dtype=np.float32)
    prev_f = prev_frame.astype(np.float32)

    for bx, by, dx, dy in motion_vectors:
        ref_y = int(np.clip(by + dy, 0, h - block_size))
        ref_x = int(np.clip(bx + dx, 0, w - block_size))
        recon[by:by+block_size, bx:bx+block_size] = (
            prev_f[ref_y:ref_y+block_size, ref_x:ref_x+block_size]
            + residual[by:by+block_size, bx:bx+block_size]
        )

    return np.clip(recon, 0, 255).astype(np.uint8)
