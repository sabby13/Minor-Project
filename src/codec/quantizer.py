"""
quantizer.py — DCT-based block quantization with adaptive alpha control.

Handles all frequency-domain operations: forward/inverse DCT,
quantization matrix scaling, and block-level encode/decode.
"""

import numpy as np
from scipy.fftpack import dct, idct

# Standard JPEG luminance quantization matrix
JPEG_Q_LUMA = np.array([
    [16, 11, 10, 16, 24,  40,  51,  61],
    [12, 12, 14, 19, 26,  58,  60,  55],
    [14, 13, 16, 24, 40,  57,  69,  56],
    [14, 17, 22, 29, 51,  87,  80,  62],
    [18, 22, 37, 56, 68, 109, 103,  77],
    [24, 35, 55, 64, 81, 104, 113,  92],
    [49, 64, 78, 87,103, 121, 120, 101],
    [72, 92, 95, 98,112, 100, 103,  99],
], dtype=np.float32)


def dct2(block: np.ndarray) -> np.ndarray:
    """2-D separable DCT-II with orthonormal normalisation."""
    return dct(dct(block.T, norm="ortho").T, norm="ortho")


def idct2(block: np.ndarray) -> np.ndarray:
    """2-D separable inverse DCT-II with orthonormal normalisation."""
    return idct(idct(block.T, norm="ortho").T, norm="ortho")


def quantize_block(
    block: np.ndarray,
    alpha: float,
    q_scale: float = 1.0,
    q_matrix: np.ndarray = JPEG_Q_LUMA,
) -> np.ndarray:
    """
    Forward pass: pixel block → quantized DCT coefficients.

    Args:
        block:    (8,8) float32 pixel values in [0,255].
        alpha:    QNet-predicted quality factor (higher = coarser).
        q_scale:  Global rate-control multiplier.
        q_matrix: Base quantization matrix.

    Returns:
        (8,8) int array of quantized DCT coefficients.
    """
    centred = block.astype(np.float32) - 128.0
    dct_coeffs = dct2(centred)
    q_step = q_matrix * alpha * q_scale
    return np.round(dct_coeffs / q_step).astype(np.int16)


def dequantize_block(
    q_block: np.ndarray,
    alpha: float,
    q_scale: float = 1.0,
    q_matrix: np.ndarray = JPEG_Q_LUMA,
) -> np.ndarray:
    """
    Inverse pass: quantized DCT coefficients → reconstructed pixel block.

    Args:
        q_block:  (8,8) int16 quantized coefficients.
        alpha:    Must be the SAME alpha used during quantize_block.
        q_scale:  Same global multiplier used during encoding.
        q_matrix: Same base quantization matrix.

    Returns:
        (8,8) float32 pixel values (not clipped; caller clips as needed).
    """
    q_step = q_matrix * alpha * q_scale
    dct_coeffs = q_block.astype(np.float32) * q_step
    return idct2(dct_coeffs) + 128.0


def compute_psnr(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio between two uint8 frames."""
    mse = np.mean((original.astype(np.float64) - reconstructed.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 10.0 * np.log10(255.0 ** 2 / mse)
