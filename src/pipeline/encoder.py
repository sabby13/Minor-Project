"""
encoder.py — Frame-level and video-level encoding pipeline.

Orchestrates QNet inference, YOLO masking, DCT quantization, motion
estimation, and entropy coding into a clean encode() API.

Bitstream frame layout
──────────────────────
I-frame:
  [1B]  frame_type = 0x00
  [4B]  float32 Q_scale
  [rows*cols*4B]  alpha_grid (float32 per block)
  [4B]  data_length
  [1B]  huffman_padding_bits
  [NB]  huffman_data

P-frame:
  [1B]  frame_type = 0x01
  [4B]  float32 Q_scale
  [rows*cols*4B]  alpha_grid
  [4B]  num_motion_vectors
  [num_mv * 8B]  motion_vectors as int16 (bx,by,dx,dy each 2B)
  [4B]  data_length
  [1B]  huffman_padding_bits
  [NB]  huffman_data
"""

from __future__ import annotations
import io
import struct
import numpy as np
from dataclasses import dataclass
from typing import BinaryIO, List, Optional, Tuple

from codec.quantizer import quantize_block, JPEG_Q_LUMA
from codec.entropy import encode_frame_symbols, compute_entropy_stats
from codec.motion import motion_estimation
from models.qnet_inference import predict_alpha_frame


@dataclass
class EncodeStats:
    frame_index: int
    frame_type: str           # "I" or "P"
    raw_bits: int
    encoded_bits: int
    ratio: float
    bytes_saved: int
    psnr: Optional[float] = None


class VideoEncoder:
    """
    Stateful encoder that processes frames sequentially.

    Usage
    -----
    enc = VideoEncoder(stream_file)
    for gray_frame, mask in frames:
        stats = enc.encode_frame(gray_frame, mask)
    enc.close()
    """

    def __init__(
        self,
        stream: BinaryIO,
        target_bitrate: int = 300_000,
        fps: int = 25,
        block_size: int = 16,
        i_frame_interval: int = 30,
    ):
        self.stream = stream
        self.target_bits_per_frame = target_bitrate / fps
        self.block_size = block_size
        self.i_frame_interval = i_frame_interval

        self.q_scale = 1.0
        self.prev_gray: Optional[np.ndarray] = None
        self.frame_index = 0

    def encode_frame(
        self,
        gray_frame: np.ndarray,
        importance_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, EncodeStats]:
        """
        Encode one grayscale frame and write to the bitstream.

        Returns
        -------
        recon : reconstructed frame (uint8, same shape as input)
        stats : EncodeStats for this frame
        """
        is_i_frame = (
            self.prev_gray is None
            or self.frame_index % self.i_frame_interval == 0
        )

        # Predict alpha grid ONCE using the pixel-domain frame
        alpha_grid = predict_alpha_frame(gray_frame, importance_mask)

        if is_i_frame:
            recon, stats = self._encode_i_frame(gray_frame, alpha_grid)
        else:
            recon, stats = self._encode_p_frame(gray_frame, alpha_grid)

        # Rate control: proportional controller on Q_scale
        ratio = stats.encoded_bits / max(self.target_bits_per_frame, 1)
        self.q_scale *= 1 + 0.1 * (ratio - 1)
        self.q_scale = float(np.clip(self.q_scale, 0.5, 20.0))

        self.prev_gray = recon.copy()
        self.frame_index += 1
        return recon, stats

    # ── I-frame ───────────────────────────────────────────────────────────────

    def _encode_i_frame(
        self,
        gray: np.ndarray,
        alpha_grid: np.ndarray,
    ) -> Tuple[np.ndarray, EncodeStats]:
        h, w = gray.shape
        q_frame = np.zeros((h, w), dtype=np.int16)

        for i in range(0, h - 7, 8):
            for j in range(0, w - 7, 8):
                block = gray[i:i+8, j:j+8].astype(np.float32)
                alpha = float(alpha_grid[i // 8, j // 8])
                q_frame[i:i+8, j:j+8] = quantize_block(
                    block, alpha, self.q_scale, JPEG_Q_LUMA
                )

        tokens, codec = encode_frame_symbols(q_frame)
        bitstring = codec.encode(tokens)
        data, pad = codec.bits_to_bytes(bitstring)

        # Write bitstream
        s = self.stream
        s.write(b"\x00")  # I-frame
        s.write(struct.pack(">f", self.q_scale))
        s.write(alpha_grid.astype(np.float32).tobytes())
        s.write(struct.pack(">I", len(data)))
        s.write(struct.pack(">B", pad))
        s.write(data)

        stats_dict = compute_entropy_stats(tokens, codec, h, w)
        recon = self._reconstruct_i(q_frame, alpha_grid)

        return recon, EncodeStats(
            frame_index=self.frame_index,
            frame_type="I",
            **stats_dict,
        )

    # ── P-frame ───────────────────────────────────────────────────────────────

    def _encode_p_frame(
        self,
        gray: np.ndarray,
        alpha_grid: np.ndarray,
    ) -> Tuple[np.ndarray, EncodeStats]:
        h, w = gray.shape

        mvs, residual = motion_estimation(
            self.prev_gray, gray, self.block_size
        )

        # Shift residual into [0,255] for quantization
        res_shifted = residual + 128.0
        q_res = np.zeros((h, w), dtype=np.int16)

        for i in range(0, h - 7, 8):
            for j in range(0, w - 7, 8):
                block = res_shifted[i:i+8, j:j+8]
                if block.shape != (8, 8):
                    continue
                alpha = float(alpha_grid[i // 8, j // 8])
                q_res[i:i+8, j:j+8] = quantize_block(
                    block, alpha, self.q_scale, JPEG_Q_LUMA
                )

        tokens, codec = encode_frame_symbols(q_res)
        bitstring = codec.encode(tokens)
        data, pad = codec.bits_to_bytes(bitstring)

        mv_array = np.array(mvs, dtype=np.int16)

        s = self.stream
        s.write(b"\x01")  # P-frame
        s.write(struct.pack(">f", self.q_scale))
        s.write(alpha_grid.astype(np.float32).tobytes())
        s.write(struct.pack(">I", len(mvs)))
        s.write(mv_array.tobytes())
        s.write(struct.pack(">I", len(data)))
        s.write(struct.pack(">B", pad))
        s.write(data)

        stats_dict = compute_entropy_stats(tokens, codec, h, w)
        recon = self._reconstruct_p(q_res, alpha_grid, mvs)

        return recon, EncodeStats(
            frame_index=self.frame_index,
            frame_type="P",
            **stats_dict,
        )

    # ── Reconstruction helpers ─────────────────────────────────────────────────

    def _reconstruct_i(self, q_frame: np.ndarray, alpha_grid: np.ndarray) -> np.ndarray:
        from codec.quantizer import dequantize_block
        h, w = q_frame.shape
        recon = np.zeros((h, w), dtype=np.float32)
        for i in range(0, h - 7, 8):
            for j in range(0, w - 7, 8):
                alpha = float(alpha_grid[i // 8, j // 8])
                recon[i:i+8, j:j+8] = dequantize_block(
                    q_frame[i:i+8, j:j+8], alpha, self.q_scale
                )
        return np.clip(recon, 0, 255).astype(np.uint8)

    def _reconstruct_p(
        self,
        q_res: np.ndarray,
        alpha_grid: np.ndarray,
        mvs: list,
    ) -> np.ndarray:
        from codec.quantizer import dequantize_block
        from codec.motion import motion_compensation
        h, w = q_res.shape
        res = np.zeros((h, w), dtype=np.float32)
        for i in range(0, h - 7, 8):
            for j in range(0, w - 7, 8):
                alpha = float(alpha_grid[i // 8, j // 8])
                res[i:i+8, j:j+8] = dequantize_block(
                    q_res[i:i+8, j:j+8], alpha, self.q_scale
                )
        res -= 128.0
        return motion_compensation(self.prev_gray, mvs, res, self.block_size)

    def close(self):
        pass  # stream lifecycle managed by caller
