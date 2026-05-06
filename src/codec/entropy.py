"""
entropy.py — Zigzag scan, Run-Length Encoding, and Huffman coding.

All stateless helpers are pure functions. HuffmanCodec is a reusable
object that can be serialised alongside each compressed frame.
"""

from __future__ import annotations
from collections import Counter
import heapq
import numpy as np
from typing import List, Tuple

# Pre-computed zigzag index pairs for an 8×8 block
ZIGZAG_IDX: List[Tuple[int, int]] = [
    (0,0),(0,1),(1,0),(2,0),(1,1),(0,2),(0,3),(1,2),
    (2,1),(3,0),(4,0),(3,1),(2,2),(1,3),(0,4),(0,5),
    (1,4),(2,3),(3,2),(4,1),(5,0),(6,0),(5,1),(4,2),
    (3,3),(2,4),(1,5),(0,6),(0,7),(1,6),(2,5),(3,4),
    (4,3),(5,2),(6,1),(7,0),(7,1),(6,2),(5,3),(4,4),
    (3,5),(2,6),(1,7),(2,7),(3,6),(4,5),(5,4),(6,3),
    (7,2),(7,3),(6,4),(5,5),(4,6),(3,7),(4,7),(5,6),
    (6,5),(7,4),(7,5),(6,6),(5,7),(6,7),(7,6),(7,7),
]

EOB = 999  # End-of-block sentinel


# ── Zigzag ────────────────────────────────────────────────────────────────────

def zigzag_scan(block: np.ndarray) -> List[int]:
    """Linearise an (8,8) block in zigzag order."""
    return [int(block[r, c]) for r, c in ZIGZAG_IDX]


def zigzag_unscan(flat: List[int]) -> np.ndarray:
    """Reconstruct an (8,8) block from a zigzag-ordered list."""
    block = np.zeros((8, 8), dtype=np.float32)
    for idx, (r, c) in enumerate(ZIGZAG_IDX):
        block[r, c] = flat[idx]
    return block


# ── Run-Length Encoding ───────────────────────────────────────────────────────

def rle_encode(coeffs: List[int]) -> List[Tuple[int, int]]:
    """
    Encode a zigzag coefficient list as (zero_run, value) pairs.
    Terminated with an EOB marker.
    """
    symbols, zero_run = [], 0
    for val in coeffs:
        if val == 0:
            zero_run += 1
        else:
            symbols.append((zero_run, val))
            zero_run = 0
    symbols.append((0, EOB))
    return symbols


def rle_decode(symbols: List[Tuple[int, int]], total: int = 64) -> List[int]:
    """Decode (zero_run, value) pairs back to a flat coefficient list."""
    coeffs = []
    for run, val in symbols:
        if val == EOB:
            break
        coeffs.extend([0] * run)
        coeffs.append(val)
    coeffs.extend([0] * (total - len(coeffs)))
    return coeffs[:total]


def symbols_from_rle(rle_pairs: List[Tuple[int, int]]) -> List[int]:
    """
    Flatten (run, val) pairs into a token stream suitable for Huffman coding.
    Interleaves run and value as separate integer tokens.
    """
    out = []
    for run, val in rle_pairs:
        out.append(run)
        out.append(val)
    return out


# ── Huffman Codec ─────────────────────────────────────────────────────────────

class HuffmanCodec:
    """
    Canonical Huffman codec.

    Typical usage
    -------------
    >>> codec = HuffmanCodec()
    >>> codec.build(all_symbols)          # learns from corpus
    >>> bits = codec.encode(some_symbols)
    >>> recovered = codec.decode(bits)
    >>> byte_data, pad = codec.bits_to_bytes(bits)
    """

    def __init__(self) -> None:
        self.codes: dict[int, str] = {}
        self.reverse: dict[str, int] = {}

    # ── Building ──────────────────────────────────────────────────────────────

    def build(self, symbols: List[int]) -> None:
        """Fit the codec to a list of integer symbols."""
        freq = Counter(symbols)
        if not freq:
            return

        if len(freq) == 1:
            sym = next(iter(freq))
            self.codes = {sym: "0"}
            self.reverse = {"0": sym}
            return

        heap = [[f, i, [sym, [], []]] for i, (sym, f) in enumerate(freq.items())]
        heapq.heapify(heap)
        counter = len(heap)

        while len(heap) > 1:
            lo = heapq.heappop(heap)
            hi = heapq.heappop(heap)
            merged = [lo[0] + hi[0], counter, [None, lo[2], hi[2]]]
            counter += 1
            heapq.heappush(heap, merged)

        self._assign_codes(heap[0][2], "")
        self.reverse = {v: k for k, v in self.codes.items()}

    def _assign_codes(self, node, prefix: str) -> None:
        sym, left, right = node
        if left == [] and right == []:
            self.codes[sym] = prefix or "0"
            return
        self._assign_codes(left, prefix + "0")
        self._assign_codes(right, prefix + "1")

    # ── Encoding / Decoding ───────────────────────────────────────────────────

    def encode(self, symbols: List[int]) -> str:
        """Encode a list of integers to a binary string."""
        return "".join(self.codes[s] for s in symbols)

    def decode(self, bitstring: str) -> List[int]:
        """Decode a binary string back to a list of integers."""
        result, current = [], ""
        for bit in bitstring:
            current += bit
            if current in self.reverse:
                result.append(self.reverse[current])
                current = ""
        return result

    # ── Byte Packing ──────────────────────────────────────────────────────────

    def bits_to_bytes(self, bitstring: str) -> Tuple[bytes, int]:
        """Pack a bitstring into bytes; returns (data, padding_bits)."""
        pad = (8 - len(bitstring) % 8) % 8
        bitstring += "0" * pad
        data = bytearray(int(bitstring[i:i+8], 2) for i in range(0, len(bitstring), 8))
        return bytes(data), pad

    def bytes_to_bits(self, data: bytes, pad: int) -> str:
        """Unpack bytes to a bitstring, removing trailing padding."""
        bits = "".join(f"{b:08b}" for b in data)
        return bits[: len(bits) - pad] if pad else bits


# ── Frame-level helpers ───────────────────────────────────────────────────────

def encode_frame_symbols(q_frame: np.ndarray) -> Tuple[List[int], HuffmanCodec]:
    """
    Encode an entire quantized frame into Huffman-coded tokens.

    Args:
        q_frame: (H, W) int16 array of quantized DCT coefficients.

    Returns:
        (flat_tokens, fitted_codec)
    """
    h, w = q_frame.shape
    all_tokens: List[int] = []

    for i in range(0, h - 7, 8):
        for j in range(0, w - 7, 8):
            block = q_frame[i:i+8, j:j+8]
            zz = zigzag_scan(block)
            rle = rle_encode(zz)
            all_tokens.extend(symbols_from_rle(rle))

    codec = HuffmanCodec()
    codec.build(all_tokens)
    return all_tokens, codec


def compute_entropy_stats(
    tokens: List[int],
    codec: HuffmanCodec,
    h: int,
    w: int,
) -> dict:
    """Return a dict with bit-level compression statistics."""
    bitstring = codec.encode(tokens)
    raw_bits = h * w * 8
    encoded_bits = len(bitstring)
    ratio = raw_bits / max(encoded_bits, 1)
    return {
        "raw_bits": raw_bits,
        "encoded_bits": encoded_bits,
        "ratio": round(ratio, 3),
        "bytes_saved": max((raw_bits - encoded_bits) // 8, 0),
    }
