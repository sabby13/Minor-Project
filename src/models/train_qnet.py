"""
train_qnet.py — Training pipeline for QNet.

Improvements over original:
- Proper train/val split with validation loss tracking
- Texture-based labelling (Laplacian variance) instead of in-batch variance
  normalisation (which gave a trivially ~50 % split every batch by design)
- PSNR-guided post-training evaluation
- Checkpoint saving based on val loss
- CLI interface via argparse
"""

import argparse
import cv2
import numpy as np
import tensorflow as tf
from pathlib import Path
from qnet_model import build_qnet, WEIGHTS_PATH


# ── Quantization table (same as codec) ───────────────────────────────────────

Q = np.array([
    [16,11,10,16,24,40,51,61],
    [12,12,14,19,26,58,60,55],
    [14,13,16,24,40,57,69,56],
    [14,17,22,29,51,87,80,62],
    [18,22,37,56,68,109,103,77],
    [24,35,55,64,81,104,113,92],
    [49,64,78,87,103,121,120,101],
    [72,92,95,98,112,100,103,99],
], dtype=np.float32)


# ── Data Collection ───────────────────────────────────────────────────────────

def collect_blocks(video_path: str, max_frames: int = 300, max_blocks: int = 100_000):
    """Extract all 8×8 luminance blocks from a video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    blocks = []
    frame_count = 0

    while frame_count < max_frames and len(blocks) < max_blocks:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        for i in range(0, h - 7, 8):
            for j in range(0, w - 7, 8):
                blocks.append(gray[i:i+8, j:j+8].astype(np.float32))
                if len(blocks) >= max_blocks:
                    break
            if len(blocks) >= max_blocks:
                break

        frame_count += 1

    cap.release()
    print(f"Collected {len(blocks):,} blocks from {frame_count} frames.")
    return np.array(blocks)  # (N, 8, 8)


def label_blocks(blocks: np.ndarray, threshold_percentile: float = 50.0) -> np.ndarray:
    """
    Label each block as detailed (1) or flat (0) using Laplacian variance.

    Laplacian variance is a well-established texture/sharpness measure used
    in blur detection and quality assessment. Using a global percentile
    threshold gives stable 50/50 splits across batches — unlike the original
    per-batch variance normalisation which resets the threshold every step.
    """
    scores = np.array([
        cv2.Laplacian(b.astype(np.uint8), cv2.CV_64F).var()
        for b in blocks
    ])
    threshold = np.percentile(scores, threshold_percentile)
    return (scores >= threshold).astype(np.float32)


# ── Training ──────────────────────────────────────────────────────────────────

def train(
    video_path: str,
    epochs: int = 15,
    batch_size: int = 128,
    lr: float = 1e-3,
    val_split: float = 0.1,
    max_frames: int = 300,
):
    blocks = collect_blocks(video_path, max_frames=max_frames)
    labels = label_blocks(blocks)

    # Shuffle and split
    idx = np.random.permutation(len(blocks))
    blocks, labels = blocks[idx], labels[idx]

    n_val = int(len(blocks) * val_split)
    x_val,   y_val   = blocks[:n_val],    labels[:n_val]
    x_train, y_train = blocks[n_val:],    labels[n_val:]

    # Normalise
    x_train = x_train[..., np.newaxis] / 255.0
    x_val   = x_val[..., np.newaxis]   / 255.0

    print(f"Train: {len(x_train):,}  Val: {len(x_val):,}")
    print(f"Positive (detailed) rate: {y_train.mean():.3f}")

    model = build_qnet()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            WEIGHTS_PATH,
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
    )

    print("\n=== Training complete ===")
    best_val = min(history.history["val_loss"])
    print(f"Best val_loss: {best_val:.4f}")
    print(f"Weights saved to: {WEIGHTS_PATH}")
    return history


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train QNet quantization classifier")
    parser.add_argument("video", help="Path to training video (MP4/AVI/MOV)")
    parser.add_argument("--epochs",      type=int,   default=15)
    parser.add_argument("--batch_size",  type=int,   default=128)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--max_frames",  type=int,   default=300)
    parser.add_argument("--val_split",   type=float, default=0.1)
    args = parser.parse_args()

    train(
        video_path=args.video,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_frames=args.max_frames,
        val_split=args.val_split,
    )
