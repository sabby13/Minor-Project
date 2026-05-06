"""
config.py — Central configuration for SmartVid.

All tuneable parameters in one place; importable from any module.
"""

from dataclasses import dataclass, field


@dataclass
class EncoderConfig:
    # Resolution
    resize_width:  int = 640
    resize_height: int = 360

    # Rate control
    target_bitrate:    int   = 300_000   # bits/sec
    q_scale_min:       float = 0.5
    q_scale_max:       float = 20.0
    rc_gain:           float = 0.1       # proportional controller gain

    # GOP structure
    i_frame_interval:  int = 30

    # Motion estimation
    me_block_size:     int = 16
    me_max_step:       int = 8           # TSS initial step

    # YOLO
    yolo_model:        str   = "yolov8n.pt"
    yolo_conf:         float = 0.25
    yolo_update_every: int   = 5         # frames between YOLO inference
    yolo_blend_alpha:  float = 0.7

    # QNet
    qnet_weights:      str   = "qnet.weights.h5"
    importance_bonus:  float = 0.7       # alpha multiplier for YOLO regions
    flat_penalty:      float = 1.5       # alpha multiplier for background


@dataclass
class TrainConfig:
    max_frames:           int   = 300
    max_blocks:           int   = 100_000
    epochs:               int   = 15
    batch_size:           int   = 128
    learning_rate:        float = 1e-3
    val_split:            float = 0.1
    texture_percentile:   float = 50.0   # Laplacian var threshold


# Default singleton instances
encoder_cfg = EncoderConfig()
train_cfg   = TrainConfig()
