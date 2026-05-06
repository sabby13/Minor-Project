"""
qnet_model.py — Quality Network (QNet) for adaptive block-level quantization.

Architecture: lightweight CNN that classifies an 8×8 luminance block as
"detailed" (high spatial frequency) or "flat" (low spatial frequency).
The output probability p ∈ (0,1) is mapped to an alpha factor that scales
the quantization step size:  alpha = 2.5 - 2.0 * p

    p → 1  (detailed) → alpha → 0.5  (fine quantization, preserves detail)
    p → 0  (flat)     → alpha → 2.5  (coarse quantization, saves bits)

NOTE: This is a supervised binary classifier, NOT Q-learning.
The name "QNet" refers to "Quantization Network".
"""

import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv2D, BatchNormalization, GlobalAveragePooling2D,
    Dense, Dropout, Activation,
)
import tensorflow as tf

WEIGHTS_PATH = "qnet.weights.h5"
ALPHA_MAX = 2.5
ALPHA_MIN = 0.5


def build_qnet(dropout_rate: float = 0.2) -> Model:
    """
    Build the QNet classification model.

    Input  : (batch, 8, 8, 1)  — normalised to [0, 1]
    Output : (batch, 1)        — sigmoid probability of "detailed"

    Improvements over original:
    - BatchNormalization for training stability
    - Dropout to reduce overfitting (blocks are highly repetitive)
    - Deeper feature extraction with 3 conv stages
    """
    inp = Input(shape=(8, 8, 1), name="block_input")

    x = Conv2D(16, (3, 3), padding="same", name="conv1")(inp)
    x = BatchNormalization(name="bn1")(x)
    x = Activation("relu")(x)

    x = Conv2D(32, (3, 3), padding="same", name="conv2")(x)
    x = BatchNormalization(name="bn2")(x)
    x = Activation("relu")(x)

    x = Conv2D(64, (3, 3), padding="same", name="conv3")(x)
    x = BatchNormalization(name="bn3")(x)
    x = Activation("relu")(x)

    x = GlobalAveragePooling2D(name="gap")(x)
    x = Dropout(dropout_rate, name="dropout")(x)
    out = Dense(1, activation="sigmoid", name="quality_prob")(x)

    model = Model(inputs=inp, outputs=out, name="QNet")
    return model


def prob_to_alpha(prob: float) -> float:
    """Map classifier probability to a quantization alpha factor."""
    return ALPHA_MAX - (ALPHA_MAX - ALPHA_MIN) * float(prob)


if __name__ == "__main__":
    m = build_qnet()
    m.summary()
    print(f"Trainable parameters: {m.count_params():,}")
