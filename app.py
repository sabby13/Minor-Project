"""
app.py — SmartVid Streamlit demo.

Thin orchestration layer — all logic lives in src/.
"""

import os
import subprocess
import tempfile
import cv2
import numpy as np
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SmartVid — Adaptive Video Compression",
    page_icon="🎬",
    layout="wide",
)

# ── Imports (after sys.path so src/ is importable) ────────────────────────────
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from config import EncoderConfig
from pipeline.encoder import VideoEncoder
from detection.importance import get_importance_mask_temporal
from codec.quantizer import compute_psnr

cfg = EncoderConfig()

# ── Model caching ─────────────────────────────────────────────────────────────

@st.cache_resource
def preload_models():
    from models.qnet_inference import get_model
    from detection.importance import load_yolo
    get_model()
    load_yolo(cfg.yolo_model)

preload_models()


# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🎬 SmartVid — Adaptive Video Compression")
st.caption("QNet + YOLO-guided adaptive DCT quantization with motion compensation")

with st.sidebar:
    st.header("⚙️ Encoder Settings")
    target_kbps      = st.slider("Target Bitrate (kbps)", 100, 2000, 300, step=50)
    i_interval       = st.slider("I-Frame Interval",        1,   60,  30)
    me_block_size    = st.selectbox("Motion Block Size (px)", [8, 16, 32], index=1)
    yolo_every       = st.slider("YOLO Every N Frames",       1,   30,   5)
    show_mask        = st.checkbox("Show Importance Mask Overlay", value=False)

uploaded_file = st.file_uploader("📁 Upload Video", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    suffix = os.path.splitext(uploaded_file.name)[1]

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tfile:
        tfile.write(uploaded_file.read())
        temp_path = tfile.name

    cap = cv2.VideoCapture(temp_path)
    if not cap.isOpened():
        st.error("Could not open video.")
        st.stop()

    fps          = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    raw_output  = "temp_raw.mp4"
    stream_path = "stream.bin"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(
        raw_output, fourcc, fps,
        (cfg.resize_width, cfg.resize_height),
        isColor=True,
    )

    if not out.isOpened():
        st.error("Could not create output writer.")
        st.stop()

    progress    = st.progress(0)
    status_text = st.empty()

    all_stats  = []
    prev_mask  = None
    frame_idx  = 0

    encoder_cfg = EncoderConfig(
        target_bitrate  = target_kbps * 1000,
        i_frame_interval= i_interval,
        me_block_size   = me_block_size,
        yolo_update_every = yolo_every,
    )

    with open(stream_path, "wb") as stream_file:
        encoder = VideoEncoder(
            stream_file,
            target_bitrate   = encoder_cfg.target_bitrate,
            fps              = fps,
            block_size       = encoder_cfg.me_block_size,
            i_frame_interval = encoder_cfg.i_frame_interval,
        )

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (cfg.resize_width, cfg.resize_height))
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            mask = get_importance_mask_temporal(
                frame, prev_mask, frame_idx,
                update_interval = encoder_cfg.yolo_update_every,
                blend_alpha     = encoder_cfg.yolo_blend_alpha,
                model_path      = encoder_cfg.yolo_model,
                conf_threshold  = encoder_cfg.yolo_conf,
            )
            prev_mask = mask

            recon, stats = encoder.encode_frame(gray, mask)
            all_stats.append(stats)

            # Optionally overlay the YOLO mask in red
            recon_bgr = cv2.cvtColor(recon, cv2.COLOR_GRAY2BGR)
            if show_mask and mask is not None:
                overlay = recon_bgr.copy()
                overlay[mask == 1] = [0, 0, 180]
                recon_bgr = cv2.addWeighted(recon_bgr, 0.7, overlay, 0.3, 0)

            out.write(recon_bgr)

            frame_idx += 1
            progress.progress(min(frame_idx / total_frames, 1.0))
            status_text.text(
                f"Frame {frame_idx}/{total_frames} | "
                f"Type={stats.frame_type} | "
                f"Ratio={stats.ratio:.2f}× | "
                f"Q_scale={encoder.q_scale:.2f}"
            )

    cap.release()
    out.release()

    # Re-encode with H.264 for browser playback
    compressed_output = "compressed_output.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-i", raw_output,
        "-vcodec", "libx264", "-b:v", f"{target_kbps}k",
        compressed_output,
    ], check=False, capture_output=True)

    try:
        os.remove(temp_path)
    except Exception:
        pass

    # ── Results ───────────────────────────────────────────────────────────────
    st.success(f"✅ Processed {frame_idx} frames.")

    stream_kb = os.path.getsize(stream_path) / 1024

    col1, col2, col3, col4 = st.columns(4)
    avg_ratio  = np.mean([s.ratio for s in all_stats])
    avg_saved  = np.mean([s.bytes_saved for s in all_stats])
    i_count    = sum(1 for s in all_stats if s.frame_type == "I")
    p_count    = sum(1 for s in all_stats if s.frame_type == "P")

    col1.metric("Custom Stream", f"{stream_kb:.1f} KB")
    col2.metric("Avg Huffman Ratio", f"{avg_ratio:.2f}×")
    col3.metric("I-Frames / P-Frames", f"{i_count} / {p_count}")
    col4.metric("Avg Bytes Saved / Frame", f"{avg_saved:,.0f}")

    st.subheader("🎥 Reconstructed Output")
    st.video(compressed_output)

    with open(compressed_output, "rb") as f:
        st.download_button(
            "⬇️ Download Compressed Video",
            data=f,
            file_name="smartvid_output.mp4",
            mime="video/mp4",
        )

    # Per-frame stats chart
    if all_stats:
        import pandas as pd
        df = pd.DataFrame([{
            "frame": s.frame_index,
            "ratio": s.ratio,
            "type":  s.frame_type,
        } for s in all_stats])
        st.subheader("📊 Per-Frame Compression Ratio")
        st.line_chart(df.set_index("frame")["ratio"])
