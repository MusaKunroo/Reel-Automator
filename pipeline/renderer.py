"""
Single-pass video renderer.

Composites background video, character stickers, and image overlays
in one pass, with ASS subtitles burned in via FFmpeg filter.
Uses the optimized implementation with vectorized sticker blending,
smart frame caching, and GPU-accelerated encoding (h264_nvenc).
"""

import os
import subprocess

import cv2
import numpy as np
import soundfile as sf
from tqdm import tqdm

from .config import (
    HAS_GPU,
    TARGET_W,
    TARGET_H,
    FPS,
    SPEED_MULTIPLIER,
    find_ffmpeg,
    load_characters,
)
from .images import load_image


# ---------------------------------------------------------------------------
# Alpha Compositing
# ---------------------------------------------------------------------------

def overlay_image_alpha(
    img: np.ndarray, img_overlay: np.ndarray, x: int, y: int
) -> np.ndarray:
    """
    Overlay an RGBA image onto a BGR background with alpha blending.

    Uses CuPy for GPU acceleration when available, with NumPy fallback.

    Args:
        img: Background image (BGR, uint8).
        img_overlay: Overlay image (BGRA, uint8).
        x, y: Top-left position for the overlay.

    Returns:
        The composited background image (modified in-place).
    """
    h, w = img.shape[:2]
    h_overlay, w_overlay = img_overlay.shape[:2]

    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + w_overlay, w), min(y + h_overlay, h)

    ox1, oy1 = max(0, -x), max(0, -y)
    ox2, oy2 = ox1 + (x2 - x1), oy1 + (y2 - y1)

    if x1 >= x2 or y1 >= y2 or ox1 >= ox2 or oy1 >= oy2:
        return img

    # GPU path
    if HAS_GPU:
        try:
            import cupy as cp

            alpha_mask = cp.asarray(img_overlay[oy1:oy2, ox1:ox2, 3]) / 255.0
            overlay_rgb = cp.asarray(img_overlay[oy1:oy2, ox1:ox2, :3])
            bg_rgb = cp.asarray(img[y1:y2, x1:x2, :3])

            blended = (
                alpha_mask[..., None] * overlay_rgb
                + (1 - alpha_mask[..., None]) * bg_rgb
            ).astype(cp.uint8)

            img[y1:y2, x1:x2, :3] = cp.asnumpy(blended)
            return img
        except Exception:
            pass  # Fallback to NumPy

    # NumPy fallback
    alpha_mask = img_overlay[oy1:oy2, ox1:ox2, 3:4] / 255.0
    overlay_rgb = img_overlay[oy1:oy2, ox1:ox2, :3].astype(np.float32)
    bg_rgb = img[y1:y2, x1:x2, :3].astype(np.float32)

    blended = (alpha_mask * overlay_rgb + (1 - alpha_mask) * bg_rgb).astype(np.uint8)
    img[y1:y2, x1:x2, :3] = blended
    return img


# ---------------------------------------------------------------------------
# Single-Pass Video Renderer
# ---------------------------------------------------------------------------

def render_video(
    background_path: str,
    audio_path: str,
    script: dict,
    audio_segments: list[tuple[np.ndarray, int]],
    ass_file: str,
    output_path: str,
    image_timeline: dict[float, str] | None = None,
):
    """
    Render the final video in a single pass.

    Composites:
    - Background video (sped up, cropped to 720x1280)
    - Character stickers (positioned Left/Right/Center by appearance order)
    - Image overlays (timed to transcript via image_timeline)
    - ASS subtitles (burned in via FFmpeg subtitle filter)

    Args:
        background_path: Path to background gameplay video.
        audio_path: Path to the stitched TTS audio WAV.
        script: Parsed script dict with 'dialogs'.
        audio_segments: List of (audio_array, sample_rate) per dialog.
        ass_file: Path to the .ass subtitle file.
        output_path: Path for the output .mp4 file.
        image_timeline: Optional dict mapping timestamps to image paths
                        or "<clear>". If None, no image overlays are rendered.
    """
    character_details = load_characters()
    ffmpeg_exe = find_ffmpeg()
    
    # --- Encoder Selection ---
    # Try to auto-detect the best hardware encoder
    encoder = "libx264" # Default fallback
    
    # Check for AMD (AMF) or NVIDIA (NVENC)
    gpu_type = "CPU (Slow)"
    
    # Priority: AMF (AMD) -> NVENC (NVIDIA) -> libx264 (CPU)
    if ffmpeg_exe:
        try:
            # Check if AMF is supported
            encoders = subprocess.check_output([ffmpeg_exe, "-encoders"])
            if b"amf" in encoders:
                encoder = "h264_amf"
                gpu_type = "AMD (AMF)"
            elif b"nvenc" in encoders:
                encoder = "h264_nvenc"
                gpu_type = "NVIDIA (NVENC)"
        except:
            pass

    print(f"Initializing Single-Pass Renderer... (Hardware Acceleration: {gpu_type})")

    # --- 1. Background Video Setup ---
    cap = cv2.VideoCapture(background_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open background video: {background_path}")

    bg_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    bg_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_step = (bg_fps * SPEED_MULTIPLIER) / FPS

    # Pre-calculate crop dimensions
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = max(TARGET_W / orig_w, TARGET_H / orig_h)
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)
    crop_x = (new_w - TARGET_W) // 2
    crop_y = (new_h - TARGET_H) // 2

    print(f"Background FPS: {bg_fps} | Output FPS: {FPS} | Step: {frame_step:.3f}")

    # --- 2. Audio Duration → Total Frames ---
    total_duration = sf.info(audio_path).duration
    total_frames = int(total_duration * FPS)

    # --- 3. FFmpeg Subprocess ---
    abs_ass_path = (
        os.path.abspath(ass_file).replace("\\", "/").replace(":", "\\:")
    )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    command = [
        ffmpeg_exe,
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{TARGET_W}x{TARGET_H}",
        "-pix_fmt", "bgr24",
        "-r", str(FPS),
        "-i", "-",               # Pipe: raw video frames
        "-i", audio_path,        # Input: audio file
        "-map", "0:v",
        "-map", "1:a",
        "-vf", f"subtitles='{abs_ass_path}'",
        "-c:v", encoder,
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        output_path,
    ]

    # stderr=DEVNULL prevents buffer deadlock at ~1% progress
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=10**8,
    )

    # --- 4. Preload Character Stickers (Vectorized) ---
    sticker_cache = {}
    unique_names = list(dict.fromkeys(d["name"] for d in script["dialogs"]))
    pos_map = {name: i % 3 for i, name in enumerate(unique_names)}

    for name in unique_names:
        path = character_details[name]["sticker"]
        stk = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if stk is None:
            print(f"Warning: Sticker not found: {path}")
            continue
        h, w = stk.shape[:2]
        s = 600 / max(h, w)
        stk = cv2.resize(stk, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        sticker_cache[name] = {
            "rgb": stk[:, :, :3].astype(np.float32),
            "alpha": (stk[:, :, 3:4] / 255.0).astype(np.float32),
        }

    # --- 5. Build Sticker Timeline ---
    sticker_timeline = []
    curr_t = 0.0
    for i, (wav, sr) in enumerate(audio_segments):
        dur = len(wav) / sr
        sticker_timeline.append(
            (int(curr_t * FPS), int((curr_t + dur) * FPS), script["dialogs"][i]["name"])
        )
        curr_t += dur

    # --- 6. Build Image Overlay Timeline (frame-indexed) ---
    overlay_frame_map = {}  # frame_index -> image_path or None
    overlay_cache = {}      # image_path -> loaded BGRA array

    if image_timeline:
        OVERLAY_SIZE = 500
        overlay_x = (TARGET_W - OVERLAY_SIZE) // 2
        overlay_y = 10

        timestamps = sorted(float(t) for t in image_timeline.keys())
        for i, ts in enumerate(timestamps):
            start_frame = int(ts * FPS)
            end_frame = (
                int(timestamps[i + 1] * FPS) if i + 1 < len(timestamps) else total_frames
            )
            value = image_timeline[ts]

            for f in range(start_frame, min(end_frame, total_frames)):
                overlay_frame_map[f] = None if value == "<clear>" else value

        # Pre-load overlay images
        unique_images = {v for v in image_timeline.values() if v != "<clear>"}
        for img_path in unique_images:
            loaded = load_image(img_path, target_size=OVERLAY_SIZE)
            if loaded is not None:
                overlay_cache[img_path] = loaded

    # --- 7. Render Loop ---
    print(f"Rendering {total_frames} frames...")

    cap_pos = -1
    last_frame = None

    try:
        with tqdm(total=total_frames, desc="Rendering", unit="f", ncols=80) as pbar:
            for f_idx in range(total_frames):
                # --- Background frame (smart seeking) ---
                target_bg = int(f_idx * frame_step) % bg_total

                if target_bg != cap_pos:
                    if target_bg < cap_pos:  # Video looped
                        cap.set(cv2.CAP_PROP_POS_FRAMES, target_bg)
                        cap_pos = target_bg

                    # Skip frames efficiently via grab()
                    while cap_pos < target_bg:
                        cap.grab()
                        cap_pos += 1

                    ret, raw_frame = cap.read()
                    cap_pos += 1
                    if not ret:
                        break

                    raw_frame = cv2.resize(
                        raw_frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR
                    )
                    last_frame = raw_frame[
                        crop_y : crop_y + TARGET_H, crop_x : crop_x + TARGET_W
                    ].astype(np.float32)

                final_frame = last_frame.copy()

                # --- Composite character sticker ---
                for start, end, name in sticker_timeline:
                    if start <= f_idx < end:
                        data = sticker_cache.get(name)
                        if data:
                            stk_rgb = data["rgb"]
                            alpha = data["alpha"]
                            sh, sw = stk_rgb.shape[:2]

                            pos = pos_map[name]
                            if pos == 0:
                                x = 0
                            elif pos == 1:
                                x = TARGET_W - sw
                            else:
                                x = (TARGET_W - sw) // 2
                            y = TARGET_H - sh

                            roi = final_frame[y : y + sh, x : x + sw]
                            final_frame[y : y + sh, x : x + sw] = (
                                stk_rgb * alpha + roi * (1 - alpha)
                            )
                        break

                # --- Composite image overlay ---
                img_path = overlay_frame_map.get(f_idx)
                if img_path and img_path in overlay_cache:
                    overlay_data = overlay_cache[img_path]

                    # GIF: cycle through frames
                    if isinstance(overlay_data, list):
                        overlay = overlay_data[f_idx % len(overlay_data)]
                    else:
                        overlay = overlay_data

                    final_frame_u8 = final_frame.astype(np.uint8)
                    final_frame_u8 = overlay_image_alpha(
                        final_frame_u8, overlay, overlay_x, overlay_y
                    )
                    process.stdin.write(final_frame_u8.tobytes())
                else:
                    process.stdin.write(final_frame.astype(np.uint8).tobytes())

                pbar.update(1)

    finally:
        cap.release()
        if process.stdin:
            process.stdin.close()
        process.wait()

    if process.returncode == 0:
        print(f"Rendering complete! Saved to {output_path}")
    else:
        print(f"FFmpeg exited with code {process.returncode}")
