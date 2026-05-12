"""
Instagram Video Generation Pipeline.

Public API — import everything you need from here:

    from pipeline import generate_script, generate_script_audio, render_video
"""

from .config import (
    HAS_GPU,
    TARGET_W,
    TARGET_H,
    FPS,
    SPEED_MULTIPLIER,
    find_ffmpeg,
    load_characters,
    ensure_dirs,
)

from .script_gen import generate_script

from .audio import (
    generate_audio,
    generate_script_audio,
    generate_transcript,
)

from .images import (
    get_first_image_bing,
    download_images,
    map_picture_positions,
    load_image,
    resize_with_aspect_ratio,
)

from .subtitles import generate_ass_subtitles

from .renderer import (
    overlay_image_alpha,
    render_video,
)

__all__ = [
    # Config
    "HAS_GPU",
    "TARGET_W",
    "TARGET_H",
    "FPS",
    "SPEED_MULTIPLIER",
    "find_ffmpeg",
    "load_characters",
    "ensure_dirs",
    # Script
    "generate_script",
    # Audio
    "generate_audio",
    "generate_script_audio",
    "generate_transcript",
    # Images
    "get_first_image_bing",
    "download_images",
    "map_picture_positions",
    "load_image",
    "resize_with_aspect_ratio",
    # Subtitles
    "generate_ass_subtitles",
    # Renderer
    "overlay_image_alpha",
    "render_video",
]
