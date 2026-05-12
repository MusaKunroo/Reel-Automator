"""
Image search, downloading, and timeline position mapping.

Handles Bing Image Search scraping, concurrent image downloads,
image loading/resizing utilities, and mapping image display tags
to word-level timestamps from the transcript.
"""

import os
import re
import json
import time

import cv2
import requests
import numpy as np
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor

from .config import IMAGES_DOWNLOAD_DIR


# ---------------------------------------------------------------------------
# Bing Image Search
# ---------------------------------------------------------------------------

def get_first_image_bing(query: str) -> str | None:
    """
    Scrape Bing Image Search for the first result URL.

    Args:
        query: Search query string.

    Returns:
        Direct image URL, or None if no result found.
    """
    url = f"https://www.bing.com/images/search?q={query.replace(' ', '+')}"
    html = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}).text
    soup = BeautifulSoup(html, "html.parser")

    img = soup.find("a", class_="iusc")
    if not img:
        return None

    meta = img.get("m")
    if not meta:
        return None

    data = json.loads(meta)
    return data.get("murl")


# ---------------------------------------------------------------------------
# Image Downloading
# ---------------------------------------------------------------------------

def _download_image_sync(
    url: str, filename: str, max_retries: int = 3
) -> bool:
    """
    Download a single image with retry logic and exponential backoff.

    Args:
        url: Image URL to download.
        filename: Local path to save the image.
        max_retries: Maximum retry attempts.

    Returns:
        True if successful, False otherwise.
    """
    headers = {"User-Agent": "Mozilla/5.0"}

    for attempt in range(max_retries):
        try:
            r = requests.get(url, headers=headers, timeout=10)
            if r.status_code == 200:
                os.makedirs(os.path.dirname(filename), exist_ok=True)
                with open(filename, "wb") as f:
                    f.write(r.content)
                print(f"Saved: {filename}")
                return True
            else:
                print(
                    f"Attempt {attempt + 1}/{max_retries}: "
                    f"HTTP {r.status_code} for {filename}"
                )
        except requests.Timeout:
            print(
                f"Attempt {attempt + 1}/{max_retries}: "
                f"Timeout downloading {filename}"
            )
        except Exception as e:
            print(
                f"Attempt {attempt + 1}/{max_retries}: "
                f"Error downloading {filename} — {e}"
            )

        if attempt < max_retries - 1:
            time.sleep(2**attempt)  # Exponential backoff: 1s, 2s, 4s

    print(f"Failed to download {filename} after {max_retries} attempts")
    return False


def download_images(script: dict, max_workers: int = 5) -> dict[str, str]:
    """
    Download all images referenced in the script's pictures array.

    This can run in parallel with TTS since it only needs the script
    (not the transcript).

    Args:
        script: Parsed script dict with a 'pictures' key.
        max_workers: Number of concurrent download threads.

    Returns:
        Mapping of image tags to local file paths.
        Example: {"<img1>": "images/downloaded/img1.png", "<clear>": "<clear>"}
    """
    image_map = {"<clear>": "<clear>"}
    download_tasks = []

    for i, picture_query in enumerate(script.get("pictures", [])):
        print(f"Searching image: {picture_query}")
        link = get_first_image_bing(picture_query)
        if link is None:
            print(f"Warning: Could not find image for '{picture_query}'")
            continue

        image_path = os.path.join(IMAGES_DOWNLOAD_DIR, f"img{i + 1}.png")
        image_map[f"<img{i + 1}>"] = image_path
        download_tasks.append((link, image_path))

    if download_tasks:
        print(f"Downloading {len(download_tasks)} images concurrently...")
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(
                executor.map(
                    lambda args: _download_image_sync(args[0], args[1], max_retries=3),
                    download_tasks,
                )
            )
        print(f"Downloads complete: {sum(results)}/{len(results)} successful")

    return image_map


# ---------------------------------------------------------------------------
# Position Mapping (requires transcript + audio segment durations)
# ---------------------------------------------------------------------------

def map_picture_positions(
    script: dict,
    transcript: dict,
    image_map: dict[str, str],
    audio_segments: list | None = None,
) -> dict[float, str]:
    """
    Map image display tags from dialog text to timestamps.

    Uses TTS audio segment durations to determine each dialog's time range,
    then uses Whisper word timestamps within that range to place images at
    the correct spoken-text position.

    Args:
        script: Parsed script dict with 'dialogs'.
        transcript: Whisper transcription result with word timestamps.
        image_map: Mapping from tag names to file paths (from download_images).
        audio_segments: List of (audio_array, sample_rate) per dialog.
                        Used to compute precise dialog time boundaries.

    Returns:
        Dict mapping timestamps (seconds) to image file paths or "<clear>".
    """
    TAG_PATTERN = re.compile(r"(<img\d+>|<clear>)")

    # --- 1. Extract tags and their relative positions per dialog ---
    # For each dialog, find tags and compute their character position
    # in the "spoken text only" (i.e. with all tags stripped out).
    dialog_tags = []  # List of (dialog_index, tag_name, spoken_char_position)

    for d_idx, dialog in enumerate(script["dialogs"]):
        text = dialog["dialog"]
        spoken_pos = 0  # Character position in spoken-only text

        last_end = 0
        for match in TAG_PATTERN.finditer(text):
            # Characters of spoken text before this tag
            spoken_pos += len(text[last_end : match.start()])
            dialog_tags.append((d_idx, match.group(1), spoken_pos))
            last_end = match.end()

    print(f"Found {len(dialog_tags)} tags: {[(t[1], t[2]) for t in dialog_tags]}")

    # --- 2. Compute dialog time boundaries from audio segments ---
    dialog_boundaries = []  # List of (start_time, end_time)
    if audio_segments:
        current_time = 0.0
        for wav_data, sr in audio_segments:
            duration = len(wav_data) / sr
            dialog_boundaries.append((current_time, current_time + duration))
            current_time += duration
    else:
        # Fallback: treat entire audio as one segment
        if transcript["segments"]:
            last_word = transcript["segments"][-1]["words"][-1]
            dialog_boundaries.append((0.0, last_word["end"]))

    # --- 3. Collect all Whisper words with absolute timestamps ---
    all_words = []
    for segment in transcript["segments"]:
        for w in segment.get("words", []):
            all_words.append(w)

    # --- 4. Map each tag to a timestamp ---
    result = {}

    for d_idx, tag_name, spoken_char_pos in dialog_tags:
        # Resolve tag to file path
        if tag_name not in image_map:
            continue

        if d_idx >= len(dialog_boundaries):
            continue

        seg_start, seg_end = dialog_boundaries[d_idx]

        # Get Whisper words that fall within this dialog's time range
        # (use a small tolerance to catch edge cases)
        tolerance = 0.5
        segment_words = [
            w for w in all_words
            if w["start"] >= seg_start - tolerance
            and w["start"] < seg_end + tolerance
        ]

        if not segment_words:
            # No words found — place at the segment start
            timestamp = seg_start
        else:
            # Count characters through the segment's words until we
            # reach the tag's spoken-text position
            char_count = 0
            timestamp = segment_words[0]["start"]

            for w in segment_words:
                word_text = w["word"].strip()
                char_count += len(word_text) + 1  # +1 for space between words
                if char_count >= spoken_char_pos:
                    timestamp = w["start"]
                    break

        result[timestamp] = image_map[tag_name]

    print(f"Image timeline: {result}")
    return result


# ---------------------------------------------------------------------------
# Image Loading Utilities (for overlays in the renderer)
# ---------------------------------------------------------------------------

def load_image(path: str, target_size: int | None = None):
    """
    Load an image (GIF or static) with optional aspect-ratio-preserving resize.

    Args:
        path: Path to the image file.
        target_size: If set, resize so the longest dimension equals this value,
                     centered on a transparent canvas.

    Returns:
        For static images: BGRA numpy array.
        For GIFs: list of BGRA numpy arrays (one per frame).
        None if the file cannot be loaded.
    """
    if not os.path.exists(path):
        print(f"Not found: {path}")
        return None

    # GIF handling
    if path.lower().endswith(".gif"):
        try:
            cap = cv2.VideoCapture(path)
            frames = []
            while cap.grab():
                ret, frame = cap.retrieve()
                if not ret:
                    break
                if len(frame.shape) == 3 and frame.shape[2] == 3:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
                elif len(frame.shape) == 2:
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGRA)
                frames.append(frame)
            cap.release()

            if len(frames) > 1:
                print(f"GIF loaded: {len(frames)} frames")
                if target_size:
                    frames = [
                        resize_with_aspect_ratio(f, target_size) for f in frames
                    ]
                return frames
        except Exception:
            pass

    # Static image
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"Failed to load: {path}")
        return None

    # Ensure BGRA
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif len(img.shape) == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)

    if target_size:
        img = resize_with_aspect_ratio(img, target_size)

    return img


def resize_with_aspect_ratio(image: np.ndarray, target_size: int) -> np.ndarray:
    """
    Resize an image preserving aspect ratio, centered on a transparent canvas.

    The longer dimension is scaled to target_size. The result is always
    a (target_size x target_size x 4) BGRA array.

    Args:
        image: Input BGRA image.
        target_size: Desired size for the longer dimension.

    Returns:
        Resized image on a transparent square canvas.
    """
    h, w = image.shape[:2]
    scale = target_size / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Create transparent canvas
    canvas = np.zeros((target_size, target_size, 4), dtype=np.uint8)

    # Center the image
    y_offset = (target_size - new_h) // 2
    x_offset = (target_size - new_w) // 2
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized

    return canvas
