"""
Instagram Video Generator — Main Orchestrator.

Runs the full pipeline:
1. Generate script via LLM
2. TTS audio generation + image downloads (in parallel)
3. Whisper transcription
4. ASS subtitle generation + image position mapping
5. Single-pass video rendering

Usage:
    python main.py
"""

import os
import json
import numpy as np
from concurrent.futures import ThreadPoolExecutor

from pipeline import (
    ensure_dirs,
    generate_script,
    generate_script_audio,
    generate_transcript,
    generate_ass_subtitles,
    download_images,
    map_picture_positions,
    render_video,
)


def main():
    ensure_dirs()

    # --- 1. Generate Script ---
    print("=" * 60)
    print("STEP 1: Generating Script...")
    print("=" * 60)

    script = generate_script(
        """
        Characters:
        Rick, Morty
        Scenario:
        Rick and Morty from the show Rick and Morty
        The script is about them discussing the simulation hypothesis, its feasibility
        and the possibility of us living in a simulation. The converstaion should be technical
        and upto date with the latest information and conversations on the topic. The characters can also interrupt each other in middle of dialog.
        Make sure you use a lot of funny, interesting and informative imagery in the script. Also use GIFs by specifically searching for gif memes and not just images.
        Tone:
        Dark humor, witty, slightly chaotic.
        Keep the script very short and dark and funny.
        The dialog count should be 2 only
        """
    )
    print(f"Script: {script['title']} | {len(script['dialogs'])} dialogs")

    # Save script for reproducibility
    script_file = f"scripts/script{np.random.randint(10, 99)}.json"
    with open(script_file, "w") as f:
        json.dump(script, f, indent=2)
    print(f"Script saved: {script_file}")

    # --- 2. TTS + Image Downloads (Parallel) ---
    print("\n" + "=" * 60)
    print("STEP 2: Generating Audio + Downloading Images (parallel)...")
    print("=" * 60)

    with ThreadPoolExecutor(max_workers=2) as executor:
        # Start image downloads immediately (only needs script)
        image_future = executor.submit(download_images, script)

        # TTS runs on GPU in the main thread
        audio_file, audio_segments, sr = generate_script_audio(script)

        # Collect downloaded images
        image_map = image_future.result()

    # --- 3. Transcription ---
    print("\n" + "=" * 60)
    print("STEP 3: Transcribing Audio (Whisper)...")
    print("=" * 60)

    transcript = generate_transcript(audio_file, script.get("keywords", []))

    # --- 4. Subtitles + Image Position Mapping ---
    print("\n" + "=" * 60)
    print("STEP 4: Generating Subtitles + Mapping Image Positions...")
    print("=" * 60)

    ass_path = generate_ass_subtitles(transcript)
    image_timeline = map_picture_positions(script, transcript, image_map, audio_segments)
    print(f"Image timeline: {image_timeline}")

    # --- 5. Render ---
    print("\n" + "=" * 60)
    print("STEP 5: Rendering Video (single pass)...")
    print("=" * 60)

    output_path = "videos/final_output.mp4"
    render_video(
        background_path="videos/backgrounds/minecraft1.mp4",
        audio_path=audio_file,
        script=script,
        audio_segments=audio_segments,
        ass_file=ass_path,
        output_path=output_path,
        image_timeline=image_timeline,
    )

    print(f"\n{'=' * 60}")
    print(f"Done! Video saved to {output_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()