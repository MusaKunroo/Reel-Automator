"""
Audio generation (TTS) and transcription (Whisper).

Uses Qwen3-TTS for voice cloning and OpenAI Whisper for
word-level timestamp transcription.
"""

import os
import gc

import torch
import whisper
import numpy as np
import soundfile as sf
from qwen_tts import Qwen3TTSModel

from .config import load_characters, AUDIO_OUTPUT_DIR


def generate_audio(
    model: Qwen3TTSModel,
    ref_audio: str,
    ref_text: str,
    text: str,
) -> tuple[np.ndarray, int]:
    """
    Generate a single voice-cloned audio segment.

    Args:
        model: Loaded Qwen3-TTS model.
        ref_audio: Path to reference audio for voice cloning.
        ref_text: Transcript of the reference audio.
        text: Text to synthesize.

    Returns:
        Tuple of (normalized_audio_array, sample_rate).
    """
    wavs, sr = model.generate_voice_clone(
        text=text,
        language="English",
        ref_audio=ref_audio,
        ref_text=ref_text,
    )
    peak = np.max(np.abs(wavs[0]))
    audio_data = wavs[0] / peak if peak > 0 else wavs[0]
    return audio_data, sr


def generate_script_audio(script: dict) -> tuple[str, list[tuple[np.ndarray, int]], int]:
    """
    Generate TTS audio for all dialogs in a script.

    Loads the Qwen3-TTS model, iterates through each dialog entry,
    clones the character's voice, pads with a short silence, and
    stitches all segments into one WAV.

    Args:
        script: Parsed script dict with 'dialogs' and 'pictures' keys.

    Returns:
        Tuple of (audio_file_path, list_of_segments, sample_rate).
        Each segment is (audio_array, sample_rate).
    """
    character_details = load_characters()

    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        device_map="cpu",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )

    segments = []
    for i, dialog in enumerate(script["dialogs"]):
        name = dialog["name"]

        # Strip control tags — TTS should only see spoken text
        text = dialog["dialog"].replace("<clear>", "")
        for j in range(len(script.get("pictures", []))):
            text = text.replace(f"<img{j + 1}>", "")

        print(f"Generating Audio [{i}]: {name}")
        audio_data, sr = generate_audio(
            model,
            character_details[name]["audio"],
            character_details[name]["transcript"],
            text,
        )
        
        # Pad with 0.4s of silence at the end for natural pacing
        # and to give Whisper a clear boundary between speakers.
        silence = np.zeros(int(sr * 0.4), dtype=audio_data.dtype)
        padded_audio = np.concatenate([audio_data, silence])
        
        segments.append((padded_audio, sr))

    if not segments:
        raise ValueError("No audio generated — script has no dialogs.")

    # Stitch all segments into one file
    stitched = np.concatenate([wav for wav, _ in segments])
    os.makedirs(AUDIO_OUTPUT_DIR, exist_ok=True)
    audio_file = os.path.join(
        AUDIO_OUTPUT_DIR, f"script_audio_{np.random.randint(100, 999)}.wav"
    )
    sf.write(audio_file, stitched, segments[0][1])
    print(f"Audio saved: {audio_file}")

    # Free GPU memory
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return audio_file, segments, segments[0][1]


def generate_transcript(audio_file: str, keywords: list[str] | None = None) -> dict:
    """
    Transcribe audio using Whisper with word-level timestamps.

    Args:
        audio_file: Path to the WAV file to transcribe.
        keywords: Optional list of expected keywords to improve accuracy.

    Returns:
        Whisper transcription result dict with 'segments' containing word timestamps.
    """
    if keywords is None:
        keywords = []

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model("medium.en", device=device)

    # Whisper expects initial_prompt to be normal text context
    prompt = ", ".join(keywords) if keywords else None

    result = model.transcribe(
        audio_file,
        word_timestamps=True,
        initial_prompt=prompt,
    )

    # Free GPU memory
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return result
