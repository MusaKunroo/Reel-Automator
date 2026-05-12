"""
ASS subtitle generation with per-word pop animations.
"""

import os

from .config import TARGET_W, TARGET_H


def generate_ass_subtitles(
    transcript: dict,
    output_file: str = "subtitles.ass",
    width: int = TARGET_W,
    height: int = TARGET_H,
) -> str:
    """
    Generate an ASS subtitle file with pop-in animations for each word.

    Each word gets its own Dialogue event timed to Whisper's word timestamps.
    The pop animation scales text from 100% to 120% over the first 100ms.

    Style: Impact font, yellow text (#00FFFF in ASS BGR), black outline,
    centered (alignment 5), no vertical margin.

    Args:
        transcript: Whisper transcription result with word timestamps.
        output_file: Path for the output .ass file.
        width: Video width (for PlayResX).
        height: Video height (for PlayResY).

    Returns:
        Absolute path to the generated .ass file.
    """
    header = f"""[Script Info]
Title: Brainrot Script
ScriptType: v4.00+
WrapStyle: 0
PlayResX: {width}
PlayResY: {height}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Impact,75,&H0000FFFF,&H000000FF,&H00000000,&H00000000,-1,0,1,4,0,5,10,10,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events = []

    for segment in transcript["segments"]:
        for w in segment["words"]:
            word_text = w["word"].strip().upper()
            start = w["start"]
            end = w["end"]

            # Ensure minimum duration for readability
            if end - start < 0.1:
                end = start + 0.1

            t_start = _format_ass_time(start)
            t_end = _format_ass_time(end)

            # Pop animation: scale 100% → 120% in first 100ms
            dialogue = (
                f"Dialogue: 0,{t_start},{t_end},Default,,0,0,0,,"
                f"{{\\fscx100\\fscy100\\t(0,100,\\fscx120\\fscy120)}}{word_text}"
            )
            events.append(dialogue)

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(events))

    return os.path.abspath(output_file)


def _format_ass_time(seconds: float) -> str:
    """Convert seconds to ASS timestamp format: H:MM:SS.CC"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    cs = int((seconds % 1) * 100)
    return f"{h}:{m:02}:{s:02}.{cs:02}"
