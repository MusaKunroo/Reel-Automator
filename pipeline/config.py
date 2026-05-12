"""
Shared configuration, constants, and utility functions for the video pipeline.
"""

import os
import json
import warnings
import shutil
import sys

# Suppress Whisper FP16 warnings
warnings.filterwarnings("ignore", category=UserWarning, module="whisper")

# --- SoX & FFmpeg Path Setup ---

# 1. FFmpeg (Full explicit path for Windows/WinGet)
def get_ffmpeg_exe():
    possible_paths = [
        r"C:\Users\Musa\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-7.1.1-full_build\bin\ffmpeg.exe",
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Packages", 
                     "Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe", "ffmpeg-7.1.1-full_build", "bin", "ffmpeg.exe"),
        os.path.join(os.environ.get("ProgramFiles", ""), "ffmpeg", "bin", "ffmpeg.exe")
    ]
    for p in possible_paths:
        if os.path.exists(p):
            # Inject into PATH so Whisper can find it via subprocess
            ffmpeg_dir = os.path.dirname(p)
            if ffmpeg_dir not in os.environ["PATH"]:
                os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ["PATH"]
            return p
            
    # Fallback to system which
    found = shutil.which("ffmpeg")
    if found:
        return found
    return "ffmpeg"

# 2. SoX
def setup_sox():
    sox_path = r"C:\Users\Musa\AppData\Local\Microsoft\WinGet\Packages\ChrisBagwell.SoX_Microsoft.Winget.Source_8wekyb3d8bbwe\sox-14.4.2"
    if os.path.exists(sox_path) and sox_path not in os.environ["PATH"]:
        os.environ["PATH"] = sox_path + os.pathsep + os.environ["PATH"]

# Initialize environment
FFMPEG_EXE = get_ffmpeg_exe()
setup_sox()


# --- GPU Detection ---
try:
    import cupy as cp
    HAS_GPU = True
except ImportError:
    HAS_GPU = False

# --- Video Constants ---
TARGET_W = 720
TARGET_H = 1280
FPS = 60
SPEED_MULTIPLIER = 1.5

# --- Project Paths ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHARACTERS_FILE = os.path.join(PROJECT_ROOT, "characters.json")
SYSTEM_PROMPT_FILE = os.path.join(PROJECT_ROOT, "system_prompt.txt")
API_KEY_FILE = os.path.join(PROJECT_ROOT, "api_key.txt")

# --- Output Directories ---
AUDIO_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "audios", "output")
IMAGES_DOWNLOAD_DIR = os.path.join(PROJECT_ROOT, "images", "downloaded")
VIDEOS_DIR = os.path.join(PROJECT_ROOT, "videos")
SCRIPTS_DIR = os.path.join(PROJECT_ROOT, "scripts")


def ensure_dirs():
    """Create all required output directories."""
    for d in [AUDIO_OUTPUT_DIR, IMAGES_DOWNLOAD_DIR, VIDEOS_DIR, SCRIPTS_DIR]:
        os.makedirs(d, exist_ok=True)


def find_ffmpeg():
    """Locate the best FFmpeg on the system (using cached value)."""
    return FFMPEG_EXE


def load_characters():
    """Load character details from characters.json."""
    with open(CHARACTERS_FILE, "r") as f:
        return json.load(f)


def load_system_prompt():
    """Load the system prompt for script generation."""
    if os.path.exists(SYSTEM_PROMPT_FILE):
        with open(SYSTEM_PROMPT_FILE, "r") as f:
            return f.read()
    return "You are a helpful assistant that outputs JSON."


def load_api_key():
    """Load the API key from api_key.txt."""
    if os.path.exists(API_KEY_FILE):
        with open(API_KEY_FILE, "r") as f:
            return f.read().strip()
    return ""
