# Reel Automator

An automated short-form video generation pipeline optimized for Windows and AMD RDNA 4 hardware. This tool automates the entire process from script generation to final video rendering.

## Overview

Reel Automator uses a combination of local AI models and high-performance rendering engines to create viral-style reels. It is specifically patched to utilize AMD's Advanced Media Framework (AMF) for hardware-accelerated encoding and optimized for local LLM servers.

## Features

- Script Generation: Interfaces with LM Studio (local OpenAI-compatible API) to generate creative scripts.
- Image Sourcing: Automatically searches and downloads background and reaction images based on script context.
- Voice Synthesis: Uses Qwen3-TTS (12Hz) for high-quality character voice cloning.
- Transcription: Utilizes OpenAI Whisper (GPU-accelerated via ROCm) for precise word-level subtitles.
- Hardware Rendering: Leverages GPU-accelerated encoding (AMD AMF or NVIDIA NVENC) for high-speed video compositing.
- Robust Parsing: Self-healing JSON parser handles common LLM formatting inconsistencies.

## Prerequisites

- Windows 10/11
- Modern GPU (AMD RDNA 4 or NVIDIA RTX recommended)
- Python 3.12+
- FFmpeg (Installed via WinGet: Gyan.FFmpeg)
- SoX (Installed via WinGet: ChrisBagwell.SoX)
- LM Studio (Configured to listen on port 8000)

## Installation

1. Clone the repository to your local machine.
2. Create a virtual environment:
   python -m venv venv
3. Activate the environment:
   .\venv\Scripts\activate
4. Install dependencies:
   pip install -e .

## Usage

### 1. Start your LLM Server
Open LM Studio,Ollama and start the local server on port 8000. Ensure a model (e.g., Gemma 2 or Llama 3) is loaded.ALternatively use api based AI models for scripting.

### 2. Configure Characters
Update characters.json with your character names and reference audio paths.

### 3. Run the Pipeline
Execute the main script to start a single-pass generation:
python main.py

The final video will be saved in the videos/ directory.

## Project Structure

- pipeline/: Core logic for audio, scripting, and rendering.
- scripts/: Generated JSON scripts.
- audios/: Reference and generated voice files.
- images/: Downloaded assets for video overlays.
- videos/: Background assets and final rendered outputs.
- characters.json: Configuration for character voices and stickers.

## Hardware Optimization Notes

This project contains specific patches for cross-platform hardware acceleration:
- Video Rendering: Automatically switches between `h264_amf` (AMD) and `h264_nvenc` (NVIDIA) based on your system.
- Transcription: Uses GPU acceleration (ROCm/CUDA) for Whisper.
- Audio Generation: **Note for AMD Users**: Qwen3-TTS is configured to run on the **CPU** by default on Windows/AMD systems. This ensures 100% stability and avoids driver-level crashes common with experimental ROCm kernels.
- FFmpeg/SoX: Automatically detects and injects local binary paths into the project environment.
