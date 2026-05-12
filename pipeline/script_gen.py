"""
Script generation via LLM API.

Sends prompts to a local FastAPI server wrapping Gemini,
and extracts structured JSON scripts for video generation.
"""

import re
import json
import requests

from .config import load_system_prompt


def generate_script(prompt: str, base_url: str = "http://localhost:8000") -> dict:
    """
    Generate a video script by routing through the local FastAPI server.

    Args:
        prompt: The creative prompt describing characters, scenario, etc.
        base_url: URL of the local server.py instance.

    Returns:
        Parsed JSON dict with keys: title, keywords, pictures, dialogs.
    """
    system_instruction = load_system_prompt()

    payload = {
        "model": "local-model",
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.9,
        "stream": False,
    }

    try:
        response = requests.post(
            f"{base_url}/v1/chat/completions",
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=120,
        )
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        raise ConnectionError(
            f"Could not connect to server.py at {base_url}. Error: {e}"
        )

    result = response.json()
    raw_text = result["choices"][0]["message"]["content"]

    print("=== RAW RESPONSE FROM SERVER ===")
    print(raw_text)
    print("================================\n")

    return _extract_json(raw_text)


def _extract_json(raw_text: str) -> dict:
    """
    Mega-robust JSON extraction.
    """
    # 1. Find the outermost { }
    start_idx = raw_text.find("{")
    end_idx = raw_text.rfind("}")
    
    if start_idx == -1 or end_idx == -1:
        raise ValueError("No JSON structure found in LLM response.")
        
    json_str = raw_text[start_idx : end_idx + 1]
    
    # 2. Try standard parse first
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        pass

    # 3. Aggressive syntax fixing
    # Fix missing commas between keys (e.g. ] "pictures" -> ], "pictures")
    # This matches ] or } or " followed by whitespace and then "
    json_str = re.sub(r'(\]|\}|"|true|false)\s*\n?\s*"', r'\1, "', json_str)
    
    # Remove any double commas we might have created
    json_str = json_str.replace(",,", ",")
    # Remove trailing commas
    json_str = re.sub(r',\s*(\]|\})', r'\1', json_str)

    try:
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        print(f"CRITICAL JSON ERROR. PROCESSED STRING:\n{json_str}")
        raise ValueError(f"AI produced invalid JSON and auto-fix failed: {e}")
