"""Offline Vietnamese speech recognition using the local Vosk model."""
from __future__ import annotations

import json
import importlib.util
import threading
from pathlib import Path


MODEL_PATH = Path(__file__).resolve().parent / "models" / "vosk-model-small-vn-0.4"
SAMPLE_RATE = 16_000
MAX_ALTERNATIVES = 5
_model = None
_model_lock = threading.Lock()
_recognition_lock = threading.Lock()


class VoiceModelUnavailable(RuntimeError):
    """Raised when the offline Vietnamese speech model is not installed."""


def voice_status() -> dict[str, object]:
    return {
        "mode": "offline",
        "runtime_ready": importlib.util.find_spec("vosk") is not None,
        "model_ready": (MODEL_PATH / "am" / "final.mdl").is_file(),
        "sample_rate": SAMPLE_RATE,
    }


def transcribe_pcm16_candidates(audio: bytes) -> list[str]:
    if not MODEL_PATH.is_dir():
        raise VoiceModelUnavailable(
            "Chưa có mô hình nhận dạng tiếng Việt. Chạy setup_windows.bat khi có Internet."
        )
    if not audio or len(audio) % 2:
        raise ValueError("Dữ liệu micro không hợp lệ.")

    try:
        from vosk import KaldiRecognizer, Model
    except ImportError as exc:
        raise VoiceModelUnavailable(
            "Chưa cài Vosk. Chạy setup_windows.bat để cài thành phần nhận dạng giọng nói."
        ) from exc

    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                _model = Model(str(MODEL_PATH))

    with _recognition_lock:
        recognizer = KaldiRecognizer(_model, SAMPLE_RATE)
        recognizer.SetMaxAlternatives(MAX_ALTERNATIVES)
        recognizer.AcceptWaveform(audio)
        result = json.loads(recognizer.FinalResult())
    alternatives = result.get("alternatives", [])
    candidates = []
    if isinstance(alternatives, list):
        for alternative in alternatives:
            if not isinstance(alternative, dict):
                continue
            text = alternative.get("text")
            if isinstance(text, str) and text.strip() and text.strip() not in candidates:
                candidates.append(text.strip())
    if candidates:
        return candidates
    text = result.get("text", "")
    return [text.strip()] if isinstance(text, str) and text.strip() else []


def transcribe_pcm16(audio: bytes) -> str:
    """Return Vosk's best transcript for callers that do not need alternatives."""
    candidates = transcribe_pcm16_candidates(audio)
    return candidates[0] if candidates else ""
