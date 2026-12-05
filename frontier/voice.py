"""Opt-in offline speech utilities. No microphone capture or model download."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any


def transcribe_file(audio_path: str | Path, model_path: str | Path) -> dict[str, Any]:
    """Transcribe an explicitly selected file with a pre-existing local Whisper model."""
    audio = Path(audio_path).resolve(strict=True)
    model = Path(model_path).resolve(strict=True)
    if not audio.is_file() or not model.is_dir():
        raise ValueError("audio must be a file and ASR model must be an existing local directory")
    from faster_whisper import WhisperModel
    start = time.perf_counter()
    engine = WhisperModel(str(model), device="cpu", compute_type="int8", cpu_threads=2,
                          num_workers=1, local_files_only=True)
    segments, info = engine.transcribe(str(audio), vad_filter=True)
    rows = [{"start": float(row.start), "end": float(row.end), "text": row.text.strip()}
            for row in segments]
    return {"text": " ".join(row["text"] for row in rows), "segments": rows,
            "language": info.language, "duration_seconds": info.duration,
            "elapsed_seconds": time.perf_counter() - start,
            "model": str(model), "device": "cpu", "compute_type": "int8"}


def download_tiny_english_model(model_root: str | Path) -> Path:
    """Download the small public faster-whisper tiny.en model into Frontier only."""
    root = Path(model_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / "tiny.en"
    if target.exists() and any(target.iterdir()):
        return target
    # Preserve normal certificate verification while using Windows trust roots.
    import truststore
    truststore.inject_into_ssl()
    from faster_whisper.utils import download_model
    resolved = download_model("tiny.en", output_dir=str(target), local_files_only=False)
    model = Path(resolved).resolve(strict=True)
    required = ("model.bin", "config.json")
    if not all((model / name).is_file() for name in required):
        raise RuntimeError("downloaded Whisper model is incomplete")
    return model


def synthesize_to_file(text: str, output_path: str | Path, *, rate: int = 180,
                       voice_id: str | None = None) -> dict[str, Any]:
    """Use Windows SAPI through pyttsx3 and write a new WAV; never plays audio."""
    if not isinstance(text, str) or not text.strip() or len(text) > 20_000:
        raise ValueError("speech text must contain 1-20,000 characters")
    if not 80 <= int(rate) <= 350:
        raise ValueError("speech rate must be between 80 and 350 words per minute")
    target = Path(output_path).resolve()
    if target.suffix.casefold() != ".wav" or target.exists():
        raise ValueError("output must be a new WAV file")
    target.parent.mkdir(parents=True, exist_ok=True)
    import pyttsx3
    engine = pyttsx3.init(driverName="sapi5")
    try:
        engine.setProperty("rate", int(rate))
        if voice_id:
            engine.setProperty("voice", voice_id)
        engine.save_to_file(text, str(target))
        engine.runAndWait()
    finally:
        engine.stop()
    if not target.is_file() or target.stat().st_size <= 44:
        raise RuntimeError("Windows speech engine did not produce a valid WAV")
    return {"path": str(target), "bytes": target.stat().st_size,
            "rate": int(rate), "voice_id": voice_id or "system default",
            "played": False}
