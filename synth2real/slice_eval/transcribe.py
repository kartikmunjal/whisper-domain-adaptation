"""Whisper transcription with an optional LoRA adapter, plus a prediction cache.

Imports of torch/transformers are deferred so the statistics and CLI can be
used (and tested) on machines without a GPU stack.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .manifest import resolve_audio


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def adapter_fingerprint(adapter_path: str | None) -> str | None:
    if not adapter_path:
        return None
    root = Path(adapter_path)
    parts = []
    for name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
        if (root / name).is_file():
            parts.append(f"{name}:{sha256_file(root / name)}")
    if not parts:
        raise FileNotFoundError(f"no adapter files under {root}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def cache_key(model_id, adapter_path, manifest_fp, decode: dict) -> str:
    payload = json.dumps({"model": model_id, "adapter": adapter_fingerprint(adapter_path),
                          "manifest": manifest_fp, "decode": decode}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def transcribe_manifest(df, *, id_column, audio_column, audio_root, model_id,
                        adapter_path, device, batch_size, chunk_s, stride_s) -> dict[str, str]:
    import librosa
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline

    torch.manual_seed(0)
    use_cuda = (device or ("cuda" if torch.cuda.is_available() else "cpu")) == "cuda"
    model = WhisperForConditionalGeneration.from_pretrained(model_id)
    processor = WhisperProcessor.from_pretrained(model_id)
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path).merge_and_unload()
    model.eval()
    recognizer = pipeline(
        "automatic-speech-recognition", model=model, tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=torch.float16 if use_cuda else torch.float32,
        device=0 if use_cuda else -1, chunk_length_s=chunk_s, stride_length_s=stride_s,
    )
    ids = df[id_column].astype(str).tolist()
    sr = processor.feature_extractor.sampling_rate
    inputs = []
    for value in df[audio_column]:
        samples, _ = librosa.load(str(resolve_audio(value, audio_root)), sr=sr, mono=True)
        inputs.append({"raw": samples, "sampling_rate": sr})
    outputs = recognizer(inputs, batch_size=batch_size,
                         generate_kwargs={"language": "en", "task": "transcribe"})
    return {i: o["text"] for i, o in zip(ids, outputs)}


def load_predictions(path: str | Path) -> dict[str, str]:
    """Accept {id: text}, a list of {id, hypothesis}, a results JSON with
    "predictions", or JSON lines."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(data, dict) and "predictions" in data:
        data = data["predictions"]
    if isinstance(data, dict):
        return {str(k): str(v) for k, v in data.items()}
    return {str(row["id"]): str(row["hypothesis"]) for row in data}
