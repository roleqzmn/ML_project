"""Audio -> WAV -> speech chunks -> normalized 2 s clips -> CNN scores.

Every step reuses the project's own code so the demo sees audio exactly as the
model did during training:
  * conversion: the same ffmpeg arguments as m1/wav_converter.ps1,
  * chunking: m1/smart_chunk_wav.py with its default settings,
  * normalization: normalize_audio() from m1/training/normalize_audio.py,
  * 2 s centre crop / zero padding: as AudioDataset in m1/training/train.py.
"""
from __future__ import annotations

import base64
import io
import math
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "m1"), str(ROOT / "m1" / "training")]

import smart_chunk_wav as chunker  # noqa: E402
from models import create_model  # noqa: E402
from normalize_audio import SR, normalize_audio  # noqa: E402

SECONDS = 2  # train.SECONDS; importing train.py would pull in the training stack.
CHUNK_OPTIONS = chunker.parse_args(["input", "output"])  # the script's defaults
WAVEFORM_POINTS = 480
RECORDING_THRESHOLD = 0.67


class AudioError(ValueError):
    """A problem with the input that the user can fix."""


@dataclass
class Model:
    network: torch.nn.Module
    threshold: float
    name: str
    options: dict
    epoch: int
    path: Path

    @classmethod
    def load(cls, path: Path, threshold: float | None = None) -> "Model":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("sample_rate") != SR or checkpoint.get("seconds") != SECONDS:
            raise ValueError("Checkpoint audio settings do not match the demo (16 kHz, 2 s)")
        name = checkpoint.get("model_name", "baseline")
        options = checkpoint.get("model_options", {})
        network = create_model(name, **options)
        network.load_state_dict(checkpoint["model"])
        network.eval()
        # Training optimized the checkpoint threshold for individual chunks.
        if threshold is None:
            threshold = max(float(checkpoint["threshold"]), RECORDING_THRESHOLD)
        if not 0 < threshold <= 1:
            raise ValueError("Recording threshold must be in (0, 1].")
        return cls(network, threshold, name, options, int(checkpoint.get("epoch", 0)), path)

    @torch.inference_mode()
    def scores(self, clips: np.ndarray) -> list[float]:
        logits = self.network(torch.from_numpy(clips))
        return logits.sigmoid().tolist()


def to_wav(source: Path, target: Path) -> None:
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
               "-nostdin", "-y", "-i", str(source), "-map", "0:a:0", "-vn",
               "-c:a", "pcm_s16le", str(target)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0 or not target.exists():
        raise AudioError("Could not read audio from this file. "
                         "Try a WAV, MP3, M4A, OGG or WEBM recording.")


def find_chunks(audio: np.ndarray, rate: int):
    """smart_chunk_wav.main() for one recording, kept in memory."""
    o = CHUNK_OPTIONS
    minimum = math.ceil(o.min_seconds * rate)
    maximum = math.floor(o.max_seconds * rate)
    target = round(o.target_seconds * rate)
    speech, energy, _ = chunker.detect(audio, rate, o.vad_mode)
    measure = chunker.speech_measure(speech)
    chunks, skipped = [], []
    for begin, finish in chunker.speech_regions(speech, rate, len(audio), o.gap_ms / 1000,
                                                o.padding_ms / 1000):
        if finish - begin < minimum:
            skipped.append((begin / rate, finish / rate, "speech too short"))
            continue
        for start, end, _ in chunker.partition(begin, finish, rate, speech, energy,
                                               minimum, maximum, target):
            duration = (end - start) / rate
            ratio = min(duration, measure(start / rate, end / rate)) / duration
            if ratio < o.min_speech_ratio:
                skipped.append((start / rate, end / rate, "too little speech"))
            else:
                chunks.append((start, end, ratio))
    return chunks, skipped


def model_input(segment: np.ndarray, rate: int) -> np.ndarray:
    """load_segment() + normalize_audio() + the evaluation crop from train.py."""
    x = segment.mean(axis=1).astype(np.float32)
    if rate != SR:
        divisor = math.gcd(rate, SR)
        x = resample_poly(x, SR // divisor, rate // divisor)
    x = normalize_audio(x)
    length = SR * SECONDS
    if len(x) > length:
        start = (len(x) - length) // 2
        x = x[start:start + length]
    return np.pad(x, (0, max(0, length - len(x)))).astype(np.float32)


def wav_data_url(x: np.ndarray) -> str:
    buffer = io.BytesIO()
    sf.write(buffer, x, SR, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def waveform(audio: np.ndarray) -> list[float]:
    mono = np.abs(audio).max(axis=1)
    bins = np.array_split(mono, min(WAVEFORM_POINTS, len(mono)))
    peaks = np.array([b.max() for b in bins])
    top = peaks.max()
    return np.round(peaks / top if top > 0 else peaks, 3).tolist()


def analyze(model: Model, upload: bytes, filename: str) -> dict:
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / ("input" + Path(filename).suffix.lower()[:8])
        source.write_bytes(upload)
        wav = Path(temp) / "converted.wav"
        to_wav(source, wav)
        audio, rate = sf.read(str(wav), dtype="float64", always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise AudioError("The recording is empty.")
    duration = len(audio) / rate
    chunks, skipped = find_chunks(audio, rate)
    result = dict(duration=duration, sample_rate=rate, channels=audio.shape[1],
                  waveform=waveform(audio), threshold=model.threshold,
                  skipped=[dict(start=s, end=e, reason=r) for s, e, r in skipped],
                  chunks=[], mean_score=None, allowed=None)
    if not chunks:
        return result
    clips = np.stack([model_input(audio[s:e], rate) for s, e, _ in chunks])
    scores = model.scores(clips)
    for (start, end, ratio), clip, score in zip(chunks, clips, scores):
        result["chunks"].append(dict(
            start=start / rate, end=end / rate, speech_ratio=ratio, score=score,
            allowed=score >= model.threshold, audio=wav_data_url(clip)))
    result["mean_score"] = float(np.mean(scores))
    result["allowed"] = result["mean_score"] >= model.threshold
    return result
