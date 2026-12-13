import math
import zlib
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

from normalize_audio import MAX_PEAK, SR

NOISE_COLORS = {"white": 0.0, "pink": 1.0}


@dataclass(frozen=True)
class Condition:
    noise: str | None = None
    snr_db: float | None = None
    rt60: float | None = None
    mic: str | None = None

    @property
    def name(self):
        parts = []
        if self.noise:
            parts.append(f"{self.noise}_{self.snr_db:g}dB")
        if self.rt60:
            parts.append(f"reverb_{self.rt60:g}s")
        if self.mic:
            parts.append(f"mic_{self.mic}")
        return "+".join(parts) or "clean"


def colored_noise(length, exponent, rng):
    bins = length // 2 + 1
    spectrum = rng.standard_normal(bins) + 1j * rng.standard_normal(bins)
    freqs = np.fft.rfftfreq(length, 1 / SR)
    freqs[0] = freqs[1]
    noise = np.fft.irfft(spectrum / freqs ** (exponent / 2), n=length)
    return noise / np.std(noise)


def babble(pool, length, rng, talkers=5):
    mix = np.zeros(length)
    for i in rng.choice(len(pool), size=talkers, replace=False):
        voice = np.resize(pool[i], length)
        mix += voice / max(np.sqrt(np.mean(voice ** 2)), 1e-6)
    return mix


def mix_at_snr(audio, noise, snr_db):
    speech_rms = np.sqrt(np.mean(audio ** 2))
    if speech_rms == 0:
        return audio
    noise_rms = np.sqrt(np.mean(noise ** 2))
    return audio + noise * (speech_rms * 10 ** (-snr_db / 20) / noise_rms)


def room_impulse(rt60, rng):
    t = np.arange(round(rt60 * SR)) / SR
    tail = rng.standard_normal(len(t)) * np.exp(-math.log(1000) * t / rt60)
    gap = round(0.003 * SR)
    impulse = np.zeros(gap + len(t))
    impulse[0] = 1.0
    impulse[gap:] = tail / np.linalg.norm(tail)
    return impulse


def microphone(audio, kind):
    if kind == "phone":
        narrowband = resample_poly(resample_poly(audio, 1, 2), 2, 1)[:len(audio)]
        return sosfilt(butter(4, 300, "highpass", fs=SR, output="sos"), narrowband)
    if kind == "laptop":
        return sosfilt(butter(4, [200, 6000], "bandpass", fs=SR, output="sos"), audio)
    if kind == "muffled":
        return sosfilt(butter(4, 1500, "lowpass", fs=SR, output="sos"), audio)
    if kind == "clipped":
        return np.clip(audio * 5, -MAX_PEAK, MAX_PEAK)
    raise ValueError(f"Unknown microphone: {kind}")


def perturb(audio, condition, key, babble_pool):
    if condition.name == "clean":
        return audio
    rng = np.random.default_rng([zlib.crc32(condition.name.encode()), key])
    if condition.rt60:
        audio = fftconvolve(audio, room_impulse(condition.rt60, rng))[:len(audio)]
    if condition.noise == "babble":
        audio = mix_at_snr(audio, babble(babble_pool, len(audio), rng), condition.snr_db)
    elif condition.noise:
        noise = colored_noise(len(audio), NOISE_COLORS[condition.noise], rng)
        audio = mix_at_snr(audio, noise, condition.snr_db)
    if condition.mic:
        audio = microphone(audio, condition.mic)
    peak = np.max(np.abs(audio))
    if peak > MAX_PEAK:
        audio = audio * (MAX_PEAK / peak)
    return audio.astype(np.float32)
