import numpy as np
from scipy.signal import fftconvolve

from normalize_audio import MAX_PEAK, SR


def _limit_peak(audio):
    peak = np.max(np.abs(audio))
    if peak > MAX_PEAK:
        audio *= MAX_PEAK / peak
    return audio


def add_noise(audio, snr_db):
    signal_rms = np.sqrt(np.mean(audio ** 2))
    if signal_rms == 0:
        return audio

    noise = np.random.standard_normal(audio.shape).astype(np.float32)
    noise_rms = np.sqrt(np.mean(noise ** 2))
    target_rms = signal_rms * 10 ** (-snr_db / 20)
    return _limit_peak(audio + noise * (target_rms / noise_rms))


def time_shift(audio, shift_samples):
    if shift_samples == 0:
        return audio
    shifted = np.zeros_like(audio)
    if shift_samples > 0:
        shifted[shift_samples:] = audio[:-shift_samples]
    else:
        shifted[:shift_samples] = audio[-shift_samples:]
    return shifted


def apply_reverb(audio, decay_seconds):
    delay = round(0.008 * SR)
    length = round(decay_seconds * SR)
    # The reflection envelope drops by 60 dB over the chosen decay time
    envelope = np.logspace(0, -3, length, dtype=np.float32)
    tail = np.random.standard_normal(length).astype(np.float32) * envelope
    tail *= 0.35 / np.linalg.norm(tail)
    impulse = np.zeros(delay + length, dtype=np.float32)
    impulse[0] = 1.0
    impulse[delay:] = tail
    reverberated = fftconvolve(audio, impulse)[:len(audio)]
    return _limit_peak(reverberated)
