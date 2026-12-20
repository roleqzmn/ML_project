# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

FastAPI (Python) serving one plain HTML/CSS/JS page, run locally. The backend reuses the repository's own preprocessing code (`m1/smart_chunk_wav.py`, `m1/training/normalize_audio.py`, `m1/training/models.py`).

## Users

- A university ML course: the team presents the demo to the lecturer and group on a projector. The verdict must read at a glance from the back of the room.
- The project team, testing the trained model among themselves. They need the details: score per chunk, the threshold, and which checkpoint is loaded.

## Product Purpose

A voice-access demo for the IML project. A person records their voice in the browser or uploads an audio file. The app converts it to WAV, splits it into speech chunks, normalizes each chunk and runs the trained CNN (`model.pt`). It then says whether the speaker would be let in ("allowed") or not. Success means the model's decision and its basis are clear to a non-technical audience and checkable by the team.

## Operating Context

- Runs on a team member's laptop, opened in a desktop browser, often mirrored to a classroom projector.
- Input is a short spoken phrase recorded on the spot, or an existing recording (wav, mp3, m4a, ogg, webm, flac).
- Decision rule: the mean of per-chunk probabilities is compared with the threshold stored in the checkpoint.

## Capabilities and Constraints

- Model input: 2 s of 16 kHz mono audio. The model computes its own log-Mel spectrogram (64 × 201).
- Chunking: WebRTC VAD; clips are 1–3 s with a 2 s target. Chunks with less than 50% speech are dropped.
- Normalization: bounded RMS (target 0.1, max gain 10, peak 0.99).
- Clips with no detected speech cannot be classified, and the app must say so plainly.
- UI language: English.

## Brand Commitments

The user's explicit constraint: the demo must be very simple and feel human-made, not like a generic AI-generated tool.

## Evidence on Hand

- Trained checkpoint: `~/Downloads/model.pt` (state dict, threshold, model name and options).
- Experiment results in `EXPERIMENTS.md` and `m1/training/results_m1/`.
- No real speaker names or photos: do not invent people, accuracy claims or benchmarks in the UI.

## Product Principles

1. The verdict first, the evidence one step below it.
2. Show the real numbers the model produced; never decorate them into claims.
3. One obvious action at a time: record or upload, then read the result.
4. Every failure (no microphone, no speech, unsupported file) gets a plain sentence that says what to do.
