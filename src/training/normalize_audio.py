import argparse
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
TARGET_RMS = 0.1
MAX_GAIN = 10.0
MAX_PEAK = 0.99
NORMALIZATION = "bounded_rms"


def read_data(filename):
    filename = Path(filename).resolve()
    with filename.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    modes = {row.get("normalization", "") for row in rows}
    if len(modes) > 1 or not modes.issubset({"", NORMALIZATION}):
        raise ValueError("Mixed or unknown audio normalization in manifest")
    groups, files, segments = {}, {}, set()
    for row in rows:
        row["path"] = str((filename.parent / row["path"]).resolve())
        row["label"] = int(row["label"])
        row["start_frame"] = int(row.get("start_frame") or 0)
        row["num_frames"] = int(row["num_frames"]) if row.get("num_frames") else -1
        if row["label"] not in (0, 1) or row["split"] not in ("train", "val", "test"):
            raise ValueError("Expected labels 0/1 and splits train/val/test")
        if row["start_frame"] < 0 or row["num_frames"] == 0 or row["num_frames"] < -1:
            raise ValueError("Invalid audio segment")
        segment = (row["path"], row["start_frame"], row["num_frames"])
        if segment in segments:
            raise ValueError(f"Repeated audio segment: {segment}")
        segments.add(segment)
        for mapping, key in [(groups, row["group_id"]), (files, row["path"])]:
            if mapping.setdefault(key, row["split"]) != row["split"]:
                raise ValueError(f"Audio source occurs in multiple splits: {key}")
    subsets = {split: [r for r in rows if r["split"] == split]
               for split in ("train", "val", "test")}
    for split, subset in subsets.items():
        if {r["label"] for r in subset} != {0, 1}:
            raise ValueError(f"Both classes are required in {split}")
    return subsets


def load_segment(row):
    x, sr = sf.read(row["path"], start=row["start_frame"], frames=row["num_frames"],
                    dtype="float32", always_2d=True)
    if len(x) == 0 or not np.isfinite(x).all():
        raise ValueError(f"Invalid audio: {row['path']}")
    x = x.mean(axis=1)
    if sr != SR:
        divisor = math.gcd(sr, SR)
        x = resample_poly(x, SR // divisor, sr // divisor)
    return x


def normalize_audio(audio):
    centered = audio.astype(np.float64)
    centered -= centered.mean()
    peak = np.max(np.abs(centered))
    if peak == 0:
        return centered.astype(np.float32)
    rms = np.sqrt(np.mean(centered ** 2))
    gain = min(TARGET_RMS / rms, MAX_GAIN, MAX_PEAK / peak)
    return (centered * gain).astype(np.float32)


def normalize_baseline(audio):
    centered = audio - audio.mean()
    rms = float(np.sqrt(np.mean(centered ** 2)))
    return centered * (TARGET_RMS / max(rms, 1e-4))


def normalize_manifest(filename, output):
    subsets = read_data(filename)
    first_row = subsets["train"][0]
    if first_row.get("normalization"):
        raise ValueError("This manifest already contains normalized audio")
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp)
        fields = list(dict.fromkeys([*first_row, "sample_rate", "normalization"]))
        with (staging / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for split, rows in subsets.items():
                (staging / split).mkdir()
                for index, row in enumerate(rows):
                    audio = normalize_audio(load_segment(row))
                    path = Path(split) / f"{index:06d}.wav"
                    sf.write(staging / path, audio, SR, subtype="FLOAT")
                    writer.writerow(dict(row, path=path.as_posix(), sample_rate=SR,
                                         start_frame=0, num_frames=len(audio),
                                         normalization=NORMALIZATION))
                print(f"{split}: {len(rows)} segments")
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="Manifest from prepare_data.py")
    parser.add_argument("--output", type=Path, required=True, help="New directory for normalized audio")
    args = parser.parse_args()
    normalize_manifest(args.csv, args.output)
    print(f"Saved: {args.output / 'manifest.csv'}")
