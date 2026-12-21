import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from metrics import best_f1_threshold
from normalize_audio import read_data
from perturbations import Condition
from robustness import by_recording, load_model, predict

FIELDS = ["group", "seen_in_training", "chunks", "chunks_accepted", "recordings", "recordings_accepted"]


def speaker_group(row):
    if row["label"] == 1:
        return f"allowed/{row['speaker_id']}"
    stratum = row.get("source_stratum", "")
    return stratum if stratum not in ("", ".") else "other"


def seen_status(group, seen):
    if group == "other":
        return "unknown"
    return "yes" if group in seen else "no"


def summarize(rows, scores, seen, thresholds):
    by_group = defaultdict(list)
    for row, score in zip(rows, scores):
        by_group[speaker_group(row)].append((row["group_id"], score))
    results = []
    for group, items in sorted(by_group.items()):
        recordings = defaultdict(list)
        for recording, score in items:
            recordings[recording].append(score)
        chunk_scores = np.array([score for _, score in items])
        recording_scores = np.array([np.mean(v) for v in recordings.values()])
        results.append(dict(
            group=group,
            seen_in_training=seen_status(group, seen),
            chunks=len(chunk_scores),
            chunks_accepted=float(np.mean(chunk_scores >= thresholds["chunks"])),
            recordings=len(recording_scores),
            recordings_accepted=float(np.mean(recording_scores >= thresholds["recordings"])),
        ))
    return results


def plot(rows, scores, seen, threshold, filename):
    series = defaultdict(list)
    for row, score in zip(rows, scores):
        group = speaker_group(row)
        if row["label"] == 1:
            series["allowed"].append(score)
        elif group == "other":
            series["other not allowed (speakers unknown)"].append(score)
        else:
            status = "seen" if group in seen else "unseen"
            series[f"{group} ({status})"].append(score)
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    bins = np.linspace(0, 1, 26)
    for name, values in series.items():
        ax.hist(values, bins=bins, density=True, histtype="step", linewidth=2, label=f"{name}, n={len(values)}")
    ax.axvline(threshold, color="black", linestyle="--", label="threshold")
    ax.set(xlabel="Model score", ylabel="Density", title="Test chunk scores by speaker group")
    ax.legend()
    fig.savefig(filename, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = load_model(args.checkpoint, device)
    subsets = read_data(args.csv)
    clean_val = by_recording(subsets["val"], predict(model, subsets["val"], Condition(), [], device))
    thresholds = {level: best_f1_threshold(*data) for level, data in clean_val.items()}

    test = subsets["test"]
    scores = predict(model, test, Condition(), [], device)
    seen = {speaker_group(row) for row in subsets["train"]}
    results = summarize(test, scores, seen, thresholds)

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "impostors.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(results)
    plot(test, scores, seen, thresholds["chunks"], args.output / "impostor_scores.png")

    print(f"{'group':<28}{'seen':<10}{'chunks accepted':>18}{'recordings accepted':>22}")
    for r in results:
        print(f"{r['group']:<28}{r['seen_in_training']:<10}"
              f"{r['chunks_accepted']:>12.1%} of {r['chunks']:<4}"
              f"{r['recordings_accepted']:>14.1%} of {r['recordings']}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
