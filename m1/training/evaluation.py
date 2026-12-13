"""Recording-level evaluation, plots and comparison of trained CNNs."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import (accuracy_per_recording, aggregate_recording_predictions,
                     best_f1_threshold, metrics, recording_level_metrics)

METRIC_NAMES = ("accuracy", "macro_f1", "balanced_accuracy", "FAR", "FRR")
SPLITS = ("train", "val", "test")


def save_confusion_matrix(result, filename, title):
    """Save a 2x2 confusion matrix; rows are true classes, columns predictions."""
    matrix = np.array([[result["TN"], result["FP"]], [result["FN"], result["TP"]]])
    fig, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
    im = ax.imshow(matrix, cmap="Blues", vmin=0)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Not allowed", "Allowed"],
           yticklabels=["Not allowed", "Allowed"], xlabel="Predicted class",
           ylabel="True class", title=title)
    fig.colorbar(im, ax=ax)
    fig.savefig(filename, dpi=160)
    plt.close(fig)


def save_comparison_plot(series, filename, title):
    """Plot the same metrics for several evaluation results."""
    x = np.arange(len(METRIC_NAMES))
    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    for i, (name, result) in enumerate(series.items()):
        ax.bar(x + (i - (len(series) - 1) / 2) * width,
               [result[k] for k in METRIC_NAMES], width, label=name)
    ax.set(xticks=x, xticklabels=["Accuracy", "Macro-F1", "Balanced acc.", "FAR ↓", "FRR ↓"],
           ylim=(0, 1.05), ylabel="Score", title=title)
    ax.legend()
    fig.savefig(filename, dpi=160)
    plt.close(fig)


def ordered_predictions(labels, scores, rows):
    """Attach source IDs to predictions from a sequential evaluation loader."""
    if len(labels) != len(rows) or len(scores) != len(rows):
        raise ValueError("Prediction count does not match manifest rows")
    if not np.array_equal(labels, [row["label"] for row in rows]):
        raise ValueError("Prediction labels do not match manifest order")
    return [row["group_id"] for row in rows]


def save_evaluation(predictions, subsets, chunk_threshold, output, best_epoch):
    """Save chunk and recording metrics for the supplied splits using validation-only thresholds.

    predictions maps split -> (labels, sigmoid scores, loss). Evaluation loaders
    must be sequential, without shuffling, replacement or augmentation.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    splits = SPLITS if "test" in subsets else ("train", "val")
    groups = {s: ordered_predictions(*predictions[s][:2], subsets[s]) for s in splits}
    # Each source recording must belong to exactly one split.
    seen = set()
    for split in splits:
        split_ids = set(groups[split])
        if seen & split_ids:
            raise ValueError("A source recording occurs in multiple splits")
        seen.update(split_ids)
    _, val_labels, val_scores = aggregate_recording_predictions(
        *predictions["val"][:2], groups["val"])
    recording_threshold = best_f1_threshold(val_labels, val_scores)
    report = dict(best_epoch=best_epoch, threshold=chunk_threshold,
                  recording_threshold=recording_threshold, aggregation="mean_sigmoid",
                  splits={}, recording_splits={})
    for split in splits:
        labels, scores, loss = predictions[split]
        ids = groups[split]
        chunk = metrics(labels, scores, chunk_threshold)
        chunk.update(loss=float(loss), n_chunks=len(labels))
        recording = recording_level_metrics(labels, scores, ids, recording_threshold)
        per_recording = accuracy_per_recording(labels, scores, ids, chunk_threshold)
        recording["mean_chunk_accuracy_per_recording"] = float(np.mean(list(per_recording.values())))
        report["splits"][split] = chunk
        report["recording_splits"][split] = recording
        rec_ids, rec_y, rec_scores = aggregate_recording_predictions(labels, scores, ids)
        counts = Counter(ids)
        fields = ["group_id", "label", "n_chunks", "mean_score", "chunk_accuracy",
                  "prediction", "correct"]
        with (output / f"recordings_{split}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            # Low chunk-accuracy recordings appear first for error analysis.
            records = sorted(zip(rec_ids, rec_y, rec_scores),
                             key=lambda record: (per_recording[record[0]], record[0]))
            for group_id, label, score in records:
                pred = int(score >= recording_threshold)
                writer.writerow(dict(group_id=group_id, label=int(label), n_chunks=counts[group_id],
                                     mean_score=float(score), chunk_accuracy=per_recording[group_id],
                                     prediction=pred, correct=int(pred == label)))
        save_confusion_matrix(chunk, output / f"confusion_chunks_{split}.png", f"{split}: chunks")
        save_confusion_matrix(recording, output / f"confusion_recordings_{split}.png", f"{split}: recordings")
        save_comparison_plot({"Chunks": chunk, "Recordings": recording},
                             output / f"comparison_{split}.png", f"{split}: evaluation levels")
        print(f"{split}: chunk F1={chunk['macro_f1']:.4f}, recording F1={recording['macro_f1']:.4f}, "
              f"recording accuracy={recording['accuracy']:.4f}")
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def compare_runs(runs, output, split="val"):
    """Compare saved reports, checking matching recording IDs, labels and chunk counts."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    reports = {}
    reference = None
    for run in runs:
        run = Path(run)
        with (run / f"recordings_{split}.csv").open(newline="", encoding="utf-8") as f:
            signature = sorted((r["group_id"], r["label"], r["n_chunks"]) for r in csv.DictReader(f))
        if reference is not None and signature != reference:
            raise ValueError("Runs do not contain matching recording groups, labels and chunk counts")
        reference = signature
        name = run.name
        if name in reports:
            raise ValueError("Run directory names must be distinct")
        reports[name] = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    with (output / f"models_{split}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "level", *METRIC_NAMES])
        writer.writeheader()
        for key, level in [("splits", "chunks"), ("recording_splits", "recordings")]:
            series = {name: report[key][split] for name, report in reports.items()}
            save_comparison_plot(series, output / f"models_{level}_{split}.png", f"{split}: {level}")
            for name, result in series.items():
                writer.writerow(dict(model=name, level=level, **{k: result[k] for k in METRIC_NAMES}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, default="val")
    args = parser.parse_args()
    compare_runs(args.runs, args.output, args.split)
