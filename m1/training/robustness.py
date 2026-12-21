import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from metrics import aggregate_recording_predictions, best_f1_threshold, equal_error_rate, metrics
from normalize_audio import SR, load_segment, normalize_baseline, read_data
from perturbations import Condition, perturb
from train import CNN, SECONDS

NOISES = ("white", "pink", "babble")
SNRS = (30, 20, 15, 10, 5, 0)
RT60S = (0.2, 0.4, 0.7, 1.0, 1.5)
MICS = ("phone", "laptop", "muffled", "clipped")
CONDITIONS = [
    Condition(),
    *[Condition(noise=n, snr_db=s) for n in NOISES for s in SNRS],
    *[Condition(rt60=t) for t in RT60S],
    *[Condition(noise="babble", snr_db=s, rt60=t) for s in (20, 10) for t in (0.4, 1.0)],
    *[Condition(mic=m) for m in MICS],
]
FIELDS = ["model", "condition", "level", "FAR", "FRR", "EER", "macro_f1", "threshold"]


def crop(audio):
    length = SR * SECONDS
    if len(audio) > length:
        start = (len(audio) - length) // 2
        audio = audio[start:start + length]
    return audio


class NoisyDataset(Dataset):
    def __init__(self, rows, condition, babble_pool):
        self.rows = rows
        self.condition = condition
        self.babble_pool = babble_pool

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        x = crop(load_segment(row))
        if not row.get("normalization"):
            x = normalize_baseline(x)
        x = perturb(x, self.condition, index, self.babble_pool)
        x = np.pad(x, (0, SR * SECONDS - len(x)))
        return torch.from_numpy(x.astype(np.float32)), row["label"]


def load_model(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = CNN().to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


@torch.inference_mode()
def predict(model, rows, condition, babble_pool, device):
    loader = DataLoader(NoisyDataset(rows, condition, babble_pool), batch_size=64)
    return np.concatenate([model(x.to(device)).sigmoid().cpu().numpy() for x, _ in loader])


def by_recording(rows, scores):
    labels = [row["label"] for row in rows]
    groups = [row["group_id"] for row in rows]
    _, rec_labels, rec_scores = aggregate_recording_predictions(labels, scores, groups)
    return {"chunks": (labels, scores), "recordings": (rec_labels, rec_scores)}


def evaluate_model(name, model, subsets, babble_pool, device):
    clean_val = by_recording(subsets["val"], predict(model, subsets["val"], Condition(), babble_pool, device))
    thresholds = {level: best_f1_threshold(*data) for level, data in clean_val.items()}
    results = []
    for condition in CONDITIONS:
        scores = predict(model, subsets["test"], condition, babble_pool, device)
        for level, (y, s) in by_recording(subsets["test"], scores).items():
            result = metrics(y, s, thresholds[level])
            result.update(model=name, condition=condition.name, level=level,
                          EER=equal_error_rate(y, s)[0])
            results.append(result)
        print(f"{name} {condition.name}: FAR={results[-2]['FAR']:.3f} "
              f"FRR={results[-2]['FRR']:.3f} EER={results[-2]['EER']:.3f}", flush=True)
    return results


def plot(results, level, filename):
    sweeps = [(f"{n} noise", "SNR [dB]", SNRS, [Condition(noise=n, snr_db=s) for s in SNRS])
              for n in NOISES]
    sweeps.append(("reverb", "RT60 [s]", RT60S, [Condition(rt60=t) for t in RT60S]))
    models = list(dict.fromkeys(r["model"] for r in results))
    table = {(r["model"], r["condition"]): r for r in results if r["level"] == level}
    fig, axes = plt.subplots(len(sweeps), 3, figsize=(14, 3.4 * len(sweeps)), constrained_layout=True)
    for row_axes, (title, x_label, x_values, conditions) in zip(axes, sweeps):
        names = ["clean", *[c.name for c in conditions]]
        for axis, metric in zip(row_axes, ("FAR", "FRR", "EER")):
            for model in models:
                axis.plot(range(len(names)), [table[model, n][metric] for n in names],
                          marker="o", linewidth=2, label=model)
            axis.set_xticks(range(len(names)), ["clean", *[f"{x:g}" for x in x_values]])
            axis.set(title=f"{title}: {metric}", xlabel=x_label)
            axis.set_ylim(bottom=0)
            axis.grid(alpha=0.2)
    axes[0][0].legend()
    fig.savefig(filename, dpi=160, facecolor="white")
    plt.close(fig)


def plot_microphones(results, level, filename):
    names = ["clean", *[Condition(mic=m).name for m in MICS]]
    models = list(dict.fromkeys(r["model"] for r in results))
    table = {(r["model"], r["condition"]): r for r in results if r["level"] == level}
    width = 0.8 / len(models)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for axis, metric in zip(axes, ("FAR", "FRR", "EER")):
        for i, model in enumerate(models):
            positions = np.arange(len(names)) + (i - (len(models) - 1) / 2) * width
            axis.bar(positions, [table[model, n][metric] for n in names], width, label=model)
        axis.set_xticks(range(len(names)), ["clean", *MICS])
        axis.set(title=f"microphone: {metric}")
        axis.grid(axis="y", alpha=0.2)
    axes[0].legend()
    fig.savefig(filename, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    subsets = read_data(args.csv)
    negatives = [row for row in subsets["train"] if row["label"] == 0]
    picks = np.random.default_rng(0).choice(len(negatives), size=min(300, len(negatives)), replace=False)
    babble_pool = [crop(load_segment(negatives[i])) for i in sorted(picks)]

    results = []
    for path in args.checkpoint:
        results += evaluate_model(path.parent.name, load_model(path, device), subsets, babble_pool, device)

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "robustness.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    for level in ("chunks", "recordings"):
        plot(results, level, args.output / f"robustness_{level}.png")
        plot_microphones(results, level, args.output / f"microphones_{level}.png")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
