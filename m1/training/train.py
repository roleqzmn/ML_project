import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchaudio.transforms import MelSpectrogram

from augmentation import add_noise, apply_reverb, time_shift
from batching import RatioBatchSampler
from metrics import best_f1_threshold, metrics
from normalize_audio import SR, load_segment, normalize_baseline, read_data

BASE = Path(__file__).resolve().parent
SECONDS = 2


class AudioDataset(Dataset):
    def __init__(self, rows, training=False, noise_probability=0.0,
                 reverb_probability=0.0, time_shift_probability=0.0):
        self.rows = rows
        self.training = training
        self.noise_probability = noise_probability if training else 0.0
        self.reverb_probability = reverb_probability if training else 0.0
        self.time_shift_probability = time_shift_probability if training else 0.0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        x = load_segment(row)
        length = SR * SECONDS
        if len(x) > length:
            start = random.randint(0, len(x) - length) if self.training else (len(x) - length) // 2
            x = x[start:start + length]
        if not row.get("normalization"):
            x = normalize_baseline(x)
        if self.noise_probability > 0 and np.random.random() < self.noise_probability:
            x = add_noise(x, snr_db=np.random.uniform(10, 30))
        # Use the padded space for delayed speech and reflection tails.
        x = np.pad(x, (0, max(0, length - len(x))))
        if self.time_shift_probability > 0 and np.random.random() < self.time_shift_probability:
            max_shift = round(0.2 * SR)
            x = time_shift(x, np.random.randint(-max_shift, max_shift + 1))
        if self.reverb_probability > 0 and np.random.random() < self.reverb_probability:
            x = apply_reverb(x, decay_seconds=np.random.uniform(0.1, 0.5))
        return torch.from_numpy(x.astype(np.float32)), torch.tensor(row["label"], dtype=torch.float32)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.mel = MelSpectrogram(sample_rate=SR, n_fft=400, hop_length=160,
                                  n_mels=64, f_min=40, f_max=7600)
        self.network = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 1)), nn.Flatten(),
            nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1),
        )

    def forward(self, audio):
        spec = self.mel(audio).clamp_min(1e-6).log()
        mean = spec.mean(dim=(-2, -1), keepdim=True)
        std = spec.std(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
        return self.network(((spec - mean) / std).unsqueeze(1)).squeeze(1)


@torch.inference_mode()
def evaluate(model, loader, device, loss_fn):
    model.eval()
    labels, scores = [], []
    total_loss, seen = 0.0, 0
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True))
        total_loss += loss_fn(logits, y.to(device, non_blocking=True)).item() * len(y)
        seen += len(y)
        scores.extend(logits.sigmoid().cpu().tolist())
        labels.extend(y.tolist())
    return labels, scores, total_loss / seen


def save_plot(history, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    epochs = [row["epoch"] for row in history]
    panels = [
        ("loss", "val_loss", "Strata"),
        ("train_accuracy", "val_accuracy", "Accuracy"),
        ("train_macro_f1", "val_macro_f1", "Macro-F1"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for axis, (train_key, val_key, title) in zip(axes, panels):
        axis.plot(epochs, [row[train_key] for row in history], label="Trening", color="#2563eb", linewidth=2)
        axis.plot(epochs, [row[val_key] for row in history], label="Walidacja", color="#ea580c", linewidth=2)
        axis.set(title=title, xlabel="Epoka", ylabel=title)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=0.2)
        if train_key != "loss":
            axis.set_ylim(0, 1.02)
        axis.legend()
    axes[2].axhline(0.6, color="#64748b", linestyle="--", linewidth=1)
    fig.suptitle("Przebieg treningu CNN", fontsize=16)
    fig.savefig(filename, dpi=180, facecolor="white")
    plt.close(fig)


def probability(value):
    value = float(value)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("probability must be between 0 and 1")
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=BASE / "prepared_data" / "manifest.csv")
    parser.add_argument("--output", type=Path, default=BASE / "results")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--noise-probability", type=probability, default=0.0,
                        help="Chance of adding Gaussian noise at 10–30 dB SNR per training clip")
    parser.add_argument("--reverb-probability", type=probability, default=0.0,
                        help="Chance of adding room reverb with a 0.1–0.5 s decay per training clip")
    parser.add_argument("--time-shift-probability", type=probability, default=0.0,
                        help="Chance of shifting a training clip by up to 200 ms in either direction")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    if args.epochs < 1 or args.workers < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("epochs >= 1, workers >= 0 and lr > 0 are required")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; install PyTorch with CUDA support")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    subsets = read_data(args.csv)
    sampler = RatioBatchSampler([r["label"] for r in subsets["train"]], args.batch_size)
    loader_options = dict(num_workers=args.workers, pin_memory=device.type == "cuda")
    train_dataset = AudioDataset(
        subsets["train"], training=True, noise_probability=args.noise_probability,
        reverb_probability=args.reverb_probability, time_shift_probability=args.time_shift_probability,
    )
    train_loader = DataLoader(train_dataset, batch_sampler=sampler, **loader_options)
    evaluation_loaders = {
        split: DataLoader(AudioDataset(rows), batch_size=args.batch_size, **loader_options)
        for split, rows in subsets.items()
    }
    model = CNN().to(device)
    weight = sampler.denied_per_batch / sampler.allowed_per_batch
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "model.pt"
    best = -1.0
    history = []
    print(f"Device: {device}; parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    print(f"Batches: {len(sampler)}; allowed/not_allowed: "
          f"{sampler.allowed_per_batch}/{sampler.denied_per_batch}; pos_weight: {weight:g}", flush=True)
    with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "loss", "val_loss", "train_accuracy",
                                              "val_accuracy", "train_macro_f1", "val_macro_f1", "threshold"])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss, seen = 0.0, 0
            for step, (x, y) in enumerate(train_loader, 1):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(x), y)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(y)
                seen += len(y)
                if step % 50 == 0:
                    print(f"Epoch {epoch}/{args.epochs}, batch {step}/{len(train_loader)}", flush=True)
            val_y, val_scores, val_loss = evaluate(model, evaluation_loaders["val"], device, loss_fn)
            threshold = best_f1_threshold(val_y, val_scores)
            val_result = metrics(val_y, val_scores, threshold)
            train_y, train_scores, _ = evaluate(model, evaluation_loaders["train"], device, loss_fn)
            train_result = metrics(train_y, train_scores, threshold)
            row = dict(epoch=epoch, loss=total_loss / seen, val_loss=val_loss,
                       train_accuracy=train_result["accuracy"], val_accuracy=val_result["accuracy"],
                       train_macro_f1=train_result["macro_f1"],
                       val_macro_f1=val_result["macro_f1"], threshold=threshold)
            writer.writerow(row)
            history.append(row)
            f.flush()
            print(f"Epoch {epoch:02}: loss={row['loss']:.4f}, "
                  f"train acc={row['train_accuracy']:.4f}, val acc={row['val_accuracy']:.4f}, "
                  f"train macro-F1={row['train_macro_f1']:.4f}, val macro-F1={row['val_macro_f1']:.4f}", flush=True)
            if row["val_macro_f1"] > best:
                best = row["val_macro_f1"]
                torch.save(dict(model=model.state_dict(), threshold=threshold, epoch=epoch,
                                sample_rate=SR, seconds=SECONDS), checkpoint)
    save_plot(history, args.output / "training.png")
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["model"])
    report = dict(best_epoch=saved["epoch"], threshold=saved["threshold"], splits={})
    for split, loader in evaluation_loaders.items():
        labels, scores, loss = evaluate(model, loader, device, loss_fn)
        result = metrics(labels, scores, saved["threshold"])
        result["loss"] = loss
        report["splits"][split] = result
        print(f"{split}: accuracy={result['accuracy']:.4f}, macro-F1={result['macro_f1']:.4f}", flush=True)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.output / "settings.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    print(f"Saved: {args.output}", flush=True)


if __name__ == "__main__":
    main()
