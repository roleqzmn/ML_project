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

from augmentation import add_noise, apply_reverb, time_shift
from batching import RatioBatchSampler
from metrics import best_f1_threshold, metrics
from models import ACTIVATIONS, INITIALIZATIONS, MODEL_CLASSES, DeepCNN, create_model
from normalize_audio import SR, load_segment, normalize_baseline, read_data
from evaluation import save_evaluation

BASE = Path(__file__).resolve().parent
SECONDS = 2
OPTIMIZERS = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}


def optimizer_options(name, lr, weight_decay=None, momentum=None):
    if weight_decay is None:
        weight_decay = 0.01 if name == "adamw" else 0.0
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("--weight-decay must be finite and nonnegative")
    options = dict(lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        if momentum is not None and not 0 <= momentum < 1:
            raise ValueError("--momentum must be in [0, 1)")
        options["momentum"] = 0.0 if momentum is None else momentum
    elif momentum is not None:
        raise ValueError("--momentum requires --optimizer sgd")
    return options


def create_scheduler(optimizer, name, epochs):
    if name == "plateau":
        # PyTorch reduces the rate after patience + 1 unsuccessful epochs.
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=2, threshold=0.0
        )
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if name != "none":
        raise ValueError(f"Unknown scheduler: {name}")
    return None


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


def possible_overfitting(history, patience):
    """Compare consecutive clean evaluations with the best validation epoch."""
    if len(history) <= patience:
        return False
    best = min(history[:-patience], key=lambda row: row["val_loss"])
    return all(
        row["train_eval_loss"] < best["train_eval_loss"]
        and row["val_loss"] > 1.01 * best["val_loss"]
        for row in history[-patience:]
    )


def save_plot(history, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    epochs = [row["epoch"] for row in history]
    panels = [
        ("train_eval_loss", "val_loss", "Strata"),
        ("train_accuracy", "val_accuracy", "Accuracy"),
        ("train_macro_f1", "val_macro_f1", "Macro-F1"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for axis, (train_key, val_key, title) in zip(axes, panels):
        axis.plot(epochs, [row[train_key] for row in history], label="Trening", color="#2563eb", linewidth=2, marker="o")
        axis.plot(epochs, [row[val_key] for row in history], label="Walidacja", color="#ea580c", linewidth=2, marker="o")
        axis.set(title=title, xlabel="Epoka", ylabel=title)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=0.2)
        if train_key == "train_eval_loss":
            flagged = [row for row in history if row["possible_overfitting"]]
            if flagged:
                axis.scatter([r["epoch"] for r in flagged], [r["val_loss"] for r in flagged],
                             marker="x", s=70, color="crimson", zorder=3, label="Possible overfitting")
        else:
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


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_CLASSES, default="baseline")
    parser.add_argument("--variant", choices=DeepCNN.VARIANTS, help="DeepCNN variant (default: standard)")
    parser.add_argument("--csv", type=Path, default=BASE / "prepared_data" / "manifest.csv")
    parser.add_argument("--batch-norm", choices=["none", "before", "after"],
                        help="BatchNorm position relative to the activation (default: before)")
    parser.add_argument("--dropout", type=probability, help="Classifier dropout (default: 0.3)")
    parser.add_argument("--activation", choices=ACTIVATIONS, default="relu", help="Hidden activation")
    parser.add_argument("--init", choices=INITIALIZATIONS, default="default", help="Hidden weight initialization")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-test", action="store_true", help="Evaluate only train and validation")
    parser.add_argument("--overfit-patience", type=int, default=3,
                        help="Consecutive epochs required to warn about possible overfitting")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--optimizer", choices=OPTIMIZERS, default="adam")
    parser.add_argument("--scheduler", choices=["none", "plateau", "cosine"], default="none")
    parser.add_argument("--early-stop-patience", type=int, default=0,
                        help="Stop after N epochs without a higher validation macro-F1 (0 disables)")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--momentum", type=float, help="SGD momentum in [0, 1) (default: 0)")
    parser.add_argument("--weight-decay", type=float, help="Default: 0.01 for AdamW, 0 for Adam and SGD")
    parser.add_argument("--noise-probability", type=probability, default=0.0,
                        help="Chance of adding Gaussian noise at 10–30 dB SNR per training clip")
    parser.add_argument("--reverb-probability", type=probability, default=0.0,
                        help="Chance of adding room reverb with a 0.1–0.5 s decay per training clip")
    parser.add_argument("--time-shift-probability", type=probability, default=0.0,
                        help="Chance of shifting a training clip by up to 200 ms in either direction")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args(argv)
    try:
        optim_options = optimizer_options(args.optimizer, args.lr, args.weight_decay, args.momentum)
    except ValueError as exc:
        parser.error(str(exc))
    args.weight_decay = optim_options["weight_decay"]
    args.momentum = optim_options.get("momentum")
    automatic_output = args.output is None
    model_options = {}
    if args.variant is not None and args.model != "deep":
        parser.error("--variant requires --model deep")
    if args.model in ("improved", "deep", "residual"):
        args.batch_norm = args.batch_norm or "before"
        args.dropout = 0.3 if args.dropout is None else args.dropout
        if args.dropout >= 1:
            parser.error("--dropout must be less than 1")
        model_options = dict(batch_norm=args.batch_norm, dropout=args.dropout,
                             activation=args.activation, init=args.init)
        run_name = args.model
        if args.model == "deep":
            args.variant = args.variant or "standard"
            model_options["variant"] = args.variant
            run_name = f"deep_{args.variant}"
        if args.output is None:
            args.output = BASE / "results" / f"{run_name}_{args.batch_norm}_{args.dropout:g}"
    elif args.batch_norm is not None or args.dropout is not None:
        parser.error("--batch-norm and --dropout require --model improved, deep or residual")
    if args.output is None:
        args.output = BASE / "results"
    custom_weights = args.activation != "relu" or args.init != "default"
    if args.model == "baseline" and custom_weights:
        parser.error("The baseline uses ReLU and default initialization")
    if automatic_output and custom_weights:
        args.output = args.output / f"{args.activation}_{args.init}"
    if automatic_output and (args.optimizer != "adam" or args.weight_decay or args.lr != 0.001):
        suffix = f"{args.optimizer}_lr{args.lr}_wd{args.weight_decay}"
        if args.momentum is not None:
            suffix += f"_m{args.momentum}"
        args.output = args.output / suffix
    if args.early_stop_patience < 0:
        parser.error("--early-stop-patience must be nonnegative")
    if automatic_output and (args.scheduler != "none" or args.early_stop_patience):
        args.output = args.output / f"{args.scheduler}_epochs{args.epochs}_stop{args.early_stop_patience}"
    if args.overfit_patience < 1:
        parser.error("--overfit-patience must be at least 1")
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
    if args.skip_test:
        subsets.pop("test")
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
    model = create_model(args.model, **model_options).to(device)
    weight = sampler.denied_per_batch / sampler.allowed_per_batch
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device))
    optimizer = OPTIMIZERS[args.optimizer](model.parameters(), **optim_options)
    scheduler = create_scheduler(optimizer, args.scheduler, args.epochs)
    print(f"Optimizer: {args.optimizer} {optim_options}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "model.pt"
    best, best_epoch = -1.0, 0
    history = []
    print(f"Device: {device}; parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    print(f"Batches: {len(sampler)}; allowed/not_allowed: "
          f"{sampler.allowed_per_batch}/{sampler.denied_per_batch}; pos_weight: {weight:g}", flush=True)
    with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "loss", "val_loss", "train_accuracy",
                                              "val_accuracy", "train_macro_f1", "val_macro_f1", "threshold",
                                              "train_eval_loss", "possible_overfitting", "lr"])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            epoch_lr = optimizer.param_groups[0]["lr"]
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
            train_y, train_scores, train_eval_loss = evaluate(model, evaluation_loaders["train"], device, loss_fn)
            train_result = metrics(train_y, train_scores, threshold)
            row = dict(epoch=epoch, loss=total_loss / seen, val_loss=val_loss,
                       train_accuracy=train_result["accuracy"], val_accuracy=val_result["accuracy"],
                       train_macro_f1=train_result["macro_f1"],
                       val_macro_f1=val_result["macro_f1"], threshold=threshold)
            row["train_eval_loss"] = train_eval_loss
            row["lr"] = epoch_lr
            history.append(row)
            row["possible_overfitting"] = possible_overfitting(history, args.overfit_patience)
            if row["possible_overfitting"] and not history[-2]["possible_overfitting"]:
                print(f"Epoch {epoch}: possible overfitting for {args.overfit_patience} epochs "
                      f"(train eval loss={train_eval_loss:.4f}, val loss={val_loss:.4f})", flush=True)
            writer.writerow(row)
            f.flush()
            print(f"Epoch {epoch:02}: lr={epoch_lr:.6g}, loss={row['loss']:.4f}, "
                  f"train acc={row['train_accuracy']:.4f}, val acc={row['val_accuracy']:.4f}, "
                  f"train macro-F1={row['train_macro_f1']:.4f}, val macro-F1={row['val_macro_f1']:.4f}", flush=True)
            if row["val_macro_f1"] > best:
                best, best_epoch = row["val_macro_f1"], epoch
                torch.save(dict(model=model.state_dict(), threshold=threshold, epoch=epoch,
                                sample_rate=SR, seconds=SECONDS, model_name=args.model,
                                model_options=model_options), checkpoint)
            if args.early_stop_patience and epoch - best_epoch >= args.early_stop_patience:
                print(f"Early stop at epoch {epoch}. Best validation macro-F1: {best:.4f} "
                      f"at epoch {best_epoch}.", flush=True)
                break
            if args.scheduler == "plateau":
                scheduler.step(row["val_macro_f1"])
            elif scheduler is not None:
                scheduler.step()
    save_plot(history, args.output / "training.png")
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["model"])
    predictions = {
        split: evaluate(model, loader, device, loss_fn)
        for split, loader in evaluation_loaders.items()
    }

    save_evaluation(
        predictions,
        subsets,
        saved["threshold"],
        args.output,
        saved["epoch"]
    )
    (args.output / "settings.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    print(f"Saved: {args.output}", flush=True)


if __name__ == "__main__":
    main()
