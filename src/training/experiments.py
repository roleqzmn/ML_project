"""Run E0-E26 sequentially and compare validation results."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter


RUNS = {
    "E0": "--model baseline",
    "E1": "--model improved --batch-norm before --dropout 0",
    "E2": "--model improved --batch-norm after --dropout 0",
    "E3": "--model improved --batch-norm none --dropout 0.3",
    "E4": "--model improved",
    "E5": "--model improved --batch-norm after --dropout 0.3",
    "E6": "--model deep --variant standard",
    "E7": "--model deep --variant double",
    "E8": "--model deep --variant wide",
    "E9": "--model residual",
    "E10": "--model improved --optimizer sgd",
    "E11": "--model improved --optimizer sgd --momentum 0.9",
    "E12": "--model improved --optimizer adam --weight-decay 0.01",
    "E13": "--model improved --optimizer adamw --weight-decay 0.01",
    "E14": "--model improved --optimizer sgd --momentum 0.9 --lr 0.01",
    "E15": "--model improved --scheduler plateau",
    "E16": "--model improved --scheduler cosine",
    "E17": "--model improved --early-stop-patience 6",
    "E18": "--model improved --scheduler plateau --early-stop-patience 6",
    "E19": "--model improved --activation relu --init xavier",
    "E20": "--model improved --activation relu --init he",
    "E21": "--model improved --activation leaky_relu --init default",
    "E22": "--model improved --activation leaky_relu --init xavier",
    "E23": "--model improved --activation leaky_relu --init he",
    "E24": "--model improved --activation sigmoid --init default",
    "E25": "--model improved --activation sigmoid --init xavier",
    "E26": "--model improved --activation sigmoid --init he",
}


def select_runs(value):
    if value.lower() == "all":
        return list(RUNS)
    selected = []
    for part in value.upper().split(","):
        first, dash, last = part.strip().partition("-")
        if not dash:
            last = first
        if first not in RUNS or last not in RUNS or int(first[1:]) > int(last[1:]):
            raise argparse.ArgumentTypeError("Use all, E4 or ranges such as E0-E9,E13")
        selected.extend(f"E{i}" for i in range(int(first[1:]), int(last[1:]) + 1))
    return list(dict.fromkeys(selected))


def summarize(folder, seconds):
    report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    with (folder / "history.csv").open(newline="", encoding="utf-8") as f:
        history = list(csv.DictReader(f))
    row = dict(run=folder.name, arguments=RUNS[folder.name], seconds=round(seconds, 2),
               epochs=len(history), best_epoch=report["best_epoch"],
               first_warning=next((r["epoch"] for r in history if r["possible_overfitting"] == "True"), ""))
    for level, key in [("chunk", "splits"), ("recording", "recording_splits")]:
        for metric in ("macro_f1", "accuracy", "balanced_accuracy", "FAR", "FRR"):
            row[f"val_{level}_{metric}"] = report[key]["val"][metric]
    return row


def save_progress(root, state):
    # Commit progress before updating the replaceable CSV view.
    temp = root / "series.json.tmp"
    temp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    temp.replace(root / "series.json")
    rows = [state["runs"][key] for key in RUNS if state["runs"].get(key)]
    if rows:
        temp = root / "summary.csv.tmp"
        with temp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(root / "summary.csv")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=select_runs, default="all", help="all, E4 or E0-E9,E13")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/experiments"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--dry-run", action="store_true", help="List selected configurations without training")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.workers < 0 or args.batch_size < 4 or args.batch_size % 4:
        parser.error("Use positive epochs, nonnegative workers and a positive batch size divisible by 4")
    if args.dry_run:
        for key in args.runs:
            print(f"{key}: {RUNS[key]}")
        return
    if not args.csv or not args.csv.is_file():
        parser.error("Provide an existing manifest with --csv")

    from train import main as train_model

    root = args.output.resolve()
    manifest = args.csv.resolve()
    shared = ["--csv", str(manifest), "--skip-test", "--epochs", str(args.epochs),
              "--batch-size", str(args.batch_size), "--workers", str(args.workers), "--device", args.device]
    modules = ("train", "models", "evaluation", "metrics", "batching", "augmentation", "normalize_audio")
    source = hashlib.sha256()
    for module in modules:
        source.update(Path(__file__).with_name(module + ".py").read_bytes())
    config = dict(arguments=shared, manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                  source_sha256=source.hexdigest(), recipes=RUNS)
    progress = root / "series.json"
    if progress.exists():
        state = json.loads(progress.read_text(encoding="utf-8"))
        if state["config"] != config:
            parser.error("Manifest, training code or settings changed. Use a separate --output directory.")
    else:
        if root.exists() and any(root.iterdir()):
            parser.error("Use an empty --output directory or resume an existing series.")
        state = dict(config=config, runs={})
        root.mkdir(parents=True, exist_ok=True)

    completed = state["runs"]
    required = ("model.pt", "settings.json", "metrics.json", "history.csv", "recordings_val.csv")
    for i, key in enumerate(args.runs, 1):
        folder = root / key
        if key not in completed and folder.exists():
            parser.error(f"Unmanaged run directory: {folder}")
        if completed.get(key) and all((folder / f).is_file() for f in required):
            print(f"[{i}/{len(args.runs)}] {key} already complete")
            continue
        completed[key] = None
        save_progress(root, state)
        print(f"[{i}/{len(args.runs)}] {key} {RUNS[key]}", flush=True)
        start = perf_counter()
        train_model([*shared, "--output", str(folder), *RUNS[key].split()])
        row = summarize(folder, perf_counter() - start)
        completed[key] = row
        save_progress(root, state)
        print(f"{key}: {row['seconds']} s, validation recording macro-F1={row['val_recording_macro_f1']:.4f}",
              flush=True)
    save_progress(root, state)
    print(f"Summary: {root / 'summary.csv'}")


if __name__ == "__main__":
    main()
