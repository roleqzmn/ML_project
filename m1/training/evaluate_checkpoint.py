"""Evaluate an existing checkpoint from the current CNN on its matching dataset."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from evaluation import save_evaluation
from metrics import best_f1_threshold
from models import create_model
from train import AudioDataset, SECONDS, SR, evaluate, read_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--pos-weight", type=float, default=3.0,
                        help="BCE positive weight used in training (default 1:3 batches -> 3)")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0 or args.pos_weight <= 0:
        parser.error("Require batch-size >= 1, workers >= 0 and pos-weight > 0")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if checkpoint.get("sample_rate") != SR or checkpoint.get("seconds") != SECONDS:
        raise ValueError("Checkpoint audio settings do not match this CNN")
    model = create_model(checkpoint.get("model_name", "baseline"),
                         **checkpoint.get("model_options", {})).to(device)
    model.load_state_dict(checkpoint["model"])
    subsets = read_data(args.csv)
    loaders = {split: DataLoader(AudioDataset(rows), batch_size=args.batch_size,
                                 shuffle=False, num_workers=args.workers)
               for split, rows in subsets.items()}
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(args.pos_weight, device=device))
    predictions = {split: evaluate(model, loader, device, loss_fn)
                   for split, loader in loaders.items()}
    threshold = best_f1_threshold(*predictions["val"][:2])
    save_evaluation(predictions, subsets, threshold, args.output, checkpoint["epoch"])


if __name__ == "__main__":
    main()
