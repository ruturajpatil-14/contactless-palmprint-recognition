"""Train a palm classifier and save the best validation checkpoint."""

import argparse
import hashlib
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import select_device
from .dataset import MANIFEST, ROI_ROOT, PalmDataset, read_manifest, split_manifest
from .logger import get_logger
from .models import MODEL_NAMES, build_model, checkpoint_path
from .preprocessing import PREPROCESSING_VERSION


def make_loader(root, rows, classes, batch_size, training=False, seed=42):
    """Create a deterministic, low-memory batch loader for one split."""
    dataset = PalmDataset(root, rows, classes, training)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=training,
                      num_workers=0, generator=generator)


def run_epoch(model, loader, device, criterion, optimizer=None):
    """Return sample-weighted cross-entropy and accuracy after one pass."""
    training = optimizer is not None
    model.train(training)
    if training and not next(model.features.parameters()).requires_grad:
        # Frozen BatchNorm statistics must remain unchanged during head training.
        model.features.eval()
    loss_sum = correct = samples = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            count = labels.numel()
            loss_sum += loss.item() * count
            correct += (logits.argmax(1) == labels).sum().item()
            samples += count
    if samples == 0:
        raise ValueError("An epoch received an empty dataset.")
    return {"loss": loss_sum / samples, "accuracy": correct / samples}


def save_checkpoint(path, checkpoint):
    """Atomically replace a checkpoint after it has been completely written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(checkpoint, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def train(args):
    """Train one architecture and track the best validation epoch."""
    logger = get_logger("training")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = select_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    split_settings = dict(seed=args.seed, held_out=args.held_out, max_train_palms=args.max_train_palms)
    splits = split_manifest(read_manifest(args.manifest), **split_settings)
    classes = sorted({row["palm"] for row in splits["train"]})
    train_loader = make_loader(args.root, splits["train"], classes, args.batch_size, True, args.seed)
    val_loader = make_loader(args.root, splits["validation"], classes, args.batch_size)
    model = build_model(args.model, len(classes), pretrained=not args.scratch).to(device)
    model.features.requires_grad_(args.fine_tune or args.scratch)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad], lr=args.lr
    )
    criterion = nn.CrossEntropyLoss()
    path = args.output or checkpoint_path(args.model)
    history, best_accuracy = [], -1.0
    logger.info("Begin %s | device %s | classes %d | splits %s", args.model, device, len(classes),
                {key: len(rows) for key, rows in splits.items()})
    checkpoint = {
        "format": 1, "model": args.model, "classes": classes, "preprocessing": PREPROCESSING_VERSION,
        "split": split_settings, "manifest_hash": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "parameters": dict(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                           optimizer="AdamW", scratch=args.scratch, fine_tune=args.fine_tune,
                           device=str(device), data_kind=args.data_kind),
    }
    for epoch in range(1, args.epochs + 1):
        training = run_epoch(model, train_loader, device, criterion, optimizer)
        validation = run_epoch(model, val_loader, device, criterion)
        history.append(dict(epoch=epoch, train=training, validation=validation))
        logger.info("Epoch %d/%d | train loss %.4f acc %.4f | val loss %.4f acc %.4f",
                    epoch, args.epochs, training["loss"], training["accuracy"],
                    validation["loss"], validation["accuracy"])
        if validation["accuracy"] > best_accuracy:
            best_accuracy = validation["accuracy"]
            checkpoint["best_epoch"] = epoch
            # Independent CPU tensors preserve the best epoch during subsequent updates.
            checkpoint["weights"] = {key: value.detach().cpu().clone()
                                     for key, value in model.state_dict().items()}
            checkpoint["history"] = history
            save_checkpoint(path, checkpoint)
            logger.info("Saved best validation checkpoint at epoch %d", epoch)
    save_checkpoint(path, checkpoint)
    logger.info("Completed %s | best validation accuracy %.4f", args.model, best_accuracy)


def main():
    """Parse a training run configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--root", type=Path, default=ROI_ROOT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--held-out", type=int, default=60, help="Palms per verification group.")
    parser.add_argument("--max-train-palms", type=int, help="Limit training classes for a pilot.")
    parser.add_argument("--data-kind", choices=("tongji", "synthetic"), default="tongji")
    parser.add_argument("--scratch", action="store_true")
    parser.add_argument("--fine-tune", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 0 < args.lr < 1:
        parser.error("Use positive epochs, batch size, and a learning rate between 0 and 1.")
    try:
        train(args)
    except (OSError, ValueError) as error:
        get_logger("training").error("%s", error)
        parser.exit(2)


if __name__ == "__main__":
    main()
