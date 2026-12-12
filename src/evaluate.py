"""Evaluate closed-set identification and separate held-out palm verification."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .config import select_device
from .dataset import MANIFEST, ROI_ROOT, read_manifest, split_manifest
from .logger import get_logger
from .matching import METRICS, calibrate, equal_error_rate, error_rates, unit_vector, verification_curve
from .models import MODEL_NAMES, checkpoint_path, load_checkpoint
from .train import make_loader


def file_hash(path: Path) -> str:
    """Hash a private artifact without loading the whole file into memory."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@torch.inference_mode()
def identify(model, loader, device, classes):
    """Calculate classification, top-k and confusion metrics on later-session images."""
    truth, predictions = [], []
    top_matches = 0
    top_k = min(5, len(classes))
    for images, labels in loader:
        logits = model(images.to(device)).cpu()
        top_matches += (logits.topk(top_k).indices == labels[:, None]).any(dim=1).sum().item()
        truth.extend(labels.tolist())
        predictions.extend(logits.argmax(1).tolist())
    indices = list(range(len(classes)))
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predictions, labels=indices, average="macro", zero_division=0
    )
    metrics = dict(accuracy=accuracy_score(truth, predictions), macro_precision=precision,
                   macro_recall=recall, macro_f1=f1, top_k=top_k,
                   top_k_accuracy=top_matches / len(truth), samples=len(truth))
    return metrics, confusion_matrix(truth, predictions, labels=indices)


def template_scores(probes, labels, templates):
    """Return genuine and impostor scores for both metrics from unit vectors."""
    mask = np.arange(len(templates))[None, :] == np.asarray(labels)[:, None]
    cosine = np.clip(probes @ templates.T, -1.0, 1.0)
    # Squared L2 distance between unit vectors is 2 - 2 times their dot product.
    distances = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * cosine))
    return {metric: (scores[mask], scores[~mask])
            for metric, scores in (("cosine", cosine), ("euclidean", distances))}


@torch.inference_mode()
def verification_pairs(model, rows, root, device, batch_size):
    """Use one Session 1 enrollment per palm and score each Session 2 probe."""
    palms = sorted({row["palm"] for row in rows})
    enrollments = {}
    for row in sorted(rows, key=lambda entry: entry["path"]):
        if row["session"] == "session1":
            enrollments.setdefault(row["palm"], row)
    gallery_rows = list(enrollments.values())
    probe_rows = [row for row in rows if row["session"] == "session2"]
    gallery = [None for _ in palms]
    for images, labels in make_loader(root, gallery_rows, palms, batch_size):
        for feature, label in zip(model.embed(images.to(device)).cpu().numpy(), labels.tolist()):
            gallery[label] = unit_vector(feature)
    templates = np.stack(gallery)
    score_batches = {metric: {"genuine": [], "impostor": []} for metric in METRICS}
    for images, labels in make_loader(root, probe_rows, palms, batch_size):
        features = model.embed(images.to(device)).cpu().numpy()
        probes = np.stack([unit_vector(feature) for feature in features])
        for metric, (genuine, impostor) in template_scores(probes, labels.numpy(), templates).items():
            score_batches[metric]["genuine"].append(genuine)
            score_batches[metric]["impostor"].append(impostor)
    return {metric: (np.concatenate(batch["genuine"]), np.concatenate(batch["impostor"]))
            for metric, batch in score_batches.items()}


@torch.inference_mode()
def latency_ms(model, images, device):
    """Return median warm single-ROI forward time, including device synchronization."""
    image = images[:1].to(device)
    times = []
    for index in range(15):
        start = perf_counter()
        model.embed(image).cpu()
        if index >= 5:
            times.append((perf_counter() - start) * 1000)
    return float(np.median(times))


def save_verification_plots(genuine, impostor, metric, far, tar, thresholds, folder):
    """Write a ROC curve, threshold sweep and score distribution for one metric."""
    figure, ax = plt.subplots()
    ax.plot(far, tar)
    ax.plot([0, 1], [0, 1], ":", color="gray")
    ax.set(xlabel="False acceptance rate", ylabel="True acceptance rate", title=f"{metric} ROC")
    figure.savefig(folder / f"{metric}_roc.png", dpi=140, bbox_inches="tight")
    plt.close(figure)

    figure, ax = plt.subplots()
    finite = np.isfinite(thresholds)
    ax.plot(thresholds[finite], far[finite], label="FAR")
    ax.plot(thresholds[finite], 1 - tar[finite], label="FRR")
    ax.set(xlabel=f"{metric} threshold", ylabel="Error rate")
    ax.legend()
    figure.savefig(folder / f"{metric}_errors.png", dpi=140, bbox_inches="tight")
    plt.close(figure)

    figure, ax = plt.subplots()
    bounds = (min(genuine.min(), impostor.min()), max(genuine.max(), impostor.max()))
    ax.hist(genuine, bins=40, range=bounds, density=True, alpha=0.55, label="Genuine")
    ax.hist(impostor, bins=40, range=bounds, density=True, alpha=0.55, label="Impostor")
    ax.set(xlabel=f"{metric} score", ylabel="Density")
    ax.legend()
    figure.savefig(folder / f"{metric}_scores.png", dpi=140, bbox_inches="tight")
    plt.close(figure)


def evaluate(args):
    """Evaluate a saved run, keeping all calibration and test comparisons independent."""
    logger = get_logger("evaluation")
    device = select_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    path = args.checkpoint or checkpoint_path(args.model)
    checksum = file_hash(path)
    model, checkpoint = load_checkpoint(path, device)
    if file_hash(path) != checksum:
        raise ValueError("Checkpoint changed while loading. Run evaluation again.")
    if checkpoint["model"] != args.model or checkpoint["manifest_hash"] != file_hash(args.manifest):
        raise ValueError("Checkpoint model or dataset manifest does not match this evaluation.")
    splits = split_manifest(read_manifest(args.manifest), **checkpoint["split"])
    classes = checkpoint["classes"]
    logger.info("Evaluating %s | %s | %d identification classes", args.model, device, len(classes))
    loader = make_loader(args.root, splits["test"], classes, args.batch_size)
    identification, matrix = identify(model, loader, device, classes)
    calibration = verification_pairs(model, splits["calibration"], args.root, device, args.batch_size)
    verification = verification_pairs(model, splits["verification"], args.root, device, args.batch_size)
    folder = args.output / args.model
    folder.mkdir(parents=True, exist_ok=True)
    metrics = {
        "model": args.model, "checkpoint_sha256": checksum, "device": str(device),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "checkpoint_bytes": path.stat().st_size, "best_epoch": checkpoint["best_epoch"],
        "training": checkpoint["parameters"], "history": checkpoint["history"],
        "split": checkpoint["split"], "split_sizes": {name: len(rows) for name, rows in splits.items()},
        "manifest_sha256": checkpoint["manifest_hash"],
        "identification": identification, "verification": {},
        "latency_ms": latency_ms(model, next(iter(loader))[0], device),
        "protocol": "Session 2 closed-set identification. Palm-disjoint validation and test "
                    "verification, Single Session 1 image per enrollment and Session 2 probes.",
    }
    np.save(folder / "confusion_matrix.npy", matrix)
    figure, ax = plt.subplots()
    plot = ax.imshow(matrix, cmap="Blues", interpolation="nearest")
    ax.set(xlabel="Predicted class index", ylabel="True class index", title="Identification confusion")
    figure.colorbar(plot, ax=ax, label="Images")
    figure.savefig(folder / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(figure)

    for metric in METRICS:
        threshold = calibrate(*calibration[metric], metric)
        genuine, impostor = verification[metric]
        far, tar, thresholds, auc = verification_curve(genuine, impostor, metric)
        result = error_rates(genuine, impostor, threshold, metric)
        result.update(threshold=threshold, calibration=error_rates(*calibration[metric], threshold, metric),
                      eer=equal_error_rate(far, tar), roc_auc=auc, genuine_pairs=len(genuine),
                      impostor_pairs=len(impostor))
        # Report empirical operating points only where the impostor count resolves the target.
        result["tar_at_far"] = {str(target): float(max(tar[far <= target]))
                                for target in (0.01, 0.001) if len(impostor) * target >= 10}
        metrics["verification"][metric] = result
        save_verification_plots(genuine, impostor, metric, far, tar, thresholds, folder)
        logger.info("%s | threshold %.5f | FAR %.4f | FRR %.4f | EER %.4f",
                    metric, threshold, result["far"], result["frr"], result["eer"])
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    logger.info("Identification accuracy %.4f | median warm latency %.2f ms",
                identification["accuracy"], metrics["latency_ms"])


def main():
    """Run evaluation against the specified checkpoint and same manifest used for training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--root", type=Path, default=ROI_ROOT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/metrics"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Use a positive batch size.")
    try:
        evaluate(args)
    except (OSError, ValueError) as error:
        get_logger("evaluation").error("%s", error)
        parser.exit(2)


if __name__ == "__main__":
    main()
