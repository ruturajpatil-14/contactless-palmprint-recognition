"""Calibrate and test MediaPipe-aligned full-hand captures on Tongji images."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .config import select_device
from .dataset import MANIFEST, read_manifest, split_manifest
from .evaluate import file_hash, template_scores
from .logger import get_logger
from .matching import METRICS, calibrate, equal_error_rate, error_rates, unit_vector, verification_curve
from .models import MODEL_NAMES, checkpoint_path, load_checkpoint
from .preprocessing import load_image, quality_warnings, roi_transform
from .roi_extraction import CAPTURE_PROFILE, HAND_MODEL_SHA256, capture_palm, create_landmarker


def collect(model, root, rows, detector, device, max_probes):
    """Return embeddings and coverage counts using one gallery capture and later probes."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in sorted(rows, key=lambda item: item["path"]):
        groups[row["palm"]][row["session"]].append(row)
    transform = roi_transform()
    gallery, probes, labels = [], [], []
    counts = dict(enrollment_attempts=0, enrollment_successes=0, scheduled_probes=0,
                  probe_attempts=0, probe_successes=0)

    def get_crop(row):
        """Apply the same image-quality and alignment rules as the local app."""
        image = load_image(root / Path(row["path"]).with_suffix(".tiff"))
        roi, _ = capture_palm(image, detector)
        if quality_warnings(roi):
            raise ValueError("Capture ROI failed quality checks.")
        return roi

    for group in groups.values():
        counts["enrollment_attempts"] += 1
        first = group["session1"][0]
        later = group["session2"][:max_probes]
        counts["scheduled_probes"] += len(later)
        try:
            gallery_image = get_crop(first)
        except ValueError:
            continue
        counts["enrollment_successes"] += 1
        label = len(gallery)
        gallery.append(gallery_image)
        for row in later:
            counts["probe_attempts"] += 1
            try:
                probe = get_crop(row)
            except ValueError:
                continue
            counts["probe_successes"] += 1
            probes.append(probe)
            labels.append(label)
    if len(gallery) < 2 or len(set(labels)) < 2:
        raise ValueError(f"Too few acquired captures to evaluate. Coverage {counts}")

    @torch.inference_mode()
    def embeddings(images):
        """Batch prepared ROI tensors to reduce device synchronization overhead."""
        vectors = []
        for start in range(0, len(images), 32):
            batch = torch.stack([transform(image) for image in images[start:start+32]])
            vectors.extend(model.embed(batch.to(device)).cpu().numpy())
        return np.stack([unit_vector(vector) for vector in vectors])

    return template_scores(embeddings(probes), labels, embeddings(gallery)), counts


def main():
    """Write capture-specific calibration and independent test results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--root", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=Path("artifacts/metrics"))
    parser.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    parser.add_argument("--probes-per-palm", type=int, default=10)
    args = parser.parse_args()
    if args.probes_per_palm < 1:
        parser.error("Use at least one probe per palm.")
    logger = get_logger("evaluation")
    try:
        if not all((args.root / name).is_dir() for name in ("session1", "session2")):
            raise ValueError("Extract the official original images into data/raw/original first.")
        device = select_device(args.device)
        path = args.checkpoint or checkpoint_path(args.model)
        fingerprint = file_hash(path)
        model, checkpoint = load_checkpoint(path, device)
        if (checkpoint["model"] != args.model or checkpoint["manifest_hash"] != file_hash(args.manifest)
                or fingerprint != file_hash(path)):
            raise ValueError("Manifest or checkpoint does not match the trained run.")
        if checkpoint["parameters"]["data_kind"] != "tongji":
            raise ValueError("Capture calibration requires a Tongji-trained checkpoint.")
        splits = split_manifest(read_manifest(args.manifest), **checkpoint["split"])
        required = splits["calibration"] + splits["verification"]
        if any(not (args.root / Path(row["path"]).with_suffix(".tiff")).is_file() for row in required):
            raise ValueError("Original captures are missing from the extracted dataset.")
        logger.info("Starting capture evaluation for %s", args.model)
        with create_landmarker() as detector:
            calibration, calibration_counts = collect(model, args.root, splits["calibration"], detector,
                                                       device, args.probes_per_palm)
            logger.info("Capture calibration coverage %s", calibration_counts)
            verification, test_counts = collect(model, args.root, splits["verification"], detector,
                                                device, args.probes_per_palm)
            logger.info("Capture test coverage %s", test_counts)
        results = dict(model=args.model, checkpoint_sha256=fingerprint,
                       capture_profile=CAPTURE_PROFILE, landmarker_sha256=HAND_MODEL_SHA256,
                       calibration_coverage=calibration_counts, test_coverage=test_counts,
                       probes_per_palm=args.probes_per_palm, device=str(device), verification={})
        for metric in METRICS:
            threshold = calibrate(*calibration[metric], metric)
            far, tar, _, auc = verification_curve(*verification[metric], metric)
            rates = error_rates(*verification[metric], threshold, metric)
            results["verification"][metric] = dict(
                **rates, threshold=threshold, eer=equal_error_rate(far, tar), roc_auc=auc,
                calibration=error_rates(*calibration[metric], threshold, metric), genuine_pairs=len(verification[metric][0]), impostor_pairs=len(verification[metric][1])
            )
            logger.info("Capture %s | FAR %.4f | FRR %.4f | EER %.4f",
                        metric, rates["far"], rates["frr"], results["verification"][metric]["eer"])
        folder = args.output / args.model
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "capture.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, RuntimeError) as error:
        logger.error("Capture evaluation stopped (%s): %s", type(error).__name__, error)
        parser.exit(2)


if __name__ == "__main__":
    main()
