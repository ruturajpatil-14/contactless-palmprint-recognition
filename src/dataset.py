"""Validate Tongji filenames and build deterministic train and evaluation splits."""

import argparse
import csv
import hashlib
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from torch.utils.data import Dataset

from .logger import get_logger
from .preprocessing import load_image, quality, roi_transform

SESSIONS = ("session1", "session2")
MANIFEST = Path("data/splits/manifest.csv")
ROI_ROOT = Path("data/roi")
IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}
FIELDS = ["path", "session", "palm", "width", "height", "sha256",
          "brightness", "contrast", "sharpness"]


def parse_label(relative: Path) -> tuple[str, str]:
    """Return the session and palm ID from an official relative image path."""
    if len(relative.parts) != 2 or relative.parts[0] not in SESSIONS:
        raise ValueError("Images must be directly under session1 or session2.")
    if not re.fullmatch(r"[0-9]{5}", relative.stem):
        raise ValueError("Expected a five-digit Tongji image number.")
    number = int(relative.stem)
    if not 1 <= number <= 6000:
        raise ValueError("Tongji image number must be in 1..6000.")
    palm_number = (number - 1) // 10 + 1
    return relative.parts[0], f"palm-{palm_number:03d}"


def scan(root: Path) -> tuple[list[dict], Counter]:
    """Decode images and return manifest rows and aggregate validation counts."""
    if not all((root / session).is_dir() for session in SESSIONS):
        raise ValueError("Both Tongji session directories are required.")
    rows, counts = [], Counter(valid=0, corrupt=0, invalid_labels=0, duplicate_labels=0)
    sample_keys = set()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        relative = path.relative_to(root)
        try:
            session, palm = parse_label(relative)
        except ValueError:
            counts["invalid_labels"] += 1
            continue
        key = (session, path.stem)
        if key in sample_keys:
            counts["duplicate_labels"] += 1
            continue
        try:
            image = load_image(path)
        except ValueError:
            counts["corrupt"] += 1
            continue
        sample_keys.add(key)
        # Hash decoded pixels so an exact copy with different file metadata is detected.
        fingerprint = hashlib.sha256(f"{image.size}".encode() + image.tobytes()).hexdigest()
        rows.append(dict(path=relative.as_posix(), session=session, palm=palm,
                         width=image.width, height=image.height, sha256=fingerprint,
                         **quality(image)))
        counts["valid"] += 1
    counts["missing_of_12000"] = 12000 - len(rows)
    counts["duplicate_pixels"] = len(rows) - len({row["sha256"] for row in rows})
    return rows, counts


def read_manifest(path: Path) -> list[dict]:
    """Load a private CSV manifest and check its schema, paths and stored labels."""
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError("Manifest columns are missing. Rebuild with src.dataset.")
        rows = list(reader)
    seen = set()
    for row in rows:
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts or relative in seen:
            raise ValueError("Manifest contains an unsafe or duplicate image path.")
        if parse_label(relative) != (row["session"], row["palm"]):
            raise ValueError("Manifest label does not match its image path.")
        if not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ValueError("Manifest contains an invalid image hash.")
        seen.add(relative)
    if not rows:
        raise ValueError("Manifest is empty.")
    return rows


def split_manifest(rows: list[dict], seed: int = 42, held_out: int = 60,
                   max_train_palms: int | None = None) -> dict[str, list[dict]]:
    """Keep Session 2 for identification test and reserve disjoint verification palms."""
    grouped = defaultdict(lambda: defaultdict(list))
    for row in sorted(rows, key=lambda entry: entry["path"]):
        grouped[row["palm"]][row["session"]].append(row)
    palms = sorted(grouped)
    if held_out < 2 or len(palms) < 2 * held_out + 2:
        raise ValueError("Need at least two palms per verification group and two training palms.")
    if max_train_palms is not None and max_train_palms < 2:
        raise ValueError("Use at least two training palms.")
    rng = random.Random(seed)
    rng.shuffle(palms)
    splits = {name: [] for name in ("train", "validation", "test", "calibration", "verification")}
    for index, palm in enumerate(palms):
        first, second = (grouped[palm][session] for session in SESSIONS)
        if len(first) < 2 or not second:
            raise ValueError("Each palm needs at least two Session 1 images and one Session 2 image.")
        if index < held_out:
            splits["calibration"].extend(first + second)
        elif index < 2 * held_out:
            splits["verification"].extend(first + second)
        elif max_train_palms is None or index - 2 * held_out < max_train_palms:
            rng.shuffle(first)
            validation_count = max(1, len(first) // 5)
            splits["validation"].extend(first[:validation_count])
            splits["train"].extend(first[validation_count:])
            splits["test"].extend(second)
    seen = set()
    for subset in splits.values():
        hashes = {row["sha256"] for row in subset}
        if len(hashes) != len(subset) or hashes & seen:
            raise ValueError("Duplicate image pixels would compromise evaluation. Inspect the dataset.")
        seen.update(hashes)
    return splits


class PalmDataset(Dataset):
    """Yield a preprocessed ROI tensor and a palm label for each manifest row."""

    def __init__(self, root, rows, classes, training=False):
        self.root = root
        self.rows = rows
        self.labels = {name: index for index, name in enumerate(classes)}
        self.transform = roi_transform(training)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = load_image(self.root / row["path"])
        return self.transform(image), self.labels[row["palm"]]


def main() -> None:
    """Check the local release and save its private manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROI_ROOT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    logger = get_logger("preprocessing")
    logger.info("Dataset validation started")
    try:
        rows, counts = scan(args.root)
    except ValueError as error:
        logger.error("%s", error)
        parser.exit(2)
    logger.info("Image validation counts %s", dict(counts))
    logger.info("Palms %d | sessions %s | sizes %s",
                len({row["palm"] for row in rows}),
                dict(Counter(row["session"] for row in rows)),
                dict(Counter((row["width"], row["height"]) for row in rows)))
    if not rows:
        logger.error("No decodable images with valid labels")
        parser.exit(2)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Manifest saved. Subject and laterality mappings require separate metadata.")


if __name__ == "__main__":
    main()
