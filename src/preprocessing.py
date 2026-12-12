"""Load images and prepare a palm ROI for a pretrained CNN."""

from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
from PIL import Image, ImageOps
from torchvision import transforms

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PREPROCESSING_VERSION = "gray3-resize224-imagenet-v1"
MAX_PIXELS = 20_000_000


def load_image(source: Path | BinaryIO) -> Image.Image:
    """Decode a single image, normalize EXIF orientation and return a detached RGB image."""
    try:
        with Image.open(source) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Image exceeds 20 megapixels.")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Upload a single still image.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, Image.DecompressionBombError, SyntaxError) as error:
        raise ValueError("The file could not be decoded as a supported image.") from error


def quality(image: Image.Image) -> dict:
    """Measure luminance, contrast and sharpness after size normalization."""
    preview = ImageOps.grayscale(image)
    preview.thumbnail((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    gray = np.asarray(preview)
    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }


def quality_warnings(image: Image.Image) -> list[str]:
    """Return coarse capture warnings for the demonstration, using heuristic limits."""
    measurements = quality(image)
    warnings = []
    if min(image.size) < 96:
        warnings.append("The palm crop is below 96 pixels on its shortest edge.")
    if not 30 <= measurements["brightness"] <= 225:
        warnings.append("The image may be too dark or too bright.")
    if measurements["contrast"] < 10 or measurements["sharpness"] < 8:
        warnings.append("The image may be flat or blurry.")
    return warnings


def enhance_contrast(image: Image.Image) -> Image.Image:
    """Return a grayscale CLAHE preview for inspection and ablation."""
    gray = np.asarray(ImageOps.grayscale(image))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return Image.fromarray(clahe.apply(gray))


def roi_transform(training: bool = False) -> transforms.Compose:
    """Return a transform from a Pillow ROI to a [3, 224, 224] float tensor."""
    operations = [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
        transforms.Grayscale(num_output_channels=3),
    ]
    if training:
        operations.extend([
            transforms.RandomAffine(8, translate=(0.03, 0.03), scale=(0.95, 1.05),
                                    interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
        ])
    operations.extend([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return transforms.Compose(operations)
