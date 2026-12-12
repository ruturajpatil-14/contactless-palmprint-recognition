"""Validate cropped palms and align annotated full hands with a TPS warp."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def checked_roi(image: Image.Image) -> Image.Image:
    """Return a square, pre-aligned palm crop that meets the minimum size contract."""
    if image.width != image.height or image.width < 96:
        raise ValueError("Provide a square pre-aligned palm ROI of at least 96 × 96 pixels.")
    return image


def center_preview(image: Image.Image) -> Image.Image:
    """Show a framing guide crop for camera preview without claiming hand alignment."""
    edge = round(min(image.size) * 0.65)
    left = (image.width - edge) // 2
    top = (image.height - edge) // 2
    return image.crop((left, top, left + edge, top + edge))


def tps_kernel(first, second):
    """Return squared radial distances times their log for the TPS linear system."""
    squared = ((first[:, None, :] - second[None, :, :]) ** 2).sum(axis=2)
    return squared * np.log(np.maximum(squared, 1e-12))


def align_from_landmarks(image, source, canonical, size=112):
    """Warp a full hand to a square using corresponding normalized XY landmark arrays."""
    source = np.asarray(source, dtype=np.float64)
    canonical = np.asarray(canonical, dtype=np.float64)
    for points in (source, canonical):
        if points.shape != (9, 2) or not np.isfinite(points).all() or (np.abs(points) > 1).any():
            raise ValueError("Provide nine finite (x, y) landmark pairs in [-1, 1].")
    if any(np.linalg.matrix_rank(points - points.mean(axis=0)) < 2 for points in (source, canonical)):
        raise ValueError("Landmarks do not define a stable warp.")
    if size < 2:
        raise ValueError("ROI edge length must be at least two pixels.")
    # Solve the inverse map from normalized output points to original image coordinates.
    affine = np.column_stack((np.ones(9), canonical))
    system = np.block([[tps_kernel(canonical, canonical), affine],
                       [affine.T, np.zeros((3, 3))]])
    targets = np.vstack((source, np.zeros((3, 2))))
    try:
        coefficients = np.linalg.solve(system, targets)
    except np.linalg.LinAlgError as error:
        raise ValueError("Canonical landmarks do not define a stable warp.") from error
    axis = np.linspace(-1, 1, size)
    grid_x, grid_y = np.meshgrid(axis, axis)
    grid = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    basis = np.column_stack((tps_kernel(grid, canonical), np.ones(len(grid)), grid))
    samples = (basis @ coefficients + 1) * 0.5
    x = (samples[:, 0] * (image.width - 1)).reshape(size, size).astype(np.float32)
    y = (samples[:, 1] * (image.height - 1)).reshape(size, size).astype(np.float32)
    result = cv2.remap(np.asarray(image), x, y, interpolation=cv2.INTER_LINEAR)
    return Image.fromarray(result)

# Keep the local task model beside the other private runtime artifacts.
HAND_MODEL = Path("artifacts/models/hand_landmarker.task")
HAND_MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
CAPTURE_PROFILE = "mediapipe-palm-affine-v1"


def create_landmarker(model_path=HAND_MODEL):
    """Open the pinned public MediaPipe Hand Landmarker in still-image mode."""
    import mediapipe as mp

    with model_path.open("rb") as model_file:
        if hashlib.file_digest(model_file, "sha256").hexdigest() != HAND_MODEL_SHA256:
            raise ValueError("Unexpected MediaPipe task bundle. Use the documented model.")
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def palm_crop(image, points):
    """Map a palm box derived from wrist and knuckles to a 128-pixel square."""
    points = np.asarray(points, dtype=np.float32)
    if points.shape != (21, 2) or not np.isfinite(points).all():
        raise ValueError("The detector did not return valid hand landmarks.")
    wrist = points[0]
    knuckles = points[[5, 9, 13, 17]].mean(axis=0)
    palm_length = np.linalg.norm(wrist - knuckles)
    width = np.linalg.norm(points[17] - points[5])
    size = 0.84 * min(palm_length, 1.25 * width)
    if size < 48:
        raise ValueError("Move the palm closer to the camera and open the fingers.")
    # Align the wrist at the bottom. The perpendicular vector keeps a consistent image handedness.
    down = (wrist - knuckles) / palm_length
    right = np.array([down[1], -down[0]])
    middle = wrist + 0.59 * (knuckles - wrist)
    half = size / 2
    corners = middle + half * np.array([-right - down, right - down, right + down, -right + down])
    if (corners < 0).any() or (corners[:, 0] >= image.width).any() or (corners[:, 1] >= image.height).any():
        raise ValueError("Keep the entire palm inside the frame.")
    target = np.float32([[0, 0], [127, 0], [127, 127], [0, 127]])
    warp = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    return Image.fromarray(cv2.warpPerspective(np.asarray(image), warp, (128, 128)))


def capture_palm(image, landmarker):
    """Detect one hand and return an aligned crop plus the pixel coordinates."""
    import mediapipe as mp

    if min(image.size) < 48:
        raise ValueError("Use a full-hand frame of at least 48 pixels on its shortest edge.")
    # Bound detector memory, then map landmarks from the square input back to the capture.
    detector_image = image.convert("RGB")
    detector_image.thumbnail((1024, 1024), Image.Resampling.BILINEAR)
    edge = max(detector_image.size)
    offset = ((edge - detector_image.width) // 2, (edge - detector_image.height) // 2)
    square = Image.new("RGB", (edge, edge))
    square.paste(detector_image, offset)
    frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(square))
    result = landmarker.detect(frame)
    if len(result.hand_landmarks) != 1:
        raise ValueError("The detector needs one visible open hand.")
    scale_x = image.width / detector_image.width
    scale_y = image.height / detector_image.height
    points = np.array([((point.x * edge - offset[0]) * scale_x,
                        (point.y * edge - offset[1]) * scale_y)
                       for point in result.hand_landmarks[0]])
    return palm_crop(image, points), points
