"""Extract unit-normalized vectors from trained palm classifiers."""

import torch

from .matching import unit_vector
from .preprocessing import roi_transform


@torch.inference_mode()
def embed_image(model, image, device):
    """Return one float32 vector from a Pillow palm ROI and evaluation-mode model."""
    batch = roi_transform()(image).unsqueeze(0).to(device)
    return unit_vector(model.embed(batch)[0].cpu().numpy())
