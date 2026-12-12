"""ImageNet initialization for the three comparison backbones."""

import torch
from torch import nn
from torchvision import models

MODEL_NAMES = ("vgg16", "resnet18", "mobilenet_v2")


class PalmClassifier(nn.Module):
    """Share pooled feature extraction between identification and verification."""

    def __init__(self, features, feature_size, num_classes):
        super().__init__()
        self.features = features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(feature_size, num_classes)

    def embed(self, images):
        """Return a [batch, feature_size] matrix before the classification head."""
        feature_maps = self.features(images)
        return self.pool(feature_maps).flatten(1)

    def forward(self, images):
        """Map a batch of input images to unnormalized class logits."""
        return self.head(self.embed(images))


def build_model(name: str, num_classes: int, pretrained=False) -> PalmClassifier:
    """Build the requested CNN with a palm-class head and stable embedding dimensions."""
    if name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)
        return PalmClassifier(nn.Sequential(*list(backbone.children())[:-2]), 512, num_classes)
    if name == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = models.mobilenet_v2(weights=weights)
        return PalmClassifier(backbone.features, 1280, num_classes)
    if name == "vgg16":
        # Only the convolutional weights are used. Avoid allocating the original large FC head.
        from torchvision.models.vgg import make_layers, cfgs

        features = make_layers(cfgs["D"])
        if pretrained:
            weights = models.VGG16_Weights.IMAGENET1K_V1
            state = weights.get_state_dict(progress=True, check_hash=True)
            features.load_state_dict({
                key.removeprefix("features."): value
                for key, value in state.items() if key.startswith("features.")
            })
        return PalmClassifier(features, 512, num_classes)
    raise ValueError(f"Unsupported model: {name}")


def checkpoint_path(name):
    """Return the default private checkpoint path for an architecture."""
    from pathlib import Path

    return Path("artifacts/models") / f"{name}.pt"


def load_checkpoint(path, device):
    """Load a tensor-only project checkpoint and recreate its model in eval mode."""
    from ..preprocessing import PREPROCESSING_VERSION

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != 1 or checkpoint.get("preprocessing") != PREPROCESSING_VERSION:
        raise ValueError("Unsupported model checkpoint format or preprocessing version.")
    model = build_model(checkpoint["model"], len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["weights"])
    return model.to(device).eval(), checkpoint
