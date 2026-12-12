"""ROI-LAnet localization network reconstructed from the published architecture."""

from torch import nn
from torchvision.models.vgg import cfgs, make_layers


class ROILAnet(nn.Module):
    """Regress nine normalized landmark pairs from a [B, 3, 56, 56] input."""

    def __init__(self):
        super().__init__()
        self.features = make_layers(cfgs["D"][:10])
        self.normalization = nn.LocalResponseNorm(1024, alpha=1e-6, beta=1, k=0.5)
        self.regressor = nn.Sequential(
            nn.Linear(256 * 7 * 7, 512),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.1),
            nn.Linear(128, 18),
        )

    def forward(self, images):
        """Return [B, 9, 2] ordered coordinate predictions in the training convention."""
        features = self.normalization(self.features(images))
        return self.regressor(features.flatten(1)).reshape(-1, 9, 2)
