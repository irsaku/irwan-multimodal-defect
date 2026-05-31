"""Multi-modal EA-TD classifier: 3-channel (PL + backscattering + OM)."""
import torch
import torch.nn as nn
try:
    import torchvision.models as models
    _TV_AVAILABLE = True
except ImportError:
    _TV_AVAILABLE = False

class MultiModalDefectNet(nn.Module):
    """3-channel EA-TD classifier. Input: [batch, 3, H, W] = [PL, backscatter, OM]."""
    def __init__(self, n_classes: int = 3, pretrained: bool = False):
        super().__init__()
        if _TV_AVAILABLE:
            backbone = models.resnet34(weights=None)
            backbone.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
            backbone.fc = nn.Linear(512, n_classes)
            self.net = backbone
        else:
            self.net = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
                nn.Flatten(), nn.Linear(64*16, 128), nn.ReLU(), nn.Linear(128, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

# n_classes: 0=benign TD, 1=EA-TD, 2=micropipe
