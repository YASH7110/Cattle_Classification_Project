

import timm
import torch.nn as nn

def get_device():
    import torch
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

DEVICE = get_device()

def build_model(name="mobilenetv3_large_100", num_classes=41, pretrained=True, bottleneck=None):
    try:
        model = timm.create_model(name, pretrained=pretrained, num_classes=0)  # no classifier
    except Exception as e:
        print(f"[ERROR] Could not create model '{name}': {e}")
        return None

    feat_dim = model.num_features  # backbone output feature dim

    if bottleneck is None:
        bottleneck = max(128, min(512, num_classes * 8))

    classifier = nn.Sequential(
        nn.Linear(feat_dim, bottleneck),
        nn.BatchNorm1d(bottleneck),
        nn.ReLU(inplace=True),
        nn.Dropout(0.4),
        nn.Linear(bottleneck, num_classes)
    )

    # wrapper to include global average pooling
    class ModelWrapper(nn.Module):
        def __init__(self, backbone, head):
            super().__init__()
            self.backbone = backbone
            self.head = head

        def forward(self, x):
            feats = self.backbone.forward_features(x)  # [B, C, H, W]
            feats = feats.mean([2,3])                  # global avg pool -> [B, C]
            out = self.head(feats)
            return out

    return ModelWrapper(model, classifier)
