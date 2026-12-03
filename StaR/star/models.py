"""Detectors: CLIP ViT-L/14 and ResNet-50-NoDown.

Every detector returns ``(logits, features)`` where ``features`` is the
detached penultimate representation used for the StaR centroids (CLIP:
``pooler_output``; ResNet: average-pooled layer4 output), and exposes
``get_fc_weight()`` for the penalty.
"""

import torch
import torch.nn as nn
from transformers import CLIPModel

from .third_party.resnet_nodown import build_res50nodown

CLIP_NAME = "openai/clip-vit-large-patch14"
CLIP_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"


# ------------------------------------------------------------------ CLIP

class CLIPDetector(nn.Module):
    """CLIP ViT-L/14 vision tower with a linear real/fake head on ``pooler_output``."""

    def __init__(self, clip_name=CLIP_NAME):
        super().__init__()
        self.clip = CLIPModel.from_pretrained(clip_name, revision=CLIP_REVISION)
        del self.clip.text_model
        del self.clip.text_projection
        for name, param in self.clip.named_parameters():
            if not name.startswith("vision_model.") or ".mlp.fc" in name:
                param.requires_grad = False
        dim = self.clip.config.vision_config.hidden_size
        self.fc = nn.Linear(dim, 1)
        nn.init.normal_(self.fc.weight.data, 0.0, 0.02)
        nn.init.zeros_(self.fc.bias.data)

    def forward(self, x):
        features = self.clip.vision_model(x)["pooler_output"]
        logits = self.fc(features).squeeze(-1)
        return logits, features.detach()

    def get_fc_weight(self):
        return self.fc.weight.squeeze(0)

    def backbone_parameters(self):
        """Backbone parameters passed to the optimizer.

        The ``mlp.fc1`` and ``mlp.fc2`` weights and biases of every transformer
        block stay at their CLIP values (about two thirds of the vision
        parameters); attention, LayerNorm and embedding parameters train.
        """
        return [p for p in self.clip.parameters() if p.requires_grad]


# ------------------------------------------------------------------ ResNet-50-NoDown

class ResNetNoDownDetector(nn.Module):
    """ResNet-50 without early downsampling (stride 1 in conv1 and maxpool),
    ImageNet V1 initialization, Dropout(0.5) and a one-logit head."""

    def __init__(self, pretrained=True, dropout=0.5):
        super().__init__()
        self.backbone = build_res50nodown(pretrained=pretrained, num_classes=1, dropout=dropout)
        self._features = None
        self.backbone.avgpool.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self._features = output.squeeze(-1).squeeze(-1)

    def forward(self, x):
        logits = self.backbone(x).squeeze(-1)
        return logits, self._features.detach()

    def get_fc_weight(self):
        return self.backbone.fc.weight.squeeze(0)


# ------------------------------------------------------------------ checkpoints

def _load_state_dict(path, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    if isinstance(ck, dict) and "model_state_dict" in ck:
        return ck["model_state_dict"]
    return ck


def load_detector(backbone, path, device):
    """Build a detector of the given backbone and load a checkpoint written by this repository."""
    if backbone == "resnet":
        model = ResNetNoDownDetector(pretrained=False)
    elif backbone == "clip":
        model = CLIPDetector()
    else:
        raise ValueError(f"unknown backbone {backbone}")
    model.load_state_dict(_load_state_dict(path, device), strict=True)
    return model.to(device).eval()


def init_from_checkpoint(model, path, device):
    """Warm start: model weights only (optimizer, centroids and schedule start fresh)."""
    model.load_state_dict(_load_state_dict(path, device), strict=True)
    print(f"  initialized weights from {path}")
