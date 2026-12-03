# Adapted from resnet_mod.py of the training code of DMimageDetection
# (https://github.com/grip-unina/DMimageDetection), Copyright 2024 Image Processing Research Group of
# University Federico II of Naples ('GRIP-UNINA'), licensed under the Apache License, Version 2.0
# (LICENSE-APACHE-2.0 in this folder). Modified: reduced to the builder used by this repository.
"""ResNet-50 with stride 1 in the first convolution and max-pool (resnet_mod.py of the Corvi et al. code).

Loads the torchvision ImageNet V1 weights, then replaces the head by a
one-logit layer initialized with N(0, 0.02).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.hub import load_state_dict_from_url

MODEL_URLS = {
    "resnet50": "https://download.pytorch.org/models/resnet50-19c8e357.pth",
}


class ChannelLinear(nn.Linear):
    """Linear layer that operates along channel dimension (supports spatial maps)."""
    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__(in_features, out_features, bias)
        self.compute_axis = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        axis_ref = len(x.shape) - 1
        x = torch.transpose(x, self.compute_axis, axis_ref)
        out_shape = list(x.shape)
        out_shape[-1] = self.out_features
        x = x.reshape(-1, x.shape[-1])
        x = x.matmul(self.weight.t())
        if self.bias is not None:
            x = x + self.bias[None, :]
        x = torch.transpose(x.view(out_shape), axis_ref, self.compute_axis)
        return x


def _conv3x3(in_planes: int, out_planes: int, stride: int = 1, padding: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=padding, bias=False)


def _conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes: int, planes: int, stride: int = 1, padding: int = 1,
                 downsample: nn.Module | None = None) -> None:
        super().__init__()
        self.conv1 = _conv1x1(inplanes, planes)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = _conv3x3(planes, planes, stride, padding=padding)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = _conv1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.padding == 0:
            identity = identity[..., 1:-1, 1:-1]
        if self.downsample is not None:
            identity = self.downsample(identity)
        out += identity
        return self.relu(out)


class ResNetNoDown(nn.Module):
    """ResNet-50 with stride 1 in the first conv and max-pool (no early downsampling)."""

    def __init__(
        self,
        num_classes: int = 1,
        dropout: float = 0.5,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.inplanes = 64
        block = Bottleneck
        layers = [3, 4, 6, 3]
        stride0 = 1  # no early downsampling

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=stride0, padding=3 * padding, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=stride0, padding=padding)

        if dropout > 0:
            self.dropout = nn.Dropout(dropout)
        else:
            self.dropout = None

        self.layer1 = self._make_layer(block, 64, layers[0], padding=padding)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2, padding=padding)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2, padding=padding)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2, padding=padding)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.num_features = 512 * block.expansion
        self.fc = ChannelLinear(self.num_features, num_classes)

        # Initialization of the original code
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes: int, blocks: int, stride: int = 1, padding: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                _conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride=stride, downsample=downsample, padding=padding)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, padding=padding))
        return nn.Sequential(*layers)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_features(x)
        x = self.avgpool(x)
        if self.dropout is not None:
            x = self.dropout(x)
        x = self.fc(x)
        # Squeeze spatial dims after GAP
        x = x.squeeze(-1).squeeze(-1)
        return x

    def change_output(self, num_classes: int) -> "ResNetNoDown":
        """Reinitialize FC head (called after loading pretrained weights)."""
        self.fc = ChannelLinear(self.num_features, num_classes)
        nn.init.normal_(self.fc.weight.data, 0.0, 0.02)
        nn.init.zeros_(self.fc.bias.data)
        return self


def build_res50nodown(pretrained: bool = True, num_classes: int = 1, dropout: float = 0.5) -> ResNetNoDown:
    """Build a ResNet-50-NoDown model.

    When pretrained=True, loads V1 ImageNet weights, then reinitializes
    the FC head for num_classes with normal_(0, 0.02).
    """
    model = ResNetNoDown(num_classes=1000, dropout=dropout)

    if pretrained:
        state_dict = load_state_dict_from_url(MODEL_URLS["resnet50"], weights_only=True, check_hash=True)
        model_dict = model.state_dict()
        filtered = {k: v for k, v in state_dict.items()
                    if k in model_dict and v.size() == model_dict[k].size()}
        missing, unexpected = model.load_state_dict(filtered, strict=False)
        if missing:
            print(f"[model] Missing keys when loading V1 weights: {missing}")
        if unexpected:
            print(f"[model] Unexpected keys: {unexpected}")
        print(f"[model] Loaded V1 pretrained weights ({len(filtered)}/{len(model_dict)} params matched)")

    # Reinitialize FC for the target num_classes
    model.change_output(num_classes)
    return model
