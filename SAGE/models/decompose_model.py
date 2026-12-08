from typing import List, Optional

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionMLP(nn.Module):

    def __init__(self, input_dim: int, hidden_dims: List[int], output_dim: int,
                 dropout: float = 0.1):
        super().__init__()
        self.use_residual = (input_dim == output_dim)

        layers = []
        dims = [input_dim] + hidden_dims + [output_dim]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.LayerNorm(dims[i + 1]))
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        if self.use_residual:
            out = out + x
        return out


class SoftTripleHead(nn.Module):

    def __init__(self, dim: int, num_classes: int = 2, K: int = 2,
                 scale: float = 20.0, margin: float = 0.1, gamma: float = 0.1):
        super().__init__()
        self.K = K
        self.num_classes = num_classes
        self.scale = scale
        self.margin = margin
        self.gamma = gamma

        self.proxies = nn.Parameter(torch.randn(num_classes * K, dim))
        nn.init.xavier_uniform_(self.proxies)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        proxies = F.normalize(self.proxies, dim=-1)

        sim_all = features @ proxies.t()

        sim_reshaped = sim_all.view(-1, self.num_classes, self.K)
        attn = F.softmax(sim_reshaped / self.gamma, dim=-1)
        sim_class = (attn * sim_reshaped).sum(dim=-1)

        return sim_class * self.scale

    def forward_with_margin(self, features: torch.Tensor,
                            labels: torch.Tensor) -> torch.Tensor:
        sim_class = self.forward(features) / self.scale

        one_hot = F.one_hot(labels, self.num_classes).float()
        sim_class = sim_class - one_hot * self.margin

        return sim_class * self.scale
