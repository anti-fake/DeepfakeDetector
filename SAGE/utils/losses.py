import torch
import torch.nn as nn
import torch.nn.functional as F


def _rbf_kernel(X: torch.Tensor, sigma: float = None) -> torch.Tensor:
    dists_sq = torch.cdist(X, X, p=2).pow(2)

    if sigma is None:
        with torch.no_grad():
            mask = torch.triu(torch.ones(
                X.shape[0], X.shape[0], dtype=torch.bool, device=X.device,
            ), diagonal=1)
            median_dist_sq = dists_sq.detach()[mask].median()
            sigma_sq = (median_dist_sq / 2.0).clamp(min=1e-8).item()
    else:
        sigma_sq = sigma ** 2

    return torch.exp(-dists_sq / (2.0 * sigma_sq))


def _center_kernel(K: torch.Tensor) -> torch.Tensor:
    row_mean = K.mean(dim=1, keepdim=True)
    col_mean = K.mean(dim=0, keepdim=True)
    total_mean = K.mean()
    return K - row_mean - col_mean + total_mean
