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


def hsic_loss(z: torch.Tensor, s: torch.Tensor,
              sigma_z: float = None, sigma_s: float = None,
              kernel: str = "rbf") -> torch.Tensor:
    n = z.shape[0]
    if n < 4:
        return torch.tensor(0.0, device=z.device)

    if kernel == "linear":
        z_c = z - z.mean(dim=0, keepdim=True)
        s_c = s - s.mean(dim=0, keepdim=True)
        cross_cov = z_c.t() @ s_c
        return (cross_cov ** 2).sum() / n
    else:
        K_z = _rbf_kernel(z, sigma_z)
        K_s = _rbf_kernel(s, sigma_s)
        CK_z = _center_kernel(K_z)
        CK_s = _center_kernel(K_s)
        return (CK_z * CK_s).sum() / n


def image_consistency_loss(z_paired: torch.Tensor,
                           z_proxy: torch.Tensor) -> torch.Tensor:
    return (z_paired - z_proxy).pow(2).sum(dim=-1).mean()


def delta_consistency_loss(z_paired: torch.Tensor, z_proxy: torch.Tensor,
                           labels: torch.Tensor) -> torch.Tensor:
    real_mask = (labels == 0)
    fake_mask = (labels == 1)

    if real_mask.sum() == 0 or fake_mask.sum() == 0:
        return torch.tensor(0.0, device=z_paired.device)

    delta_paired = z_paired[fake_mask].mean(0) - z_paired[real_mask].mean(0)
    delta_proxy = z_proxy[fake_mask].mean(0) - z_proxy[real_mask].mean(0)

    return (delta_paired - delta_proxy).pow(2).sum()
