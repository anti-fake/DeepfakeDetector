"""The StaR regularizer.

StaR keeps running centroids of the backbone features of the generated
training images, one centroid per generator (or per pseudo-label group).
Every ``update_interval`` batches (Delta in the paper, counted by the
training loop) it recomputes

1. a basis ``V`` (k x D): the top-k right singular vectors of the centered
   centroid matrix, i.e. the top-k LDA directions of the generator classes
   (k is capped at n_active - 1);
2. a stability score ``s_i`` for every direction: the basis is recomputed on
   every leave-one-generator-out subset of the centroids (each subset gives
   min(k, n_active - 2) directions) and ``s_i`` is the minimum (or mean, with
   ``stability_agg="mean"``) over subsets of max_j |v_i . v_j^sub|;
3. a weight per direction: continuous ``omega_i = max(1 - s_i, 0)`` or, with
   a threshold ``t``, ``omega_i = 1[s_i < t]``.

The penalty on the classifier weight vector ``w`` is
``sum_i omega_i (v_i . w)^2 / ||w||^2`` with ``V`` and the weights detached.

Ablations (all off by default): ``reverse`` penalizes the stable directions
instead (``s_i`` or ``1[s_i >= t]``); ``random_directions`` replaces ``V``
with random orthonormal directions and ``perpendicular`` with random
orthonormal directions perpendicular to the top-k basis ``V`` (fresh draws from the global
torch RNG at every recompute; stability is then scored for the replaced
directions); ``uniform`` sets every weight to 1 after the stability weights
have been computed. Random is applied before perpendicular.

Two details that affect results: the centroid of a generator is set to the
first batch mean seen and only then updated by EMA, and nothing is computed
while fewer than three generators have been observed (the penalty is then 0).
"""

import torch


class StaRRegularizer:
    def __init__(self, n_generators, feature_dim, k=5, momentum=0.99,
                 update_interval=10, threshold=None, stability_agg="min",
                 reverse=False, random_directions=False, perpendicular=False,
                 uniform=False, device="cpu"):
        if stability_agg not in ("min", "mean"):
            raise ValueError("stability_agg must be 'min' or 'mean'")
        if k < 1 or update_interval < 1:
            raise ValueError("k and update_interval must be at least 1")
        self.n_generators = n_generators
        self.feature_dim = feature_dim
        self.k = k
        self.momentum = momentum
        self.update_interval = update_interval
        self.threshold = threshold
        self.stability_agg = stability_agg
        self.reverse = reverse
        self.random_directions = random_directions
        self.perpendicular = perpendicular
        self.uniform = uniform
        self.device = device

        # Running centroids of the generated images (real images are never used).
        self.centroids = torch.zeros(n_generators, feature_dim, device=device)
        self.counts = torch.zeros(n_generators, device=device)
        self.initialized = torch.zeros(n_generators, dtype=torch.bool, device=device)

        # Set by recompute().
        self.directions = None      # (k, D)
        self.stabilities = None     # (k,) raw stability scores
        self.weights = None         # (k,) penalty weight per direction
        self.singular_values = None

    # ------------------------------------------------------------------ state
    def state_dict(self):
        """Directions and weights for a checkpoint (both may be None)."""
        return {
            "star_directions": None if self.directions is None else self.directions.detach().cpu(),
            "star_weights": None if self.weights is None else self.weights.detach().cpu(),
        }

    # ---------------------------------------------------------------- updates
    def update_centroids(self, features, gen_indices):
        """EMA update of the per-generator centroids from one batch.

        ``gen_indices`` is -1 for real images. Ids outside [0, n_generators)
        are ignored.
        """
        for g in range(self.n_generators):
            mask = gen_indices == g
            if mask.sum() == 0:
                continue
            batch_mean = features[mask].mean(dim=0)
            if not self.initialized[g]:
                self.centroids[g] = batch_mean
                self.initialized[g] = True
            else:
                self.centroids[g] = (self.momentum * self.centroids[g]
                                     + (1 - self.momentum) * batch_mean)
            self.counts[g] += mask.sum()

    @staticmethod
    def _basis(centroids, k):
        """Top-k right singular vectors of the centered centroids and their singular values."""
        k = min(k, centroids.shape[0] - 1)
        diffs = centroids - centroids.mean(dim=0)
        _, S, Vt = torch.linalg.svd(diffs, full_matrices=False)
        return Vt[:k], S[:k]

    def recompute(self):
        """Recompute the basis, the stability scores and the weights."""
        n_active = int(self.initialized.sum())
        if n_active < 3:
            self.directions = None
            self.weights = None
            return None

        centroids = self.centroids[torch.where(self.initialized)[0]]
        k = min(self.k, n_active - 1)
        V_full, S_full = self._basis(centroids, k)
        self.singular_values = S_full.detach().cpu().clone()

        if self.random_directions:
            rand_mat = torch.randn(k, self.feature_dim, device=self.device)
            Q, _ = torch.linalg.qr(rand_mat.T)
            V_full = Q.T[:k]
        if self.perpendicular:
            rand_mat = torch.randn(k, self.feature_dim, device=self.device)
            proj = V_full.T @ (V_full @ rand_mat.T)
            rand_perp = rand_mat - proj.T
            Q, _ = torch.linalg.qr(rand_perp.T)
            V_full = Q.T[:k]
        self.directions = V_full

        per_drop = []
        for drop_idx in range(n_active):
            keep = torch.cat([centroids[:drop_idx], centroids[drop_idx + 1:]])
            V_sub, _ = self._basis(keep, k)
            alignment = torch.abs(V_full @ V_sub.T)
            per_drop.append(alignment.max(dim=1).values)
        stacked = torch.stack(per_drop)
        if self.stability_agg == "mean":
            stabilities = stacked.mean(dim=0)
        else:
            stabilities = stacked.min(dim=0).values
        self.stabilities = stabilities.detach().cpu().clone()

        if self.reverse:
            if self.threshold is not None:
                weights = (stabilities >= self.threshold).float()
            else:
                weights = stabilities.clamp(min=0.0)
        else:
            if self.threshold is not None:
                weights = (stabilities < self.threshold).float()
            else:
                weights = (1.0 - stabilities).clamp(min=0.0)

        if self.uniform:
            weights = torch.ones(k, device=self.device)
        self.weights = weights
        return self.directions

    def penalty(self, fc_weight):
        """sum_i omega_i (v_i . w)^2 / ||w||^2, or 0 before the first recompute or for w = 0."""
        if self.directions is None or self.weights is None:
            return torch.tensor(0.0, device=self.device)
        if self.weights.sum() < 1e-8:
            return torch.tensor(0.0, device=self.device)
        norm_sq = (fc_weight ** 2).sum()
        if norm_sq == 0:
            return torch.tensor(0.0, device=self.device)
        V = self.directions.detach()
        weights = self.weights.detach()
        proj = V @ fc_weight
        return (weights * proj ** 2).sum() / norm_sq

    def epoch_summary(self):
        """What the training scripts write to history.json after each epoch."""
        if self.weights is None:
            return None
        return {
            "penalty_weights": self.weights.cpu().tolist(),
            "stabilities": None if self.stabilities is None else self.stabilities.tolist(),
            "singular_values": None if self.singular_values is None else self.singular_values.tolist(),
            "centroids_init_mask": self.initialized.cpu().tolist(),
            "centroids_counts": self.counts.cpu().tolist(),
        }
