"""Unit tests of StaRRegularizer on hand-built centroids (CPU, no data, no weights).

Run with pytest or ``python tests/test_regularizer.py``.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from star.regularizer import StaRRegularizer  # noqa: E402


def _feed(reg, n_gen, D, n_batches=20, batch=32, seed=0, ids=None):
    """Feed random batches whose generator means are separated along the first axes."""
    g = torch.Generator().manual_seed(seed)
    ids = list(range(n_gen)) if ids is None else ids
    for _ in range(n_batches):
        gen_idx = torch.tensor([ids[int(i)] for i in torch.randint(0, len(ids), (batch,), generator=g)])
        gen_idx[torch.rand(batch, generator=g) < 0.3] = -1   # real images
        feats = torch.randn(batch, D, generator=g)
        feats = feats + 3.0 * torch.nn.functional.one_hot(gen_idx.clamp(min=0), D).float() * (gen_idx >= 0)[:, None]
        reg.update_centroids(feats, gen_idx)
    return reg


def test_penalty_formula():
    """sum_i w_i (v_i . w)^2 / ||w||^2 with detached V and weights."""
    reg = StaRRegularizer(3, 8, k=2, device="cpu")
    V = torch.linalg.qr(torch.randn(8, 2))[0].T
    reg.directions = V
    reg.weights = torch.tensor([0.25, 1.0])
    w = torch.randn(8, requires_grad=True)
    pen = reg.penalty(w)
    expected = (0.25 * (V[0] @ w) ** 2 + (V[1] @ w) ** 2) / (w ** 2).sum()
    assert abs(pen.item() - expected.item()) < 1e-6
    pen.backward()
    assert w.grad is not None


def test_k_is_capped_at_active_generators_minus_one():
    for n_gen, k, expected in [(5, 5, 4), (7, 5, 5), (5, 1, 1), (7, 10, 6)]:
        reg = _feed(StaRRegularizer(n_gen, 16, k=k, device="cpu"), n_gen, 16)
        reg.recompute()
        assert reg.directions.shape == (expected, 16)
        assert reg.stabilities.shape == (expected,) and reg.weights.shape == (expected,)


def test_directions_are_orthonormal_and_stabilities_in_unit_interval():
    reg = _feed(StaRRegularizer(6, 32, k=5, device="cpu"), 6, 32)
    reg.recompute()
    gram = reg.directions @ reg.directions.T
    assert torch.allclose(gram, torch.eye(5), atol=1e-5)
    assert (reg.stabilities >= 0).all() and (reg.stabilities <= 1 + 1e-6).all()


def test_thresholded_and_continuous_weights():
    base = _feed(StaRRegularizer(6, 32, k=5, device="cpu"), 6, 32)
    base.recompute()
    s = base.stabilities
    cont = StaRRegularizer(6, 32, k=5, device="cpu")
    thr = StaRRegularizer(6, 32, k=5, threshold=0.9, device="cpu")
    for reg in (cont, thr):
        reg.centroids, reg.initialized, reg.counts = base.centroids.clone(), base.initialized.clone(), base.counts.clone()
        reg.recompute()
    assert torch.allclose(cont.weights, (1 - s).clamp(min=0))
    assert torch.equal(thr.weights, (s < 0.9).float())


def test_ablation_weights():
    base = _feed(StaRRegularizer(6, 32, k=5, device="cpu"), 6, 32)
    base.recompute()
    s = base.stabilities

    def clone(**kw):
        reg = StaRRegularizer(6, 32, k=5, device="cpu", **kw)
        reg.centroids, reg.initialized, reg.counts = base.centroids.clone(), base.initialized.clone(), base.counts.clone()
        reg.recompute()
        return reg

    assert torch.equal(clone(threshold=0.9, reverse=True).weights, (s >= 0.9).float())
    assert torch.allclose(clone(reverse=True).weights, s.clamp(min=0))
    assert torch.equal(clone(threshold=0.9, uniform=True).weights, torch.ones(5))
    rnd = clone(threshold=0.9, random_directions=True)
    assert torch.allclose(rnd.directions @ rnd.directions.T, torch.eye(5), atol=1e-5)
    assert not torch.allclose(rnd.directions, base.directions)
    perp = clone(threshold=0.9, perpendicular=True)
    assert torch.allclose(perp.directions @ base.directions.T, torch.zeros(5, 5), atol=1e-5)


def test_mean_aggregation_is_at_least_the_minimum():
    mn = _feed(StaRRegularizer(6, 32, k=5, device="cpu"), 6, 32)
    mn.recompute()
    mean = StaRRegularizer(6, 32, k=5, stability_agg="mean", device="cpu")
    mean.centroids, mean.initialized, mean.counts = mn.centroids.clone(), mn.initialized.clone(), mn.counts.clone()
    mean.recompute()
    assert (mean.stabilities >= mn.stabilities - 1e-6).all()


def test_fewer_than_three_generators_gives_zero_penalty():
    reg = StaRRegularizer(5, 16, k=5, threshold=0.9, device="cpu")
    reg.update_centroids(torch.randn(8, 16), torch.tensor([0, 0, 1, 1, -1, -1, 0, 1]))
    reg.recompute()
    assert reg.directions is None
    assert reg.penalty(torch.randn(16)).item() == 0.0


def test_ids_outside_the_slot_range_are_ignored():
    reg = StaRRegularizer(7, 16, k=5, device="cpu")
    reg.update_centroids(torch.randn(8, 16), torch.tensor([0, 1, 2, 9, 10, 13, -1, 3]))
    assert reg.initialized.tolist() == [True, True, True, True, False, False, False]


def test_effective_k_with_four_active_groups():
    """Family labels with four groups give three directions although k=5."""
    reg = _feed(StaRRegularizer(7, 32, k=5, threshold=0.9, device="cpu"), 7, 32, ids=[0, 1, 2, 3])
    reg.recompute()
    assert reg.directions.shape[0] == 3


def test_first_batch_sets_the_centroid_then_ema():
    reg = StaRRegularizer(2, 4, k=1, momentum=0.5, device="cpu")
    f1 = torch.ones(2, 4)
    reg.update_centroids(f1, torch.tensor([0, 0]))
    assert torch.equal(reg.centroids[0], torch.ones(4))
    reg.update_centroids(3 * f1, torch.tensor([0, 0]))
    assert torch.equal(reg.centroids[0], 2 * torch.ones(4))


def test_zero_classifier_weight_gives_zero_penalty():
    reg = _feed(StaRRegularizer(5, 16, k=5, device="cpu"), 5, 16)
    reg.recompute()
    assert reg.penalty(torch.zeros(16)).item() == 0.0


def test_invalid_k_or_interval_is_rejected():
    for kw in ({"k": 0}, {"update_interval": 0}):
        try:
            StaRRegularizer(5, 16, device="cpu", **kw)
        except ValueError:
            continue
        raise AssertionError(f"accepted {kw}")


def test_checkpoint_state():
    reg = _feed(StaRRegularizer(5, 16, k=5, threshold=0.9, device="cpu"), 5, 16)
    reg.recompute()
    sd = reg.state_dict()
    assert sd["star_directions"].shape == (4, 16) and sd["star_weights"].shape == (4,)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {e!r}")
    print(f"{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
