"""Directions ("dials"): difference-of-means extraction, projection, calibration, scoring.

Pure tensor maths -- no model, no GPU. Runs anywhere.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True)
class Calibration:
    """Maps a raw projection onto a direction into a 0..1 dashboard reading."""

    low: float  # raw score at `low_percentile` of the build set
    high: float  # raw score at `high_percentile`
    mean: float
    std: float  # steering coefficients are expressed in units of this

    def to_unit(self, score: float | Tensor) -> Any:
        span = max(self.high - self.low, 1e-8)
        if isinstance(score, Tensor):
            return ((score - self.low) / span).clamp(0.0, 1.0)
        return float(min(max((score - self.low) / span, 0.0), 1.0))

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, float]) -> "Calibration":
        return cls(**{k: float(v) for k, v in data.items()})


# --------------------------------------------------------------------------------------
# extraction
# --------------------------------------------------------------------------------------
def difference_of_means(pos: Tensor, neg: Tensor) -> Tensor:
    """Unit-norm direction pointing from the mean of ``neg`` to the mean of ``pos``.

    ``pos`` / ``neg`` are ``[n, hidden]`` activation matrices.
    """
    if pos.ndim != 2 or neg.ndim != 2:
        raise ValueError("expected [n, hidden] matrices")
    if pos.shape[1] != neg.shape[1]:
        raise ValueError("pos and neg have different hidden sizes")
    direction = pos.float().mean(0) - neg.float().mean(0)
    norm = direction.norm()
    if norm < 1e-8:
        raise ValueError("degenerate direction: pos and neg means coincide")
    return direction / norm


def project(activations: Tensor, direction: Tensor) -> Tensor:
    """Scalar readout: project ``[n, hidden]`` (or ``[hidden]``) onto a unit direction."""
    acts = activations.float()
    if acts.ndim == 1:
        acts = acts.unsqueeze(0)
    return acts @ direction.float()


def calibrate(
    scores: Tensor,
    low_percentile: float = 5.0,
    high_percentile: float = 95.0,
) -> Calibration:
    """Percentile-clipped calibration from the build-set projections."""
    flat = scores.float().flatten()
    qs = torch.tensor([low_percentile / 100.0, high_percentile / 100.0])
    low, high = torch.quantile(flat, qs).tolist()
    return Calibration(
        low=float(low),
        high=float(high),
        mean=float(flat.mean()),
        std=float(flat.std(unbiased=False)),
    )


# --------------------------------------------------------------------------------------
# quality metrics (numpy-free, so src/ stays dependency-light)
# --------------------------------------------------------------------------------------
def auroc(scores: Tensor, labels: Tensor) -> float:
    """Rank-based AUROC. ``labels`` is 1 for the positive class, 0 otherwise."""
    scores = scores.float().flatten()
    labels = labels.flatten()
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC needs both classes present")

    order = torch.argsort(scores)
    sorted_scores = scores[order]
    ranks = torch.empty_like(sorted_scores)
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[i : j + 1] = (i + j) / 2.0 + 1.0  # average rank for ties, 1-based
        i = j + 1
    rank_of = torch.empty_like(ranks)
    rank_of[order] = ranks
    sum_pos_ranks = float(rank_of[labels == 1].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def cohens_d(pos_scores: Tensor, neg_scores: Tensor) -> float:
    """Standardised mean difference between the two score distributions."""
    a, b = pos_scores.float(), neg_scores.float()
    n_a, n_b = a.numel(), b.numel()
    pooled_var = ((n_a - 1) * a.var(unbiased=True) + (n_b - 1) * b.var(unbiased=True)) / max(
        n_a + n_b - 2, 1
    )
    pooled = float(pooled_var.sqrt())
    return float(a.mean() - b.mean()) / max(pooled, 1e-8)


# --------------------------------------------------------------------------------------
# persistence
# --------------------------------------------------------------------------------------
def save_direction(path: str | Path, direction: Tensor, meta: dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"direction": direction.float().cpu(), "meta": meta}, path)


def load_direction(path: str | Path) -> tuple[Tensor, dict[str, Any]]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return blob["direction"], blob.get("meta", {})


def save_calibrations(path: str | Path, calibs: dict[str, Calibration]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {name: c.to_dict() for name, c in calibs.items()}
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_calibrations(path: str | Path) -> dict[str, Calibration]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {name: Calibration.from_dict(data) for name, data in payload.items()}


# --------------------------------------------------------------------------------------
if __name__ == "__main__":  # smoke test (CPU, synthetic tensors)
    torch.manual_seed(0)
    d = 32
    true_dir = torch.zeros(d)
    true_dir[3] = 1.0

    pos = torch.randn(60, d) * 0.5 + true_dir * 3.0
    neg = torch.randn(60, d) * 0.5 - true_dir * 3.0

    direction = difference_of_means(pos, neg)
    assert abs(float(direction.norm()) - 1.0) < 1e-5, "direction must be unit norm"
    assert float(direction @ true_dir) > 0.9, "recovered direction should align with truth"

    pos_scores, neg_scores = project(pos, direction), project(neg, direction)
    all_scores = torch.cat([pos_scores, neg_scores])
    labels = torch.cat([torch.ones(60), torch.zeros(60)])
    a = auroc(all_scores, labels)
    assert a > 0.99, f"separable data should give AUROC ~1, got {a}"
    assert abs(auroc(-all_scores, labels) - (1 - a)) < 1e-6, "AUROC must flip when negated"
    assert abs(auroc(torch.zeros(120), labels) - 0.5) < 1e-6, "ties should give 0.5"

    calib = calibrate(all_scores, 5.0, 95.0)
    assert calib.to_unit(calib.low) == 0.0 and calib.to_unit(calib.high) == 1.0
    assert calib.to_unit(calib.low - 100) == 0.0, "must clamp below"
    assert calib.to_unit(calib.high + 100) == 1.0, "must clamp above"

    # steering by `k` std along the direction must shift the projection by k*std
    shifted = project(pos + direction * (2.0 * calib.std), direction)
    assert abs(float((shifted - pos_scores).mean()) - 2.0 * calib.std) < 1e-3

    dcohen = cohens_d(pos_scores, neg_scores)
    assert dcohen > 3.0, f"expected a large effect size, got {dcohen}"

    print(
        f"dials OK: cos(recovered,true)={float(direction @ true_dir):.3f} "
        f"AUROC={a:.3f} d={dcohen:.2f} calib=[{calib.low:.2f},{calib.high:.2f}] "
        f"std={calib.std:.2f}"
    )
