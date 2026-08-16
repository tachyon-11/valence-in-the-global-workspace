"""The confidence dial: read straight off the next-token distribution.

No probe and no contrastive set needed -- confidence is already a property of the output
distribution. Two estimators, selected by ``config.yaml -> dials.confidence.method``:

* ``max_prob``    -- probability mass on the argmax token (1/V .. 1).
* ``neg_entropy`` -- ``1 - H(p)/log(V)``: 1 when the distribution is a point mass, 0 when
  it is uniform. More robust than max_prob for flat-but-peaked distributions.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from .config import load_config


def max_prob(logits: Tensor) -> Tensor:
    """Probability of the most likely next token. ``logits``: ``[..., vocab]``."""
    return torch.softmax(logits.float(), dim=-1).max(dim=-1).values


def normalised_neg_entropy(logits: Tensor, normalise: bool = True) -> Tensor:
    """``1 - H(p)/log(V)`` (or raw ``-H(p)`` when ``normalise`` is False)."""
    logp = torch.log_softmax(logits.float(), dim=-1)
    entropy = -(logp.exp() * logp).sum(dim=-1)
    if not normalise:
        return -entropy
    # clamp: floating-point error can push the ratio a hair outside [0, 1]
    return (1.0 - entropy / math.log(logits.shape[-1])).clamp(0.0, 1.0)


def confidence_from_logits(logits: Tensor, cfg: dict[str, Any] | None = None) -> Tensor:
    """Confidence in ``0..1`` for each row of ``[batch, vocab]`` next-token logits."""
    cfg = cfg or load_config()
    spec = cfg["dials"]["confidence"]
    method = str(spec.get("method", "max_prob"))
    if method == "max_prob":
        return max_prob(logits)
    if method == "neg_entropy":
        return normalised_neg_entropy(logits, bool(spec.get("entropy_norm", True)))
    raise ValueError(f"unknown confidence method: {method!r}")


if __name__ == "__main__":  # smoke test (CPU, synthetic logits)
    vocab = 512
    uniform = torch.zeros(1, vocab)
    peaked = torch.full((1, vocab), -20.0)
    peaked[0, 7] = 20.0
    middling = torch.zeros(1, vocab)
    middling[0, :4] = 5.0

    cfg_max = {"dials": {"confidence": {"method": "max_prob"}}}
    cfg_ent = {"dials": {"confidence": {"method": "neg_entropy", "entropy_norm": True}}}

    mp = confidence_from_logits(torch.cat([uniform, middling, peaked]), cfg_max)
    ne = confidence_from_logits(torch.cat([uniform, middling, peaked]), cfg_ent)

    assert torch.all(mp[:-1] < mp[1:]), f"max_prob should be monotone, got {mp.tolist()}"
    assert torch.all(ne[:-1] < ne[1:]), f"neg_entropy should be monotone, got {ne.tolist()}"
    assert abs(float(mp[0]) - 1.0 / vocab) < 1e-6, "uniform max_prob should be 1/V"
    assert abs(float(ne[0])) < 1e-5, "uniform normalised neg-entropy should be 0"
    assert float(ne[2]) > 0.99 and float(mp[2]) > 0.99, "point mass should read ~1"
    assert torch.all((ne >= 0) & (ne <= 1)) and torch.all((mp >= 0) & (mp <= 1))

    try:
        confidence_from_logits(uniform, {"dials": {"confidence": {"method": "nope"}}})
        raise AssertionError("unknown method should raise")
    except ValueError:
        pass

    print(
        f"confidence OK: max_prob(uniform,mid,peaked)="
        f"{[round(float(v), 4) for v in mp]} neg_entropy={[round(float(v), 4) for v in ne]}"
    )
