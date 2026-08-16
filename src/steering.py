"""Steering: add ``coeff * direction`` to the residual stream at the configured layer.

Coefficients are expressed in **units of the projection's standard deviation on the build
set** (``Calibration.std``), so ``coeff=2.0`` means "shift this dial by two standard
deviations" regardless of dial, layer, or model scale.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
from torch import Tensor

from .config import load_config
from .dials import Calibration, project
from .model_io import SteeringHook


def alpha_for(coeff: float, calib: Calibration) -> float:
    """Raw vector magnitude that shifts the projection by ``coeff`` standard deviations."""
    return float(coeff) * float(calib.std)


def make_steering_hook(
    direction: Tensor,
    coeff: float,
    calib: Calibration,
    cfg: dict[str, Any] | None = None,
) -> SteeringHook | None:
    """Build the forward hook for one steering condition. ``coeff=0`` -> no hook."""
    if coeff == 0.0:
        return None
    cfg = cfg or load_config()
    unit = direction.float() / max(float(direction.float().norm()), 1e-8)
    return SteeringHook(
        direction=unit * alpha_for(coeff, calib),
        coeff=1.0,  # magnitude is already folded into the vector
        apply_to_prompt=bool(cfg["steering"].get("apply_to_prompt", True)),
    )


def sweep_coeffs(cfg: dict[str, Any] | None = None) -> list[float]:
    cfg = cfg or load_config()
    return [float(c) for c in cfg["steering"]["sweep_coeffs"]]


def default_coeff(cfg: dict[str, Any] | None = None) -> float:
    cfg = cfg or load_config()
    return float(cfg["steering"]["default_coeff"])


def apply_offline(
    activations: Tensor,
    direction: Tensor,
    coeff: float,
    calib: Calibration,
) -> Tensor:
    """Same shift as the hook, applied to already-captured activations (for tests/plots)."""
    unit = direction.float() / max(float(direction.float().norm()), 1e-8)
    return activations.float() + unit * alpha_for(coeff, calib)


def describe(coeffs: Sequence[float]) -> str:
    return ", ".join(f"{c:+.1f}sd" for c in coeffs)


if __name__ == "__main__":  # smoke test (CPU, synthetic tensors)
    torch.manual_seed(0)
    d = 16
    direction = torch.randn(d)
    direction = direction / direction.norm()
    acts = torch.randn(40, d) * 2.0
    calib = Calibration(low=-3.0, high=3.0, mean=0.0, std=2.5)
    cfg = {"steering": {"apply_to_prompt": True, "sweep_coeffs": [-1, 0, 1], "default_coeff": 2.0}}

    base = project(acts, direction)
    for coeff in (-3.0, -1.5, 0.0, 1.5, 3.0):
        shifted = project(apply_offline(acts, direction, coeff, calib), direction)
        delta = float((shifted - base).mean())
        assert abs(delta - coeff * calib.std) < 1e-3, f"coeff {coeff}: delta {delta}"

    assert make_steering_hook(direction, 0.0, calib, cfg) is None, "coeff 0 -> no hook"

    hook = make_steering_hook(direction, 2.0, calib, cfg)
    assert hook is not None
    hidden = torch.randn(2, 5, d)
    out = hook(None, None, (hidden,))[0]  # type: ignore[arg-type]
    delta = (out - hidden)[0, 0]
    assert torch.allclose(delta, direction * alpha_for(2.0, calib), atol=1e-5)
    assert torch.allclose(out - hidden, delta.expand(2, 5, d), atol=1e-5), "all positions steered"

    # prompt-only mode must steer just the final position
    cfg_last = {"steering": {"apply_to_prompt": False}}
    hook_last = make_steering_hook(direction, 2.0, calib, cfg_last)
    assert hook_last is not None
    out_last = hook_last(None, None, (hidden,))[0]  # type: ignore[arg-type]
    diff = out_last - hidden
    assert torch.allclose(diff[:, :-1], torch.zeros_like(diff[:, :-1]), atol=1e-6)
    assert torch.allclose(diff[:, -1], direction * alpha_for(2.0, calib), atol=1e-5)

    assert sweep_coeffs(cfg) == [-1.0, 0.0, 1.0] and default_coeff(cfg) == 2.0

    print(
        f"steering OK: coeff units = sd of build-set projection (std={calib.std}), "
        f"sweep {describe(sweep_coeffs(cfg))}, prompt-only mode touches only the last token"
    )
