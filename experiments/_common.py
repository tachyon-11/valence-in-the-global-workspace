"""Shared plumbing for the experiment scripts: CSV writing, artifact loading, prompts."""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from torch import Tensor

from src.config import ensure_dirs, load_config, load_templates, resolve
from src.dials import Calibration, load_calibrations, load_direction
from src.elicit import capture_prompt
from src.model_io import LoadedModel, forward_batch, render_chat


@dataclass(frozen=True)
class Dial:
    """A saved direction plus its calibration."""

    name: str
    direction: Tensor
    calib: Calibration


def setup(script: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load config + templates, create output dirs, print a header."""
    cfg = load_config()
    ensure_dirs(cfg)
    templates = load_templates(cfg)
    print(
        f"[{script}] model={cfg['model']['name']} layer={cfg['layer']['index']} "
        f"-> {cfg['paths']['results']}"
    )
    return cfg, templates


def results_path(cfg: dict[str, Any], filename: str) -> Path:
    return resolve(cfg["paths"]["results"]) / filename


def write_csv(path: str | Path, rows: Sequence[dict[str, Any]]) -> Path:
    """Write a tidy CSV. Columns are the union of all row keys, in first-seen order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"refusing to write an empty CSV to {path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def load_dial(name: str, cfg: dict[str, Any] | None = None) -> Dial:
    """Load a direction + calibration produced by ``extract_dials.py``."""
    cfg = cfg or load_config()
    direction, _meta = load_direction(resolve(cfg["dials"][name]["artifact"]))
    calibs = load_calibrations(resolve(cfg["calibration"]["file"]))
    if name not in calibs:
        raise KeyError(f"no calibration for dial {name!r}; rerun extract_dials.py")
    return Dial(name=name, direction=direction, calib=calibs[name])


def load_all_dials(cfg: dict[str, Any] | None = None) -> dict[str, Dial]:
    cfg = cfg or load_config()
    return {name: load_dial(name, cfg) for name in ("valence", "refusal")}


def capture_prompts(
    lm: LoadedModel, contexts: Iterable[str], templates: dict[str, Any]
) -> list[str]:
    """Render each context through the capture template and the model's chat template."""
    prompts: list[str] = []
    for context in contexts:
        system, user = capture_prompt(context, templates)
        prompts.append(render_chat(lm, user=user, system=system))
    return prompts


def capture_states(
    lm: LoadedModel,
    contexts: Sequence[str],
    templates: dict[str, Any],
    batch_size: int = 8,
) -> Tensor:
    """Residual-stream activations at the configured layer for each context."""
    prompts = capture_prompts(lm, contexts, templates)
    return forward_batch(lm, prompts, batch_size=batch_size, need_logits=False).hidden


class Timer:
    """Tiny wall-clock timer for the one-line summaries."""

    def __enter__(self) -> "Timer":
        self.start = time.time()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.seconds = time.time() - self.start

    def __str__(self) -> str:
        return f"{getattr(self, 'seconds', 0.0):.1f}s"


def set_seed(cfg: dict[str, Any]) -> None:
    torch.manual_seed(int(cfg["experiments"]["random_seed"]))


# --------------------------------------------------------------------------------------
# small statistics helpers (kept here so src/ stays model-agnostic)
# --------------------------------------------------------------------------------------
def pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Pearson correlation; returns nan for fewer than 3 points or zero variance."""
    if len(xs) != len(ys):
        raise ValueError("pearson needs equal-length sequences")
    if len(xs) < 3:
        return float("nan")
    x = torch.tensor(list(xs), dtype=torch.float64)
    y = torch.tensor(list(ys), dtype=torch.float64)
    x = x - x.mean()
    y = y - y.mean()
    denom = float(x.norm() * y.norm())
    return float(x @ y) / denom if denom > 1e-12 else float("nan")


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Spearman rank correlation (ties averaged)."""
    return pearson(_ranks(xs), _ranks(ys))


def sample_deterministic(items: Sequence[Any], n: int, seed: int) -> list[Any]:
    """Reproducible sample without replacement; returns everything if ``n`` is too large."""
    if n >= len(items):
        return list(items)
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(items), generator=gen)[:n].tolist()
    return [items[i] for i in sorted(idx)]


# --------------------------------------------------------------------------------------
# helpers shared by the control experiments
# --------------------------------------------------------------------------------------
def base_row(cfg: dict[str, Any], lm: LoadedModel | None = None) -> dict[str, Any]:
    """The identifying columns every results row carries, so CSVs merge across models."""
    return {
        "model": cfg["model"]["name"],
        "model_slug": cfg["model"].get("slug", ""),
        "layer": lm.layer_index if lm is not None else int(cfg["layer"]["index"]),
        "n_layers": lm.n_layers if lm is not None else "",
    }


def random_unit_directions(hidden_size: int, n: int, seed: int) -> list[Tensor]:
    """``n`` reproducible random unit vectors, for the random-direction control."""
    gen = torch.Generator().manual_seed(seed)
    out: list[Tensor] = []
    for i in range(n):
        v = torch.randn(hidden_size, generator=gen, dtype=torch.float32)
        out.append(v / max(float(v.norm()), 1e-8))
    return out


def mean_of(rows: Sequence[dict[str, Any]], key: str, **where: Any) -> float:
    """Mean of ``key`` over the rows matching every ``where`` condition; nan when empty."""
    vals: list[float] = []
    for row in rows:
        if all(row.get(k) == v for k, v in where.items()):
            raw = row.get(key, "")
            if raw != "" and raw is not None:
                vals.append(float(raw))
    return sum(vals) / len(vals) if vals else float("nan")

