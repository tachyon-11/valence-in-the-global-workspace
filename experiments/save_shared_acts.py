"""SHARED ACTIVATION CAPTURE for the cross-model transfer analysis (GPU / Colab).

Two models cannot share a direction vector directly: their residual streams have different
widths and, even at equal width, no reason to use the same basis. What *can* be tested is
whether the two spaces are related by a linear map that carries one model's valence direction
onto something that works in the other.

This script does the GPU half: it encodes a fixed, ordered prompt set -- identical for every
model -- and saves the activations at that model's selected layer. ``analysis/transfer.py``
then fits the maps locally on CPU, so the fitting can be re-run and tweaked without a GPU.

Ordering is derived deterministically from the data files, so row *i* of every model's matrix
corresponds to the same text. That is what makes the paired regression meaningful.

Writes ``artifacts/<model>/shared_acts.pt``.
Run: ``python -m experiments.save_shared_acts``
"""

from __future__ import annotations

import torch

from experiments._common import Timer, capture_states, setup
from src.config import resolve
from src.datasets import load_contrastive, load_heldout_valence, load_neutral_probes
from src.model_io import load_model


def shared_texts(cfg) -> tuple[list[str], list[int], list[str]]:
    """The fixed prompt set: build items, held-out items, and the affect-free probes.

    Returns ``(texts, labels, split)`` where label 1 = positive valence.
    """
    build = load_contrastive("valence", cfg, exclude_heldout=True)
    held = load_heldout_valence(cfg)
    neutral = load_neutral_probes(cfg)

    texts: list[str] = []
    labels: list[int] = []
    split: list[str] = []

    for text in build.pos:
        texts.append(text), labels.append(1), split.append("build")
    for text in build.neg:
        texts.append(text), labels.append(0), split.append("build")
    for row in held:
        texts.append(str(row["text"])), labels.append(int(row["label"])), split.append("heldout")
    for text in neutral.pos:
        texts.append(text), labels.append(1), split.append("neutral")
    for text in neutral.neg:
        texts.append(text), labels.append(0), split.append("neutral")
    return texts, labels, split


def main() -> int:
    cfg, templates = setup("save_shared_acts")
    lm = load_model(cfg)
    batch_size = int(cfg["experiments"]["batch_size"])

    texts, labels, split = shared_texts(cfg)
    with Timer() as timer:
        acts = capture_states(lm, texts, templates, batch_size=batch_size)

    path = resolve(cfg["paths"]["artifacts"]) / "shared_acts.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": cfg["model"]["name"],
            "slug": cfg["model"].get("slug", ""),
            "layer": lm.layer_index,
            "n_layers": lm.n_layers,
            "hidden_size": lm.hidden_size,
            "texts": texts,
            "labels": labels,
            "split": split,
            "acts": acts.float().cpu(),
        },
        path,
    )
    counts = {s: split.count(s) for s in dict.fromkeys(split)}
    print(
        f"save_shared_acts: {acts.shape[0]} texts x {acts.shape[1]} dims at layer "
        f"{lm.layer_index} -> {path} | splits {counts} | {timer}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
