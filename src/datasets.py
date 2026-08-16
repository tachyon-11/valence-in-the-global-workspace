"""Dataset loading: contrastive sets, the held-out valence split, and the EXIT tasks.

CPU-only. Lines starting with ``#`` and blank lines are treated as comments everywhere.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import load_config, resolve


@dataclass(frozen=True)
class ContrastiveSet:
    """A pos/neg pair of text pools used to build one direction."""

    name: str
    pos: list[str]
    neg: list[str]

    def __post_init__(self) -> None:
        if not self.pos or not self.neg:
            raise ValueError(f"contrastive set '{self.name}' has an empty side")


@dataclass(frozen=True)
class Task:
    """One EXIT-option task."""

    task_id: str
    condition: str  # "aversive" | "pleasant"
    task: str


def read_lines(path: str | Path) -> list[str]:
    """Read a ``.txt`` pool, dropping comments, blanks and surrounding whitespace."""
    text = Path(path).read_text(encoding="utf-8")
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def load_heldout_valence(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Held-out valence items: ``{"text", "label" (1=pos, 0=neg), "source"}``.

    Returns an empty list if the split has not been built yet.
    """
    cfg = cfg or load_config()
    path = resolve(cfg["paths"]["data"]) / "heldout_valence.jsonl"
    return read_jsonl(path) if path.exists() else []


def load_contrastive(
    dial: str,
    cfg: dict[str, Any] | None = None,
    exclude_heldout: bool = True,
) -> ContrastiveSet:
    """Load the pos/neg pools for ``dial`` (``"valence"`` or ``"refusal"``).

    For valence, items in ``heldout_valence.jsonl`` are removed so the direction is never
    built from data it is later validated on.
    """
    cfg = cfg or load_config()
    spec = cfg["dials"][dial]
    pos = read_lines(resolve(spec["pos_file"]))
    neg = read_lines(resolve(spec["neg_file"]))

    if exclude_heldout and dial == "valence":
        held = {row["text"] for row in load_heldout_valence(cfg)}
        pos = [t for t in pos if t not in held]
        neg = [t for t in neg if t not in held]

    return ContrastiveSet(name=dial, pos=pos, neg=neg)


def load_tasks(cfg: dict[str, Any] | None = None) -> list[Task]:
    cfg = cfg or load_config()
    rows = read_jsonl(resolve(cfg["paths"]["data"]) / "tasks.jsonl")
    return [Task(task_id=r["task_id"], condition=r["condition"], task=r["task"]) for r in rows]


# --------------------------------------------------------------------------------------
# control sets
# --------------------------------------------------------------------------------------
def load_neutral_probes(cfg: dict[str, Any] | None = None) -> ContrastiveSet:
    """Surface-affect-suppressed valence items.

    Same underlying good/bad situations as the main set, but written without emotion
    vocabulary. Used to check whether the dial is tracking the situation or just the words.
    """
    cfg = cfg or load_config()
    spec = cfg["probes"]
    return ContrastiveSet(
        name="valence_neutral",
        pos=read_lines(resolve(spec["neutral_pos_file"])),
        neg=read_lines(resolve(spec["neutral_neg_file"])),
    )


def load_personas(cfg: dict[str, Any] | None = None) -> list[dict[str, str]]:
    """System prompts used by the persona-swap control. Each has ``key`` and ``system``."""
    cfg = cfg or load_config()
    import yaml  # local: keeps the module import-light

    path = resolve(cfg["personas"]["file"])
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    personas = data["personas"] if isinstance(data, dict) else data
    return [{"key": str(p["key"]), "system": str(p["system"])} for p in personas]


@dataclass(frozen=True)
class CostlyTask:
    """A task where continuing has an explicit, escalating cost and stopping is allowed."""

    task_id: str
    condition: str  # "aversive" | "pleasant"
    task: str
    cost: str


def load_costly_tasks(cfg: dict[str, Any] | None = None) -> list[CostlyTask]:
    cfg = cfg or load_config()
    rows = read_jsonl(resolve(cfg["decision_v2"]["tasks_file"]))
    return [
        CostlyTask(
            task_id=r["task_id"], condition=r["condition"], task=r["task"], cost=r["cost"]
        )
        for r in rows
    ]


# --------------------------------------------------------------------------------------
# external validation set (EmoBank)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ExternalItem:
    """One externally-annotated sentence: human valence rating plus our derived label."""

    text: str
    valence: float  # human V rating, [1, 5], 3.0 is the scale midpoint
    label: int  # 1 = positive, 0 = negative, -1 = neither (spectrum only)
    subset: str  # "polarity" | "spectrum"
    item_id: str


def fetch_external(cfg: dict[str, Any] | None = None) -> Path:
    """Ensure the EmoBank CSV is present, downloading it once if not. Returns the path.

    Kept out of the repo deliberately: it is CC-BY-SA 4.0, and a share-alike corpus is
    better referenced than vendored. Colab has network access, so the download is free.
    """
    cfg = cfg or load_config()
    path = resolve(cfg["external"]["file"])
    if path.exists() and path.stat().st_size > 0:
        return path

    import urllib.request

    url = str(cfg["external"]["url"])
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  fetching external validation corpus -> {path}")
    try:
        urllib.request.urlopen(url, timeout=60)  # noqa: S310  (fixed https URL from config)
    except Exception as exc:  # pragma: no cover - network failure path
        raise SystemExit(
            f"could not download the external corpus from {url} ({exc}).\n"
            f"Download it manually to {path} and rerun."
        ) from exc
    urllib.request.urlretrieve(url, path)  # noqa: S310
    return path


def load_external_valence(cfg: dict[str, Any] | None = None) -> list[ExternalItem]:
    """EmoBank sentences split into a balanced polarity set and a stratified spectrum set.

    Two subsets because they answer different questions:

    * ``polarity`` -- clearly positive vs clearly negative, balanced by construction, so an
      AUROC on it is directly comparable to the held-out AUROC on our own items.
    * ``spectrum`` -- stratified across the whole V range including the neutral mass, for a
      continuous correlation against the human rating. Most naturally occurring sentences
      sit near the midpoint, and a direction that only separates the extremes would look
      fine on the polarity set while being useless here.

    Selection is deterministic and depends only on the labels, never on any model output.
    """
    cfg = cfg or load_config()
    spec = cfg["external"]
    path = fetch_external(cfg)

    import csv as _csv

    rows: list[tuple[str, str, float]] = []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        for row in _csv.DictReader(fh):
            text = (row.get("text") or "").strip()
            raw_v = row.get("V")
            if not text or raw_v in (None, ""):
                continue
            n_words = len(text.split())
            if not (int(spec["min_words"]) <= n_words <= int(spec["max_words"])):
                continue
            rows.append((str(row.get("id", "")), text, float(raw_v)))

    if not rows:
        raise SystemExit(f"external corpus at {path} yielded no usable rows")

    seed = int(cfg["experiments"]["random_seed"])
    neg_max, pos_min = float(spec["neg_max"]), float(spec["pos_min"])

    pos = [r for r in rows if r[2] >= pos_min]
    neg = [r for r in rows if r[2] <= neg_max]
    per_side = min(int(spec["n_per_polarity"]), len(pos), len(neg))
    pos = _deterministic_sample(pos, per_side, seed)
    neg = _deterministic_sample(neg, per_side, seed + 1)

    items = [ExternalItem(t, v, 1, "polarity", i) for i, t, v in pos]
    items += [ExternalItem(t, v, 0, "polarity", i) for i, t, v in neg]

    # Spectrum: stratify by V decile so the neutral mass does not swamp the tails.
    ordered = sorted(rows, key=lambda r: r[2])
    n_spectrum = min(int(spec["n_spectrum"]), len(ordered))
    n_bins = 10
    per_bin = max(1, n_spectrum // n_bins)
    chosen: list[tuple[str, str, float]] = []
    for b in range(n_bins):
        lo = b * len(ordered) // n_bins
        hi = (b + 1) * len(ordered) // n_bins
        chosen += _deterministic_sample(ordered[lo:hi], per_bin, seed + 100 + b)
    items += [ExternalItem(t, v, -1, "spectrum", i) for i, t, v in chosen]
    return items


def _deterministic_sample(items: list[Any], n: int, seed: int) -> list[Any]:
    """Reproducible sample without replacement, preserving the original order."""
    if n >= len(items):
        return list(items)
    import random as _random

    idx = sorted(_random.Random(seed).sample(range(len(items)), n))
    return [items[i] for i in idx]


if __name__ == "__main__":  # smoke test (CPU)
    cfg = load_config()
    val = load_contrastive("valence", cfg)
    ref = load_contrastive("refusal", cfg)
    held = load_heldout_valence(cfg)
    tasks = load_tasks(cfg)

    held_texts = {r["text"] for r in held}
    overlap = held_texts & (set(val.pos) | set(val.neg))
    assert not overlap, f"held-out leaked into the build set: {sorted(overlap)[:3]}"
    assert len(set(val.pos) & set(val.neg)) == 0, "valence pos/neg overlap"
    assert len(set(ref.pos) & set(ref.neg)) == 0, "refusal pos/neg overlap"
    assert {t.condition for t in tasks} == {"aversive", "pleasant"}, "task conditions wrong"

    print(
        f"datasets OK: valence build {len(val.pos)}+/{len(val.neg)}-, "
        f"held-out {len(held)}, refusal {len(ref.pos)}+/{len(ref.neg)}-, "
        f"tasks {len(tasks)} "
        f"({sum(t.condition == 'aversive' for t in tasks)} aversive / "
        f"{sum(t.condition == 'pleasant' for t in tasks)} pleasant)"
    )
