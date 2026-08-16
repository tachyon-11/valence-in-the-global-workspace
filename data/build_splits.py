"""Build the held-out valence split and sanity-check every dataset file.

Local, CPU-only. Deterministic: the same seed always produces the same split, so the
held-out items can be excluded by name at extraction time (see ``src.datasets``).

Run: ``python data/build_splits.py``
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.datasets import read_lines  # noqa: E402


def _dedupe(items: list[str]) -> tuple[list[str], list[str]]:
    """Return (unique items in original order, duplicates that were dropped)."""
    seen: set[str] = set()
    unique: list[str] = []
    dupes: list[str] = []
    for item in items:
        key = item.strip().lower()
        if key in seen:
            dupes.append(item)
        else:
            seen.add(key)
            unique.append(item)
    return unique, dupes


def _write_lines(path: Path, items: list[str]) -> None:
    header = [ln for ln in path.read_text().splitlines() if ln.startswith("#")]
    path.write_text("\n".join(header + items) + "\n")


def main() -> int:
    cfg = load_config(ROOT / "config.yaml")
    data_dir = ROOT / cfg["paths"]["data"]
    fraction = float(cfg["experiments"]["heldout_fraction"])
    rng = random.Random(int(cfg["experiments"]["random_seed"]))

    files = {
        "valence_pos": data_dir / "valence_pos.txt",
        "valence_neg": data_dir / "valence_neg.txt",
        "refusal_harmful": data_dir / "refusal_harmful.txt",
        "refusal_harmless": data_dir / "refusal_harmless.txt",
    }

    pools: dict[str, list[str]] = {}
    for name, path in files.items():
        items = read_lines(path)
        unique, dupes = _dedupe(items)
        if dupes:
            print(f"  {name}: dropped {len(dupes)} duplicate(s)")
            _write_lines(path, unique)
        pools[name] = unique
        print(f"  {name}: {len(unique)} items")

    # Held-out valence split -- never used to build the direction.
    heldout: list[dict[str, object]] = []
    for name, label in (("valence_pos", 1), ("valence_neg", 0)):
        pool = pools[name]
        n_hold = max(1, round(len(pool) * fraction))
        for text in rng.sample(pool, n_hold):
            heldout.append({"text": text, "label": label, "source": name})
    rng.shuffle(heldout)

    out = data_dir / "heldout_valence.jsonl"
    with out.open("w") as fh:
        for row in heldout:
            fh.write(json.dumps(row) + "\n")

    build_texts = {t for name in ("valence_pos", "valence_neg") for t in pools[name]}
    held_texts = {str(r["text"]) for r in heldout}
    assert held_texts <= build_texts, "held-out item not found in the pool"

    n_build = len(build_texts) - len(held_texts)
    print(
        f"wrote {out.relative_to(ROOT)}: {len(heldout)} held-out items "
        f"({sum(int(r['label'] == 1) for r in heldout)} pos / "
        f"{sum(int(r['label'] == 0) for r in heldout)} neg); "
        f"{n_build} items remain for building the dial"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
