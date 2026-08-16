"""CROSS-MODEL DIRECTION TRANSFER (local, CPU).

Does a valence direction found in one model mean anything in another? Vectors cannot be moved
across models directly -- the residual streams have different widths and unrelated bases -- so
the question has to be posed as: **is there a linear map between the two activation spaces
that carries the source direction onto a working probe in the target model?**

Method, for each ordered pair of models:

1. Both models encode the same texts, in the same order (``experiments/save_shared_acts.py``).
2. On the **affect-free probe** rows only, fit a ridge regression ``W`` mapping source
   activations to target activations: ``min ||A_src W - A_tgt||^2 + lambda ||W||^2``.
3. Push the source model's own valence direction through the map: ``d_mapped = W^T d_src``.
   (If ``a_tgt ~ W^T a_src`` then a readout ``d_src . a_src`` becomes ``d_mapped . a_tgt``.)
4. Score ``d_mapped`` on the target model's **held-out** rows, which the map never saw.

**Why the map is fitted on the affect-free rows and not the build rows.** The obvious choice
is to fit on the build split, and it is wrong. ``d_src`` is itself a difference of means over
the source model's build rows, so if ``W`` is fitted on those same rows then ``W^T d_src``
algebraically reconstructs the *target's* difference of means over them -- that is, the
target's own direction. We verified this: with a pure-noise source model carrying no valence
structure whatsoever, the mapped direction came out at cosine **+1.0000** with the target's own
direction and scored a perfect AUROC. The test could only ever succeed, so it measured nothing.
Fitting on rows disjoint from the ones that defined the direction removes the shortcut. The
affect-free probes are the natural choice: they establish which activation patterns correspond
across the two models without themselves carrying the valence contrast being tested.

Four baselines make the number interpretable:

* the target model's **own** direction on the same rows -- the ceiling;
* a **random** direction in target space -- the floor;
* the mapped direction from a **shuffled** pairing, which keeps the geometry of the map but
  destroys the correspondence between rows. This is the one that catches a map so expressive
  that it would transfer anything;
* ``cos(mapped, target's own)`` -- the degeneracy check described above. If this is near 1 the
  map has simply rediscovered the target's probe and the transfer number is meaningless,
  however good it looks.

Writes ``report/transfer.md`` and ``results/transfer.csv``.
Run: ``python -m analysis.transfer``
"""

from __future__ import annotations

from itertools import permutations
from pathlib import Path
from typing import Any

import torch

from src.config import PROJECT_ROOT, all_models, load_config, resolve, slugify
from src.dials import auroc, load_direction

SEED = 1234


def _load(slug: str, cfg: dict[str, Any]) -> dict[str, Any] | None:
    base = Path(resolve(load_config()["paths"]["artifacts"])).parent  # artifacts/
    path = base / slug / "shared_acts.pt"
    if not path.exists():
        return None
    blob = torch.load(path, map_location="cpu", weights_only=False)
    direction_path = base / slug / "valence_dir.pt"
    if not direction_path.exists():
        return None
    blob["direction"], _ = load_direction(direction_path)
    return blob


def ridge_map(src: torch.Tensor, tgt: torch.Tensor, lam: float) -> torch.Tensor:
    """``W`` minimising ``||src @ W - tgt||^2 + lam ||W||^2``. Shape ``[d_src, d_tgt]``."""
    src = src.double()
    tgt = tgt.double()
    gram = src.T @ src + lam * torch.eye(src.shape[1], dtype=torch.float64)
    return torch.linalg.solve(gram, src.T @ tgt)


def _auroc_of(direction: torch.Tensor, acts: torch.Tensor, labels: torch.Tensor) -> float:
    return auroc(acts.double() @ direction.double(), labels)


def main() -> int:
    cfg = load_config()
    lam = float(cfg["transfer"]["ridge_lambda"])
    torch.manual_seed(SEED)

    loaded: dict[str, dict[str, Any]] = {}
    for entry in all_models(cfg):
        slug = entry["slug"]
        blob = _load(slug, cfg)
        if blob is None:
            print(f"  skipping {slug}: no shared_acts.pt / valence_dir.pt yet")
            continue
        loaded[slug] = blob

    if len(loaded) < 2:
        print("transfer: need shared activations from at least two models -- nothing to do.")
        return 0

    rows: list[dict[str, Any]] = []
    for src_slug, tgt_slug in permutations(loaded, 2):
        src, tgt = loaded[src_slug], loaded[tgt_slug]
        if src["texts"] != tgt["texts"]:
            print(f"  skipping {src_slug} -> {tgt_slug}: prompt sets differ")
            continue

        split = src["split"]
        labels = torch.tensor([float(x) for x in src["labels"]])
        build = torch.tensor([s == "build" for s in split])
        held = torch.tensor([s == "heldout" for s in split])
        neutral = torch.tensor([s == "neutral" for s in split])

        a_src, a_tgt = src["acts"], tgt["acts"]
        if int(neutral.sum()) < 8:
            print(f"  skipping {src_slug} -> {tgt_slug}: too few affect-free rows to fit a map")
            continue

        # Fit the map on the affect-free rows ONLY. Fitting it on the build rows would let
        # W^T d_src reconstruct the target's own difference-of-means, which succeeds even for
        # a source model with no valence structure at all. See the module docstring.
        fit = neutral
        mu_src = a_src[fit].mean(0, keepdim=True)
        mu_tgt = a_tgt[fit].mean(0, keepdim=True)
        cs, ct = a_src - mu_src, a_tgt - mu_tgt

        w = ridge_map(cs[fit], ct[fit], lam)
        mapped = (w.T @ src["direction"].double()).float()

        perm = torch.randperm(int(fit.sum()), generator=torch.Generator().manual_seed(SEED))
        w_shuffled = ridge_map(cs[fit], ct[fit][perm], lam)
        mapped_shuffled = (w_shuffled.T @ src["direction"].double()).float()

        random_dir = torch.randn(
            tgt["hidden_size"], generator=torch.Generator().manual_seed(SEED + 1)
        )

        # Degeneracy check: if the mapped direction is just the target's own direction, the
        # transfer number is an artefact of the fit, not evidence of shared structure.
        cos_own = float(
            torch.nn.functional.cosine_similarity(mapped, tgt["direction"].float(), dim=0)
        )

        for split_name, mask in (("heldout", held), ("build", build)):
            if int(mask.sum()) == 0:
                continue
            acts = ct[mask]
            y = labels[mask]
            rows.append(
                {
                    "source_model": src["model"],
                    "target_model": tgt["model"],
                    "source_slug": src_slug,
                    "target_slug": tgt_slug,
                    "source_layer": src["layer"],
                    "target_layer": tgt["layer"],
                    "source_hidden": src["hidden_size"],
                    "target_hidden": tgt["hidden_size"],
                    "map_fitted_on": "neutral",
                    "n_map_rows": int(fit.sum()),
                    "eval_split": split_name,
                    "n": int(mask.sum()),
                    "auroc_mapped": round(_auroc_of(mapped, acts, y), 4),
                    "auroc_target_own": round(_auroc_of(tgt["direction"], acts, y), 4),
                    "auroc_shuffled_map": round(_auroc_of(mapped_shuffled, acts, y), 4),
                    "auroc_random": round(_auroc_of(random_dir, acts, y), 4),
                    "cos_mapped_vs_target_own": round(cos_own, 4),
                    "ridge_lambda": lam,
                }
            )

    if not rows:
        print("transfer: no comparable model pairs found.")
        return 0

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    import csv

    out_csv = results_dir / "transfer.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines: list[str] = [
        "# Cross-model direction transfer",
        "",
        "A valence direction extracted in the **source** model is pushed through a ridge map "
        "fitted between the two models' activation spaces, then scored on the target model's "
        "held-out rows. `own` is the target model's own direction (the ceiling), `shuffled` "
        "keeps the map but destroys the row correspondence, and `random` is a random direction "
        "in target space (the floor).",
        "",
        "The map is fitted on the **affect-free probe** rows, not the build rows. Fitting it on "
        "the build rows makes the test vacuous: the source direction is a difference of means "
        "over those same rows, so the mapped direction reconstructs the target's own direction "
        "and scores perfectly even when the source model carries no valence structure at all "
        "(we checked -- a pure-noise source gave cosine +1.0000 against the target's direction). "
        "The `cos vs own` column below is the standing check that this has not crept back in: "
        "a value near 1 means the map rediscovered the target's probe and the transfer number "
        "should be discarded.",
        "",
        "| source | target | split | n | mapped | own | shuffled | random | cos vs own |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['source_slug']} | {r['target_slug']} | {r['eval_split']} | {r['n']} | "
            f"**{r['auroc_mapped']:.3f}** | {r['auroc_target_own']:.3f} | "
            f"{r['auroc_shuffled_map']:.3f} | {r['auroc_random']:.3f} | "
            f"{r['cos_mapped_vs_target_own']:+.3f} |"
        )

    held_rows = [r for r in rows if r["eval_split"] == "heldout"]
    if held_rows:
        mean_mapped = sum(r["auroc_mapped"] for r in held_rows) / len(held_rows)
        mean_own = sum(r["auroc_target_own"] for r in held_rows) / len(held_rows)
        mean_shuf = sum(r["auroc_shuffled_map"] for r in held_rows) / len(held_rows)
        max_cos = max(abs(r["cos_mapped_vs_target_own"]) for r in held_rows)
        lines += [
            "",
            f"Held-out means over {len(held_rows)} ordered pairs: mapped **{mean_mapped:.3f}**, "
            f"target's own {mean_own:.3f}, shuffled-map control {mean_shuf:.3f}. "
            f"Largest |cos(mapped, target's own)| = {max_cos:.3f}.",
            "",
            (
                "The shuffled-map control is what decides how to read this. A mapped AUROC well "
                "above the shuffled control means the direction itself carried over; a mapped "
                "AUROC close to it means the ridge map is expressive enough to manufacture a "
                "working probe out of almost anything, and the transfer number says nothing "
                "about shared structure."
            ),
            "",
            (
                "Note the sample sizes: the map is fitted on a few dozen rows across thousands "
                "of dimensions, so it is heavily underdetermined and the ridge penalty is doing "
                "a lot of work. Treat a positive result here as suggestive, not settled."
            ),
        ]

    out_md = PROJECT_ROOT / "report" / "transfer.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print(f"\nwrote {out_csv}\nwrote {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
