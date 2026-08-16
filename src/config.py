"""Configuration loading. Every tunable in the project comes from here.

CPU-only; imported by every other module.

The project runs the same battery over several models. Which model is active is decided by
``config.yaml``'s ``model.name`` and can be overridden per-process with the ``VW_MODEL``
environment variable, so one notebook can drive every model without editing files. Results
and artifacts are written under a per-model subdirectory so runs never overwrite each other.
"""

from __future__ import annotations

import copy
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

# Environment overrides, so Colab can switch models without rewriting config.yaml.
ENV_MODEL = "VW_MODEL"
ENV_LAYER = "VW_LAYER"


@lru_cache(maxsize=8)
def _read_yaml(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path} did not parse to a mapping")
    return data


def slugify(model_name: str) -> str:
    """``Qwen/Qwen2.5-3B-Instruct`` -> ``qwen2.5-3b-instruct``. Used for output paths."""
    tail = str(model_name).split("/")[-1].lower()
    return re.sub(r"[^a-z0-9._-]+", "-", tail).strip("-")


def model_entry(cfg: dict[str, Any], name: str | None = None) -> dict[str, Any]:
    """The ``models:`` list entry for ``name`` (defaults to the active model)."""
    name = name or cfg["model"]["name"]
    for entry in cfg.get("models", []) or []:
        if entry.get("name") == name or entry.get("slug") == name:
            return entry
    return {"name": name, "slug": slugify(name)}


def model_slug(cfg: dict[str, Any] | None = None) -> str:
    cfg = cfg or load_config()
    return str(model_entry(cfg).get("slug") or slugify(cfg["model"]["name"]))


def _selected_layer_file(cfg: dict[str, Any]) -> Path:
    """Where ``sweep_layers`` records the layer it picked for the active model."""
    return resolve(cfg["paths"]["artifacts"]) / "selected_layer.json"


def _resolve_model_name(raw: dict[str, Any]) -> str:
    """Apply the ``VW_MODEL`` override, accepting either a full name or a slug."""
    requested = os.environ.get(ENV_MODEL, "").strip()
    if not requested:
        return str(raw["model"]["name"])
    for entry in raw.get("models", []) or []:
        if requested in (entry.get("name"), entry.get("slug")):
            return str(entry["name"])
    return requested  # an arbitrary HF id is allowed


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load ``config.yaml`` with model/layer overrides and per-model output paths applied.

    Precedence for the capture layer: ``VW_LAYER`` env > the layer ``sweep_layers`` recorded
    for this model > ``models[].layer`` in the YAML > the global ``layer.index`` default.
    """
    raw = _read_yaml(str(Path(path) if path else CONFIG_PATH))
    cfg = copy.deepcopy(raw)

    name = _resolve_model_name(raw)
    cfg["model"]["name"] = name
    entry = model_entry(cfg, name)
    slug = str(entry.get("slug") or slugify(name))
    cfg["model"]["slug"] = slug

    # Per-model output directories keep multi-model runs from clobbering each other.
    for key in ("artifacts", "results"):
        cfg["paths"][key] = str(Path(raw["paths"][key]) / slug)
    for dial in cfg["dials"].values():
        if isinstance(dial, dict) and "artifact" in dial:
            p = Path(dial["artifact"])
            dial["artifact"] = str(p.parent / slug / p.name)
    calib = Path(cfg["calibration"]["file"])
    cfg["calibration"]["file"] = str(calib.parent / slug / calib.name)

    layer = entry.get("layer", raw["layer"]["index"])
    recorded = _selected_layer_file(cfg)
    if recorded.exists():
        try:
            layer = int(json.loads(recorded.read_text(encoding="utf-8"))["layer"])
        except (ValueError, KeyError, TypeError):
            pass
    env_layer = os.environ.get(ENV_LAYER, "").strip()
    if env_layer:
        layer = int(env_layer)
    cfg["layer"]["index"] = int(layer)
    return cfg


def record_selected_layer(cfg: dict[str, Any], layer: int, extra: dict[str, Any] | None = None) -> Path:
    """Persist the swept layer for this model so later scripts pick it up automatically."""
    path = _selected_layer_file(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": cfg["model"]["name"], "layer": int(layer), **(extra or {})}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def all_models(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Every model in the ``models:`` list, in declared order."""
    cfg = cfg or load_config()
    entries = cfg.get("models", []) or []
    return [dict(e, slug=e.get("slug") or slugify(e["name"])) for e in entries]


def load_templates(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load the prompt templates named by ``paths.templates``."""
    cfg = cfg or load_config()
    return _read_yaml(str(resolve(cfg["paths"]["templates"])))


def resolve(relative: str | Path) -> Path:
    """Resolve a config path against the project root."""
    p = Path(relative)
    return p if p.is_absolute() else PROJECT_ROOT / p


def ensure_dirs(cfg: dict[str, Any] | None = None) -> None:
    """Create the artifacts / results / figures directories if they are missing."""
    cfg = cfg or load_config()
    for key in ("artifacts", "results", "figures"):
        resolve(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":  # smoke test (CPU)
    cfg = load_config()
    tpl = load_templates(cfg)
    assert cfg["model"]["name"], "model.name missing"
    assert isinstance(cfg["layer"]["index"], int), "layer.index must be an int"
    assert "self_report" in tpl and "exit_task" in tpl, "templates missing keys"

    slug = model_slug(cfg)
    assert cfg["paths"]["results"].endswith(slug), "results dir must be model-scoped"
    assert slug in cfg["dials"]["valence"]["artifact"], "dial artifacts must be model-scoped"
    assert slugify("Qwen/Qwen2.5-3B-Instruct") == "qwen2.5-3b-instruct"

    models = all_models(cfg)
    assert len(models) >= 3, f"expected at least 3 models in config, got {len(models)}"
    assert len({m["slug"] for m in models}) == len(models), "model slugs must be unique"

    # The VW_MODEL override must swap the model *and* every derived path.
    other = next(m for m in models if m["name"] != cfg["model"]["name"])
    os.environ[ENV_MODEL] = other["slug"]
    try:
        swapped = load_config()
        assert swapped["model"]["name"] == other["name"], "VW_MODEL did not take effect"
        assert swapped["paths"]["results"].endswith(other["slug"])
        assert swapped["paths"]["results"] != cfg["paths"]["results"]
    finally:
        del os.environ[ENV_MODEL]

    print(
        f"config OK: model={cfg['model']['name']} slug={slug} layer={cfg['layer']['index']} "
        f"models={[m['slug'] for m in models]} results={cfg['paths']['results']}"
    )
