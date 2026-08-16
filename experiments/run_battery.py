"""Run the whole experiment battery for ONE model, loading the weights only once.

Running the battery as fourteen separate ``python -m experiments.X`` invocations reloads the
weights fourteen times. Across four models that is ~56 loads of dead GPU time. Every
experiment obtains its model through the module-level name ``load_model``, so this driver can
bind that name to an already-loaded model and call each ``main()`` in-process -- the same
trick ``tests/e2e_cpu.py`` uses, which is how we know it works.

One process per model (not one process for all four): a fresh process is the only reliable
way to hand the whole of a T4 back to the next model.

Usage (from the repo root):

    VW_MODEL=qwen2.5-3b-instruct python -m experiments.run_battery
    VW_MODEL=phi-3-mini-4k-instruct python -m experiments.run_battery --skip dose_response
    python -m experiments.run_battery --only conflict_test,control_random

The final block it prints is a complete, self-contained record of the run: it is designed to
be copied out of Colab and pasted back verbatim.
"""

from __future__ import annotations

import argparse
import importlib
import sys
import time
import traceback
from typing import Any

from experiments._common import write_csv
from src.config import load_config, model_slug, resolve

# Order matters: sweep_layers picks the layer, extract_dials builds the directions every
# later script loads, and validate_dials confirms them before anything is spent on the
# battery proper. test_decision (v1) is deliberately absent -- it is superseded by v2.
BATTERY: list[str] = [
    "sweep_layers",
    "extract_dials",
    "validate_dials",
    "external_validation",
    "test_reportability",
    "test_modulation",
    "conflict_test",
    "control_random",
    "control_surface",
    "control_persona",
    "test_channels",
    "test_decision_v2",
    "dose_response",
    "save_shared_acts",
]


def _refresh_layer(lm: Any) -> int:
    """Re-read the config and point the shared model at the currently selected layer.

    ``sweep_layers`` writes ``artifacts/<slug>/selected_layer.json`` *after* the model was
    loaded. Capture and steering both read ``lm.layer_index`` (not the config), so without
    this the rest of the battery would silently run at the fallback layer.
    """
    cfg = load_config()
    layer = int(cfg["layer"]["index"])
    if layer >= lm.n_layers:
        raise ValueError(f"selected layer {layer} out of range for a {lm.n_layers}-layer model")
    lm.layer_index = layer
    lm.cfg = cfg
    return layer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default="", help="comma-separated subset to run")
    parser.add_argument("--skip", default="", help="comma-separated subset to skip")
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="abort at the first failure (default: keep going, so one bad script "
        "does not cost the whole GPU session)",
    )
    args = parser.parse_args(argv)

    only = {s.strip() for s in args.only.split(",") if s.strip()}
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    plan = [n for n in BATTERY if (not only or n in only) and n not in skip]

    cfg = load_config()
    slug = model_slug(cfg)
    print("=" * 78)
    print(f"BATTERY  model={cfg['model']['name']}  slug={slug}")
    print(f"         {len(plan)} experiments: {', '.join(plan)}")
    print("=" * 78, flush=True)

    from src.model_io import load_model

    t0 = time.time()
    lm = load_model(cfg)
    load_seconds = time.time() - t0
    print(
        f"loaded {cfg['model']['name']} on {lm.device} "
        f"({lm.n_layers} layers, d={lm.hidden_size}) in {load_seconds:.1f}s",
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    for name in plan:
        module = importlib.import_module(f"experiments.{name}")
        # Bind the shared model onto the module, replacing the name it imported.
        module.load_model = lambda _cfg=None, _lm=lm: _lm  # type: ignore[attr-defined]

        layer = _refresh_layer(lm)
        print(f"\n{'=' * 78}\n{name}  (layer {layer})\n{'=' * 78}", flush=True)

        start = time.time()
        try:
            code = module.main()
            status = "ok" if code == 0 else f"exit {code}"
        except Exception as exc:  # noqa: BLE001 - a failure must not kill the whole session
            traceback.print_exc()
            status = f"{type(exc).__name__}: {exc}"
        elapsed = time.time() - start

        rows.append(
            {
                "model": cfg["model"]["name"],
                "slug": slug,
                "experiment": name,
                "layer": layer,
                "status": status,
                "seconds": round(elapsed, 1),
            }
        )
        print(f"-- {name}: {status} in {elapsed:.1f}s", flush=True)
        if status != "ok" and args.stop_on_error:
            break

    write_csv(resolve(cfg["paths"]["results"]) / "battery_status.csv", rows)

    failures = [r for r in rows if r["status"] != "ok"]
    total = sum(float(r["seconds"]) for r in rows) + load_seconds
    print(f"\n{'=' * 78}")
    print(f"BATTERY SUMMARY  {cfg['model']['name']}  (slug {slug})")
    print(f"{'experiment':<22}{'layer':>6}{'secs':>9}  status")
    for row in rows:
        print(f"{row['experiment']:<22}{row['layer']:>6}{row['seconds']:>9}  {row['status']}")
    print(
        f"\n{len(rows) - len(failures)}/{len(rows)} ok, {len(failures)} failed, "
        f"{total / 60:.1f} min total (model load {load_seconds:.1f}s)"
    )
    for row in failures:
        print(f"  FAIL {row['experiment']}: {row['status']}")
    print("=" * 78, flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
