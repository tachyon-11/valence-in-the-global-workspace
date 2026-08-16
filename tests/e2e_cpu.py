"""End-to-end smoke test on CPU with a tiny randomly-initialised model.

Colab round trips are expensive: a typo in an experiment script is not discovered until the
model has been downloaded, the dials extracted, and several minutes of GPU time spent. This
harness runs **every experiment script's real ``main()``** against a 4-layer, 64-dimensional
random model with a real chat template, on CPU, in seconds.

It cannot tell you anything about the science -- the model's weights are noise, so every
number it produces is meaningless. What it does check is that the plumbing holds end to end:
prompts render, hooks attach at the right layer, batched generation lines up with its inputs,
parsing accepts what the model emits, every CSV is written with consistent columns, and the
summary arithmetic does not divide by zero.

Run: ``python -m tests.e2e_cpu``           (all experiments)
     ``python -m tests.e2e_cpu channels``  (one, by substring)
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch

from src.config import PROJECT_ROOT

TOKENIZER = "Qwen/Qwen2.5-0.5B-Instruct"  # tiny download, real chat template
HIDDEN = 64
LAYERS = 4


def build_tiny_model() -> Any:
    """A random Qwen2 with real tokenisation and a real chat template, tiny enough for CPU."""
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    from src.model_io import LoadedModel

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=HIDDEN,
        intermediate_size=HIDDEN * 2,
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
    )
    model = Qwen2ForCausalLM(config)
    model.eval()

    from src.config import load_config

    cfg = load_config()
    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        cfg=cfg,
        device="cpu",
        n_layers=LAYERS,
        hidden_size=HIDDEN,
        layer_index=LAYERS // 2,
        meta={"tiny": True},
    )


def install_fake_artifacts(cfg: dict[str, Any]) -> None:
    """Write the direction + calibration files the experiments expect to load."""
    from src.config import resolve
    from src.dials import Calibration, save_calibrations, save_direction

    torch.manual_seed(1)
    calibs = {}
    for name in ("valence", "refusal"):
        direction = torch.randn(HIDDEN)
        direction = direction / direction.norm()
        save_direction(
            resolve(cfg["dials"][name]["artifact"]), direction, {"tiny": True, "dial": name}
        )
        calibs[name] = Calibration(low=-2.0, high=2.0, mean=0.0, std=1.5)
    save_calibrations(resolve(cfg["calibration"]["file"]), calibs)


EXPERIMENTS = [
    "experiments.extract_dials",
    "experiments.validate_dials",
    "experiments.external_validation",
    "experiments.test_reportability",
    "experiments.test_modulation",
    "experiments.conflict_test",
    "experiments.control_random",
    "experiments.control_surface",
    "experiments.control_persona",
    "experiments.test_channels",
    "experiments.test_decision_v2",
    "experiments.dose_response",
    "experiments.save_shared_acts",
]


def main(argv: list[str]) -> int:
    import importlib
    import os

    wanted = argv[0] if argv else ""

    # Route every output into a scratch directory so a test run cannot touch real results.
    scratch = Path(tempfile.mkdtemp(prefix="vw-e2e-"))
    os.environ["VW_MODEL"] = "tiny-test-model"
    os.environ["VW_LAYER"] = str(LAYERS // 2)

    from src import config as config_module

    original_root = config_module.PROJECT_ROOT

    def scratch_resolve(relative: str | Path) -> Path:
        p = Path(relative)
        if p.is_absolute():
            return p
        # data/ and templates stay real; everything written goes to the scratch dir.
        if p.parts and p.parts[0] in {"artifacts", "results", "figures", "report"}:
            return scratch / p
        return original_root / p

    config_module.resolve = scratch_resolve  # type: ignore[assignment]

    lm = build_tiny_model()
    cfg = config_module.load_config()
    install_fake_artifacts(cfg)

    passed: list[str] = []
    failed: list[tuple[str, str]] = []

    for name in EXPERIMENTS:
        if wanted and wanted not in name:
            continue
        module = importlib.import_module(name)
        # Each experiment did `from src.model_io import load_model`, so the name has to be
        # replaced on the module itself, not on src.model_io.
        for attr in ("resolve",):
            if hasattr(module, attr):
                setattr(module, attr, scratch_resolve)
        module.load_model = lambda _cfg=None, _lm=lm: _lm  # type: ignore[attr-defined]

        print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
        try:
            code = module.main()
            if code != 0:
                raise RuntimeError(f"main() returned {code}")
            passed.append(name)
        except Exception as exc:  # noqa: BLE001 - the point is to report every failure
            import traceback

            traceback.print_exc()
            failed.append((name, f"{type(exc).__name__}: {exc}"))

    print(f"\n{'=' * 70}")
    print(f"e2e_cpu: {len(passed)} passed, {len(failed)} failed")
    for name, err in failed:
        print(f"  FAIL {name}: {err}")
    written = sorted(p.name for p in (scratch / "results" / "tiny-test-model").glob("*.csv"))
    print(f"  CSVs written: {written}")
    shutil.rmtree(scratch, ignore_errors=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
