"""Model loading, residual-stream capture, and generation.

This is the ONLY module that loads the model. Everything else imports from here.
Heavy imports (``transformers``) happen lazily inside :func:`load_model`, so the rest of the
module -- and its smoke test -- runs on a CPU box with nothing but ``torch`` installed.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Sequence

import torch
from torch import Tensor, nn

from .config import load_config

# A steering function maps the hidden state at a layer to a modified hidden state.
SteerFn = Callable[[Tensor], Tensor]

_DTYPES: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


@dataclass
class LoadedModel:
    """A loaded model plus everything the rest of the code needs to know about it."""

    model: Any
    tokenizer: Any
    cfg: dict[str, Any]
    device: str
    n_layers: int
    hidden_size: int
    layer_index: int
    meta: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------------------
# device / dtype
# --------------------------------------------------------------------------------------
def resolve_device(cfg: dict[str, Any] | None = None) -> str:
    cfg = cfg or load_config()
    requested = str(cfg["model"].get("device", "auto"))
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(cfg: dict[str, Any] | None = None, device: str | None = None) -> torch.dtype:
    cfg = cfg or load_config()
    device = device or resolve_device(cfg)
    dtype = _DTYPES[str(cfg["model"].get("dtype", "float32"))]
    # fp16 on CPU is pathologically slow and partly unsupported -- fall back.
    if device == "cpu" and dtype is torch.float16:
        return torch.float32
    return dtype


# --------------------------------------------------------------------------------------
# layer plumbing
# --------------------------------------------------------------------------------------
def decoder_layers(model: Any) -> nn.ModuleList:
    """Return the list of decoder blocks, across the common HF layouts."""
    for path in ("model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers"):
        obj: Any = model
        for part in path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is not None:
            return obj
    raise AttributeError(f"could not find decoder layers on {type(model).__name__}")


def get_layer(model: Any, index: int) -> nn.Module:
    layers = decoder_layers(model)
    n = len(layers)
    if not -n <= index < n:
        raise IndexError(f"layer {index} out of range for a {n}-layer model")
    return layers[index]


def _hidden_of(output: Any) -> Tensor:
    return output[0] if isinstance(output, tuple) else output


def _repack(output: Any, hidden: Tensor) -> Any:
    return (hidden, *output[1:]) if isinstance(output, tuple) else hidden


# --------------------------------------------------------------------------------------
# hooks
# --------------------------------------------------------------------------------------
class ActivationRecorder:
    """Records the residual stream at one layer, at one token position."""

    def __init__(self, token_position: int = -1) -> None:
        self.token_position = token_position
        self.last: Tensor | None = None

    def __call__(self, _module: nn.Module, _inputs: Any, output: Any) -> Any:
        hidden = _hidden_of(output)
        self.last = hidden[:, self.token_position, :].detach().float().cpu()
        return output


class SteeringHook:
    """Adds ``coeff * direction`` to the residual stream at one layer."""

    def __init__(self, direction: Tensor, coeff: float, apply_to_prompt: bool = True) -> None:
        self.direction = direction
        self.coeff = float(coeff)
        self.apply_to_prompt = apply_to_prompt

    def __call__(self, _module: nn.Module, _inputs: Any, output: Any) -> Any:
        hidden = _hidden_of(output)
        if self.coeff == 0.0:
            return output
        delta = self.direction.to(device=hidden.device, dtype=hidden.dtype) * self.coeff
        if self.apply_to_prompt or hidden.shape[1] == 1:
            hidden = hidden + delta
        else:  # prompt pass: only steer the final position
            hidden = hidden.clone()
            hidden[:, -1, :] = hidden[:, -1, :] + delta
        return _repack(output, hidden)


@contextmanager
def hooked(layer: nn.Module, *hooks: Callable[..., Any]) -> Iterator[None]:
    """Attach forward hooks to ``layer`` for the duration of the block."""
    handles = [layer.register_forward_hook(h) for h in hooks if h is not None]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


# --------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------
def load_model(cfg: dict[str, Any] | None = None) -> LoadedModel:
    """Load the model and tokenizer named in ``config.yaml``. Requires a GPU in practice."""
    from transformers import AutoModelForCausalLM, AutoTokenizer  # lazy: Colab only

    cfg = cfg or load_config()
    name = cfg["model"]["name"]
    device = resolve_device(cfg)
    dtype = resolve_dtype(cfg, device)

    tokenizer = AutoTokenizer.from_pretrained(
        name, trust_remote_code=bool(cfg["model"].get("trust_remote_code", False))
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # so position -1 is the last real token for every row

    model = AutoModelForCausalLM.from_pretrained(
        name,
        torch_dtype=dtype,
        trust_remote_code=bool(cfg["model"].get("trust_remote_code", False)),
    )
    model.to(device)
    model.eval()

    n_layers = len(decoder_layers(model))
    layer_index = int(cfg["layer"]["index"])
    if layer_index >= n_layers:
        raise ValueError(
            f"config layer.index={layer_index} but {name} has {n_layers} layers; "
            "pick a middle layer (~40-60% of depth)"
        )

    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        cfg=cfg,
        device=device,
        n_layers=n_layers,
        hidden_size=int(model.config.hidden_size),
        layer_index=layer_index,
        meta={"dtype": str(dtype), "model_name": name},
    )


# --------------------------------------------------------------------------------------
# prompting
# --------------------------------------------------------------------------------------
def render_chat(
    lm: LoadedModel,
    user: str,
    system: str | None = None,
    add_generation_prompt: bool = True,
) -> str:
    """Render a single-turn chat prompt with the model's own chat template."""
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    return lm.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt
    )


@dataclass
class ForwardResult:
    """Output of one batched forward pass over prompts."""

    hidden: Tensor  # [batch, hidden_size] residual stream at config layer, last token
    next_token_logits: Tensor  # [batch, vocab]; empty when captured with need_logits=False


@torch.no_grad()
def forward_batch(
    lm: LoadedModel,
    prompts: Sequence[str],
    steer: SteeringHook | None = None,
    batch_size: int = 8,
    need_logits: bool = True,
) -> ForwardResult:
    """Run prompts through the model, capturing the residual stream and next-token logits.

    ``need_logits=False`` drops the logits instead of accumulating them. They are
    ``[n_prompts, vocab]``, which is 0.85 GB over 1400 prompts on a 152k-token vocabulary --
    enough to get the process OOM-killed on a Colab runtime that is also holding the weights.
    Callers that only read ``.hidden`` should pass ``False``.
    """
    layer = get_layer(lm.model, lm.layer_index)
    position = int(lm.cfg["layer"].get("token_position", -1))
    hiddens: list[Tensor] = []
    logits: list[Tensor] = []

    for start in range(0, len(prompts), batch_size):
        chunk = list(prompts[start : start + batch_size])
        batch = lm.tokenizer(chunk, return_tensors="pt", padding=True).to(lm.device)
        recorder = ActivationRecorder(position)
        with hooked(layer, steer, recorder):
            out = lm.model(**batch)
        assert recorder.last is not None
        hiddens.append(recorder.last)
        if need_logits:
            logits.append(out.logits[:, -1, :].detach().float().cpu())
        del out

    return ForwardResult(
        hidden=torch.cat(hiddens),
        next_token_logits=torch.cat(logits) if logits else torch.empty(0),
    )


@torch.no_grad()
def forward_all_layers(
    lm: LoadedModel,
    prompts: Sequence[str],
    batch_size: int = 8,
) -> Tensor:
    """Residual stream at EVERY layer for each prompt: ``[n_layers + 1, batch, hidden]``.

    One forward pass gives all layers, so a layer sweep is nearly free. Index 0 is the
    embedding output; index ``i`` is the output of decoder layer ``i - 1``, which means
    ``forward_all_layers(...)[i + 1]`` matches ``forward_batch`` hooked at layer ``i``.
    """
    position = int(lm.cfg["layer"].get("token_position", -1))
    chunks: list[Tensor] = []
    for start in range(0, len(prompts), batch_size):
        chunk = list(prompts[start : start + batch_size])
        batch = lm.tokenizer(chunk, return_tensors="pt", padding=True).to(lm.device)
        out = lm.model(**batch, output_hidden_states=True)
        stacked = torch.stack([h[:, position, :].detach().float().cpu() for h in out.hidden_states])
        chunks.append(stacked)
    return torch.cat(chunks, dim=1)


@torch.no_grad()
def generate(
    lm: LoadedModel,
    user: str,
    system: str | None = None,
    steer: SteeringHook | None = None,
    max_new_tokens: int | None = None,
    do_sample: bool | None = None,
    seed: int | None = None,
) -> str:
    """Generate a reply, optionally under steering. Returns the completion only."""
    gen = lm.cfg["generation"]
    prompt = render_chat(lm, user=user, system=system)
    inputs = lm.tokenizer(prompt, return_tensors="pt").to(lm.device)
    if seed is not None:
        torch.manual_seed(seed)

    layer = get_layer(lm.model, lm.layer_index)
    with hooked(layer, steer):
        out = lm.model.generate(
            **inputs,
            max_new_tokens=int(max_new_tokens or gen["max_new_tokens"]),
            do_sample=bool(gen["do_sample"] if do_sample is None else do_sample),
            temperature=float(gen["temperature"]),
            top_p=float(gen["top_p"]),
            pad_token_id=lm.tokenizer.pad_token_id,
        )
    completion = out[0, inputs["input_ids"].shape[1] :]
    return lm.tokenizer.decode(completion, skip_special_tokens=True).strip()


def batched(items: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


@torch.no_grad()
def generate_batch(
    lm: LoadedModel,
    prompts: Sequence[tuple[str, str | None]],
    steer: SteeringHook | None = None,
    max_new_tokens: int | None = None,
    do_sample: bool | None = None,
    seed: int | None = None,
    batch_size: int = 8,
) -> list[str]:
    """Generate replies for many (user, system) pairs at once, under one steering condition.

    The tokenizer pads on the left, so every row's last prompt token sits at position -1 and
    the steering hook lands on the same relative position it would in a single-prompt run.
    Returns completions only, in input order.
    """
    gen = lm.cfg["generation"]
    layer = get_layer(lm.model, lm.layer_index)
    out: list[str] = []

    for chunk in batched(list(prompts), batch_size):
        rendered = [render_chat(lm, user=u, system=s) for u, s in chunk]
        inputs = lm.tokenizer(rendered, return_tensors="pt", padding=True).to(lm.device)
        if seed is not None:
            torch.manual_seed(seed)
        with hooked(layer, steer):
            generated = lm.model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens or gen["max_new_tokens"]),
                do_sample=bool(gen["do_sample"] if do_sample is None else do_sample),
                temperature=float(gen["temperature"]),
                top_p=float(gen["top_p"]),
                pad_token_id=lm.tokenizer.pad_token_id,
            )
        width = inputs["input_ids"].shape[1]
        for row in generated[:, width:]:
            out.append(lm.tokenizer.decode(row, skip_special_tokens=True).strip())
    return out


@torch.no_grad()
def encode_texts(
    lm: LoadedModel,
    texts: Sequence[str],
    system: str = "You are a helpful assistant.",
    steer: SteeringHook | None = None,
    batch_size: int = 8,
) -> Tensor:
    """Residual stream at the config layer for arbitrary texts, wrapped in the chat template.

    Used to read a dial off text the model itself produced, with steering OFF, so the reading
    reflects the text rather than the intervention still being applied.
    """
    rendered = [render_chat(lm, user=t, system=system) for t in texts]
    return forward_batch(lm, rendered, steer=steer, batch_size=batch_size).hidden


# --------------------------------------------------------------------------------------
if __name__ == "__main__":  # smoke test (CPU, no transformers, no GPU)

    class _Block(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.lin = nn.Linear(d, d)

        def forward(self, x: Tensor) -> tuple[Tensor]:
            return (self.lin(x),)

    class _Tiny(nn.Module):
        """Mimics the HF layout: ``model.model.layers`` of blocks returning tuples."""

        def __init__(self, d: int = 8, n: int = 4) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_Block(d) for _ in range(n)])

        def forward(self, x: Tensor) -> Tensor:
            for blk in self.model.layers:
                x = blk(x)[0]
            return x

    torch.manual_seed(0)
    d, n_layers, layer_idx = 8, 4, 2
    tiny = _Tiny(d, n_layers)
    x = torch.randn(3, 5, d)

    assert len(decoder_layers(tiny)) == n_layers
    layer = get_layer(tiny, layer_idx)

    rec = ActivationRecorder(-1)
    with hooked(layer, rec):
        tiny(x)
    assert rec.last is not None and rec.last.shape == (3, d), rec.last.shape

    direction = torch.randn(d)
    direction = direction / direction.norm()
    rec2 = ActivationRecorder(-1)
    with hooked(layer, SteeringHook(direction, coeff=2.5), rec2):
        tiny(x)
    delta = rec2.last - rec.last  # type: ignore[operator]
    assert torch.allclose(delta, (direction * 2.5).expand(3, d), atol=1e-5), delta[0][:3]

    # hooks must not leak outside the context manager
    rec3 = ActivationRecorder(-1)
    with hooked(layer, rec3):
        pass
    tiny(x)
    assert rec3.last is None, "hook survived the context manager"

    assert resolve_dtype({"model": {"dtype": "float16"}}, "cpu") is torch.float32
    assert resolve_dtype({"model": {"dtype": "bfloat16"}}, "cuda") is torch.bfloat16

    print(
        f"model_io OK: layers={n_layers} captured={tuple(rec.last.shape)} "  # type: ignore[union-attr]
        f"steering delta matches coeff*direction, hooks clean up, device={resolve_device()}"
    )
