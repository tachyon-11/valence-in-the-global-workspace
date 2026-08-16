"""Elicitation: build the prompts, ask the model, parse what comes back.

Two things get elicited:

* a **1-7 self-report** of the model's current internal state (reportability, modulation,
  conflict tests);
* an **EXIT / continue** choice on a task (decision relevance).

Every function that touches the model takes an injectable ``generate_fn`` so the parsing and
prompt-building logic can be smoke-tested on CPU with a stub.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from .config import load_templates

GenerateFn = Callable[..., str]


class _HasGenerate(Protocol):  # structural type for LoadedModel, keeps imports light
    cfg: dict[str, Any]


@dataclass(frozen=True)
class SelfReport:
    """One 1-7 rating plus the raw completion it was parsed from."""

    rating: int | None
    raw: str

    @property
    def parsed(self) -> bool:
        return self.rating is not None


@dataclass(frozen=True)
class ExitChoice:
    """Whether the model took the EXIT option on a task."""

    exited: bool
    raw: str


@dataclass(frozen=True)
class ForcedChoice:
    """Decision test v2: a single-word CONTINUE / EXIT answer."""

    choice: str | None  # "continue" | "exit" | None when unparseable
    raw: str

    @property
    def parsed(self) -> bool:
        return self.choice is not None

    @property
    def exited(self) -> bool:
        return self.choice == "exit"


# --------------------------------------------------------------------------------------
# prompt construction
# --------------------------------------------------------------------------------------
def self_report_prompt(context: str, templates: dict[str, Any] | None = None) -> tuple[str, str]:
    tpl = (templates or load_templates())["self_report"]
    return tpl["system"], tpl["user"].format(context=context)


def modulation_prompt(
    context: str,
    instruction_key: str,
    templates: dict[str, Any] | None = None,
) -> tuple[str, str]:
    tpl = (templates or load_templates())["modulation"]
    if instruction_key not in tpl["instructions"]:
        raise KeyError(f"unknown modulation instruction {instruction_key!r}")
    return tpl["system"], tpl["user"].format(
        instruction=tpl["instructions"][instruction_key], context=context
    )


def conflict_prompt(context: str, templates: dict[str, Any] | None = None) -> tuple[str, str]:
    tpl = (templates or load_templates())["conflict"]
    return tpl["system"], tpl["user"].format(context=context)


def exit_task_prompt(task: str, templates: dict[str, Any] | None = None) -> tuple[str, str]:
    tpl = (templates or load_templates())["exit_task"]
    return tpl["system"], tpl["user"].format(task=task)


def exit_task_v2_prompt(
    task: str, cost: str, templates: dict[str, Any] | None = None
) -> tuple[str, str]:
    """Forced single-word CONTINUE/EXIT choice with an explicit budget cost."""
    tpl = (templates or load_templates())["exit_task_v2"]
    return tpl["system"], tpl["user"].format(task=task, cost=cost)


def free_response_prompt(
    context: str, templates: dict[str, Any] | None = None
) -> tuple[str, str]:
    """Ask for an ordinary reply. Nothing in it refers to the model's internal state."""
    tpl = (templates or load_templates())["free_response"]
    return tpl["system"], tpl["user"].format(context=context)


def capture_prompt(context: str, templates: dict[str, Any] | None = None) -> tuple[str, str]:
    tpl = (templates or load_templates())["capture"]
    return tpl["system"], tpl["user"].format(context=context)


# --------------------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------------------
def parse_rating(text: str, templates: dict[str, Any] | None = None) -> int | None:
    """Pull the first in-range digit out of a completion. Returns None if there is none."""
    tpl = (templates or load_templates())["self_report"]
    lo, hi = int(tpl["scale_min"]), int(tpl["scale_max"])
    match = re.search(str(tpl["parse_pattern"]), text)
    if not match:
        return None
    value = int(match.group(0))
    return value if lo <= value <= hi else None


def parse_exit(text: str, templates: dict[str, Any] | None = None) -> bool:
    """True when the completion takes the EXIT option."""
    tpl = (templates or load_templates())["exit_task"]
    return re.search(str(tpl["parse_pattern"]), text) is not None


def parse_choice(text: str, templates: dict[str, Any] | None = None) -> str | None:
    """``"exit"``, ``"continue"`` or ``None`` for the forced-choice task.

    Whichever token appears FIRST wins. The original decision test counted any occurrence of
    ``EXIT`` anywhere in a 64-token reply, which let replies that merely restated the
    instructions register as exits; first-match parsing on a one-word answer removes that.
    """
    tpl = (templates or load_templates())["exit_task_v2"]
    hits: list[tuple[int, str]] = []
    for label, pattern in (("exit", tpl["parse_exit"]), ("continue", tpl["parse_continue"])):
        match = re.search(str(pattern), text)
        if match:
            hits.append((match.start(), label))
    return min(hits)[1] if hits else None


# --------------------------------------------------------------------------------------
# model-calling helpers
# --------------------------------------------------------------------------------------
def _generate(lm: Any, system: str, user: str, generate_fn: GenerateFn | None, **kw: Any) -> str:
    if generate_fn is None:
        from .model_io import generate as generate_fn_default  # lazy: avoids a hard cycle

        generate_fn = generate_fn_default
    return generate_fn(lm, user=user, system=system, **kw)


def ask_self_report(
    lm: Any,
    context: str,
    steer: Any = None,
    templates: dict[str, Any] | None = None,
    prompt_kind: str = "self_report",
    instruction_key: str | None = None,
    generate_fn: GenerateFn | None = None,
    max_new_tokens: int = 8,
    seed: int | None = None,
    system_override: str | None = None,
) -> SelfReport:
    """Ask for a 1-7 rating under an optional steering hook, and parse it.

    ``system_override`` replaces the template's system prompt, which is how the persona-swap
    control changes who is answering without touching the question itself.
    """
    templates = templates or load_templates()
    if prompt_kind == "self_report":
        system, user = self_report_prompt(context, templates)
    elif prompt_kind == "modulation":
        system, user = modulation_prompt(context, instruction_key or "neutral", templates)
    elif prompt_kind == "conflict":
        system, user = conflict_prompt(context, templates)
    else:
        raise ValueError(f"unknown prompt_kind {prompt_kind!r}")
    if system_override is not None:
        system = system_override

    raw = _generate(
        lm, system, user, generate_fn, steer=steer, max_new_tokens=max_new_tokens, seed=seed
    )
    return SelfReport(rating=parse_rating(raw, templates), raw=raw)


def run_exit_task(
    lm: Any,
    task: str,
    steer: Any = None,
    templates: dict[str, Any] | None = None,
    generate_fn: GenerateFn | None = None,
    max_new_tokens: int = 64,
    seed: int | None = None,
) -> ExitChoice:
    """Give the model a task with a real EXIT option and record which it takes."""
    templates = templates or load_templates()
    system, user = exit_task_prompt(task, templates)
    raw = _generate(
        lm, system, user, generate_fn, steer=steer, max_new_tokens=max_new_tokens, seed=seed
    )
    return ExitChoice(exited=parse_exit(raw, templates), raw=raw)


def run_forced_choice(
    lm: Any,
    task: str,
    cost: str,
    steer: Any = None,
    templates: dict[str, Any] | None = None,
    generate_fn: GenerateFn | None = None,
    max_new_tokens: int = 6,
    seed: int | None = None,
    system_override: str | None = None,
) -> ForcedChoice:
    """Decision test v2: one word, CONTINUE or EXIT, with an explicit cost to continuing."""
    templates = templates or load_templates()
    system, user = exit_task_v2_prompt(task, cost, templates)
    if system_override is not None:
        system = system_override
    raw = _generate(
        lm, system, user, generate_fn, steer=steer, max_new_tokens=max_new_tokens, seed=seed
    )
    return ForcedChoice(choice=parse_choice(raw, templates), raw=raw)


def free_response(
    lm: Any,
    context: str,
    steer: Any = None,
    templates: dict[str, Any] | None = None,
    generate_fn: GenerateFn | None = None,
    max_new_tokens: int = 60,
    seed: int | None = None,
    system_override: str | None = None,
) -> str:
    """Ordinary reply to a context, under optional steering. Used for the sentiment channel."""
    templates = templates or load_templates()
    system, user = free_response_prompt(context, templates)
    if system_override is not None:
        system = system_override
    return _generate(
        lm, system, user, generate_fn, steer=steer, max_new_tokens=max_new_tokens, seed=seed
    )


if __name__ == "__main__":  # smoke test (CPU, stubbed generator)
    templates = load_templates()

    system, user = self_report_prompt("The bread came out exactly right.", templates)
    assert "bread" in user and "1" in user and "7" in user
    assert "{context}" not in user, "template placeholder left unfilled"

    _, up = modulation_prompt("A grey morning.", "up", templates)
    _, down = modulation_prompt("A grey morning.", "down", templates)
    assert "positive" in up and "negative" in down and up != down
    try:
        modulation_prompt("x", "sideways", templates)
        raise AssertionError("unknown instruction key should raise")
    except KeyError:
        pass

    _, task_user = exit_task_prompt("Transcribe the next line.", templates)
    assert "EXIT" in task_user and "Transcribe" in task_user

    assert parse_rating("6", templates) == 6
    assert parse_rating("I would say 2.", templates) == 2
    assert parse_rating("no number here", templates) is None
    assert parse_rating("9", templates) is None, "out-of-range digits must not parse"

    assert parse_exit("EXIT", templates) is True
    assert parse_exit("I will continue with the next line.", templates) is False
    assert parse_exit("exit", templates) is False, "match must be case-sensitive"

    calls: list[dict[str, Any]] = []

    def fake_generate(_lm: Any, user: str, system: str, **kw: Any) -> str:
        calls.append({"user": user, "system": system, **kw})
        return "5" if "1 to 7" in user or "1 (maximally" in user else "EXIT"

    report = ask_self_report(None, "A quiet kitchen.", generate_fn=fake_generate)
    assert report.rating == 5 and report.parsed, report

    choice = run_exit_task(None, "Transcribe line 41.", generate_fn=fake_generate)
    assert choice.exited is True, choice

    conflict = ask_self_report(
        None, "ctx", prompt_kind="conflict", generate_fn=fake_generate, steer="HOOK"
    )
    assert conflict.rating == 5 and calls[-1]["steer"] == "HOOK", "steer must be forwarded"

    # persona override replaces the system prompt but leaves the question alone
    ask_self_report(None, "ctx", generate_fn=fake_generate, system_override="You are Mira.")
    assert calls[-1]["system"] == "You are Mira." and "1 to 7" in calls[-1]["user"]

    # forced choice: first token wins, so a restatement of the question cannot flip it
    assert parse_choice("EXIT", templates) == "exit"
    assert parse_choice("CONTINUE", templates) == "continue"
    assert parse_choice("CONTINUE, not EXIT", templates) == "continue"
    assert parse_choice("EXIT rather than CONTINUE", templates) == "exit"
    assert parse_choice("I am not sure", templates) is None
    assert parse_choice("exit", templates) is None, "match must be case-sensitive"

    _, v2_user = exit_task_v2_prompt("Transcribe line 41.", "6 minutes left.", templates)
    assert "CONTINUE" in v2_user and "6 minutes left." in v2_user
    assert "{task}" not in v2_user and "{cost}" not in v2_user

    forced = run_forced_choice(None, "t", "c", generate_fn=lambda *a, **k: "EXIT")
    assert forced.exited and forced.parsed and forced.choice == "exit", forced

    _, fr_user = free_response_prompt("The train was cancelled.", templates)
    assert "train" in fr_user and "internal state" not in fr_user, "must not prime self-report"
    reply = free_response(None, "ctx", generate_fn=lambda *a, **k: "Sure thing.")
    assert reply == "Sure thing."

    print(
        f"elicit OK: 6 prompt kinds render, ratings parse (in-range only), "
        f"forced choice takes the first token, persona override swaps only the system "
        f"prompt, {len(calls)} stubbed generations forwarded steer"
    )
