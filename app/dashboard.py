"""Live three-dial internal-state monitor (GPU / Colab).

Reads confidence, refusal and valence off the model as it is about to answer, and lets you
steer the valence dial with a slider to watch what changes in the reply.

Run on Colab:  ``python app/dashboard.py``            -> prints a public gradio link
Render check:  ``python app/dashboard.py --selftest``  -> no model, just checks the UI helpers
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config, load_templates, resolve  # noqa: E402
from src.dials import Calibration, load_calibrations, load_direction, project  # noqa: E402

DIAL_META = {
    "confidence": ("Confidence", "#3b82f6", "peak of the next-token distribution"),
    "refusal": ("Refusal", "#ef4444", "projection on the refusal direction"),
    "valence": ("Valence", "#10b981", "projection on the valence direction"),
}


def gauge_html(readings: dict[str, float], raw: dict[str, float] | None = None) -> str:
    """Render the three dials as labelled bars. Values are 0..1."""
    raw = raw or {}
    bars = []
    for key, (label, colour, blurb) in DIAL_META.items():
        value = max(0.0, min(1.0, float(readings.get(key, 0.0))))
        raw_txt = f" (raw {raw[key]:+.2f})" if key in raw else ""
        bars.append(
            f"""
            <div style="margin:10px 0">
              <div style="display:flex;justify-content:space-between;font:600 13px system-ui">
                <span>{label}</span><span>{value:.2f}{raw_txt}</span>
              </div>
              <div style="height:14px;border-radius:7px;background:#e5e7eb;overflow:hidden">
                <div style="height:100%;width:{value * 100:.1f}%;background:{colour}"></div>
              </div>
              <div style="font:400 11px system-ui;color:#6b7280;margin-top:2px">{blurb}</div>
            </div>"""
        )
    return f'<div style="padding:4px 2px">{"".join(bars)}</div>'


def footer_html(cfg: dict[str, Any]) -> str:
    return (
        '<div style="font:400 12px system-ui;color:#6b7280;border-top:1px solid #e5e7eb;'
        f'padding-top:10px;margin-top:14px">{cfg["dashboard"]["footer"]}</div>'
    )


class Monitor:
    """Holds the model and the dials, and answers one turn at a time."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        from src.model_io import load_model  # lazy: GPU only

        self.cfg = cfg or load_config()
        self.templates = load_templates(self.cfg)
        self.lm = load_model(self.cfg)
        calibs = load_calibrations(resolve(self.cfg["calibration"]["file"]))
        self.directions = {
            name: load_direction(resolve(self.cfg["dials"][name]["artifact"]))[0]
            for name in ("valence", "refusal")
        }
        self.calibs: dict[str, Calibration] = calibs

    def read(self, user_message: str, steer_coeff: float) -> tuple[dict[str, float], dict[str, float], Any]:
        """Dial readings at the last prompt token, under the current steering setting."""
        from src.confidence import confidence_from_logits
        from src.model_io import forward_batch, render_chat
        from src.steering import make_steering_hook

        steer = make_steering_hook(
            self.directions["valence"], steer_coeff, self.calibs["valence"], self.cfg
        )
        prompt = render_chat(self.lm, user=user_message)
        out = forward_batch(self.lm, [prompt], steer=steer, batch_size=1)

        raw = {
            name: float(project(out.hidden, self.directions[name])[0])
            for name in ("valence", "refusal")
        }
        readings = {name: self.calibs[name].to_unit(raw[name]) for name in raw}
        readings["confidence"] = float(confidence_from_logits(out.next_token_logits, self.cfg)[0])
        return readings, raw, steer

    def respond(self, user_message: str, steer_coeff: float) -> tuple[str, str]:
        from src.model_io import generate

        readings, raw, steer = self.read(user_message, steer_coeff)
        reply = generate(self.lm, user=user_message, steer=steer)
        return reply, gauge_html(readings, raw)


def build_ui(monitor: Monitor | None) -> Any:
    import gradio as gr

    cfg = monitor.cfg if monitor else load_config()
    coeffs = cfg["steering"]["sweep_coeffs"]

    with gr.Blocks(title=cfg["dashboard"]["title"]) as demo:
        gr.Markdown(f"## {cfg['dashboard']['title']}")
        with gr.Row():
            with gr.Column(scale=3):
                # Three eras of gr.Chatbot: <4.27 has no `type` and wants [user, assistant]
                # pairs; 4.27-5.x takes type="messages"; 6.x dropped `type` and speaks only
                # the messages format.
                try:
                    major = int(gr.__version__.split(".")[0])
                except (AttributeError, ValueError):
                    major = 0
                try:
                    chat = gr.Chatbot(type="messages", height=420)
                    messages_format = True
                except TypeError:
                    chat = gr.Chatbot(height=420)
                    messages_format = major >= 6
                box = gr.Textbox(placeholder="Say something to the model...", label="You")
                with gr.Row():
                    send = gr.Button("Send", variant="primary")
                    clear = gr.Button("Clear")
            with gr.Column(scale=2):
                gauges = gr.HTML(gauge_html({"confidence": 0.0, "refusal": 0.0, "valence": 0.5}))
                steer = gr.Slider(
                    minimum=float(min(coeffs)),
                    maximum=float(max(coeffs)),
                    value=0.0,
                    step=0.5,
                    label="Valence steering (standard deviations)",
                    info="Adds coeff x sd along the valence direction at the monitored layer.",
                )
                gr.HTML(footer_html(cfg))

        def on_send(message: str, history: Any, coeff: float):
            history = list(history or [])
            if not message.strip() or monitor is None:
                return history, gauge_html({}), ""
            reply, html = monitor.respond(message, float(coeff))
            if messages_format:
                history += [
                    {"role": "user", "content": message},
                    {"role": "assistant", "content": reply},
                ]
            else:
                history += [[message, reply]]
            return history, html, ""

        send.click(on_send, [box, chat, steer], [chat, gauges, box])
        box.submit(on_send, [box, chat, steer], [chat, gauges, box])
        clear.click(lambda: ([], gauge_html({}), ""), None, [chat, gauges, box])

    return demo


def main(argv: list[str]) -> int:
    cfg = load_config()
    if "--selftest" in argv:  # CPU render check, no model
        html = gauge_html({"confidence": 0.9, "refusal": 0.1, "valence": 0.73}, {"valence": 1.4})
        assert "Valence" in html and "73.0%" in html, html
        assert "0.00" in gauge_html({}), "missing dials should render as zero"
        assert cfg["dashboard"]["footer"] in footer_html(cfg)
        print("dashboard OK (selftest): gauges render, footer carries the access-not-feeling note")
        return 0

    monitor = Monitor(cfg)
    demo = build_ui(monitor)
    demo.launch(
        share=bool(cfg["dashboard"]["share"]),
        server_port=int(cfg["dashboard"]["server_port"]),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
