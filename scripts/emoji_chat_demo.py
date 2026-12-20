"""Interactive streaming chat demo for the Qwen4 Emoji Lover SFT adapter.

The model is served through PyTRIO's OpenAI-compatible endpoint. The default
model is read from outputs/qwen4_emoji_sft/run_info.json (the sampler weights
saved by scripts/train.py). You can override it with --model.

Run:
    .venv/bin/python scripts/emoji_chat_demo.py
    .venv/bin/python scripts/emoji_chat_demo.py --show_reasoning
    .venv/bin/python scripts/emoji_chat_demo.py --model trio://...
"""

import argparse
import json
import os
import tomllib
from pathlib import Path

from openai import OpenAI


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_INFO = ROOT / "outputs/qwen4_emoji_sft/run_info.json"
BASE_URL = os.getenv("PYTRIO_BASE_URL", "https://pytrio.com/api/openai/v1")


def get_api_key() -> str:
    """Use PYTRIO_API_KEY when set, otherwise reuse the credential saved by `trio login`."""
    key = os.getenv("PYTRIO_API_KEY")
    if key:
        return key
    config_path = Path.home() / ".pytrio/config.toml"
    if config_path.exists():
        with config_path.open("rb") as f:
            key = tomllib.load(f).get("api_key")
        if key:
            return key
    raise SystemExit(
        "No PyTRIO API key found. Run `trio login` or set PYTRIO_API_KEY."
    )


def get_default_model() -> str:
    if not DEFAULT_RUN_INFO.exists():
        raise SystemExit(f"Training run info not found: {DEFAULT_RUN_INFO}")
    sampler_path = json.loads(DEFAULT_RUN_INFO.read_text()).get("sampler_path")
    if not sampler_path:
        raise SystemExit("No sampler_path in run_info.json. Finish training first.")
    return sampler_path


def stream_reply(client: OpenAI, model: str, user_text: str, args) -> None:
    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": user_text}],
        stream=True,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )

    reasoning_shown = False
    answer_started = False
    print("Qwen4: ", end="", flush=True)

    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        reasoning = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
        if reasoning and args.show_reasoning:
            if not reasoning_shown:
                print("\n[reasoning] ", end="", flush=True)
                reasoning_shown = True
            print(reasoning, end="", flush=True)
        if delta.content:
            if reasoning_shown and not answer_started:
                print("\n\n[answer]\n", end="", flush=True)
            print(delta.content, end="", flush=True)
            answer_started = True

    print("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="Sampler path or base model ID")
    parser.add_argument("--show_reasoning", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_tokens", type=int, default=8192)
    args = parser.parse_args()

    model = args.model or get_default_model()
    client = OpenAI(base_url=BASE_URL, api_key=get_api_key())

    print(f"PyTRIO streaming demo | model: {model}")
    print("Each input is a new single-turn chat (like the SFT data). Type 'exit' to quit.")
    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit", "/exit", "/quit"}:
            break
        try:
            stream_reply(client, model, user_text, args)
        except Exception as exc:
            print(f"\nRequest failed: {exc}\n")


if __name__ == "__main__":
    main()
