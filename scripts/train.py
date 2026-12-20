"""A minimal PyTRIO SFT example for Qwen4-35B-A3B.

Run from the repository root:

    .venv/bin/python scripts/train.py

The dataset is the ``sft_emoji`` config of Qwen4-Emoji-Lover-500. We put the
separate ``reasoning_content`` inside the assistant message; Qwen4's tokenizer
renders it as <think>...</think>, and we train on the full assistant turn.
"""

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import datasets
import numpy as np
import pytrio


ROOT = Path(__file__).resolve().parents[1]
DATASET_REPO = "ShaohonChen/Qwen4-Emoji-Lover-500"
DATASET_CONFIG = "sft_emoji"
OUTPUT_DIR = ROOT / "outputs/qwen4_emoji_sft"
MODEL_NAME = "Qwen/Qwen4-35B-A3B"
REASONING_EFFORT = "high"
CHECKPOINT_TTL_SECONDS = 24 * 60 * 60


@dataclass
class Config:
    learning_rate: float = 1e-4
    max_steps: int = 48  # one epoch with the default data and token budget
    max_batch_tokens: int = 40960
    max_example_tokens: int = 28000
    lora_rank: int = 32
    seed: int = 42


def parse_args() -> Config:
    parser = argparse.ArgumentParser()
    for field in fields(Config):
        parser.add_argument(f"--{field.name}", default=field.default, type=field.type)
    return Config(**vars(parser.parse_args()))


def render_chat(tokenizer, messages, add_generation_prompt: bool):
    return tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        reasoning_effort=REASONING_EFFORT,
        preserve_thinking=True,
    )


def process_example(example: dict, tokenizer) -> pytrio.Datum:
    """Turn one row into a PyTRIO Datum, with loss only on the final answer."""
    messages = [dict(message) for message in example["messages"]]
    messages[-1]["reasoning_content"] = example["reasoning_content"]

    prompt_ids = render_chat(tokenizer, messages[:-1], add_generation_prompt=True)
    full_ids = render_chat(tokenizer, messages, add_generation_prompt=False)
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("prompt is not a prefix of the full conversation")

    # Qwen4 writes reasoning inside <think>...</think>. Supervise only the
    # final answer after </think> (including the closing <|im_end|>).
    think_end = tokenizer.encode("</think>", allow_special_tokens=True)
    if len(think_end) != 1:
        raise ValueError("Qwen4 tokenizer should encode </think> as one token")
    think_end_pos = len(full_ids) - 1 - full_ids[::-1].index(think_end[0])
    answer_start = think_end_pos + 1
    weights = [0] * answer_start + [1] * (len(full_ids) - answer_start)

    return pytrio.Datum(
        model_input=pytrio.ModelInput.from_ints(tokens=full_ids[:-1]),
        loss_fn_inputs={
            "weights": np.asarray(weights[1:], dtype=np.float32),
            "target_tokens": np.asarray(full_ids[1:], dtype=np.int32),
        },
    )


def make_batches(data: list[pytrio.Datum], config: Config):
    """Fill the fewest possible batches as evenly as possible up to the token budget."""
    total_tokens = sum(len(item.model_input) for item in data)
    n_batches = math.ceil(total_tokens / config.max_batch_tokens)
    batches = [[] for _ in range(n_batches)]
    batch_tokens = [0] * n_batches

    # Longest first; assign each item to the currently lightest batch.
    for item in sorted(data, key=lambda item: len(item.model_input), reverse=True):
        i = min(range(n_batches), key=batch_tokens.__getitem__)
        batches[i].append(item)
        batch_tokens[i] += len(item.model_input)

    if max(batch_tokens) > config.max_batch_tokens:
        raise ValueError("max_batch_tokens is too small to fit the longest examples")
    random.Random(config.seed).shuffle(batches)
    return batches


def main() -> None:
    config = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset {DATASET_REPO} ({DATASET_CONFIG})...")
    dataset = datasets.load_dataset(DATASET_REPO, DATASET_CONFIG, split="train")

    print("Connecting to PyTRIO...")
    service_client = pytrio.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model=MODEL_NAME,
        rank=config.lora_rank,
        seed=config.seed,
        display_name="qwen4-emoji-lover-sft",
        description="SFT style experiment on Qwen4-Emoji-Lover-500",
    )
    tokenizer = training_client.get_tokenizer()

    data = []
    for example in dataset:
        datum = process_example(example, tokenizer)
        if len(datum.model_input) + 1 > config.max_example_tokens:
            continue  # extreme lengths make a PyTRIO training event fail
        data.append(datum)
    print(f"Using {len(data)} / {len(dataset)} examples")

    batches = make_batches(data, config)
    print(f"Built {len(batches)} batches for {config.max_steps} steps")

    run_info = {
        "training_run": training_client.training_run_cuid,
        "model": MODEL_NAME,
        "config": asdict(config),
    }
    log_path = OUTPUT_DIR / "training_log.jsonl"
    train_start = time.time()

    with log_path.open("w", encoding="utf-8") as log_file:
        for step in range(config.max_steps):
            batch = batches[step % len(batches)]
            batch_tokens = sum(len(item.model_input) for item in batch)

            batch_start = time.perf_counter()
            fwd_bwd_future = training_client.forward_backward(batch, "cross_entropy")
            lr = config.learning_rate * 0.5 * (
                1 + math.cos(math.pi * step / config.max_steps)
            )
            optim_future = training_client.optim_step(
                pytrio.AdamParams(learning_rate=lr)
            )
            fwd_bwd_result = fwd_bwd_future.result()
            optim_future.result()
            batch_seconds = time.perf_counter() - batch_start
            tokens_per_second = batch_tokens / batch_seconds

            batch_weights = sum(
                float(np.sum(item.loss_fn_inputs["weights"].data)) for item in batch
            )
            loss = fwd_bwd_result.metrics["loss_sum"] / batch_weights
            record = {
                "step": step,
                "loss": loss,
                "learning_rate": lr,
                "batch_seconds": batch_seconds,
                "batch_tokens": batch_tokens,
                "tokens_per_second": tokens_per_second,
                "elapsed_seconds": time.time() - train_start,
            }
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()

            print(
                f"Step {step + 1:3d}/{config.max_steps} | loss {loss:.4f} | "
                f"lr {lr:.2e}"
            )
            print(
                f"         batch time {batch_seconds:.1f}s | "
                f"{batch_tokens:,} tokens | {tokens_per_second:,.1f} tokens/s"
            )

    sampler = training_client.save_weights_for_sampler(
        name="final", ttl_seconds=CHECKPOINT_TTL_SECONDS
    ).result()
    run_info["sampler_path"] = sampler.path
    (OUTPUT_DIR / "run_info.json").write_text(
        json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Training finished in {time.time() - train_start:.1f}s")
    print(f"Sampler weights: {sampler.path}")
    print(f"Run info: {OUTPUT_DIR / 'run_info.json'}")


if __name__ == "__main__":
    main()
