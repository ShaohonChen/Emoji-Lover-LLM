"""A small PyTRIO SFT example for Qwen4-35B-A3B.

Run from the repository root:

    .venv/bin/python scripts/train.py

We use the ``sft_emoji`` config of Qwen4-Emoji-Lover-500. The reasoning is
part of the model input, but the SFT loss is computed only on the final answer.
"""

import json
import math
import random
import time
from pathlib import Path

import datasets
import numpy as np
import pytrio
import swanlab


ROOT = Path(__file__).resolve().parents[1]
DATASET_REPO = "ShaohonChen/Qwen4-Emoji-Lover-500"
DATASET_CONFIG = "sft_emoji"
OUTPUT_DIR = ROOT / "outputs/qwen4_emoji_sft"
MODEL_NAME = "Qwen/Qwen4-35B-A3B"

# Main experiment settings: edit these to try your own run.
EPOCHS = 1
LEARNING_RATE = 1e-4
LORA_RANK = 32
BATCH_SIZE = 32
SEED = 42
CHECKPOINT_TTL_SECONDS = 24 * 60 * 60
REASONING_EFFORT = "high"
SWANLAB_PROJECT = "qwen4-emoji-lover"


def render_chat(tokenizer, messages, add_generation_prompt: bool):
    return tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        reasoning_effort=REASONING_EFFORT,
        preserve_thinking=True,
    )


def process_example(example: dict, tokenizer) -> pytrio.Datum:
    """Turn one chat row into a PyTRIO Datum with a final-answer-only loss mask."""
    messages = [dict(message) for message in example["messages"]]
    messages[-1]["reasoning_content"] = example["reasoning_content"]

    prompt_ids = render_chat(tokenizer, messages[:-1], add_generation_prompt=True)
    full_ids = render_chat(tokenizer, messages, add_generation_prompt=False)
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("prompt is not a prefix of the full conversation")

    # Qwen4 puts reasoning inside <think>...</think>. Start the loss after
    # the closing </think>; the final answer ends with <|im_end|>.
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


def make_batches(data: list[pytrio.Datum]):
    """Shuffle the examples and split them into fixed-size batches."""
    random.Random(SEED).shuffle(data)
    return [data[i:i + BATCH_SIZE] for i in range(0, len(data), BATCH_SIZE)]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset {DATASET_REPO} ({DATASET_CONFIG})...")
    dataset = datasets.load_dataset(DATASET_REPO, DATASET_CONFIG, split="train")

    print("Connecting to PyTRIO...")
    service_client = pytrio.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model=MODEL_NAME,
        rank=LORA_RANK,
        seed=SEED,
        display_name="qwen4-emoji-lover-sft",
        description="SFT style experiment on Qwen4-Emoji-Lover-500",
    )
    tokenizer = training_client.get_tokenizer()

    data = [process_example(example, tokenizer) for example in dataset]
    print(f"Using {len(data)} examples")

    batches = make_batches(data)
    total_steps = EPOCHS * len(batches)
    print(f"Built {len(batches)} batches; training for {total_steps} steps")

    run_info = {
        "training_run": training_client.training_run_cuid,
        "model": MODEL_NAME,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
    }
    swan_run = swanlab.init(
        project=SWANLAB_PROJECT,
        name=f"qwen4-emoji-sft-{training_client.training_run_cuid}",
        config={
            "model": MODEL_NAME,
            "dataset": DATASET_REPO,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "lora_rank": LORA_RANK,
            "seed": SEED,
        },
        log_dir=str(OUTPUT_DIR / "swanlog"),
    )
    if swan_run.mode == "online":
        run_info["swanlab_url"] = swan_run.url
        print(f"SwanLab run: {swan_run.url}")

    log_path = OUTPUT_DIR / "training_log.jsonl"
    train_start = time.time()

    with log_path.open("w", encoding="utf-8") as log_file:
        for step in range(total_steps):
            batch = batches[step % len(batches)]
            batch_tokens = sum(len(item.model_input) for item in batch)

            batch_start = time.perf_counter()
            fwd_bwd_future = training_client.forward_backward(batch, "cross_entropy")
            lr = LEARNING_RATE * 0.5 * (
                1 + math.cos(math.pi * step / total_steps)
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
                "step": step + 1,
                "loss": loss,
                "learning_rate": lr,
                "batch_seconds": batch_seconds,
                "batch_tokens": batch_tokens,
                "tokens_per_second": tokens_per_second,
            }
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
            swanlab.log(
                {
                    "train/loss": loss,
                    "train/learning_rate": lr,
                    "train/epoch": (step + 1) / len(batches),
                    "train/batch_seconds": batch_seconds,
                    "train/tokens": batch_tokens,
                    "train/tokens_per_second": tokens_per_second,
                },
                step=step + 1,
            )

            print(
                f"Step {step + 1:3d}/{total_steps} | loss {loss:.4f} | lr {lr:.2e}"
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
    swanlab.finish()


if __name__ == "__main__":
    main()
