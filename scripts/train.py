"""A small PyTRIO SFT example for Qwen3.5-4B / Qwen4-35B-A3B.

Run from the repository root:

    .venv/bin/python scripts/train.py

We use the ``sft_emoji`` config of Qwen4-Emoji-Lover-2048. The reasoning is
part of the model input, but the SFT loss is computed only on the final answer.

Override the base model or output directory with ``QWEN_EMOJI_MODEL`` and
``QWEN_EMOJI_OUTPUT_DIR``:

    QWEN_EMOJI_MODEL=Qwen/Qwen4-35B-A3B \
    QWEN_EMOJI_OUTPUT_DIR=outputs/qwen4_emoji_sft_2048 \
    .venv/bin/python scripts/train.py
"""

import logging
import math
import os
import random
import time
from pathlib import Path

import datasets
import numpy as np
import pytrio
import swanlab


ROOT = Path(__file__).resolve().parents[1]
DATASET_REPO = "ShaohonChen/Qwen4-Emoji-Lover-2048"
DATASET_CONFIG = "sft_emoji"
OUTPUT_DIR = Path(
    os.getenv("QWEN_EMOJI_OUTPUT_DIR", str(ROOT / "outputs/qwen3_5_4b_emoji_sft_2048"))
)
MODEL_NAME = os.getenv("QWEN_EMOJI_MODEL", "Qwen/Qwen3.5-4B")

# Main experiment settings: edit these to try your own run.
EPOCHS = 1
LEARNING_RATE = 1e-4
LORA_RANK = 32
BATCH_SIZE = 8
SEED = 42
CHECKPOINT_TTL_SECONDS = 72 * 60 * 60
CHECKPOINT_EVERY_N_STEPS = 5
# Qwen4-specific; Qwen3.5's chat template accepts and ignores this argument.
REASONING_EFFORT = "high"
SWANLAB_PROJECT = "Emoji-Lover-LLM"

logger = logging.getLogger(__name__)


def process_example(example: dict, tokenizer) -> pytrio.Datum:
    """Turn one chat row into a PyTRIO Datum with a final-answer-only loss mask."""
    messages = [dict(message) for message in example["messages"]]
    messages[-1]["reasoning_content"] = example["reasoning_content"]

    template_kwargs = dict(
        tokenize=True,
        enable_thinking=True,
        reasoning_effort=REASONING_EFFORT,
        preserve_thinking=True,
        return_dict=False,
    )
    prompt_ids = tokenizer.apply_chat_template(
        messages[:-1], add_generation_prompt=True, **template_kwargs
    )
    full_ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=False, **template_kwargs
    )
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("prompt is not a prefix of the full conversation")

    # Qwen3.5 and Qwen4 put reasoning inside <think>...</think>. Start the loss
    # after the closing </think>; the final answer ends with <|im_end|>.
    think_end = tokenizer.encode("</think>", allow_special_tokens=True)
    if len(think_end) != 1:
        raise ValueError("tokenizer should encode </think> as one token")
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


def main() -> None:
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger.setLevel(logging.INFO)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading dataset %s (%s)...", DATASET_REPO, DATASET_CONFIG)
    dataset = datasets.load_dataset(DATASET_REPO, DATASET_CONFIG, split="train")

    logger.info("Connecting to PyTRIO...")
    service_client = pytrio.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model=MODEL_NAME,
        rank=LORA_RANK,
        seed=SEED,
        display_name="emoji-lover-sft",
        description="SFT on Qwen4-Emoji-Lover-2048",
    )
    tokenizer = training_client.get_tokenizer()
    logger.info("Training run: %s", training_client.training_run_cuid)

    data = [process_example(example, tokenizer) for example in dataset]
    logger.info("Using %d examples", len(data))

    random.Random(SEED).shuffle(data)
    batches = [data[i:i + BATCH_SIZE] for i in range(0, len(data), BATCH_SIZE)]
    total_steps = EPOCHS * len(batches)
    logger.info("Built %d batches; training for %d steps", len(batches), total_steps)

    swan_run = swanlab.init(
        project=SWANLAB_PROJECT,
        name=f"emoji-lover-sft-{training_client.training_run_cuid}",
        config={
            "model": MODEL_NAME,
            "dataset": DATASET_REPO,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "checkpoint_every_n_steps": CHECKPOINT_EVERY_N_STEPS,
            "lora_rank": LORA_RANK,
            "seed": SEED,
        },
        log_dir=str(OUTPUT_DIR / "swanlog"),
    )
    if swan_run.mode == "online":
        logger.info("SwanLab run: %s", swan_run.url)

    train_start = time.time()
    for step in range(total_steps):
        batch = batches[step % len(batches)]
        batch_tokens = sum(len(item.model_input) for item in batch)

        batch_start = time.perf_counter()
        fwd_bwd_future = training_client.forward_backward(batch, "cross_entropy")
        lr = LEARNING_RATE * 0.5 * (
            1 + math.cos(math.pi * step / total_steps)
        )
        optim_future = training_client.optim_step(pytrio.AdamParams(learning_rate=lr))
        fwd_bwd_result = fwd_bwd_future.result()
        optim_future.result()
        batch_seconds = time.perf_counter() - batch_start
        tokens_per_second = batch_tokens / batch_seconds

        batch_weights = sum(
            float(np.sum(item.loss_fn_inputs["weights"].data)) for item in batch
        )
        loss = fwd_bwd_result.metrics["loss_sum"] / batch_weights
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

        logger.info(
            "Step %3d/%d | loss %.4f | lr %.2e",
            step + 1, total_steps, loss, lr,
        )
        logger.info(
            "Batch | time %.1fs | %s tokens | %.1f tokens/s",
            batch_seconds, f"{batch_tokens:,}", tokens_per_second,
        )

        step_number = step + 1
        if step_number % CHECKPOINT_EVERY_N_STEPS == 0:
            checkpoint_start = time.perf_counter()
            name = f"step_{step_number}"
            logger.info("Saving state and sampler checkpoint %s...", name)
            state = training_client.save_state(
                name=name, ttl_seconds=CHECKPOINT_TTL_SECONDS
            ).result()
            sampler_checkpoint = training_client.save_weights_for_sampler(
                name=name, ttl_seconds=CHECKPOINT_TTL_SECONDS
            ).result()
            logger.info(
                "Checkpoint %s | state %s | sampler %s | %.1fs",
                name, state.path, sampler_checkpoint.path,
                time.perf_counter() - checkpoint_start,
            )

    sampler = training_client.save_weights_for_sampler(
        name="final", ttl_seconds=CHECKPOINT_TTL_SECONDS
    ).result()

    logger.info("Training finished in %.1fs", time.time() - train_start)
    logger.info("Sampler weights: %s", sampler.path)
    swanlab.finish()


if __name__ == "__main__":
    main()
