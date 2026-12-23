# Emoji Lover LLM

A small emoji-style SFT experiment on **Qwen3.5-4B** with [PyTRIO](https://docs.pytrio.com/). The repository contains a dataset entry point, a compact training script, and an interactive streaming demo built on PyTRIO's OpenAI-compatible API.

English | [简体中文](README.zh.md)

- **Dataset**: [Qwen4 Emoji Lover 2048](https://huggingface.co/datasets/ShaohonChen/Qwen4-Emoji-Lover-2048)
- **Dataset download**: [scripts/download_dataset.py](scripts/download_dataset.py)
- **Training script**: [scripts/train.py](scripts/train.py)
- **Streaming demo**: [scripts/emoji_chat_demo.py](scripts/emoji_chat_demo.py)
- **Training notes and limitations**: [docs/TRAINING.md](docs/TRAINING.md)

## Quick start

Requires Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Log in to PyTRIO, or set a valid PYTRIO_API_KEY
trio login

# SwanLab is used for training metrics by default
swanlab login

python scripts/train.py
# use the sampler path printed at the end of training
python scripts/emoji_chat_demo.py --model trio://...
```

Training uses PyTRIO and incurs usage costs. The default run is one epoch (256 steps); the script downloads the dataset from Hugging Face into the local cache. Metrics are logged to SwanLab by default; if you do not want to upload them, run `swanlab disabled`.

`scripts/emoji_chat_demo.py` takes the sampler path printed at the end of training via `--model`:

```text
You: 今天工作有点累，能鼓励我一下吗？
Qwen3.5-4B: 辛苦了 🌿 ...
```

Enter `exit` to quit. Available options:

```bash
# Show the model's reasoning
python scripts/emoji_chat_demo.py --model trio://... --show_reasoning

# Deterministic generation
python scripts/emoji_chat_demo.py --model trio://... --temperature 0

# Use the base model
python scripts/emoji_chat_demo.py --model Qwen/Qwen3.5-4B
```

The API key is read from `PYTRIO_API_KEY` first; if it is not set, the demo uses the `~/.pytrio/config.toml` saved by `trio login`. PyTRIO sampler paths have a 24-hour TTL, so run the demo soon after training.

## Dataset

[Qwen4 Emoji Lover 2048](https://huggingface.co/datasets/ShaohonChen/Qwen4-Emoji-Lover-2048) contains 2,048 single-turn chats: a normal answer and an emoji-styled answer for the same prompt, plus the unchanged `reasoning_content`.

| config | Contents |
|---|---|
| `pairs` | Normal answer, emoji answer, and rewrite statistics |
| `sft_emoji` | `messages`: user → emoji assistant |
| `sft_normal` | `messages`: user → normal assistant |
| `dpo_style` | Style preference: `chosen` is the emoji version, `rejected` is the normal version |

```python
from datasets import load_dataset

ds = load_dataset("ShaohonChen/Qwen4-Emoji-Lover-2048", "sft_emoji", split="train")
```

To download the complete snapshot locally (all configs, README, and manifest):

```bash
python scripts/download_dataset.py
# -> data/Qwen4-Emoji-Lover-2048/
```

Use `--output-dir` to choose another directory.

The dataset is licensed under ODC-BY 1.0; see [NOTICE.md](NOTICE.md) for sources and changes. `dpo_style` is only an “emoji style vs. normal style” preference, not a general-purpose quality preference.

## What the training script does

`scripts/train.py` is a roughly 200-line PyTRIO SFT tutorial:

- Loads the `sft_emoji` config from Hugging Face;
- Uses Qwen3.5-4B's native tokenizer (with `enable_thinking=True`) and puts the separate `reasoning_content` inside the assistant's `<think>...</think>` block;
- Reasoning is included as context but has loss weight 0; the loss is computed only on the final answer after `</think>` and `<|im_end|>`;
- Uses LoRA rank 32, seed 42, peak learning rate 1e-4, and cosine decay;
- Shuffles all 2,048 examples and uses 256 fixed-size batches of 8 examples (PyTRIO automatically shards oversized batches and accumulates gradients);
- Runs 256 steps by default (one epoch) and saves the final inference sampler weights;
- Every 5 steps, saves a training-state checkpoint (`save_state`) and sampler weights with the same `step_N` name and logs their paths (72-hour TTL);
- Logs each step's loss, learning rate, batch time, token count, and tokens/s to the terminal with a timestamp and to SwanLab.

The main settings (`EPOCHS`, `LEARNING_RATE`, `BATCH_SIZE`, etc.) are plain constants at the top of the script. Training notes, the earlier 500-row results, and limitations are recorded in [docs/TRAINING.md](docs/TRAINING.md).

## Repository layout

```text
scripts/download_dataset.py   Dataset snapshot downloader
scripts/train.py              Qwen3.5-4B SFT training script
scripts/emoji_chat_demo.py    Streaming demo
docs/TRAINING.md              Training results, parameter changes, and limitations
docs/ODC-BY-1.0.txt           Dataset license
NOTICE.md                     Dataset sources and changes
requirements.txt              Runtime dependencies
```

`data/`, `outputs/`, `analysis/`, and `.venv/` are local data and experiment artifacts and are listed in `.gitignore`.

## License

- Code: [MIT](LICENSE)
- Dataset: [ODC-BY 1.0](docs/ODC-BY-1.0.txt)
- The Qwen3.5-4B model weights are not included in this repository; their license is governed by the model release.
