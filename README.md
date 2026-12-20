# Emoji Lover LLM

A small emoji-style SFT experiment on **Qwen4-35B-A3B** with [PyTRIO](https://docs.pytrio.com/). The repository contains a dataset entry point, a compact training script, and an interactive streaming demo built on PyTRIO's OpenAI-compatible API.

English | [简体中文](README.zh.md)

- **Dataset**: [Qwen4 Emoji Lover 500](https://huggingface.co/datasets/ShaohonChen/Qwen4-Emoji-Lover-500)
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
python scripts/emoji_chat_demo.py
```

Training uses PyTRIO and incurs usage costs. The default run is one epoch (16 steps); the script downloads the dataset from Hugging Face into the local cache and writes the loss log and `run_info.json` to `outputs/qwen4_emoji_sft/`. Metrics are logged to SwanLab by default; if you do not want to upload them, run `swanlab disabled`.

`scripts/emoji_chat_demo.py` reads the sampler path from `outputs/qwen4_emoji_sft/run_info.json` by default:

```text
You: 今天工作有点累，能鼓励我一下吗？
Qwen4: 辛苦了 🌿 ...
```

Enter `exit` to quit. Available options:

```bash
# Show the model's reasoning
python scripts/emoji_chat_demo.py --show_reasoning

# Deterministic generation
python scripts/emoji_chat_demo.py --temperature 0

# Use another sampler path or the base model
python scripts/emoji_chat_demo.py --model Qwen/Qwen4-35B-A3B
```

The API key is read from `PYTRIO_API_KEY` first; if it is not set, the demo uses the `~/.pytrio/config.toml` saved by `trio login`. PyTRIO sampler paths have a 24-hour TTL, so run the demo soon after training.

## Dataset

[Qwen4 Emoji Lover 500](https://huggingface.co/datasets/ShaohonChen/Qwen4-Emoji-Lover-500) contains 500 single-turn chats: a normal answer and an emoji-styled answer for the same prompt, plus the unchanged `reasoning_content`.

| config | Contents |
|---|---|
| `pairs` | Normal answer, emoji answer, and rewrite statistics |
| `sft_emoji` | `messages`: user → emoji assistant |
| `sft_normal` | `messages`: user → normal assistant |
| `dpo_style` | Style preference: `chosen` is the emoji version, `rejected` is the normal version |

```python
from datasets import load_dataset

ds = load_dataset("ShaohonChen/Qwen4-Emoji-Lover-500", "sft_emoji", split="train")
```

The dataset is licensed under ODC-BY 1.0; see [NOTICE.md](NOTICE.md) for sources and changes. `dpo_style` is only an “emoji style vs. normal style” preference, not a general-purpose quality preference.

## What the training script does

`scripts/train.py` is a roughly 200-line PyTRIO SFT tutorial:

- Loads the `sft_emoji` config from Hugging Face;
- Uses Qwen4's native tokenizer and puts the separate `reasoning_content` inside the assistant's `<think>...</think>` block;
- Uses `reasoning_effort="high"`; reasoning is included as context but has loss weight 0. The loss is computed only on the final answer after `</think>` and `<|im_end|>`;
- Uses LoRA rank 32, seed 42, peak learning rate 1e-4, and cosine decay;
- Shuffles all 500 examples and uses fixed 32-example batches (the last batch has 20 examples), making 16 batches per epoch;
- Runs 16 steps by default (one epoch) and saves the final inference sampler weights;
- Prints `batch_seconds`, `batch_tokens`, and `tokens_per_second` for every step in the terminal and in `training_log.jsonl`;
- Reports `train/loss`, learning rate, epoch, batch time, token count, and tokens/s to SwanLab by default.

The main settings (`EPOCHS`, `LEARNING_RATE`, `BATCH_SIZE`, etc.) are plain constants at the top of the script. Training results, loss, and limitations are recorded in [docs/TRAINING.md](docs/TRAINING.md): a single epoch produced some emoji-style transfer, but it is not consistent yet; some technical answers still do not use emoji.

## Repository layout

```text
scripts/train.py              Qwen4 SFT training script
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
- The Qwen4-35B-A3B model weights are not included in this repository; their license is governed by the model release.
