# Emoji Lover LLM

[English](README.md) | 简体中文

在 **Qwen3.5-4B** 上用 [PyTRIO](https://docs.pytrio.com/) 做一个 Emoji 风格 SFT 小实验。仓库包含数据集入口、简洁的训练脚本，以及一个通过 PyTRIO OpenAI 兼容接口流式输出的交互 demo。

- **数据集**：[Qwen4 Emoji Lover 2048](https://huggingface.co/datasets/ShaohonChen/Qwen4-Emoji-Lover-2048)
- **数据集下载**：[scripts/download_dataset.py](scripts/download_dataset.py)
- **训练脚本**：[scripts/train.py](scripts/train.py)
- **流式 demo**：[scripts/emoji_chat_demo.py](scripts/emoji_chat_demo.py)
- **训练记录与限制**：[docs/TRAINING.md](docs/TRAINING.md)

## 快速开始

需要 Python 3.11+。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 登录 PyTRIO；或直接设置有效的 PYTRIO_API_KEY
trio login

# 默认使用 SwanLab 记录训练指标
swanlab login

python scripts/train.py
# 使用训练结束时打印的 sampler 路径
python scripts/emoji_chat_demo.py --model trio://...
```

训练会调用 PyTRIO 并产生费用。默认训练一个 epoch（256 步）；脚本会把数据集从 Hugging Face 下载到本地缓存。训练指标默认上报到 SwanLab；如果不想上传，可以执行 `swanlab disabled`。

`scripts/emoji_chat_demo.py` 通过 `--model` 接收训练结束时打印的 sampler 路径：

```text
You: 今天工作有点累，能鼓励我一下吗？
Qwen3.5-4B: 辛苦了 🌿 ...
```

输入 `exit` 退出。可用选项：

```bash
# 显示思考过程
python scripts/emoji_chat_demo.py --model trio://... --show_reasoning

# 确定性生成
python scripts/emoji_chat_demo.py --model trio://... --temperature 0

# 使用 base model
python scripts/emoji_chat_demo.py --model Qwen/Qwen3.5-4B
```

API Key 优先读取 `PYTRIO_API_KEY`；未设置时沿用 `trio login` 保存的 `~/.pytrio/config.toml`。PyTRIO sampler 路径有 24 小时 TTL，demo 应在训练结束后尽快运行。

## 数据集

[Qwen4 Emoji Lover 2048](https://huggingface.co/datasets/ShaohonChen/Qwen4-Emoji-Lover-2048) 包含 2,048 条单轮对话：同一个问题的普通回复和 Emoji 风格回复，以及未改动的 `reasoning_content`。

| config | 内容 |
|---|---|
| `pairs` | 原始普通回复、Emoji 回复和改写统计 |
| `sft_emoji` | `messages`：user → Emoji assistant |
| `sft_normal` | `messages`：user → 普通 assistant |
| `dpo_style` | 风格偏好：`chosen` 为 Emoji 版，`rejected` 为普通版 |

```python
from datasets import load_dataset

ds = load_dataset("ShaohonChen/Qwen4-Emoji-Lover-2048", "sft_emoji", split="train")
```

下载完整 snapshot（所有 config、README 和 manifest）到本地：

```bash
python scripts/download_dataset.py
# -> data/Qwen4-Emoji-Lover-2048/
```

可用 `--output-dir` 指定其他目录。

数据集使用 ODC-BY 1.0；来源与修改说明见 [NOTICE.md](NOTICE.md)。`dpo_style` 只是“Emoji 风格 vs 普通风格”的偏好，不是通用质量偏好金标准。

## 训练脚本做了什么

`scripts/train.py` 是一个约 200 行的 PyTRIO SFT 教学示例：

- 读取 Hugging Face 上的 `sft_emoji` config；
- 用 Qwen3.5-4B 原生 tokenizer（`enable_thinking=True`）渲染对话，把单独的 `reasoning_content` 放入 assistant 的 `<think>...</think>` 块；
- reasoning 只作为上下文，loss 权重为 0，只对 `</think>` 之后的最终回答和 `<|im_end|>` 计算 loss；
- 使用 LoRA rank 32、seed 42、peak learning rate 1e-4 和 cosine decay；
- 打乱全部 2,048 条数据，拆成 256 个固定 8 条的 batch（超过 token 限制时由 PyTRIO 自动拆分并累积梯度）；
- 默认训练 256 步（1 个 epoch），最后保存推理用 sampler 权重；
- 每 5 步用相同的 `step_N` 名字保存训练 state（`save_state`）和 sampler 权重，并把路径打印到日志中（72 小时 TTL）；
- 每个 step 的 loss、学习率、batch 时间、token 数和 tokens/s 会带时间戳输出到终端，并上报到 SwanLab。

主要设置（`EPOCHS`、`LEARNING_RATE`、`BATCH_SIZE` 等）都是脚本顶部的普通常量。训练记录、之前 500 条版本的结果和限制见 [docs/TRAINING.md](docs/TRAINING.md)。

## 仓库结构

```text
scripts/download_dataset.py   数据集下载脚本
scripts/train.py              Qwen3.5-4B SFT 训练脚本
scripts/emoji_chat_demo.py    流式生成 demo
docs/TRAINING.md              训练结果、参数调整和限制
docs/ODC-BY-1.0.txt           数据集许可证
NOTICE.md                     数据集来源与修改说明
requirements.txt              运行依赖
```

`data/`、`outputs/`、`analysis/` 和 `.venv/` 是本地的数据和实验产物，已加入 `.gitignore`。

## License

- 代码：[MIT](LICENSE)
- 数据集：[ODC-BY 1.0](docs/ODC-BY-1.0.txt)
- Qwen3.5-4B 的模型权重不包含在本仓库中，其许可证以模型发布页为准。
