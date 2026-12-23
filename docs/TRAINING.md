# Training notes: Emoji SFT experiments

This page records the experiment behind the code in [`scripts/train.py`](../scripts/train.py).

> The recorded run below is the earlier 500-example Qwen4-35B-A3B experiment.
> It used an earlier batching rule (65 batches) and supervised the full
> assistant turn, followed by an exploratory answer-only continuation.
> The current simplified script defaults to Qwen3.5-4B, loads the 2,048-example
> dataset with fixed 8-example batches (256 batches per
> epoch), and supervises only the final answer after `</think>` (reasoning has
> loss weight 0). The current script reports metrics to SwanLab by default.

## Model compatibility

[`scripts/train.py`](../scripts/train.py) defaults to `Qwen/Qwen3.5-4B`.
`Qwen/Qwen4-35B-A3B` is selectable by changing `QWEN_EMOJI_MODEL`. All 2,048
rows fit both models' context limits (maximum 32,461 tokens), so no other
training setting needs to change and no separate script is needed. The
PyTRIO SDK shards a batch that exceeds its token limit and accumulates
gradients automatically, so the script does not do token-based batch packing.

Both tokenizers put `reasoning_content` inside `<think>...</think>` and
encode `</think>` as the single token `248069`, so the same answer-only loss
mask works. Qwen4 accepts `reasoning_effort="high"` and
`preserve_thinking=True`; Qwen3.5's template accepts and ignores those
arguments. The script passes `enable_thinking=True` for both, which keeps
Qwen4's effective effort at `high` and makes Qwen3.5's thinking mode explicit
(it is also the default). Qwen3.5's `apply_chat_template(tokenize=True)`
returns a `BatchEncoding` unless `return_dict=False`, so the script passes
that too.

A 2-step validation smoke with `Qwen/Qwen3.5-4B` (`run_iyqz5gqb4lhq`) ran on
the same `sft_emoji` data: loss 1.7878 → 1.4892 and a saved sampler at
`trio://run_iyqz5gqb4lhq/sampler_weights/final`. It used 2,047 examples
because that smoke ran before `lover2048_1020` was regenerated; after the
data fix all 2,048 rows fit under 32,768 tokens. PyTRIO reported
`max_batch_size=1024`, `max_tokens_per_request=262144`, and
`max_seq_len=65536` for Qwen3.5-4B. This is a relatively small validation model:
the dataset was synthesized with Qwen4-35B-A3B, and there is no
Qwen3.5-35B-A3B (at validation time `trio models` listed `Qwen/Qwen3.5-4B`,
`Qwen/Qwen3.5-4B:peft:256k`, `Qwen/Qwen3.8-27B`, and
`Qwen/Qwen4-35B-A3B`).

## Checkpoints

The script saves both a resumable training-state checkpoint and sampler
weights every 5 completed optimizer steps: `step_5`, `step_10`, ... (51
checkpoints for a 256-step run). It calls `save_state(name=...)` and
`save_weights_for_sampler(name=...)` with a 72-hour TTL. Their paths are printed
by the logger; no local `run_info.json` is written. The `final` sampler is
saved after the last step as before.

## Data

- Dataset: [`ShaohonChen/Qwen4-Emoji-Lover-500`](https://huggingface.co/datasets/ShaohonChen/Qwen4-Emoji-Lover-500), config `sft_emoji`.
- The original 500 rows are single-turn chats. `reasoning_content` is stored separately from `messages`.
- The recorded run skipped two very long examples: 30,734 tokens (`val500_0213`) and 28,210 tokens (`val500_0162`).

## Training setup for the recorded run

- Base model: `Qwen/Qwen4-35B-A3B`
- Tokenizer: Qwen4's native tokenizer via `apply_chat_template(..., tokenize=True)`
- Thinking mode: `reasoning_effort="high"`, `preserve_thinking=True`
- LoRA rank: 32; seed: 42
- Peak learning rate: 1e-4, with a cosine decay
- Recorded batching rule: at most 16 examples and 40,960 input tokens
- One pass: 65 steps over 498 examples

The script puts the separate `reasoning_content` into the assistant message.
Qwen4 renders it inside `<think>...</think>`. In the current simplified script,
reasoning is context only: weight is 0 through `</think>`, and 1 only for the
final answer and `<|im_end|>`. The recorded run initially supervised the full
assistant turn; a later answer-only continuation was its final training stage.

Earlier experiments changed a few details from the previous Qwen3.8-27B setup:

- The recorded run used a token-bounded batching rule and a shorter run after an
  early trial failed at a much larger configuration. The current tutorial
  script uses fixed-size example batches.
- The old random `reasoning_effort` values included `medium`, which Qwen4 does
  not accept. The data was generated with the default `high` effort.
- Tokenization is done with Qwen4's chat template directly, rather than by
  slicing rendered strings and calling `.encode()`.

## Results

1. Full assistant-turn SFT: 65 steps (one pass over 498 examples). Mean loss
   was 0.4919; the first 8 steps averaged 0.5067 and the last 8 averaged 0.4762.
2. An exploratory continuation then used 32 answer-only steps (loss computed
   only for the final answer) starting from the step-65 state. Mean loss was
   0.3438. The final sampler path from that temporary run was
   `trio://run_7jd2skq7qdiz/sampler_weights/00097`. PyTRIO checkpoints have a
   24-hour TTL and are not a permanent model release.

The temporary final sampler was evaluated with the streaming demo at
`temperature=0` on four general prompts. The base model used no emoji in those
responses, while the fine-tuned model added one in 2 of 4. Examples:

| | Response |
|---|---|
| Base | 欢迎你，很高兴在这里遇见你——愿这次对话让你有所收获、也感到轻松。 |
| Fine-tuned | 欢迎你，很高兴在这里遇见你 🌟 |
| Fine-tuned | 辛苦了 🌿 ... |

At the demo default `temperature=0.7`, the welcome and encouragement prompts
also contained emoji. Technical prompts in the same small sample did not.

## Limitations and next steps

- The style shift is real but not uniform. One epoch was not enough to
  reproduce the emoji density of the training data; technical prompts often
  still have no emoji.
- The loss did not show a clear downward trend over the single full-turn pass.
  More epochs at a lower peak learning rate, or further answer-only training,
  are reasonable next experiments.
- No human quality ratings or safety audit were done for the SFT experiment.
