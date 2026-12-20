# Training notes: Qwen4-35B-A3B Emoji SFT

This page records the experiment behind the code in [`scripts/train.py`](../scripts/train.py).

> The recorded run used an earlier batching rule with a 16-example cap (65
> batches) and supervised the full assistant turn, followed by an exploratory
> answer-only continuation. The current script balances the 498 examples into
> 48 nearly full batches under the same 40,960-token budget (40,018–40,348
> tokens per batch), defaults to 48 steps, and supervises only the final answer
> after `</think>` (reasoning has loss weight 0). The results below are from
> the recorded run.

## Data

- Dataset: [`ShaohonChen/Qwen4-Emoji-Lover-500`](https://huggingface.co/datasets/ShaohonChen/Qwen4-Emoji-Lover-500), config `sft_emoji`.
- The original 500 rows are single-turn chats. `reasoning_content` is stored separately from `messages`.
- Two very long examples were skipped: 30,734 tokens (`val500_0213`) and 28,210 tokens (`val500_0162`). The first repeatedly made a PyTRIO training event fail; the second was skipped as a safety margin. 498 examples remain; the recorded run formed 65 batches, while the current balancing script forms 48.

## Training setup for the recorded run

- Base model: `Qwen/Qwen4-35B-A3B`
- Tokenizer: Qwen4's native tokenizer via `apply_chat_template(..., tokenize=True)`
- Thinking mode: `reasoning_effort="high"`, `preserve_thinking=True`
- LoRA rank: 32; seed: 42
- Peak learning rate: 1e-4, with a cosine decay
- Old batching rule: at most 16 examples and 40,960 input tokens
- One pass: 65 steps over 498 examples

The script puts the separate `reasoning_content` into the assistant message.
Qwen4 renders it inside `<think>...</think>`. In the current simplified script,
reasoning is context only: weight is 0 through `</think>`, and 1 only for the
final answer and `<|im_end|>`. The recorded run initially supervised the full
assistant turn; a later answer-only continuation was its final training stage.

Earlier experiments changed a few details from the previous Qwen3.8-27B setup:

- Random 32-example batches and 256 steps caused PyTRIO training-event failures,
  so training uses token-bounded batches and a shorter run.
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
