import math
import random
import asyncio
from dataclasses import dataclass, asdict, fields
import argparse
import time

import datasets
import numpy as np
import swanlab
import pytrio


#############
# 配置类（极简版）
#############
@dataclass
class Config:
    # 数据配置
    data_file: str = "./data/train.json"
    max_length: int = 4096
    # 模型配置
    model_name: str = "Qwen/Qwen3.8-27B"
    lora_rank: int = 32
    # 训练配置
    seed: int = 42
    batch_size: int = 32
    learning_rate: float = 1e-4
    max_steps: int = 256
    # 保存与评估
    save_steps: int = 25
    checkpoint_ttl_seconds: int = 24 * 60 * 60
    eval_steps: int = 0


def parse_args() -> Config:
    """解析命令行参数"""
    parser = argparse.ArgumentParser()
    for field in fields(Config):
        parser.add_argument(f"--{field.name}", default=field.default, type=field.type)
    return Config(**vars(parser.parse_args()))


#############
# 数据处理函数
#############
def process_example(example, tokenizer):
    reasoning_effort = random.choice(["xhigh", "medium", "low"])    # for Qwen3.8
    messages = example["messages"]
    prompt_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, reasoning_effort=reasoning_effort)
    completion_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, reasoning_effort=reasoning_effort)[len(prompt_text):]
    prompt_tokens = tokenizer.encode(prompt_text)
    completion_tokens = tokenizer.encode(completion_text)
    prompt_weights = [0] * len(prompt_tokens)
    completion_weights = [1] * len(completion_tokens)
    tokens = prompt_tokens + completion_tokens
    weights = prompt_weights + completion_weights
    input_tokens = tokens[:-1]
    target_tokens = tokens[1:]
    weights = weights[1:]
    return pytrio.Datum(
        model_input=pytrio.ModelInput.from_ints(tokens=input_tokens),
        loss_fn_inputs={
            "weights": np.asarray(weights, dtype=np.float32),
            "target_tokens": np.asarray(target_tokens, dtype=np.int32),
        },
    )


#############
# 核心训练主函数
#############
def main():
    # 初始化配置
    config = parse_args()
    random.seed(config.seed)
    swanlab.init(
        experiment_name=f"{config.model_name}-r{config.lora_rank}-B{config.batch_size}-LR{config.learning_rate}",
        config=asdict(config),
    )
    # 初始化pytrio客户端
    service_client = pytrio.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model=config.model_name, rank=config.lora_rank, seed=config.seed
    )
    tokenizer = training_client.get_tokenizer()
    # 读取数据集
    train_dataset = datasets.load_dataset(
        "json", data_files=config.data_file, split="train"
    )
    print(f"训练集大小: {len(train_dataset)}")
    # 训练主循环
    print("开始训练...")
    total_token_num = 0
    loop_start_time = time.time()
    train_start_time = loop_start_time
    for step in range(config.max_steps):

        # ===================== 获取训练批次 =====================
        batch_start = step * config.batch_size
        batch_data = [
            train_dataset[(batch_start + offset) % len(train_dataset)]
            for offset in range(config.batch_size)
        ]
        batch = [process_example(item, tokenizer) for item in batch_data]
        # ===================== 前向+反向传播 =====================
        fwd_bwd_future = training_client.forward_backward(batch)
        # ===================== 计算学习率+参数更新 =====================
        lr_scale = 0.5 * (1 + math.cos(math.pi * step / config.max_steps))
        current_lr = config.learning_rate * lr_scale
        optim_params = pytrio.AdamParams(learning_rate=current_lr)
        optim_future = training_client.optim_step(optim_params)
        fwd_bwd_result = fwd_bwd_future.result()
        optim_result = optim_future.result()

        # ===================== 指标计算 & SwanLab记录 =====================
        batch_token_num = sum(len(item.model_input) + 1 for item in batch)
        batch_weights = sum(sum(item.loss_fn_inputs["weights"].data) for item in batch)
        train_epoch = step * config.batch_size / len(train_dataset)
        total_token_num += batch_token_num
        estimate_time = (time.time() - train_start_time) / (step + 1) * (config.max_steps - step - 1)

        swanlab.log(
            {
                "train/loss": fwd_bwd_result.metrics["loss_sum"] / batch_weights,
                "train/learning_rate": current_lr,
                "train/train_epoch": train_epoch,
                "dataset/num_tokens_in_batch": batch_token_num,
                "dataset/num_weights_in_batch": batch_weights,
                "cost/total_token_num": total_token_num,
                "cost/loop_time": time.time() - loop_start_time,
            },
            step=step,
        )
        print(
            f"Step {step}: Loss={fwd_bwd_result.metrics['loss_sum']/batch_weights:.4f}, LR={current_lr:.4e}, Epoch={train_epoch:.4f}, Loop Time={time.time() - loop_start_time:.4f}, Estimate Time={estimate_time:.4f}"
        )
        loop_start_time = time.time()
        # ===================== 保存模型 =====================
        if config.save_steps > 0 and (step + 1) % config.save_steps == 0 or step == config.max_steps - 1:
            checkpoint_name = f"{step + 1:05d}"
            checkpoint = training_client.save_state(
                name=checkpoint_name,
                ttl_seconds=config.checkpoint_ttl_seconds,
            ).result()
            swanlab.log(
                {"checkpoints/state_path": swanlab.Text(checkpoint.path, caption="state_dict")}, step=step
            )
            print(f"已保存训练状态: {checkpoint.path}")
            sample_weight = training_client.save_weights_for_sampler(
                name=checkpoint_name,
                ttl_seconds=config.checkpoint_ttl_seconds,
            ).result()
            print(f"已保存采样模型: {sample_weight.path}")
            swanlab.log(
                {"checkpoints/save_path": swanlab.Text(sample_weight.path, caption="sampler")}, step=step
            )
    swanlab.finish()
    print("🏁 训练完成！")


if __name__ == "__main__":
    main()
