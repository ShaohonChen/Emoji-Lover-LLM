# PyTRIO 推理工作台

这是一个基于 FastAPI + 单页 HTML 的轻量前端，用于通过 PyTRIO 的 OpenAI 兼容接口测试模型推理表现。

## 启动

```bash
pip install -r requirements.txt
.venv/bin/uvicorn app:app --reload
```

打开终端提示的本地地址，在左侧填入 TRIO API Key。`MODEL_PATH` 默认是 `Qwen/Qwen3.8-27B`，也可以填写自己的权重路径或基模名称。

也可以提前设置 API Key：

```bash
export TRIO_API_KEY="你的 TRIO API Key"
.venv/bin/uvicorn app:app --reload
```

应用会保留当前会话的多轮上下文，并使用流式响应逐步显示模型输出。前端还支持 Qwen3.8 的思维控制参数：

- `enable_thinking`：开启或关闭思维模式
- `reasoning_effort`：`xhigh`、`medium`、`low`
- `preserve_thinking`：是否保留历史消息中的思维上下文

其中 `reasoning_effort` 作为顶层请求参数发送，另外两个参数通过 `chat_template_kwargs` 发送。

## 验证 `enable_thinking` 默认行为

运行独立验证脚本会依次请求：未指定 `enable_thinking`、显式设为 `True`、显式设为 `False`，并检查响应中的 reasoning 字段和 `<think>` 标签：

```bash
pip install -r requirements.txt
TRIO_API_KEY="你的临时 API Key" python3 verify_openai_thinking.py
```

也可以通过参数指定模型：

```bash
python3 verify_openai_thinking.py --api-key "$TRIO_API_KEY" --model Qwen/Qwen3.5-4B
```
