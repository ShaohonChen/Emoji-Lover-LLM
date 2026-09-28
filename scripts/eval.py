from evalscope import run_task
from evalscope.config import TaskConfig, GenerateConfig
import os
import dotenv

dotenv.load_dotenv()

task_cfgs = TaskConfig(
    model="trio://run_5t4kr88uuj96/sampler_weights/00256", # 我训练的模型
    api_url="https://pytrio.com/api/openai/v1",
    api_key=os.getenv("PYTRIO_API_KEY"),  # 填入PyTRIO密钥
    # model="qwen3.8-27b",
    # api_url="https://llm-w19emjxr2za7v6zf.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    # api_key=os.getenv("DASHSCOPE_API_KEY"),  # 填入DashScope密钥
    datasets=["aime26"], # 评估数据集，"aime26", "iquiz"
    timeout=300,
    stream=True,
    limit=4,
)
results = run_task(task_cfgs)
print(results)
