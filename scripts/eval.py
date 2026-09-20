from evalscope import run_task
from evalscope.config import TaskConfig
import os
import dotenv

dotenv.load_dotenv()

task_cfgs = TaskConfig(
    model="trio://run_gtemk7lg93p8/sampler_weights/origin-model", # 我训练的模型
    api_url="https://pytrio.com/api/openai/v1",
    api_key=os.getenv("PYTRIO_API_KEY"),  # 填入PyTRIO密钥
    datasets=["iquiz"], # 评估数据集，"aime26", "iquiz"
    timeout=30,
    limit=10,
)
results = run_task(task_cfgs)
print(results)
