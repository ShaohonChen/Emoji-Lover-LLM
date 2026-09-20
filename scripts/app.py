import json
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from openai import OpenAI
from pydantic import BaseModel, Field

BASE_URL = "https://pytrio.com/api/openai/v1"
DEFAULT_MODEL_PATH = "Qwen/Qwen3.8-27B"
ROOT = Path(__file__).resolve().parent

app = FastAPI(title="PyTRIO 推理工作台")


class ChatRequest(BaseModel):
    api_key: str = Field(min_length=1)
    model_path: str = Field(DEFAULT_MODEL_PATH, min_length=1)
    messages: list[dict[str, str]] = Field(min_length=1)
    max_tokens: int = Field(1024, ge=1, le=32768)
    temperature: float = Field(0.7, ge=0, le=2)
    top_p: float = Field(0.9, ge=0, le=1)
    top_k: int = Field(50, ge=0, le=1000)
    enable_thinking: bool = True
    reasoning_effort: str = Field("xhigh", pattern="^(xhigh|medium|low)$")
    preserve_thinking: bool = True


def sse(event_type: str, **payload: object) -> str:
    data = {"type": event_type, **payload}
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def stream_completion(request: ChatRequest) -> Iterator[str]:
    extra_body: dict[str, object] = {"top_k": request.top_k}
    chat_template_kwargs = {
        "enable_thinking": request.enable_thinking,
        "preserve_thinking": request.preserve_thinking,
    }

    try:
        client = OpenAI(base_url=BASE_URL, api_key=request.api_key.strip())
        stream = client.chat.completions.create(
            model=request.model_path.strip(),
            messages=request.messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            reasoning_effort=request.reasoning_effort,
            extra_body={
                **extra_body,
                "chat_template_kwargs": chat_template_kwargs,
            },
            stream=True,
        )
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            reasoning = getattr(delta, "reasoning", None) or getattr(
                delta, "reasoning_content", None
            )
            if reasoning:
                yield sse("reasoning", text=reasoning)
            if delta.content:
                yield sse("content", text=delta.content)
        yield sse("done")
    except Exception as exc:
        yield sse("error", message=str(exc))


@app.get("/")
def homepage() -> FileResponse:
    return FileResponse(ROOT / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/chat")
def chat(request: ChatRequest) -> StreamingResponse:
    if not request.api_key.strip():
        raise HTTPException(status_code=400, detail="TRIO API Key 不能为空")
    return StreamingResponse(
        stream_completion(request),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
