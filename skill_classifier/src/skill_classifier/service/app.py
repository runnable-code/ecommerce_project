"""独立的技能码推理服务。

启动（在 skill_classifier 目录下）：
    PYTHONPATH=src uvicorn skill_classifier.service.app:app --host 0.0.0.0 --port 8003

环境变量：
    SKILL_CLASSIFIER_CONFIG  配置文件路径，默认 configs/serve.yaml
"""

import asyncio
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, Header, HTTPException, Request, status
from pydantic import BaseModel, Field

from ..inference.predictor import SkillPredictor


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, description="用户当前消息")
    context: str | None = Field(default=None, description="最近一轮对话上下文，可选")
    conversation_id: str | None = None
    trace_id: str | None = None


class PredictResponse(BaseModel):
    skill_code: str
    confidence: float
    model_version: str
    latency_ms: int
    raw_text: str


def _load_config() -> dict[str, Any]:
    config_path = Path(os.getenv("SKILL_CLASSIFIER_CONFIG", "configs/serve.yaml"))
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = _load_config()
    app.state.config = config
    app.state.predictor = SkillPredictor(
        base_model=config["base_model"],
        adapter_path=config.get("adapter_path"),
        device=config.get("device", "auto"),
        max_new_tokens=int(config.get("max_new_tokens", 12)),
    )
    yield


app = FastAPI(title="Skill Classifier Service", lifespan=lifespan)


@app.get("/health")
async def health(request: Request) -> dict[str, Any]:
    config = request.app.state.config
    return {
        "status": "ok",
        "model_version": config.get("model_version", "unknown"),
        "base_model": config["base_model"],
        "adapter_path": config.get("adapter_path"),
    }


@app.post("/internal/v1/skill/predict", response_model=PredictResponse)
async def predict(
    payload: PredictRequest,
    request: Request,
    token: str | None = Header(default=None, alias="X-Internal-Service-Token"),
) -> PredictResponse:
    config = request.app.state.config
    if token != config.get("internal_token", "customer-internal-token"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="无效的内部访问令牌")

    started_at = time.perf_counter()
    prediction = await asyncio.to_thread(
        request.app.state.predictor.predict,
        payload.text,
        payload.context,
    )
    latency_ms = int((time.perf_counter() - started_at) * 1000)
    return PredictResponse(
        skill_code=prediction.skill_code,
        confidence=round(prediction.confidence, 6),
        model_version=str(config.get("model_version", "unknown")),
        latency_ms=latency_ms,
        raw_text=prediction.raw_text,
    )
