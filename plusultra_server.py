#!/usr/bin/env python3
"""
PlusUltra OpenAI-Compatible API Server (FastAPI + Unsloth)
Deploy on a free Hugging Face ZeroGPU Space, Modal, or Kaggle/Colab tunnel.
Set PLUSULTRA_API_KEY and PLUSULTRA_MODEL_PATH as environment variables.

Run locally or on a GPU host:
  export PLUSULTRA_API_KEY="pu_live_your_key_here"
  export PLUSULTRA_MODEL_PATH="/kaggle/working/qwen3-8b-super-coder-lora"
  uvicorn plusultra_server:app --host 0.0.0.0 --port 7860
"""

import os
import time
import uuid
from typing import Any, List, Optional, Union

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

API_KEY = os.environ.get("PLUSULTRA_API_KEY", "pu_live_change_me")
MODEL_PATH = os.environ.get("PLUSULTRA_MODEL_PATH", "NetherMite/qwen3-8b-super-coder-lora")
MODEL_ALIAS = os.environ.get("PLUSULTRA_MODEL_ALIAS", "plusultra-8b")

app = FastAPI(title="PlusUltra OpenAI-Compatible API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_tokenizer = None


def load_model():
    global _model, _tokenizer
    if _model is None:
        from unsloth import FastLanguageModel

        _model, _tokenizer = FastLanguageModel.from_pretrained(
            model_name=MODEL_PATH,
            max_seq_length=3072,
            dtype=None,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(_model)
    return _model, _tokenizer


def verify_key(authorization: Optional[str] = Header(default=None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer API key")
    token = authorization.split(" ", 1)[1].strip()
    if token != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid PlusUltra API key")


class ChatMessage(BaseModel):
    role: str
    content: Union[str, List[Any]]


class ChatRequest(BaseModel):
    model: str = MODEL_ALIAS
    messages: List[ChatMessage]
    temperature: float = 0.6
    max_tokens: int = 512


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_ALIAS, "source": MODEL_PATH}


@app.get("/v1/models", dependencies=[Depends(verify_key)])
def list_models():
    return {
        "object": "list",
        "data": [{"id": MODEL_ALIAS, "object": "model", "owned_by": "NetherMite"}],
    }


@app.post("/v1/chat/completions", dependencies=[Depends(verify_key)])
def chat_completions(req: ChatRequest):
    model, tokenizer = load_model()
    formatted_msgs = []
    for m in req.messages:
        if isinstance(m.content, str):
            text = m.content
        else:
            text = " ".join(p.get("text", "") for p in m.content if isinstance(p, dict) and p.get("type") == "text")
        formatted_msgs.append({"role": m.role, "content": text})

    inputs = tokenizer.apply_chat_template(
        formatted_msgs,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to("cuda")

    outputs = model.generate(
        input_ids=inputs,
        max_new_tokens=req.max_tokens,
        temperature=max(req.temperature, 0.01),
        top_p=0.9,
        do_sample=req.temperature > 0,
    )
    reply = tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True)

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }
        ],
    }
