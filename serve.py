"""FastAPI demo serving Qwen2.5-Coder-1.5B-Instruct + QLoRA text-to-SQL adapter on CPU.

Run locally:
    pip install -r requirements-serve.txt torch
    ADAPTER_ID=Thimmareddy/qwen25coder-text2sql-qlora uvicorn serve:app --port 8000

SAFETY: Returned SQL is NEVER executed by this service. Always review generated SQL
before running anywhere, and only run SELECT queries on non-production sample data.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from functools import lru_cache
import os
import re
from typing import Any

from fastapi import FastAPI, HTTPException
from peft import PeftModel
from pydantic import BaseModel, Field
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
ADAPTER_ID = os.getenv("ADAPTER_ID", "Thimmareddy/qwen25coder-text2sql-qlora")
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "200"))

SYSTEM_PROMPT = (
    "You are a text-to-SQL assistant. Given a database schema and a question, "
    "reply with exactly one SQL query and nothing else."
)


def extract_select_sql(raw_text: str) -> str:
    """Clean model output and enforce a single SELECT-only SQL statement."""
    text = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.S)
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.S | re.I)
    if fenced:
        text = fenced.group(1)

    text = text.strip()
    if not text:
        raise ValueError("Model returned an empty response.")

    statements = [part.strip() for part in text.split(";") if part.strip()]
    if len(statements) != 1:
        raise ValueError("Refusing multi-statement output; expected a single SELECT query.")

    stmt = statements[0]
    if not re.match(r"^select\b", stmt, flags=re.I):
        raise ValueError("Model did not return a SELECT statement; refusing to pass it on.")

    return f"{stmt};"


@lru_cache(maxsize=1)
def load_model_bundle() -> tuple[Any, Any]:
    """Load tokenizer and PEFT-adapted causal LM lazily on CPU."""
    if not ADAPTER_ID or ADAPTER_ID.startswith("YOUR_HF_USERNAME/"):
        raise RuntimeError(
            "Set ADAPTER_ID environment variable (or update ADAPTER_ID in serve.py) "
            "to your published Hugging Face adapter repository."
        )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_ID).eval()
    return tokenizer, model


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Optionally warm the model at startup when PRELOAD_MODEL=1 is set."""
    if os.getenv("PRELOAD_MODEL", "0") == "1":
        load_model_bundle()
    yield


app = FastAPI(
    title="Text-to-SQL (QLoRA)",
    description="CPU FastAPI demo for Qwen2.5-Coder-1.5B-Instruct QLoRA text-to-SQL adapter.",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    """Input schema DDL and natural-language question."""

    schema_sql: str = Field(..., min_length=1, description="SQL CREATE TABLE/VIEW statements.")
    question: str = Field(..., min_length=1, description="Natural-language question to translate.")


class SqlResponse(BaseModel):
    """Generated SELECT-only SQL response."""

    sql: str


@app.get("/health")
def health() -> dict[str, str]:
    """Return service readiness metadata without triggering model download."""
    return {
        "status": "ok",
        "base_model": BASE_MODEL,
        "adapter_id": ADAPTER_ID,
    }


@app.post("/sql", response_model=SqlResponse)
def generate_sql(req: AskRequest) -> SqlResponse:
    """Generate a single SELECT query from schema DDL and a user question."""
    try:
        tokenizer, model = load_model_bundle()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Schema:\n{req.schema_sql.strip()}\n\nQuestion: {req.question.strip()}",
        },
    ]
    encoded = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    input_ids = encoded if isinstance(encoded, torch.Tensor) else encoded["input_ids"]
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=pad_token_id,
        )

    raw_reply = tokenizer.decode(
        output_ids[0][input_ids.shape[1] :],
        skip_special_tokens=True,
    )
    try:
        sql = extract_select_sql(raw_reply)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return SqlResponse(sql=sql)
