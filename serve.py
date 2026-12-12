"""FastAPI demo SKELETON (untested). Loads the base model + your adapter on CPU.
Run: pip install fastapi uvicorn transformers peft torch && uvicorn serve:app --port 8000
SAFETY: the returned SQL is NOT executed here. Review it before running anywhere, and only run SELECTs on sample data."""
import re
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
ADAPTER = "YOUR_HF_USERNAME/qwen25coder-text2sql-qlora"   # <- your adapter repo
SYSTEM = "You are a text-to-SQL assistant. Given a database schema and a question, reply with exactly one SQL query and nothing else."

tok = AutoTokenizer.from_pretrained(BASE)
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32), ADAPTER).eval()
app = FastAPI(title="Text-to-SQL (QLoRA)")

class Ask(BaseModel):
    schema_sql: str
    question: str

@app.post("/sql")
def sql(req: Ask):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Schema:\n{req.schema_sql}\n\nQuestion: {req.question}"}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=200, do_sample=False)
    text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    text = re.sub(r"```(?:sql)?|```", "", text).strip()
    if not text.lower().lstrip().startswith("select"):
        raise HTTPException(422, "Model did not return a SELECT statement; refusing to pass it on.")
    return {"sql": text}
