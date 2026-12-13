---
library_name: peft
base_model: Qwen/Qwen2.5-Coder-1.5B-Instruct
datasets:
  - gretelai/synthetic_text_to_sql
language:
  - en
license: apache-2.0
pipeline_tag: text-generation
tags:
  - text-to-sql
  - qlora
  - lora
  - qwen2.5-coder
  - unsloth
---

# Qwen2.5-Coder-1.5B-Instruct QLoRA Text-to-SQL Adapter

LoRA adapter fine-tuned with 4-bit QLoRA (Unsloth + TRL) on a `20,000`-row leak-checked subset of [`gretelai/synthetic_text_to_sql`](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) to generate single SQL queries from `CREATE` schemas and natural-language questions.

## Model Details
- **Base model**: [`Qwen/Qwen2.5-Coder-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) (`Apache-2.0`)
- **Adapter type**: QLoRA (4-bit NF4 base, `r=16`, `lora_alpha=16`, `lora_dropout=0`, target modules `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`; `18,464,768` trainable parameters / `1.18%` of `1,562,179,072`)
- **Training setup**: `N_TRAIN = 20,000` (5 held-out domains excluded), `MAX_SEQ = 2048`, `lr = 2e-4`, `adamw_8bit`, effective batch size `16` (`4 x 4`, `packing=False`), `1` epoch, response-only loss masking, `SEED = 3407`
- **Hardware**: Free Google Colab Tesla T4 (`15.6 GB`), `9.9 GB` peak GPU memory reserved, `27.5 min` runtime (resumed at step `275` of `1,250` from an earlier `3k` checkpoint)

## Intended Use & Limitations
- **Intended use**: Narrow text-to-SQL prototyping and portfolio/benchmark demonstration on small schemas (`CREATE TABLE` / `CREATE VIEW`).
- **Out-of-scope / safety**: **Not for production databases.** Model outputs can hallucinate tables, columns, or dialect-specific functions (`YEAR()`, `DATE_FORMAT()`), and are not immune to prompt/SQL injection. Always review generated SQL and restrict execution to read-only `SELECT` statements on sample data.

## Evaluation (Execution Accuracy, Greedy Decoding)
Evaluated with `sql_eval.py` (multiset row match unless gold uses `ORDER BY`, float rounding to 4 decimals, `max_new_tokens=200`). DuckDB was used for Gretel sets (`54/300` ID and `39/300` OOD skipped due to synthetic context/gold incompatibilities); SQLite was used for the 50-question ETL set (`0/50` skipped).

| System | In-distribution (`n=246`) | Unseen domains (`n=261`) | ETL validation (`n=50`) |
|---|---|---|---|
| Base, zero-shot | `56.5%` (CI `50.3–62.6%`, valid `84.1%`) | `64.8%` (CI `58.8–70.3%`, valid `91.2%`) | `70.0%` (CI `56.3–80.9%`, valid `90.0%`) |
| Base, 3-shot | `64.6%` (CI `58.5–70.3%`, valid `86.6%`) | `63.6%` (CI `57.6–69.2%`, valid `86.2%`) | `66.0%` (CI `52.2–77.6%`, valid `92.0%`) |
| **Fine-tuned (QLoRA)** | **`68.7%`** (CI `62.7–74.2%`, valid `91.1%`) | **`77.0%`** (CI `71.5–81.7%`, valid `96.9%`) | `68.0%` (CI `54.2–79.2%`, valid `90.0%`) |

Paired sign tests (`finetuned` vs baselines):
- `in_distribution`: vs `zero_shot` `+44 / -14` (`188` ties, `p = 0.0001`); vs `three_shot` `+32 / -22` (`192` ties, `p = 0.2203`)
- `unseen_domains`: vs `zero_shot` `+37 / -5` (`219` ties, `p = 0.0`); vs `three_shot` `+42 / -7` (`212` ties, `p = 0.0`)
- `etl_validation`: vs `zero_shot` `+3 / -4` (`43` ties, `p = 1.0`); vs `three_shot` `+5 / -4` (`41` ties, `p = 1.0`)

## Usage
```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

base_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
adapter_id = "Thimmareddy/qwen25coder-text2sql-qlora"

tokenizer = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float32)
model = PeftModel.from_pretrained(base, adapter_id).eval()

messages = [
    {
        "role": "system",
        "content": "You are a text-to-SQL assistant. Given a database schema and a question, reply with exactly one SQL query and nothing else.",
    },
    {
        "role": "user",
        "content": "Schema:\nCREATE TABLE orders (order_id INT, amount REAL);\n\nQuestion: Return the total order amount.",
    },
]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
input_ids = inputs if isinstance(inputs, torch.Tensor) else inputs["input_ids"]
out = model.generate(input_ids=input_ids, max_new_tokens=200, do_sample=False)
print(tokenizer.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True))
```

## License & Attributions
- Base model: `Qwen/Qwen2.5-Coder-1.5B-Instruct` (`Apache-2.0`)
- Dataset: `gretelai/synthetic_text_to_sql` (`Apache-2.0`)
- Adapter weights: `Apache-2.0` derivative of the base model.

