# QLoRA Text-to-SQL (`Qwen2.5-Coder-1.5B-Instruct`)

Fine-tuned [`Qwen/Qwen2.5-Coder-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) with 4-bit NF4 QLoRA on a leak-checked `20,000`-row subset of [`gretelai/synthetic_text_to_sql`](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) using a free Google Colab Tesla T4 (`9.9 GB` peak GPU memory, `27.5 min`). Published adapter: [`Thimmareddy/qwen25coder-text2sql-qlora`](https://huggingface.co/Thimmareddy/qwen25coder-text2sql-qlora). Measured by execution accuracy against zero-shot and 3-shot baselines across three test sets: fine-tuning improved execution accuracy from `56.5%` to `68.7%` in-distribution (`p = 0.0001`), from `64.8%` (zero-shot) / `63.6%` (3-shot) to `77.0%` on held-out unseen domains (`p = 0.0`, `96.9%` valid SQL), and scored `68.0%` (`34/50`) on a 50-question SQLite ETL validation set (statistically tied with `70.0%` zero-shot and `66.0%` 3-shot, `p = 1.0`).

---

## Results (from `results/results_table.csv` and `results/results.json`)

| System | In-distribution (`n=246`) | Unseen domains (`n=261`) | ETL validation (`n=50`) |
|---|---|---|---|
| Base, zero-shot | `56.5%` (CI `50.3–62.6%`, valid `84.1%`, `54.4s`) | `64.8%` (CI `58.8–70.3%`, valid `91.2%`, `51.2s`) | `70.0%` (CI `56.3–80.9%`, valid `90.0%`, `6.8s`) |
| Base, 3-shot | `64.6%` (CI `58.5–70.3%`, valid `86.6%`, `83.1s`) | `63.6%` (CI `57.6–69.2%`, valid `86.2%`, `80.8s`) | `66.0%` (CI `52.2–77.6%`, valid `92.0%`, `11.2s`) |
| **Fine-tuned (QLoRA)** | **`68.7%`** (CI `62.7–74.2%`, valid `91.1%`, `55.0s`) | **`77.0%`** (CI `71.5–81.7%`, valid `96.9%`, `54.8s`) | `68.0%` (CI `54.2–79.2%`, valid `90.0%`, `7.1s`) |

- **Paired sign tests (`paired_comparison`)**:
  - `in_distribution`: fine-tuned vs `zero_shot` = `44` wins / `14` losses / `188` ties (`p = 0.0001`); vs `three_shot` = `32` wins / `22` losses / `192` ties (`p = 0.2203`, faster inference `55.0s` vs `83.1s`).
  - `unseen_domains`: fine-tuned vs `zero_shot` = `37` wins / `5` losses / `219` ties (`p = 0.0`); vs `three_shot` = `42` wins / `7` losses / `212` ties (`p = 0.0`).
  - `etl_validation`: fine-tuned vs `zero_shot` = `3` wins / `4` losses / `43` ties (`p = 1.0`); vs `three_shot` = `5` wins / `4` losses / `41` ties (`p = 1.0`).
- **Excluded invalid contexts**: `54/300` in-distribution and `39/300` unseen-domain synthetic rows were skipped by `sql_eval.py` due to synthetic DDL/gold incompatibilities in DuckDB (`0/50` skipped on ETL validation in SQLite). Full per-example items and raw outputs are saved in [results/results.json](results/results.json).

### Training Loss Curve

![QLoRA training loss curve](results/loss_curve.png)

*(Loss decreased from `~0.35` down to `~0.19–0.21` across `1,250` steps; final `train_loss = 0.1690`.)*

---

## What Was Trained
- **Base model**: `Qwen/Qwen2.5-Coder-1.5B-Instruct`
- **Dataset**: `gretelai/synthetic_text_to_sql` (`N_TRAIN = 20,000` training examples after excluding 5 held-out domains)
- **QLoRA settings**: 4-bit NF4 quantization (`Unsloth`), `r = 16`, `lora_alpha = 16`, `lora_dropout = 0`, target modules `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` (`18,464,768` trainable parameters / `1.1820%` of `1,562,179,072`), `lr = 2e-4`, linear scheduler, `warmup_steps = 10`, `adamw_8bit`, `weight_decay = 0.01`, `1` epoch, `per_device_train_batch_size = 4`, `gradient_accumulation_steps = 4` (effective batch `16`), `packing = False`, `MAX_SEQ = 2048`, `SEED = 3407`, response-only loss masking (`<|im_start|>user\n` / `<|im_start|>assistant\n`).
- **Hardware & run notes**: Google Colab free Tesla T4 (`15.6 GB`), `9.9 GB` peak GPU memory reserved, `27.5 min` (`1,646.3s` training runtime). Note that Google Drive `checkpoints/` retained an earlier `step 275` (`batch=1`) checkpoint from the `3k` sanity run, so this `20k` run resumed from step `275` through step `1,250`.

---

## How the Test Sets Avoid Leakage
1. **Unseen-domain test (`n=261`)**: `5` entire domains (`arts operations and management`, `climate change`, `energy`, `government services`, `logistics`) were held out from training before sampling `train_rows`.
2. **In-distribution test (`n=246`)**: Sampled from the `test` split excluding held-out domains and excluding any `sql_prompt` present in `train_rows`, verified by a code assertion (`assert not (eval_id_questions & seen_questions)`).
3. **ETL validation test (`n=50`)**: Independent SQLite suite in [data/etl_validation_testset.json](data/etl_validation_testset.json) across 5 multi-table schemas (`source_orders`/`target_orders`, `customers`/`orders`, `src_employees`/`tgt_employees`, `events`, `src_tickets`/`status_map`/`tgt_tickets`). Items `etl_001`–`006` are original template checks; `etl_007`–`050` were drafted with AI assistance and verified to execute in SQLite.

---

## What Failed (`40` Inspected Failures)
Inspected `40` failures from the `20k` fine-tuned model (`12` in-distribution, `12` unseen-domain, and all `16` ETL validation failures):

| Category | Total (`40`) | In-dist (`12`) | Unseen (`12`) | ETL (`16`) | Common cause |
|---|---|---|---|---|---|
| Wrong projection / output shape | `10` | `3` | `2` | `5` | `UNION ALL` stacking 2 rows instead of 2 columns (`etl_001`/`021`/`048`), `SELECT *`, swapped `ORDER BY` |
| Wrong aggregate / granularity | `9` | `3` | `4` | `2` | Missing `GROUP BY`, `SUM` vs `COUNT`, extra `GROUP BY`, `WHERE` instead of `HAVING` (`etl_040`) |
| Wrong join / missing table or alias | `8` | `2` | `1` | `5` | Wrong join key (`etl_009`), inner join dropping `'unknown'` (`etl_043`), missing `JOIN tgt_tickets` (`etl_050`), bad alias |
| Wrong filter / missing condition | `7` | `3` | `4` | `0` | Incomplete `UPDATE`, invented numeric threshold (`>15` vs `>10`), dropped country filter |
| SQL dialect / syntax / invented col | `5` | `1` | `0` | `4` | Emitting `YEAR()`, `EXTRACT()`, `DATE_FORMAT()` for SQLite (`etl_031`/`036`/`039`), invented `Date` |
| Harness / gold artifact (DML) | `1` | `0` | `1` | `0` | Identical `DELETE` on `shipments` marked wrong because `score_one` runs gold and pred sequentially on one connection |

### Three Concrete Failure Examples
1. **SQLite dialect mismatch (`etl_validation`, `etl_036`)**: Asked for events in January 2024; gold uses `BETWEEN '2024-01-01' AND '2024-01-31'`, while the fine-tuned model emitted `EXTRACT(MONTH FROM event_date) = 1 AND EXTRACT(YEAR FROM event_date) = 2024` (`syntax error` in SQLite).
2. **Output shape mismatch (`etl_validation`, `etl_001`)**: Asked for `source_orders` and `target_orders` row counts as two columns; the model stacked two rows with `UNION ALL` instead of scalar subqueries.
3. **Orphan-row join trap (`etl_validation`, `etl_019`)**: Asked for the existing customer with the single largest order amount; the model filtered against the global `MAX(amount)` across `orders` (`300.0` belonging to orphan `customer_id=98`), returning empty rows instead of `'Ben'` (`250.5`).

---

## Limits
- **Synthetic training data**: Trained on `gretelai/synthetic_text_to_sql`, which emphasizes single-table/analytics SQL rather than multi-table ETL reconciliation checks (helping explain why fine-tuning reached `77.0%` on unseen synthetic domains while staying at `68.0%` on ETL validation).
- **Small ETL set & single seed**: Only `50` ETL questions (`±12%` Wilson CI width) and one seed (`3407`).
- **Free-tier Colab GPU constraints**: Controlled ablations (e.g., LoRA rank `r=8/16/64`, `1` vs `2` epochs, and `Qwen2.5-Coder-3B-Instruct`) were deferred after exhausting free Colab T4 GPU quota, and the `20k` run resumed from step `275` due to an existing Drive checkpoint.
- **ETL authorship note**: `etl_001`–`006` are original; `etl_007`–`050` were drafted with AI assistance.
- **Safety**: Generated SQL can hallucinate columns/filters or produce unsafe statements—review all output and restrict execution to read-only `SELECT` queries on non-production sample data.

---

## Run

### 1. Scoring Unit Tests (no GPU needed)
```bash
python -m unittest discover -s tests -v
```
Runs [tests/test_sql_eval.py](tests/test_sql_eval.py) against [src/sql_eval.py](src/sql_eval.py) (automated via [.github/workflows/ci.yml](.github/workflows/ci.yml)).

### 2. Training & Evaluation Notebook
Open [notebooks/qlora_text2sql_colab.ipynb](notebooks/qlora_text2sql_colab.ipynb) on a Google Colab T4 GPU runtime.

### 3. FastAPI Demo (`serve.py` & Docker)
Loads the published adapter [`Thimmareddy/qwen25coder-text2sql-qlora`](https://huggingface.co/Thimmareddy/qwen25coder-text2sql-qlora) on CPU (model card: [HF_MODEL_CARD.md](HF_MODEL_CARD.md)):

**Local CPU:**
```bash
pip install -r requirements-serve.txt torch
uvicorn serve:app --port 8000
```

**Docker:**
```bash
docker build -t text2sql-qlora .
docker run -p 8000:8000 text2sql-qlora
```

**Test request:**
```bash
curl -X POST http://localhost:8000/sql \
  -H "Content-Type: application/json" \
  -d '{"schema_sql":"CREATE TABLE orders (order_id INT, customer_id INT, amount REAL);","question":"Return the total order amount."}'
```
*(Safety: [serve.py](serve.py) never executes SQL and rejects non-`SELECT` or multi-statement replies with HTTP `422`.)*

---

## Licences and Attributions
- **Base model**: [`Qwen/Qwen2.5-Coder-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) — Apache License 2.0.
- **Training dataset**: [`gretelai/synthetic_text_to_sql`](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) — Apache License 2.0.
- **Fine-tuning stack**: Unsloth, Hugging Face Transformers / PEFT / TRL, DuckDB, SQLite, FastAPI.
