# QLoRA text-to-SQL (Qwen2.5-Coder) - fill in after you measure

> One paragraph: what you trained, on what, and the headline result (use only numbers from your table).

## Results (copied unedited from the notebook)
| System | In-distribution | Unseen domains | ETL set | Valid-SQL rate |
|---|---|---|---|---|
| Base, zero-shot | | | | |
| Base, 3-shot | | | | |
| Fine-tuned (QLoRA) | | | | |

n per test set: __ . 95% confidence intervals and win/loss counts: see `results/`.

## What was trained
Base model, data (gretelai/synthetic_text_to_sql subset of __ rows), QLoRA settings (r, alpha, LR, epochs), hardware (free Colab T4), training time, peak GPU memory.

## How the test sets avoid leakage
Held-out domains, removed overlapping questions, code assertion, hand-written ETL set.

## Ablations
(table)

## What failed
Failure categories with counts and 3 examples.

## Limits
Synthetic training data; a few hundred test questions; one seed; narrow task; generated SQL must be reviewed.

## Run
`python -m unittest discover -s tests` (scoring code). Notebook: `notebooks/qlora_text2sql_colab.ipynb` on a free Colab T4. Demo: `serve.py` (skeleton).

## Licences and attributions
Base model licence, dataset licence and attribution.
