"""
Execution-based scoring for text-to-SQL (works with sqlite3; DuckDB optional).

A prediction is CORRECT when it runs and returns the same rows as the gold SQL on the same database.
Rows are compared as a multiset (order ignored) unless the gold query has ORDER BY.
Column names are ignored; floats are rounded to 4 decimals.
"""
import math
import re
import sqlite3
from typing import Any, Dict, List, Optional, Tuple


def extract_sql(text: str) -> str:
    """Pull one SQL statement out of a model reply (handles <think> blocks and code fences)."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.S | re.I)
    if fenced:
        text = fenced.group(1)
    text = text.strip()
    if not text:
        return ""
    return text.split(";")[0].strip() + ";"


def schema_only(context_sql: str) -> str:
    """Keep only CREATE statements (drops INSERT rows) so prompts stay short."""
    stmts, buf = [], ""
    for line in (context_sql or "").splitlines(keepends=True):
        buf += line
        if sqlite3.complete_statement(buf):
            stmts.append(buf.strip())
            buf = ""
    if buf.strip():
        stmts.append(buf.strip())
    return "\n".join(s for s in stmts if s.upper().startswith("CREATE"))


def _connect(engine: str):
    if engine == "duckdb":
        import duckdb  # optional
        return duckdb.connect(":memory:")
    return sqlite3.connect(":memory:")


def _run_script(con, script: str, engine: str) -> None:
    if engine == "duckdb":
        con.execute(script)
    else:
        con.executescript(script)


def _norm_value(v: Any) -> Any:
    if isinstance(v, float):
        return None if math.isnan(v) else round(v, 4)
    if isinstance(v, str):
        return v.strip()
    return v


def normalize(rows: List[tuple], ordered: bool):
    out = [tuple(_norm_value(v) for v in r) for r in rows]
    return out if ordered else sorted(out, key=lambda r: [(v is None, str(v)) for v in r])


def score_one(context_sql: str, gold_sql: str, pred_sql: str, engine: str = "sqlite") -> Dict[str, Any]:
    """Returns dict: context_error, valid, correct, error."""
    con = _connect(engine)
    try:
        try:
            _run_script(con, context_sql, engine)
        except Exception as exc:
            return {"context_error": True, "valid": False, "correct": False, "error": f"context: {str(exc)[:120]}"}
        try:
            gold_rows = con.execute(gold_sql).fetchall()
        except Exception as exc:
            return {"context_error": True, "valid": False, "correct": False, "error": f"gold: {str(exc)[:120]}"}
        try:
            pred_rows = con.execute(pred_sql).fetchall()
        except Exception as exc:
            return {"context_error": False, "valid": False, "correct": False, "error": str(exc)[:120]}
        ordered = bool(re.search(r"\border\s+by\b", gold_sql, flags=re.I))
        ok = normalize(gold_rows, ordered) == normalize(pred_rows, ordered)
        return {"context_error": False, "valid": True, "correct": ok, "error": None}
    finally:
        con.close()


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson confidence interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def score_all(examples: List[Dict[str, str]], preds: List[str], engine: str = "sqlite") -> Dict[str, Any]:
    """examples need keys: context, gold. preds are raw model replies."""
    items = []
    for ex, raw in zip(examples, preds):
        r = score_one(ex["context"], ex["gold"], extract_sql(raw), engine)
        items.append(r)
    usable = [r for r in items if not r["context_error"]]
    n, correct, valid = len(usable), sum(r["correct"] for r in usable), sum(r["valid"] for r in usable)
    lo, hi = wilson(correct, n)
    return {"n_scored": n, "n_skipped_bad_context": len(items) - n, "valid": valid, "correct": correct,
            "valid_rate": valid / n if n else 0.0, "exec_accuracy": correct / n if n else 0.0,
            "ci95": [round(lo, 4), round(hi, 4)], "items": items}


def paired_comparison(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """Win/loss counts of system B vs A on the same questions, plus an exact two-sided sign-test p-value."""
    wins = losses = ties = 0
    for ra, rb in zip(a["items"], b["items"]):
        if ra["context_error"] or rb["context_error"]:
            continue
        if rb["correct"] and not ra["correct"]:
            wins += 1
        elif ra["correct"] and not rb["correct"]:
            losses += 1
        else:
            ties += 1
    n = wins + losses
    if n == 0:
        p = 1.0
    else:
        k = min(wins, losses)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"b_wins": wins, "b_losses": losses, "ties": ties, "p_value": round(p, 4)}
