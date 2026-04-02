import re
from typing import Any, Dict, Optional
import pandas as pd
import numpy as np
from io import BytesIO

# ── In-memory session store (replace with Redis later) ──────
_sessions: Dict[str, bytes] = {}

def store_file(session_id: str, file_bytes: bytes):
    _sessions[session_id] = file_bytes

def get_file(session_id: str) -> Optional[bytes]:
    return _sessions.get(session_id)


def answer_query(query: str, file_bytes: bytes, sheet: str = None) -> Dict[str, Any]:
    """
    Rule-based NL query engine.
    Phase 2: replace with OpenAI / Claude API call.
    """
    try:
        xls = pd.ExcelFile(BytesIO(file_bytes), engine="openpyxl")
        sheet_name = sheet or xls.sheet_names[0]
        df = xls.parse(sheet_name)
        df = df.dropna(how="all")
        df.columns = [str(c).strip() for c in df.columns]

        num_cols  = df.select_dtypes(include=[np.number]).columns.tolist()
        text_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        q = query.lower()

        # ── Total / Sum ──────────────────────────────────────
        if any(w in q for w in ["total", "sum"]):
            col = _find_col(q, num_cols) or (num_cols[0] if num_cols else None)
            if col:
                val = df[col].sum()
                return {
                    "answer": f"Total {col} = {_fmt(val)} (across {len(df)} rows)",
                    "chart_suggestion": {"type": "bar", "x": text_cols[0] if text_cols else None, "y": col},
                }

        # ── Average ──────────────────────────────────────────
        if any(w in q for w in ["average", "avg", "mean"]):
            col = _find_col(q, num_cols) or (num_cols[0] if num_cols else None)
            if col:
                val = df[col].mean()
                return {"answer": f"Average {col} = {_fmt(val)}"}

        # ── Max / Highest ─────────────────────────────────────
        if any(w in q for w in ["max", "highest", "top", "best"]):
            ncol = _find_col(q, num_cols) or (num_cols[0] if num_cols else None)
            tcol = _find_col(q, text_cols) or (text_cols[0] if text_cols else None)
            if ncol and tcol:
                idx   = df[ncol].idxmax()
                best  = df.loc[idx, tcol]
                val   = df.loc[idx, ncol]
                return {
                    "answer": f"Highest {ncol}: {best} with {_fmt(val)}",
                    "chart_suggestion": {"type": "bar", "x": tcol, "y": ncol},
                }

        # ── Trend ─────────────────────────────────────────────
        if any(w in q for w in ["trend", "over time", "monthly", "growth"]):
            tcol = next((c for c in text_cols if any(w in c.lower() for w in ["month","date","year","quarter"])), text_cols[0] if text_cols else None)
            ncol = _find_col(q, num_cols) or (num_cols[0] if num_cols else None)
            if tcol and ncol:
                return {
                    "answer": f"Showing {ncol} trend over {tcol}",
                    "chart_suggestion": {"type": "line", "x": tcol, "y": ncol},
                }

        # ── Count ─────────────────────────────────────────────
        if any(w in q for w in ["count", "how many", "rows", "records"]):
            return {"answer": f"Dataset has {len(df):,} rows and {len(df.columns)} columns: {', '.join(df.columns.tolist()[:6])}"}

        # ── Columns ───────────────────────────────────────────
        if any(w in q for w in ["column", "field", "what data"]):
            return {"answer": f"Columns ({len(df.columns)}): {', '.join(df.columns.tolist())}"}

        # ── Fallback ──────────────────────────────────────────
        summary = []
        for col in num_cols[:3]:
            summary.append(f"{col}: total={_fmt(df[col].sum())}, avg={_fmt(df[col].mean())}")
        return {
            "answer": f"Dataset: {len(df):,} rows, {len(df.columns)} columns.\n" + "\n".join(summary),
            "chart_suggestion": {"type": "bar", "x": text_cols[0] if text_cols else None, "y": num_cols[0] if num_cols else None},
        }

    except Exception as e:
        return {"answer": f"Could not process query: {str(e)}"}


def _find_col(query: str, cols: list) -> Optional[str]:
    for col in cols:
        if col.lower() in query:
            return col
    return None

def _fmt(val: float) -> str:
    if abs(val) >= 1_000_000:
        return f"{val/1_000_000:.1f}M"
    if abs(val) >= 1_000:
        return f"{val/1_000:.1f}K"
    return f"{round(val, 2):,}"