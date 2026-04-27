import pandas as pd
import numpy as np
from typing import Any, Dict, List, Optional
from io import BytesIO


def _load_sheet(file_bytes: bytes, sheet: str) -> pd.DataFrame:
    magic = file_bytes[:4]
    if magic == b'PK\x03\x04':
        xls = pd.ExcelFile(BytesIO(file_bytes), engine="openpyxl")
        target = sheet if sheet in xls.sheet_names else xls.sheet_names[0]
        df = xls.parse(target)
    else:
        df = pd.read_csv(BytesIO(file_bytes))
    df = df.dropna(how="all").dropna(axis=1, how="all")
    df.columns = [str(c).strip() for c in df.columns]
    return df.reset_index(drop=True)


def _safe_val(v: Any) -> Any:
    if isinstance(v, float) and np.isnan(v):
        return None
    try:
        if pd.isna(v):
            return None
    except Exception:
        pass
    if isinstance(v, (np.bool_,)):   return bool(v)
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)):
        f = float(v)
        return None if np.isnan(f) else round(f, 4)
    if hasattr(v, "isoformat"):      return v.isoformat()
    return v


def auto_detect_foreign_keys(
    file_bytes: bytes,
    sheet_names: List[str],
) -> Dict[str, Any]:
    """
    Load all sheets, find columns that appear in 2+ sheets.
    Returns candidate FK columns ranked by match quality.
    """
    sheet_cols: Dict[str, List[str]] = {}
    for s in sheet_names:
        try:
            df = _load_sheet(file_bytes, s)
            sheet_cols[s] = df.columns.tolist()
        except Exception:
            sheet_cols[s] = []

    # count how many sheets each column name appears in
    from collections import Counter
    counter: Counter = Counter()
    for cols in sheet_cols.values():
        for c in cols:
            counter[c] += 1

    # columns in 2+ sheets = FK candidates
    candidates = [
        {"column": col, "sheet_count": cnt, "sheets": [s for s, cols in sheet_cols.items() if col in cols]}
        for col, cnt in counter.items()
        if cnt >= 2
    ]
    candidates.sort(key=lambda x: x["sheet_count"], reverse=True)

    return {
        "sheet_columns": sheet_cols,
        "fk_candidates": candidates[:10],  # top 10
    }


def join_sheets(
    file_bytes: bytes,
    sheet_configs: List[Dict],  # [{ "sheet": "Sheet1", "join_key": "model_id" }, ...]
    join_type: str = "left",     # left | inner | outer
    page: int = 1,
    limit: int = 200,
) -> Dict[str, Any]:
    """
    Merge multiple sheets on a common key.
    sheet_configs = [
      { "sheet": "Sheet1", "join_key": "model_id" },
      { "sheet": "Sheet2", "join_key": "model_id" },
      ...
    ]
    """
    if not sheet_configs or len(sheet_configs) < 2:
        return {"error": "Need at least 2 sheets to join", "rows": [], "columns": []}

    dfs = []
    for cfg in sheet_configs:
        sheet_name = cfg.get("sheet", "")
        key_col    = cfg.get("join_key", "")
        try:
            df = _load_sheet(file_bytes, sheet_name)
        except Exception as e:
            return {"error": f"Could not load sheet '{sheet_name}': {e}", "rows": [], "columns": []}

        if key_col not in df.columns:
            return {"error": f"Column '{key_col}' not found in sheet '{sheet_name}'", "rows": [], "columns": []}

        # Prefix non-key columns with sheet name to avoid collision
        rename_map = {
            c: f"{sheet_name}__{c}"
            for c in df.columns
            if c != key_col
        }
        df = df.rename(columns=rename_map)
        dfs.append((df, key_col))

    # Iteratively merge
    merged = dfs[0][0]
    base_key = dfs[0][1]
    for df, key in dfs[1:]:
        # If key col got prefixed in second df (shouldn't, but guard)
        right_key = key if key in df.columns else f"{sheet_configs[dfs.index((df, key))]['sheet']}__{key}"
        merged = pd.merge(
            merged, df,
            left_on=base_key, right_on=right_key,
            how=join_type,
            suffixes=("", "_dup"),
        )
        # Drop duplicate key columns created by merge
        dup_cols = [c for c in merged.columns if c.endswith("_dup")]
        merged = merged.drop(columns=dup_cols)

    total = len(merged)
    offset = (page - 1) * limit
    page_df = merged.iloc[offset: offset + limit]

    # Build column info
    columns = []
    for c in merged.columns:
        col_type = "number" if pd.api.types.is_numeric_dtype(merged[c]) else "string"
        columns.append({
            "name":         c,
            "type":         col_type,
            "null_count":   int(merged[c].isna().sum()),
            "unique_count": int(merged[c].nunique()),
        })

    rows = [
        {k: _safe_val(v) for k, v in row.items()}
        for row in page_df.to_dict(orient="records")
    ]

    # Also return group stats for charting
    num_cols  = [c["name"] for c in columns if c["type"] == "number"]
    text_cols = [c["name"] for c in columns if c["type"] == "string"]

    return {
        "rows":       rows,
        "columns":    columns,
        "total_rows": total,
        "page":       page,
        "limit":      limit,
        "num_cols":   num_cols,
        "text_cols":  text_cols,
        "join_type":  join_type,
        "key_column": base_key,
    }


def group_joined(
    merged_rows: List[Dict],
    group_col: str,
    agg_col: str,
    agg_func: str = "sum",
    top_n: int = 20,
) -> Dict[str, Any]:
    """
    Group-aggregate an already-joined dataset (passed as rows).
    Used for chart builder on joined data.
    """
    df = pd.DataFrame(merged_rows)
    if group_col not in df.columns or agg_col not in df.columns:
        return {"labels": [], "values": []}

    df[agg_col] = pd.to_numeric(df[agg_col], errors="coerce").fillna(0)
    fn_map = {"sum": "sum", "avg": "mean", "count": "count", "min": "min", "max": "max"}
    fn = fn_map.get(agg_func, "sum")
    grouped = df.groupby(group_col)[agg_col].agg(fn).sort_values(ascending=False).head(top_n)

    return {
        "labels": [str(k) for k in grouped.index],
        "values": [round(float(v), 2) for v in grouped.values],
        "title":  f"{agg_func.upper()}({agg_col}) by {group_col}",
    }