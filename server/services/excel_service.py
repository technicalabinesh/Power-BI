import pandas as pd
import numpy as np
from io import BytesIO
from typing import Any, Dict, List, Optional


# ─────────────────────────────────────────────────────────────
# TYPE DETECTION
# ─────────────────────────────────────────────────────────────

def detect_col_type(series: pd.Series) -> str:
    sample = series.dropna().head(30)
    if len(sample) == 0:
        return "string"
    numeric = pd.to_numeric(sample, errors="coerce")
    if numeric.notna().sum() / len(sample) > 0.7:
        return "number"
    try:
        pd.to_datetime(sample, errors="raise")
        return "date"
    except Exception:
        pass
    bools = {"true", "false", "yes", "no", "1", "0"}
    if sample.astype(str).str.lower().isin(bools).all():
        return "boolean"
    return "string"


# ─────────────────────────────────────────────────────────────
# MAIN PARSE — returns everything frontend needs
# ─────────────────────────────────────────────────────────────

def parse_excel(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext == "csv":
        df = _read_csv(file_bytes)
        sheet_names = ["Sheet1"]
        active_sheet = "Sheet1"
    else:
        xls = pd.ExcelFile(BytesIO(file_bytes), engine="openpyxl")
        sheet_names  = xls.sheet_names
        active_sheet = sheet_names[0]
        df = _read_sheet(xls, active_sheet)

    columns_info = _build_columns(df)
    rows         = _safe_rows(df.head(500))
    metadata     = _build_metadata(df)
    health       = _data_health(df)
    suggestions  = _auto_suggestions(columns_info)

    return {
        "filename":    filename,
        "sheets":      sheet_names,
        "activeSheet": active_sheet,
        "columns":     columns_info,
        "rows":        rows,
        "total_rows":  len(df),
        "metadata":    metadata,
        "health":      health,
        "suggestions": suggestions,
    }


def parse_sheet(file_bytes: bytes, sheet_name: str,
                page: int = 1, limit: int = 100) -> Dict[str, Any]:
    """Switch sheet + paginate."""
    df     = _load_df(file_bytes, sheet_name)
    offset = (page - 1) * limit
    cols   = _build_columns(df)
    rows   = _safe_rows(df.iloc[offset: offset + limit])
    try:
        magic = file_bytes[:4]
        if magic == b'PK\x03\x04':
            xls = pd.ExcelFile(BytesIO(file_bytes), engine="openpyxl")
            sheets = xls.sheet_names
        else:
            sheets = ["Sheet1"]
    except Exception:
        sheets = ["Sheet1"]
    return {
        "rows":    rows,
        "columns": cols,
        "total":   len(df),
        "page":    page,
        "limit":   limit,
        "sheets":  sheets,
    }


# ─────────────────────────────────────────────────────────────
# DATA CLEANING OPERATIONS
# ─────────────────────────────────────────────────────────────

def apply_cleaning(
    file_bytes: bytes,
    sheet: str,
    operations: List[Dict],
) -> Dict[str, Any]:
    df = _load_df(file_bytes, sheet)

    for op in operations:
        kind = op.get("op")
        col  = op.get("col")

        if kind == "remove_nulls":
            df = df.dropna(subset=[col] if col else None)

        elif kind == "fill_nulls":
            val = op.get("value", 0)

            if col:
                # ── Single column fill ──
                # If user passes "0" but column is string type → fill with "N/A" instead
                col_type = detect_col_type(df[col])
                if col_type in ("string", "date") and str(val) == "0":
                    # Don't fill string/date columns with 0 — meaningless
                    pass
                else:
                    fill_val = _coerce_fill_value(val, col_type)
                    df[col] = df[col].fillna(fill_val)
            else:
                # ── Global fill — ONLY numeric columns get 0, strings get skipped ──
                if str(val) == "0":
                    num_cols = df.select_dtypes(include=[np.number]).columns
                    df[num_cols] = df[num_cols].fillna(0)
                    # String/object columns — leave nulls alone (don't fill with 0)
                else:
                    # Custom value (e.g. "N/A") — fill all columns
                    df = df.fillna(val)

        elif kind == "remove_duplicates":
            subset = [col] if col else None
            df = df.drop_duplicates(subset=subset)

        elif kind == "trim_spaces":
            if col and col in df.columns:
                df[col] = df[col].astype(str).str.strip()
            else:
                for c in df.select_dtypes(include="object").columns:
                    df[c] = df[c].astype(str).str.strip()

        elif kind == "change_type":
            target = op.get("type", "string")
            if col and col in df.columns:
                if target == "number":
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                elif target == "date":
                    df[col] = pd.to_datetime(df[col], errors="coerce")
                else:
                    df[col] = df[col].astype(str)

        elif kind == "rename_col":
            new_name = op.get("new_name")
            if col and new_name and col in df.columns:
                df = df.rename(columns={col: new_name})

        elif kind == "remove_col":
            if col and col in df.columns:
                df = df.drop(columns=[col])

        elif kind == "find_replace":
            find    = op.get("find", "")
            replace = op.get("replace", "")
            if col and col in df.columns:
                df[col] = df[col].astype(str).str.replace(find, replace, regex=False)

    cols = _build_columns(df)
    rows = _safe_rows(df.head(500))
    return {
        "columns":    cols,
        "rows":       rows,
        "total_rows": len(df),
        "health":     _data_health(df),
    }


def _coerce_fill_value(val: str, col_type: str):
    """Convert fill value string to appropriate Python type for the column."""
    if col_type == "number":
        try:
            return float(val) if "." in str(val) else int(val)
        except (ValueError, TypeError):
            return 0
    return val  # string / date → keep as-is


# ─────────────────────────────────────────────────────────────
# FILTER + SORT + PAGINATE
# ─────────────────────────────────────────────────────────────

def query_data(
    file_bytes: bytes,
    sheet: str,
    filters: Optional[List[Dict]] = None,
    sort_col: Optional[str] = None,
    sort_dir: str = "asc",
    search: Optional[str] = None,
    page: int = 1,
    limit: int = 100,
) -> Dict[str, Any]:
    df = _load_df(file_bytes, sheet)

    # Apply filters
    if filters:
        for f in filters:
            col, op, val = f.get("col"), f.get("op"), f.get("value")
            if col not in df.columns:
                continue
            col_s = df[col]

            if op == "eq":
                # ── FIX: case-insensitive for string columns ──
                df = df[col_s.astype(str).str.lower() == str(val).lower()]

            elif op == "neq":
                df = df[col_s.astype(str).str.lower() != str(val).lower()]

            elif op == "gt":
                df = df[pd.to_numeric(col_s, errors="coerce") > float(val)]

            elif op == "lt":
                df = df[pd.to_numeric(col_s, errors="coerce") < float(val)]

            elif op == "gte":
                df = df[pd.to_numeric(col_s, errors="coerce") >= float(val)]

            elif op == "lte":
                df = df[pd.to_numeric(col_s, errors="coerce") <= float(val)]

            elif op == "contains":
                df = df[col_s.astype(str).str.contains(str(val), case=False, na=False)]

            elif op == "starts":
                df = df[col_s.astype(str).str.lower().str.startswith(str(val).lower(), na=False)]

    # Global search
    if search:
        mask = df.apply(lambda row: row.astype(str).str.contains(search, case=False).any(), axis=1)
        df = df[mask]

    # Sort
    if sort_col and sort_col in df.columns:
        ascending = sort_dir.lower() != "desc"
        df = df.sort_values(sort_col, ascending=ascending)

    total  = len(df)
    offset = (page - 1) * limit
    rows   = _safe_rows(df.iloc[offset: offset + limit])
    return {"rows": rows, "total": total, "page": page, "limit": limit}


# ─────────────────────────────────────────────────────────────
# GROUP BY + AGGREGATION
# ─────────────────────────────────────────────────────────────

def group_aggregate(
    file_bytes: bytes,
    sheet: str,
    group_cols: List[str],
    agg_col: str,
    agg_func: str = "sum",
    top_n: int = 20,
    filters: Optional[List[Dict]] = None,
) -> Dict[str, Any]:
    df = _load_df(file_bytes, sheet)

    if filters:
        for f in filters:
            col, op, val = f.get("col"), f.get("op"), f.get("value")
            if col in df.columns and op == "eq":
                df = df[df[col].astype(str).str.lower() == str(val).lower()]

    if not all(c in df.columns for c in group_cols) or agg_col not in df.columns:
        return {"labels": [], "values": [], "title": ""}

    df[agg_col] = pd.to_numeric(df[agg_col], errors="coerce").fillna(0)

    agg_map = {"sum": "sum", "avg": "mean", "count": "count", "min": "min", "max": "max"}
    fn      = agg_map.get(agg_func, "sum")
    grouped = df.groupby(group_cols)[agg_col].agg(fn).sort_values(ascending=False).head(top_n)

    labels = [" | ".join(str(k) for k in (idx if isinstance(idx, tuple) else [idx])) for idx in grouped.index]
    values = [round(float(v), 2) for v in grouped.values]

    return {
        "labels":     labels,
        "values":     values,
        "agg_func":   agg_func,
        "agg_col":    agg_col,
        "group_cols": group_cols,
        "title":      f"{agg_func.upper()}({agg_col}) by {', '.join(group_cols)}",
    }


# ─────────────────────────────────────────────────────────────
# CHART DATA GENERATION
# ─────────────────────────────────────────────────────────────

def generate_chart_data(
    file_bytes: bytes,
    sheet: Optional[str],
    x_col: str,
    y_col: str,
    chart_type: str = "bar",
    filters: Optional[Dict] = None,
) -> Dict[str, Any]:
    df = _load_df(file_bytes, sheet)

    if filters:
        for col, val in filters.items():
            if col in df.columns:
                df = df[df[col] == val]

    if x_col not in df.columns or y_col not in df.columns:
        return {"labels": [], "values": [], "chart_type": chart_type, "title": ""}

    df[y_col] = pd.to_numeric(df[y_col], errors="coerce").fillna(0)
    grouped   = df.groupby(x_col)[y_col].sum().sort_values(ascending=False).head(15)

    return {
        "labels":     [str(k) for k in grouped.index.tolist()],
        "values":     [round(float(v), 2) for v in grouped.values.tolist()],
        "chart_type": chart_type,
        "title":      f"{y_col} by {x_col}",
    }


# ─────────────────────────────────────────────────────────────
# EXPORT
# ─────────────────────────────────────────────────────────────

def export_csv(
    file_bytes: bytes,
    sheet: str,
    filters: Optional[List[Dict]] = None,
) -> bytes:
    df  = _load_df(file_bytes, sheet)
    buf = BytesIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()


# ─────────────────────────────────────────────────────────────
# PRIVATE HELPERS
# ─────────────────────────────────────────────────────────────

def _read_csv(file_bytes: bytes) -> pd.DataFrame:
    for enc in ["utf-8", "latin-1", "cp1252"]:
        try:
            df = pd.read_csv(BytesIO(file_bytes), encoding=enc)
            df = df.dropna(how="all").dropna(axis=1, how="all")
            df.columns = [str(c).strip() for c in df.columns]
            return df
        except Exception:
            continue
    raise ValueError("Could not decode CSV file")


def _is_csv(file_bytes: bytes) -> bool:
    return not file_bytes[:4] in (b'PK\x03\x04', b'PK\x05\x06', b'PK\x07\x08') and \
           not file_bytes[:8] == b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1'


def _load_df(file_bytes: bytes, sheet: Optional[str] = None) -> pd.DataFrame:
    magic   = file_bytes[:4]
    is_xlsx = magic == b'PK\x03\x04'
    is_xls  = file_bytes[:8] == b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1'

    if is_xlsx or is_xls:
        engine = "openpyxl" if is_xlsx else "xlrd"
        xls    = pd.ExcelFile(BytesIO(file_bytes), engine=engine)
        target = sheet if sheet and sheet in xls.sheet_names else xls.sheet_names[0]
        return _read_sheet(xls, target)
    else:
        return _read_csv(file_bytes)


def _read_sheet(xls: pd.ExcelFile, sheet: str) -> pd.DataFrame:
    df = xls.parse(sheet)
    df = df.dropna(how="all").dropna(axis=1, how="all")
    df.columns = [str(c).strip() for c in df.columns]
    df.columns = pd.Series(df.columns).replace("", pd.NA).ffill().tolist()
    return df.reset_index(drop=True)


def _build_columns(df: pd.DataFrame) -> List[Dict[str, Any]]:
    cols = []
    for c in df.columns:
        col_type = detect_col_type(df[c])
        sample   = df[c].dropna().head(5).tolist()
        entry: Dict[str, Any] = {
            "name":          c,
            "type":          col_type,
            "null_count":    int(df[c].isna().sum()),
            "unique_count":  int(df[c].nunique()),
            "sample_values": [_safe_val(v) for v in sample],
        }
        if col_type == "number":
            num = pd.to_numeric(df[c], errors="coerce")
            entry["min"]  = _safe_val(num.min())
            entry["max"]  = _safe_val(num.max())
            entry["mean"] = round(float(num.mean()), 2) if not np.isnan(num.mean()) else None
        cols.append(entry)
    return cols


def _safe_rows(df: pd.DataFrame) -> List[Dict[str, Any]]:
    return [{k: _safe_val(v) for k, v in row.items()} for row in df.to_dict(orient="records")]


def _safe_val(v: Any) -> Any:
    if isinstance(v, float) and np.isnan(v):
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        f = float(v)
        return None if np.isnan(f) else round(f, 4)
    if isinstance(v, np.str_):
        return str(v)
    if hasattr(v, "isoformat"):
        return v.isoformat()
    return v


def _build_metadata(df: pd.DataFrame) -> Dict[str, Any]:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    meta: Dict[str, Any] = {"shape": list(df.shape)}
    for col in num_cols[:6]:
        meta[col] = {
            "sum":  round(float(df[col].sum()), 2),
            "mean": round(float(df[col].mean()), 2),
            "max":  round(float(df[col].max()), 2),
            "min":  round(float(df[col].min()), 2),
        }
    return meta


def _data_health(df: pd.DataFrame) -> Dict[str, Any]:
    total_cells = df.shape[0] * df.shape[1]
    null_cells  = int(df.isna().sum().sum())
    dup_rows    = int(df.duplicated().sum())
    null_pct    = round(null_cells / total_cells * 100, 1) if total_cells else 0
    dup_pct     = round(dup_rows   / len(df)       * 100, 1) if len(df)    else 0
    clean_score = max(0, round(100 - null_pct - dup_pct, 0))

    col_issues = []
    for c in df.columns:
        nc = int(df[c].isna().sum())
        if nc > 0:
            col_issues.append({"col": c, "null_count": nc, "pct": round(nc / len(df) * 100, 1)})

    return {
        "null_pct":    null_pct,
        "dup_pct":     dup_pct,
        "clean_score": clean_score,
        "col_issues":  col_issues[:10],
        "total_rows":  len(df),
        "null_cells":  null_cells,
        "dup_rows":    dup_rows,
    }


def _auto_suggestions(columns: List[Dict]) -> List[Dict[str, Any]]:
    num_cols  = [c for c in columns if c["type"] == "number"]
    text_cols = [c for c in columns if c["type"] == "string"]
    date_cols = [c for c in columns if c["type"] == "date"]
    suggs = []

    if date_cols and num_cols:
        suggs.append({"type": "line",  "x": date_cols[0]["name"], "y": num_cols[0]["name"], "reason": "Date + number → trend line"})
    if text_cols and num_cols:
        suggs.append({"type": "bar",   "x": text_cols[0]["name"], "y": num_cols[0]["name"], "reason": "Category + number → bar chart"})
    if text_cols and num_cols:
        suggs.append({"type": "pie",   "x": text_cols[0]["name"], "y": num_cols[0]["name"], "reason": "Category distribution → pie"})
    if len(num_cols) >= 2:
        suggs.append({"type": "area",  "x": num_cols[0]["name"],  "y": num_cols[1]["name"], "reason": "Two numeric → area comparison"})
    if text_cols and num_cols and text_cols[0]["unique_count"] >= 3:
        suggs.append({"type": "radar", "x": text_cols[0]["name"], "y": num_cols[0]["name"], "reason": "Multi-category → radar"})

    return suggs[:4]