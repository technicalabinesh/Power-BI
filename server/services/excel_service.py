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
# STRING EMPTY DETECTION  ← NEW HELPER
# Handles: None, NaN, "", "  ", "null", "none", "na", "n/a", "-"
# ─────────────────────────────────────────────────────────────

_EMPTY_STRING_VALS = {"null", "none", "na", "n/a", "n/a", "-", "--", "nan", "nil", "undefined"}

def _is_effectively_empty(val: Any) -> bool:
    """Return True if val is any form of empty/null."""
    if val is None:
        return True
    if isinstance(val, float) and np.isnan(val):
        return True
    try:
        if pd.isna(val):
            return True
    except (TypeError, ValueError):
        pass
    if isinstance(val, str) and val.strip().lower() in _EMPTY_STRING_VALS:
        return True
    if isinstance(val, str) and val.strip() == "":
        return True
    return False


def _normalize_string_empties(series: pd.Series) -> pd.Series:
    """
    Convert "", "null", "none", "na", "n/a", "-" etc → actual NaN
    so all downstream null handling works uniformly.
    """
    def _to_nan(v):
        return np.nan if _is_effectively_empty(v) else v
    return series.apply(_to_nan)


# ─────────────────────────────────────────────────────────────
# MAIN PARSE — returns everything frontend needs
# ─────────────────────────────────────────────────────────────

def parse_excel(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext == "csv":
        df = _read_csv(file_bytes)
        sheet_names  = ["Sheet1"]
        active_sheet = "Sheet1"
    else:
        xls = pd.ExcelFile(BytesIO(file_bytes), engine="openpyxl")
        sheet_names  = xls.sheet_names
        active_sheet = sheet_names[0]
        df = _read_sheet(xls, active_sheet)

    # ── Normalize string empties on load ──
    df = _normalize_df_empties(df)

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


def _normalize_df_empties(df: pd.DataFrame) -> pd.DataFrame:
    """Run _normalize_string_empties on all object/string columns."""
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = _normalize_string_empties(df[col])
    return df


def parse_sheet(file_bytes: bytes, sheet_name: str,
                page: int = 1, limit: int = 100) -> Dict[str, Any]:
    df     = _load_df(file_bytes, sheet_name)
    df     = _normalize_df_empties(df)
    offset = (page - 1) * limit
    cols   = _build_columns(df)
    rows   = _safe_rows(df.iloc[offset: offset + limit])
    try:
        magic = file_bytes[:4]
        if magic == b'PK\x03\x04':
            xls    = pd.ExcelFile(BytesIO(file_bytes), engine="openpyxl")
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

    # Always normalize string empties first so every op sees real NaN
    df = _normalize_df_empties(df)

    op_log: List[str] = []   # track what actually changed

    for op in operations:
        kind = op.get("op")
        col  = op.get("col")

        # ── validate column exists ──────────────────────────
        if col and col not in df.columns:
            op_log.append(f"SKIP {kind}: column '{col}' not found")
            continue

        # ────────────────────────────────────────────────────
        # remove_nulls
        # ────────────────────────────────────────────────────
        if kind == "remove_nulls":
            before = len(df)
            if col:
                # Only drop rows where THIS column is null
                df = df[~df[col].apply(_is_effectively_empty)]
            else:
                # Drop rows where ALL columns are null (safe default)
                df = df.dropna(how="all")
            op_log.append(f"remove_nulls({col or 'all-null rows'}): removed {before - len(df)} rows")

        # ────────────────────────────────────────────────────
        # fill_nulls
        # ────────────────────────────────────────────────────
        elif kind == "fill_nulls":
            fill_val = op.get("value", "")   # frontend sends the desired fill string

            if col:
                col_type  = detect_col_type(df[col])
                null_mask = df[col].apply(_is_effectively_empty)
                n_nulls   = null_mask.sum()

                if col_type == "number":
                    # Numeric column → fill with 0 or user-supplied number
                    num_fill = _coerce_fill_value(fill_val if fill_val != "" else "0", "number")
                    df.loc[null_mask, col] = num_fill
                    op_log.append(f"fill_nulls({col}): filled {n_nulls} nulls with {num_fill}")

                elif col_type == "string":
                    # String column → fill with "Unknown" or user-supplied text
                    str_fill = str(fill_val) if fill_val not in ("", "0") else "Unknown"
                    df.loc[null_mask, col] = str_fill
                    op_log.append(f"fill_nulls({col}): filled {n_nulls} string nulls with '{str_fill}'")

                elif col_type == "date":
                    # Date column — skip silently, can't infer a date
                    op_log.append(f"fill_nulls({col}): SKIPPED date column (can't auto-fill dates)")

                else:
                    # boolean / other
                    df.loc[null_mask, col] = fill_val if fill_val != "" else "Unknown"
                    op_log.append(f"fill_nulls({col}): filled {n_nulls} nulls with '{fill_val}'")

            else:
                # Global fill — split by column type
                for c in df.columns:
                    col_type  = detect_col_type(df[c])
                    null_mask = df[c].apply(_is_effectively_empty)
                    n_nulls   = null_mask.sum()
                    if n_nulls == 0:
                        continue

                    if col_type == "number":
                        num_fill = _coerce_fill_value(fill_val if fill_val != "" else "0", "number")
                        df.loc[null_mask, c] = num_fill
                        op_log.append(f"fill_nulls(global/{c}): filled {n_nulls} with {num_fill}")

                    elif col_type == "string":
                        str_fill = str(fill_val) if fill_val not in ("", "0") else "Unknown"
                        df.loc[null_mask, c] = str_fill
                        op_log.append(f"fill_nulls(global/{c}): filled {n_nulls} with '{str_fill}'")

                    elif col_type == "date":
                        op_log.append(f"fill_nulls(global/{c}): SKIPPED date column")

        # ────────────────────────────────────────────────────
        # remove_duplicates
        # ────────────────────────────────────────────────────
        elif kind == "remove_duplicates":
            before = len(df)
            subset = [col] if col else None
            df     = df.drop_duplicates(subset=subset)
            op_log.append(f"remove_duplicates({col or 'all cols'}): removed {before - len(df)} rows")

        # ────────────────────────────────────────────────────
        # trim_spaces  — also collapses internal multiple spaces
        # ────────────────────────────────────────────────────
        elif kind == "trim_spaces":
            target_cols = [col] if col else df.select_dtypes(include="object").columns.tolist()
            for c in target_cols:
                if c in df.columns:
                    # Only process non-null strings
                    mask      = df[c].notna() & df[c].apply(lambda v: isinstance(v, str))
                    before_s  = df.loc[mask, c].copy()
                    df.loc[mask, c] = df.loc[mask, c].str.strip().str.replace(r"\s+", " ", regex=True)
                    changed   = (df.loc[mask, c] != before_s).sum()
                    op_log.append(f"trim_spaces({c}): trimmed {changed} values")

        # ────────────────────────────────────────────────────
        # standardize_case  ← NEW
        # op = { op: "standardize_case", col: "...", value: "upper|lower|title" }
        # ────────────────────────────────────────────────────
        elif kind == "standardize_case":
            case_mode = (op.get("value") or "title").lower()
            target_cols = [col] if col else df.select_dtypes(include="object").columns.tolist()
            for c in target_cols:
                if c not in df.columns:
                    continue
                col_type = detect_col_type(df[c])
                if col_type != "string":
                    continue
                mask = df[c].notna() & df[c].apply(lambda v: isinstance(v, str))
                if case_mode == "upper":
                    df.loc[mask, c] = df.loc[mask, c].str.upper()
                elif case_mode == "lower":
                    df.loc[mask, c] = df.loc[mask, c].str.lower()
                else:
                    df.loc[mask, c] = df.loc[mask, c].str.title()
                op_log.append(f"standardize_case({c}, {case_mode})")

        # ────────────────────────────────────────────────────
        # remove_outliers  ← NEW  (IQR method, numeric cols only)
        # op = { op: "remove_outliers", col: "...", value: "1.5" }  ← IQR multiplier
        # ────────────────────────────────────────────────────
        elif kind == "remove_outliers":
            multiplier = float(op.get("value") or 1.5)
            target_cols = [col] if col else [
                c for c in df.columns if detect_col_type(df[c]) == "number"
            ]
            before = len(df)
            for c in target_cols:
                if c not in df.columns:
                    continue
                if detect_col_type(df[c]) != "number":
                    op_log.append(f"remove_outliers({c}): SKIPPED (not numeric)")
                    continue
                num = pd.to_numeric(df[c], errors="coerce")
                Q1, Q3 = num.quantile(0.25), num.quantile(0.75)
                IQR    = Q3 - Q1
                lower, upper = Q1 - multiplier * IQR, Q3 + multiplier * IQR
                df = df[(num.isna()) | ((num >= lower) & (num <= upper))]
            op_log.append(f"remove_outliers: removed {before - len(df)} outlier rows")

        # ────────────────────────────────────────────────────
        # change_type
        # ────────────────────────────────────────────────────
        elif kind == "change_type":
            target = op.get("type", "string")
            if col and col in df.columns:
                if target == "number":
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                elif target == "date":
                    df[col] = pd.to_datetime(df[col], errors="coerce")
                else:
                    df[col] = df[col].astype(str).replace("nan", np.nan)
                op_log.append(f"change_type({col} → {target})")

        # ────────────────────────────────────────────────────
        # rename_col
        # ────────────────────────────────────────────────────
        elif kind == "rename_col":
            new_name = op.get("new_name")
            if col and new_name and col in df.columns:
                df = df.rename(columns={col: new_name})
                op_log.append(f"rename_col('{col}' → '{new_name}')")

        # ────────────────────────────────────────────────────
        # remove_col
        # ────────────────────────────────────────────────────
        elif kind == "remove_col":
            if col and col in df.columns:
                df = df.drop(columns=[col])
                op_log.append(f"remove_col('{col}')")

        # ────────────────────────────────────────────────────
        # find_replace
        # ────────────────────────────────────────────────────
        elif kind == "find_replace":
            find    = op.get("find", "")
            replace = op.get("replace", "")
            if col and col in df.columns:
                mask    = df[col].notna()
                before_s = df.loc[mask, col].astype(str).copy()
                df.loc[mask, col] = df.loc[mask, col].astype(str).str.replace(find, replace, regex=False)
                changed = (df.loc[mask, col] != before_s).sum()
                op_log.append(f"find_replace({col}, '{find}' → '{replace}'): {changed} cells changed")

        # ────────────────────────────────────────────────────
        # extract_date_parts  ← NEW
        # op = { op: "extract_date_parts", col: "OrderDate" }
        # Creates: OrderDate_Year, OrderDate_Month, OrderDate_Day columns
        # ────────────────────────────────────────────────────
        elif kind == "extract_date_parts":
            if col and col in df.columns:
                dt = pd.to_datetime(df[col], errors="coerce")
                df[f"{col}_Year"]  = dt.dt.year
                df[f"{col}_Month"] = dt.dt.month
                df[f"{col}_Day"]   = dt.dt.day
                op_log.append(f"extract_date_parts({col}): added Year/Month/Day columns")

        else:
            op_log.append(f"UNKNOWN op: {kind}")

    cols = _build_columns(df)
    rows = _safe_rows(df.head(500))
    return {
        "columns":    cols,
        "rows":       rows,
        "total_rows": len(df),
        "health":     _data_health(df),
        "op_log":     op_log,   # ← frontend can show what happened
    }


def _coerce_fill_value(val: str, col_type: str):
    if col_type == "number":
        try:
            return float(val) if "." in str(val) else int(val)
        except (ValueError, TypeError):
            return 0
    return val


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
    df = _normalize_df_empties(df)

    if filters:
        for f in filters:
            col, op, val = f.get("col"), f.get("op"), f.get("value")
            if col not in df.columns:
                continue
            col_s = df[col]

            if op == "eq":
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
            elif op == "is_null":
                df = df[df[col].apply(_is_effectively_empty)]
            elif op == "is_not_null":
                df = df[~df[col].apply(_is_effectively_empty)]

    if search:
        mask = df.apply(lambda row: row.astype(str).str.contains(search, case=False).any(), axis=1)
        df = df[mask]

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
    df = _normalize_df_empties(df)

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
# CHART DATA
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
    df = _normalize_df_empties(df)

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

def export_csv(file_bytes: bytes, sheet: str, filters: Optional[List[Dict]] = None) -> bytes:
    df  = _load_df(file_bytes, sheet)
    df  = _normalize_df_empties(df)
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
        # Count effective empties (includes "", "null", "na" etc)
        null_count = int(df[c].apply(_is_effectively_empty).sum())
        sample     = df[c].dropna().head(5).tolist()
        entry: Dict[str, Any] = {
            "name":          c,
            "type":          col_type,
            "null_count":    null_count,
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
    # ✅ removed _is_effectively_empty check here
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

    # Count effective empties (catches "", "null", "na" etc too)
    null_cells = int(sum(df[c].apply(_is_effectively_empty).sum() for c in df.columns))
    dup_rows   = int(df.duplicated().sum())
    null_pct   = round(null_cells / total_cells * 100, 1) if total_cells else 0
    dup_pct    = round(dup_rows   / len(df)       * 100, 1) if len(df)    else 0
    clean_score = max(0, round(100 - null_pct - dup_pct, 0))

    col_issues = []
    for c in df.columns:
        nc = int(df[c].apply(_is_effectively_empty).sum())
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

    # Pick best columns (highest cardinality text, highest range numeric)
    best_text = max(text_cols, key=lambda c: c["unique_count"]) if text_cols else None
    best_num  = max(num_cols,  key=lambda c: (c.get("max") or 0) - (c.get("min") or 0)) if num_cols else None

    suggs = []
    if date_cols and best_num:
        suggs.append({"type": "line",  "x": date_cols[0]["name"], "y": best_num["name"],  "reason": "Date + number → trend line"})
    if best_text and best_num:
        suggs.append({"type": "bar",   "x": best_text["name"],    "y": best_num["name"],  "reason": "Category + number → bar chart"})
    if best_text and best_num:
        suggs.append({"type": "pie",   "x": best_text["name"],    "y": best_num["name"],  "reason": "Category distribution → pie"})
    if len(num_cols) >= 2:
        suggs.append({"type": "area",  "x": num_cols[0]["name"],  "y": num_cols[1]["name"], "reason": "Two numeric → area comparison"})
    if best_text and best_num and best_text["unique_count"] >= 3:
        suggs.append({"type": "radar", "x": best_text["name"],    "y": best_num["name"],  "reason": "Multi-category → radar"})

    return suggs[:4]