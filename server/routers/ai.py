import os
import json
import traceback
import pandas as pd
import numpy as np
from io import BytesIO
from typing import Optional
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from dotenv import load_dotenv
load_dotenv()

from openai import AzureOpenAI

router = APIRouter()

print("=== AI Router ENV CHECK ===")
print("ENDPOINT  :", os.environ.get("AZURE_OPENAI_ENDPOINT",    "❌ NOT FOUND"))
print("DEPLOYMENT:", os.environ.get("AZURE_OPENAI_DEPLOYMENT",  "❌ NOT FOUND"))
print("API VER   :", os.environ.get("AZURE_OPENAI_API_VERSION", "❌ NOT FOUND"))
key = os.environ.get("AZURE_OPENAI_KEY", "")
print("KEY       :", key[:12] + "..." if key else "❌ NOT FOUND")
print("===========================")

client = AzureOpenAI(
    azure_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", ""),
    api_key        = os.environ.get("AZURE_OPENAI_KEY", ""),
    api_version    = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
)
DEPLOYMENT = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")

from routers.excel import _file_store


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def _get_df(session_id: str) -> pd.DataFrame:
    fb = _file_store.get(session_id)
    if not fb:
        raise HTTPException(404, "Session expired — please re-upload the file")
    try:
        return pd.read_excel(BytesIO(fb), engine="openpyxl")
    except Exception:
        try:
            return pd.read_csv(BytesIO(fb))
        except Exception as e:
            raise HTTPException(422, f"Could not read file: {e}")


def _get_any_df() -> tuple:
    if not _file_store:
        raise HTTPException(404, "No file uploaded — please upload a file first")
    session_id = list(_file_store.keys())[-1]
    return session_id, _get_df(session_id)


def _df_schema(df: pd.DataFrame) -> dict:
    schema = []
    for col in df.columns:
        kind = "number" if df[col].dtype.kind in "iufcb" else "string"
        schema.append({
            "name":   col,
            "type":   kind,
            "dtype":  str(df[col].dtype),
            "sample": df[col].dropna().head(5).tolist(),
        })
    return {"columns": schema, "row_count": len(df)}


def _call_ai(system: str, user: str, json_mode: bool = True) -> str:
    kwargs = {}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(
        model                 = DEPLOYMENT,
        messages              = [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        max_completion_tokens = 1000,
        temperature           = 1,
        **kwargs,
    )
    return resp.choices[0].message.content


# ─────────────────────────────────────────────────────────────
# FEATURE 1 — AUTO INSIGHT CARDS  (pure pandas, no AI cost)
# GET /api/ai/insights?session_id=...
# ─────────────────────────────────────────────────────────────

def _detect_insights(df: pd.DataFrame) -> list:
    """
    Pure pandas logic — no AI call needed.
    Returns list of insight cards: { icon, type, title, value, sub, color }
    """
    insights = []
    num_cols  = [c for c in df.columns if df[c].dtype.kind in "iufcb"]
    text_cols = [c for c in df.columns if df[c].dtype.kind not in "iufcb"]

    # ── 1. Top performer (highest sum in best text+num combo) ──
    if text_cols and num_cols:
        grp_col = text_cols[0]
        val_col = num_cols[0]
        grouped = df.groupby(grp_col)[val_col].sum().sort_values(ascending=False)
        if len(grouped) > 0:
            top_name  = str(grouped.index[0])
            top_val   = grouped.iloc[0]
            insights.append({
                "icon":  "🏆",
                "type":  "top_performer",
                "title": f"Top {grp_col}",
                "value": top_name,
                "sub":   f"{val_col}: {_fmt(top_val)}",
                "color": "#00d4a8",
            })

    # ── 2. Worst performer ──
    if text_cols and num_cols:
        grp_col = text_cols[0]
        val_col = num_cols[0]
        grouped = df.groupby(grp_col)[val_col].sum().sort_values(ascending=True)
        if len(grouped) > 1:
            worst_name = str(grouped.index[0])
            worst_val  = grouped.iloc[0]
            avg_val    = grouped.mean()
            pct_diff   = ((worst_val - avg_val) / avg_val * 100) if avg_val != 0 else 0
            insights.append({
                "icon":  "📉",
                "type":  "worst_performer",
                "title": f"Lowest {grp_col}",
                "value": worst_name,
                "sub":   f"{pct_diff:.1f}% below average",
                "color": "#f7664f",
            })

    # ── 3. Data quality warning (nulls) ──
    null_info = []
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        null_pct   = null_count / len(df) * 100
        if null_pct > 5:
            null_info.append(f"{col} ({null_pct:.0f}% missing)")
    if null_info:
        insights.append({
            "icon":  "⚠️",
            "type":  "data_warning",
            "title": "Data Quality Issue",
            "value": f"{len(null_info)} column{'s' if len(null_info)>1 else ''} with nulls",
            "sub":   ", ".join(null_info[:2]),
            "color": "#f7b64f",
        })

    # ── 4. Fastest growing (if 2+ text cols: compare subgroups) ──
    if len(text_cols) >= 2 and num_cols:
        grp_col = text_cols[0]
        val_col = num_cols[0]
        grouped = df.groupby(grp_col)[val_col].sum()
        if len(grouped) >= 3:
            mean_val = grouped.mean()
            above    = grouped[grouped > mean_val * 1.3]
            if len(above) > 0:
                fastest      = str(above.idxmax())
                fastest_val  = above.max()
                pct_above    = ((fastest_val - mean_val) / mean_val * 100)
                insights.append({
                    "icon":  "📈",
                    "type":  "fastest_growing",
                    "title": "Outperformer",
                    "value": fastest,
                    "sub":   f"+{pct_above:.0f}% above average",
                    "color": "#4f8ef7",
                })

    # ── 5. Best secondary dimension (2nd text col) ──
    if len(text_cols) >= 2 and num_cols:
        grp_col2 = text_cols[1]
        val_col  = num_cols[0]
        grouped2 = df.groupby(grp_col2)[val_col].sum().sort_values(ascending=False)
        if len(grouped2) > 0:
            best2_name = str(grouped2.index[0])
            best2_val  = grouped2.iloc[0]
            insights.append({
                "icon":  "🎯",
                "type":  "best_secondary",
                "title": f"Best {grp_col2}",
                "value": best2_name,
                "sub":   f"{val_col}: {_fmt(best2_val)}",
                "color": "#9b7ff7",
            })

    # ── 6. Total records stat ──
    insights.append({
        "icon":  "📊",
        "type":  "total_records",
        "title": "Dataset Size",
        "value": f"{len(df):,} rows",
        "sub":   f"{len(df.columns)} columns · {len(num_cols)} numeric",
        "color": "#60a5fa",
    })

    # ── 7. Duplicate rows warning ──
    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        insights.append({
            "icon":  "🔁",
            "type":  "duplicates",
            "title": "Duplicate Rows",
            "value": f"{dup_count:,} duplicates found",
            "sub":   f"{dup_count/len(df)*100:.1f}% of total rows",
            "color": "#f7664f",
        })

    return insights[:6]  # max 6 cards


def _fmt(v) -> str:
    try:
        v = float(v)
        if v >= 1e7:  return f"₹{v/1e7:.1f}Cr"
        if v >= 1e5:  return f"₹{v/1e5:.1f}L"
        if v >= 1e3:  return f"₹{v/1e3:.1f}K"
        return f"{v:,.0f}"
    except:
        return str(v)


@router.get("/ai/insights")
async def ai_insights(session_id: str = Query(...)):
    """
    Returns auto insight cards — pure pandas, no AI cost.
    Called on upload. Fast (<200ms).
    """
    try:
        df       = _get_df(session_id)
        insights = _detect_insights(df)
        return {"insights": insights, "total": len(insights)}
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"Insights failed: {e}")


# ─────────────────────────────────────────────────────────────
# FEATURE 2 — CHART-LEVEL AI SUMMARY
# POST /api/ai/chart-summary
# ─────────────────────────────────────────────────────────────

class ChartSummaryRequest(BaseModel):
    session_id: Optional[str] = None
    chart_type: str
    title:      str
    x_col:      str
    y_col:      str
    chart_data: list   # [{ name, value }, ...]


@router.post("/ai/chart-summary")
async def ai_chart_summary(req: ChartSummaryRequest):
    """
    Takes a chart's data and returns a plain-English business insight.
    e.g. "Top 3 categories contribute 67% of revenue. Electronics leads at 34%."
    """
    if not req.chart_data:
        raise HTTPException(400, "chart_data is required")

    # Build context from chart data
    total = sum(d.get("value", 0) for d in req.chart_data)
    top3  = req.chart_data[:3]
    data_lines = "\n".join(
        f"  {d['name']}: {d['value']:,.2f} ({d['value']/total*100:.1f}% of total)"
        if total > 0 else f"  {d['name']}: {d['value']:,.2f}"
        for d in req.chart_data[:10]
    )

    system_msg = """You are a business analyst writing insight summaries for a BI dashboard.
Given chart data, write 2-3 sentences of plain English business insight.

Rules:
- Start with the most important finding
- Mention specific names and numbers from the data
- End with one actionable or notable observation
- Never say "the chart shows" or "this graph displays"
- Write like a human analyst, not a robot
- Keep it under 60 words

Respond ONLY with JSON: { "summary": "your insight here" }"""

    user_msg = f"""Chart: "{req.title}"
Type: {req.chart_type}
X-axis: {req.x_col} | Y-axis: {req.y_col}
Total: {_fmt(total)}
Data (top 10):
{data_lines}"""

    try:
        raw  = _call_ai(system_msg, user_msg, json_mode=True)
        data = json.loads(raw)
        return {"summary": data.get("summary", "")}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"Chart summary failed: {e}")


# ─────────────────────────────────────────────────────────────
# EXISTING — GET /api/ai/summary  (DataSummaryCard)
# ─────────────────────────────────────────────────────────────

@router.get("/ai/summary")
async def ai_summary(session_id: str = Query(...)):
    df     = _get_df(session_id)
    schema = _df_schema(df)

    stats_lines = []
    for col in schema["columns"]:
        s = df[col["name"]]
        if col["type"] == "number":
            stats_lines.append(
                f"  {col['name']} (number): min={s.min():.2f}, max={s.max():.2f}, "
                f"mean={s.mean():.2f}, nulls={s.isna().sum()}"
            )
        else:
            top = s.value_counts().head(3).to_dict()
            stats_lines.append(
                f"  {col['name']} (text): {s.nunique()} unique, "
                f"top={list(top.keys())[:3]}, nulls={s.isna().sum()}"
            )

    user_msg = (
        f"Dataset has {schema['row_count']} rows and {len(schema['columns'])} columns.\n"
        f"Column stats:\n" + "\n".join(stats_lines)
    )

    system_msg = """You are a data analyst. Given column stats for a dataset, respond ONLY with valid JSON:
{
  "summary": "2-3 sentence plain English description of what the data is about and key highlights",
  "suggested_questions": [
    "Question 1 referencing actual column names",
    "Question 2 referencing actual column names",
    "Question 3 referencing actual column names",
    "Question 4 referencing actual column names"
  ]
}"""

    try:
        raw  = _call_ai(system_msg, user_msg, json_mode=True)
        data = json.loads(raw)
        return {
            "summary":             data.get("summary", ""),
            "suggested_questions": data.get("suggested_questions", []),
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"AI summary failed: {e}")


# ─────────────────────────────────────────────────────────────
# EXISTING — POST /ai-query  (NLChartPanel + PropertiesPanel)
# ─────────────────────────────────────────────────────────────

class NLQueryRequest(BaseModel):
    question:   Optional[str] = None
    query:      Optional[str] = None
    session_id: Optional[str] = None
    columns:    Optional[list] = None


@router.post("/ai-query")
async def ai_query(req: NLQueryRequest):
    actual_question = req.question or req.query or ""
    if not actual_question:
        raise HTTPException(400, "question or query field is required")

    if req.session_id:
        df = _get_df(req.session_id)
    else:
        _, df = _get_any_df()

    schema      = _df_schema(df)
    col_summary = ", ".join(f"{c['name']} ({c['type']})" for c in schema["columns"])

    system_msg = f"""You are a data analyst that converts natural language questions into chart configs.
Available columns: {col_summary}
Total rows: {schema['row_count']}

Respond ONLY with valid JSON:
{{
  "chart_type": "bar",
  "x_col": "<exact column name>",
  "y_col": "<exact column name>",
  "agg_func": "sum",
  "top_n": 10,
  "title": "Short descriptive chart title",
  "explanation": "One sentence explaining what this chart shows"
}}

Rules:
- x_col must be a text/category column
- y_col must be a number column
- chart_type: bar, line, area, pie, donut, radar, scatter, histogram, column
- agg_func: sum, mean, count, max, min
- trend/over time → line or area
- distribution/breakdown → pie or donut
- comparison → bar or column"""

    try:
        raw    = _call_ai(system_msg, actual_question, json_mode=True)
        config = json.loads(raw)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"AI query failed: {e}")

    x_col = config.get("x_col", "")
    y_col = config.get("y_col", "")

    if x_col not in df.columns:
        raise HTTPException(422, f"AI chose x_col='{x_col}' — not found. Columns: {list(df.columns)}")
    if y_col not in df.columns:
        raise HTTPException(422, f"AI chose y_col='{y_col}' — not found. Columns: {list(df.columns)}")

    agg_func = config.get("agg_func", "sum")
    top_n    = min(int(config.get("top_n", 10)), 20)
    agg_map  = {"sum":"sum","mean":"mean","count":"count","max":"max","min":"min"}

    try:
        grouped = (
            df.groupby(x_col)[y_col]
            .agg(agg_map.get(agg_func, "sum"))
            .reset_index()
            .sort_values(y_col, ascending=False)
            .head(top_n)
        )
        chart_data = [
            {"name": str(row[x_col]), "value": round(float(row[y_col]), 2)}
            for _, row in grouped.iterrows()
        ]
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(422, f"Data aggregation failed: {e}")

    return {
        "chart_type":  config.get("chart_type", "bar"),
        "x_col":       x_col,
        "y_col":       y_col,
        "agg_func":    agg_func,
        "title":       config.get("title", f"{y_col} by {x_col}"),
        "explanation": config.get("explanation", ""),
        "chart_data":  chart_data,
    }