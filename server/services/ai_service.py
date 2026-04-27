import json
import os
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from io import BytesIO
from openai import AzureOpenAI

# ─── Azure OpenAI client ──────────────────────────────────────
ENDPOINT         = os.getenv("AZURE_OPENAI_ENDPOINT", "https://abinesh-6966-resource.cognitiveservices.azure.com/")
DEPLOYMENT       = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.3-chat")
API_KEY          = os.getenv("AZURE_OPENAI_KEY", "")
API_VERSION      = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")

client = AzureOpenAI(
    api_version    = API_VERSION,
    azure_endpoint = ENDPOINT,
    api_key        = API_KEY,
)


def _call_azure(system: str, user: str, max_tokens: int = 800) -> str:
    """Single helper — all AI calls go through here."""
    response = client.chat.completions.create(
        model      = DEPLOYMENT,
        messages   = [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        max_completion_tokens = max_tokens,
    )
    return response.choices[0].message.content.strip()


# ══════════════════════════════════════════════════════════════
# FEATURE 1 — Instant data summary on upload
# ══════════════════════════════════════════════════════════════

def generate_data_summary(
    columns:    List[Dict[str, Any]],
    total_rows: int,
    metadata:   Dict[str, Any],
    filename:   str,
) -> Dict[str, Any]:
    """
    Called right after a file is uploaded and parsed.
    Sends column metadata + stats to Azure OpenAI.
    Returns a narrative summary + suggested questions.
    """

    # Build a compact column description for the prompt
    col_descriptions = []
    for col in columns:
        if col["type"] == "number":
            col_descriptions.append(
                f"- {col['name']} (numeric): min={col.get('min')}, "
                f"max={col.get('max')}, avg={col.get('mean')}, "
                f"nulls={col['null_count']}"
            )
        else:
            samples = ", ".join(str(v) for v in col.get("sample_values", [])[:5] if v is not None)
            col_descriptions.append(
                f"- {col['name']} ({col['type']}): {col['unique_count']} unique values. "
                f"Examples: {samples}. Nulls: {col['null_count']}"
            )

    col_text = "\n".join(col_descriptions)

    system_prompt = """You are a senior data analyst. Given column metadata from an uploaded dataset,
write a clear, specific 3–5 sentence summary of what this data is about and what the most
interesting patterns are. Then suggest exactly 3 questions the user should explore.

Rules:
- Mention actual column names and specific numbers from the stats
- Never use vague phrases like "this dataset contains" or "the data shows"
- Be direct: start with the most interesting insight
- Suggested questions must be answerable using the available columns

Return ONLY valid JSON in this exact format, no markdown, no explanation:
{
  "summary": "3-5 sentence narrative here",
  "questions": ["Question 1?", "Question 2?", "Question 3?"]
}"""

    user_prompt = f"""File: {filename}
Total rows: {total_rows:,}
Columns ({len(columns)} total):
{col_text}"""

    try:
        raw = _call_azure(system_prompt, user_prompt, max_tokens=600)

        # Strip markdown fences if present
        clean = raw.strip()
        if clean.startswith("```"):
            clean = clean.split("```")[1]
            if clean.startswith("json"):
                clean = clean[4:]
        clean = clean.strip()

        result = json.loads(clean)
        return {
            "summary":   result.get("summary", ""),
            "questions": result.get("questions", []),
            "status":    "success",
        }

    except json.JSONDecodeError:
        # If AI returns plain text instead of JSON, handle gracefully
        return {
            "summary":   raw,
            "questions": [],
            "status":    "success",
        }
    except Exception as e:
        return {
            "summary":   f"Could not generate summary: {str(e)}",
            "questions": [],
            "status":    "error",
        }


# ══════════════════════════════════════════════════════════════
# FEATURE 2 — Natural Language → Chart config
# ══════════════════════════════════════════════════════════════

VALID_CHART_TYPES = [
    "bar", "column", "line", "area", "pie", "donut",
    "radar", "scatter", "histogram", "funnel",
    "waterfall", "stackedbar", "bubble", "step",
]

VALID_AGG_FUNCS = ["sum", "avg", "count", "min", "max"]


def nl_to_chart(
    question: str,
    columns:  List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Converts a plain-English question into a chart config.
    Returns { chart_type, x_col, y_col, agg_func, title, explanation }
    which maps directly to ChartBuilder's existing state.
    """

    # Separate column types for the prompt
    num_cols  = [c["name"] for c in columns if c["type"] == "number"]
    text_cols = [c["name"] for c in columns if c["type"] == "string"]
    date_cols = [c["name"] for c in columns if c["type"] == "date"]

    system_prompt = """You are a data visualization expert. Given a user question and dataset columns,
return the best chart configuration to answer that question.

Available chart types: bar, column, line, area, pie, donut, radar, scatter, histogram, funnel, waterfall, stackedbar, bubble, step

Rules for chart type selection:
- bar/column → comparing categories
- line/area → trends over time or ordered data
- pie/donut → showing proportions (use only if ≤ 8 categories)
- scatter/bubble → correlation between two numeric columns
- radar → comparing multiple metrics across categories
- histogram → distribution of a single numeric column
- funnel → sequential stages/conversion
- waterfall → running totals or cumulative changes

Aggregation function rules:
- sum → totals, revenue, quantity
- avg → rates, scores, averages
- count → frequency, how many
- min/max → extremes

Return ONLY valid JSON, no markdown:
{
  "chart_type": "bar",
  "x_col": "column_name_for_x_axis",
  "y_col": "column_name_for_y_axis",
  "agg_func": "sum",
  "title": "Short descriptive chart title",
  "explanation": "One sentence why this chart answers the question"
}"""

    user_prompt = f"""Question: "{question}"

Available columns:
- Text/Category columns: {', '.join(text_cols) if text_cols else 'none'}
- Numeric columns: {', '.join(num_cols) if num_cols else 'none'}
- Date columns: {', '.join(date_cols) if date_cols else 'none'}

Pick the best x_col and y_col from the lists above to answer the question."""

    try:
        raw = _call_azure(system_prompt, user_prompt, max_tokens=400)

        clean = raw.strip()
        if clean.startswith("```"):
            clean = clean.split("```")[1]
            if clean.startswith("json"):
                clean = clean[4:]
        clean = clean.strip()

        result = json.loads(clean)

        # Validate — make sure columns actually exist
        chart_type = result.get("chart_type", "bar")
        x_col      = result.get("x_col", "")
        y_col      = result.get("y_col", "")
        agg_func   = result.get("agg_func", "sum")

        if chart_type not in VALID_CHART_TYPES:
            chart_type = "bar"
        if agg_func not in VALID_AGG_FUNCS:
            agg_func = "sum"

        # Fallback column selection if AI picked a non-existent column
        all_col_names = [c["name"] for c in columns]
        if x_col not in all_col_names and text_cols:
            x_col = text_cols[0]
        if y_col not in all_col_names and num_cols:
            y_col = num_cols[0]

        return {
            "chart_type":  chart_type,
            "x_col":       x_col,
            "y_col":       y_col,
            "agg_func":    agg_func,
            "title":       result.get("title", question),
            "explanation": result.get("explanation", ""),
            "status":      "success",
        }

    except json.JSONDecodeError:
        # Fallback: return sensible defaults
        return {
            "chart_type":  "bar",
            "x_col":       text_cols[0] if text_cols else "",
            "y_col":       num_cols[0]  if num_cols  else "",
            "agg_func":    "sum",
            "title":       question,
            "explanation": "Could not parse AI response, showing default chart.",
            "status":      "fallback",
        }
    except Exception as e:
        return {
            "chart_type":  "bar",
            "x_col":       text_cols[0] if text_cols else "",
            "y_col":       num_cols[0]  if num_cols  else "",
            "agg_func":    "sum",
            "title":       question,
            "explanation": str(e),
            "status":      "error",
        }