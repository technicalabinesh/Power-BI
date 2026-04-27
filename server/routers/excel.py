import uuid
from typing import List, Optional
from fastapi import APIRouter, File, UploadFile, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel
from services.excel_service import (
    parse_excel, parse_sheet, apply_cleaning,
    query_data, group_aggregate, generate_chart_data, export_csv,
)

router = APIRouter()

# In-memory session store  { session_id: bytes }
_file_store: dict = {}

ALLOWED_EXT = {".xlsx", ".xls", ".csv"}
MAX_SIZE    = 50 * 1024 * 1024   # 50 MB


# ── Pydantic models ────────────────────────────────────────────

class CleanOp(BaseModel):
    op:       str
    col:      Optional[str] = None
    value:    Optional[str] = None
    new_name: Optional[str] = None
    find:     Optional[str] = None
    replace:  Optional[str] = None
    type:     Optional[str] = None

class CleanRequest(BaseModel):
    session_id:  str
    sheet:       Optional[str] = None
    operations:  List[CleanOp]

class FilterCond(BaseModel):
    col:   str
    op:    str        # eq | neq | gt | lt | gte | lte | contains | starts
    value: str

class QueryRequest(BaseModel):
    session_id: str
    sheet:      Optional[str]  = None
    filters:    Optional[List[FilterCond]] = None
    sort_col:   Optional[str]  = None
    sort_dir:   str            = "asc"
    search:     Optional[str]  = None
    page:       int            = 1
    limit:      int            = 100

class GroupRequest(BaseModel):
    session_id: str
    sheet:      Optional[str] = None
    group_cols: List[str]
    agg_col:    str
    agg_func:   str            = "sum"
    top_n:      int            = 20
    filters:    Optional[List[FilterCond]] = None

class ChartRequest(BaseModel):
    session_id: str
    sheet:      Optional[str] = None
    x_col:      str
    y_col:      str
    chart_type: str = "bar"


# ── Upload ─────────────────────────────────────────────────────

@router.post("/upload")
async def upload_excel(file: UploadFile = File(...)):
    filename = file.filename or ""
    ext      = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if ext not in ALLOWED_EXT:
        raise HTTPException(400, f"Unsupported format '{ext}'. Use .xlsx, .xls, or .csv")

    file_bytes = await file.read()

    if len(file_bytes) == 0:
        raise HTTPException(400, "File is empty")
    if len(file_bytes) > MAX_SIZE:
        raise HTTPException(413, "File too large — max 50 MB")

    try:
        result = parse_excel(file_bytes, filename)
    except Exception as e:
        raise HTTPException(422, f"Could not parse file: {e}")

    session_id = str(uuid.uuid4())
    _file_store[session_id] = file_bytes
    result["session_id"] = session_id
    return result


# ── Sheet switch + pagination ──────────────────────────────────

@router.get("/sheet")
async def get_sheet(
    session_id: str = Query(...),
    sheet:      str = Query(...),
    page:       int = Query(1, ge=1),
    limit:      int = Query(100, le=500),
):
    fb = _get_file(session_id)
    try:
        return parse_sheet(fb, sheet, page, limit)
    except Exception as e:
        raise HTTPException(422, str(e))


# ── Data cleaning ──────────────────────────────────────────────

@router.post("/clean")
async def clean_data(req: CleanRequest):
    fb    = _get_file(req.session_id)
    sheet = _resolve_sheet(fb, req.sheet)
    ops   = [op.dict() for op in req.operations]
    try:
        result = apply_cleaning(fb, sheet, ops)
        # Persist cleaned bytes back — rebuild from result rows for now
        return result
    except Exception as e:
        raise HTTPException(422, str(e))


# ── Filter + sort + search + paginate ─────────────────────────

@router.post("/query")
async def query(req: QueryRequest):
    fb    = _get_file(req.session_id)
    sheet = _resolve_sheet(fb, req.sheet)
    filters = [f.dict() for f in req.filters] if req.filters else None
    try:
        return query_data(
            file_bytes=fb, sheet=sheet,
            filters=filters, sort_col=req.sort_col, sort_dir=req.sort_dir,
            search=req.search, page=req.page, limit=req.limit,
        )
    except Exception as e:
        raise HTTPException(422, str(e))


# ── Group by + aggregation ────────────────────────────────────

@router.post("/group")
async def group(req: GroupRequest):
    fb    = _get_file(req.session_id)
    sheet = _resolve_sheet(fb, req.sheet)
    filters = [f.dict() for f in req.filters] if req.filters else None
    try:
        return group_aggregate(
            file_bytes=fb, sheet=sheet,
            group_cols=req.group_cols, agg_col=req.agg_col,
            agg_func=req.agg_func, top_n=req.top_n, filters=filters,
        )
    except Exception as e:
        raise HTTPException(422, str(e))


# ── Chart data ────────────────────────────────────────────────

@router.post("/chart-data")
async def chart_data(req: ChartRequest):
    fb = _get_file(req.session_id)
    try:
        return generate_chart_data(
            file_bytes=fb, sheet=req.sheet,
            x_col=req.x_col, y_col=req.y_col, chart_type=req.chart_type,
        )
    except Exception as e:
        raise HTTPException(422, str(e))


# ── Export CSV ────────────────────────────────────────────────

@router.get("/export/csv")
async def export(session_id: str = Query(...), sheet: str = Query(...)):
    fb  = _get_file(session_id)
    csv = export_csv(fb, sheet)
    return Response(
        content=csv,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="export_{sheet}.csv"'},
    )


# ── Helpers ───────────────────────────────────────────────────

def _resolve_sheet(file_bytes: bytes, sheet: Optional[str]) -> str:
    """Return sheet name — use provided value or fall back to first sheet."""
    if sheet:
        return sheet
    import pandas as pd
    from io import BytesIO
    try:
        xls = pd.ExcelFile(BytesIO(file_bytes), engine="openpyxl")
        return xls.sheet_names[0]
    except Exception:
        return "Sheet1"

def _get_file(session_id: str) -> bytes:
    fb = _file_store.get(session_id)
    if not fb:
        raise HTTPException(404, "Session expired — please re-upload the file")
    return fb