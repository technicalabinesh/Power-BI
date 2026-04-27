from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

router = APIRouter()

from routers.excel import _file_store
from services.join_service import auto_detect_foreign_keys, join_sheets, group_joined


class SheetJoinConfig(BaseModel):
    sheet:    str
    join_key: str

class JoinRequest(BaseModel):
    session_id:    str
    sheet_configs: List[SheetJoinConfig]
    join_type:     str = "left"   # left | inner | outer
    page:          int = 1
    limit:         int = 200

class JoinGroupRequest(BaseModel):
    merged_rows: List[Dict[str, Any]]
    group_col:   str
    agg_col:     str
    agg_func:    str = "sum"
    top_n:       int = 20


@router.get("/join/detect-keys")
async def detect_keys(session_id: str, sheets: str):
    """
    Auto-detect FK candidates across sheets.
    sheets = comma-separated sheet names, e.g. "Sheet1,Sheet2,Sheet3"
    """
    fb = _file_store.get(session_id)
    if not fb:
        raise HTTPException(404, "Session expired — re-upload file")
    sheet_list = [s.strip() for s in sheets.split(",") if s.strip()]
    try:
        return auto_detect_foreign_keys(fb, sheet_list)
    except Exception as e:
        raise HTTPException(422, str(e))


@router.post("/join/merge")
async def merge_sheets(req: JoinRequest):
    """Merge multiple sheets on a common key column."""
    fb = _file_store.get(req.session_id)
    if not fb:
        raise HTTPException(404, "Session expired — re-upload file")
    try:
        result = join_sheets(
            file_bytes    = fb,
            sheet_configs = [c.dict() for c in req.sheet_configs],
            join_type     = req.join_type,
            page          = req.page,
            limit         = req.limit,
        )
        if "error" in result:
            raise HTTPException(422, result["error"])
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(422, str(e))


@router.post("/join/group")
async def group_merged(req: JoinGroupRequest):
    """Group-aggregate already-merged rows (for chart builder)."""
    try:
        return group_joined(
            merged_rows = req.merged_rows,
            group_col   = req.group_col,
            agg_col     = req.agg_col,
            agg_func    = req.agg_func,
            top_n       = req.top_n,
        )
    except Exception as e:
        raise HTTPException(422, str(e))