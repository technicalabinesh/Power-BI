from fastapi import APIRouter, HTTPException, Query
from models.schemas import ChartRequest, ChartResponse
from services.excel_service import generate_chart_data

router = APIRouter()

# Reuse file store from excel router (shared via import)
from routers.excel import _file_store

@router.post("/generate-chart", response_model=ChartResponse)
async def generate_chart(req: ChartRequest, session_id: str = Query(...)):
    """Generate chart data from uploaded file."""
    file_bytes = _file_store.get(session_id)
    if not file_bytes:
        raise HTTPException(status_code=404, detail="Session not found. Re-upload file.")

    try:
        result = generate_chart_data(
            file_bytes  = file_bytes,
            sheet       = None,
            x_col       = req.x_col,
            y_col       = req.y_col,
            chart_type  = req.chart_type,
            filters     = req.filters,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))