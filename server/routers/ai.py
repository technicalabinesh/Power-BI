from fastapi import APIRouter, HTTPException, Query
from models.schemas import AIQueryRequest, AIQueryResponse
from services.ai_service import answer_query
from routers.excel import _file_store

router = APIRouter()

@router.post("/ai-query", response_model=AIQueryResponse)
async def ai_query(req: AIQueryRequest, session_id: str = Query(None)):
    """Answer a natural language question about the uploaded data."""

    # If no session, return a helpful fallback
    if not session_id or session_id not in _file_store:
        return AIQueryResponse(
            answer="Please upload an Excel file first, then ask your question.",
        )

    file_bytes = _file_store[session_id]
    result = answer_query(
        query      = req.query,
        file_bytes = file_bytes,
        sheet      = req.context.get("sheet") if req.context else None,
    )

    return AIQueryResponse(
        answer           = result.get("answer", ""),
        chart_suggestion = result.get("chart_suggestion"),
    )