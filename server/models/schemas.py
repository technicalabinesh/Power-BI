from pydantic import BaseModel
from typing import Optional, List, Any, Dict

class ColumnInfo(BaseModel):
    name: str
    type: str
    null_count:    int       = 0
    unique_count:  int       = 0
    sample_values: List[Any] = []

class UploadResponse(BaseModel):
    filename:    str
    sheets:      List[str]
    activeSheet: str
    columns:     List[ColumnInfo]
    rows:        List[Dict[str, Any]]
    total_rows:  int
    metadata:    Dict[str, Any] = {}

class ChartRequest(BaseModel):
    x_col:      str
    y_col:      str
    chart_type: str = "bar"
    filters:    Optional[Dict[str, Any]] = None

class ChartResponse(BaseModel):
    labels:     List[str]
    values:     List[float]
    chart_type: str
    title:      str

class AIQueryRequest(BaseModel):
    query:   str
    context: Optional[Dict[str, Any]] = None

class AIQueryResponse(BaseModel):
    answer:           str
    chart_suggestion: Optional[Dict[str, Any]] = None