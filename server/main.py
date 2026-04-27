from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from routers import excel
from routers import join_router
from routers import ai


app = FastAPI(title="DataFlow BI API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    print(f"\n=== 422 VALIDATION ERROR ===")
    print(f"URL: {request.url}")
    print(f"Errors: {exc.errors()}")
    body = await request.body()
    print(f"Body: {body.decode()[:500]}")
    print("=" * 30)
    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors(), "body_received": body.decode()[:200]},
    )

app.include_router(excel.router,       prefix="/api", tags=["Excel"])
app.include_router(join_router.router, prefix="/api", tags=["Join"])
app.include_router(ai.router,          prefix="/api", tags=["AI"])

# ── Root-level alias so both /ai-query and /api/ai-query work ─
from routers.ai import ai_query, NLQueryRequest

@app.post("/ai-query", tags=["AI-compat"])
async def ai_query_root(req: NLQueryRequest):
    print(f"\n=== /ai-query called ===")
    print(f"question  : {req.question}")
    print(f"query     : {req.query}")
    print(f"session_id: {req.session_id}")
    print(f"columns   : {len(req.columns or [])} cols")
    print("========================")
    return await ai_query(req)


@app.get("/")
def root():
    return {"message": "DataFlow BI API Ready", "version": "2.0.0"}

@app.get("/health")
def health():
    return {"status": "ok"}