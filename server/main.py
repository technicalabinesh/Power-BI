from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from routers import excel

app = FastAPI(title="DataFlow BI API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Show exact validation errors in response ──────────────────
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

app.include_router(excel.router, prefix="/api", tags=["Excel"])

@app.get("/")
def root():
    return {"message": "DataFlow BI API Ready", "version": "2.0.0"}

@app.get("/health")
def health():
    return {"status": "ok"}