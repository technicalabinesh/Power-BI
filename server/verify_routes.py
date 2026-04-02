"""
Run this from your server folder to verify all routes are registered:
  cd C:\Bi project\bi-project\server
  python verify_routes.py
"""
try:
    from routers import excel
    routes = [r.path for r in excel.router.routes]
    required = ["/upload", "/sheet", "/clean", "/query", "/group", "/chart-data", "/export/csv"]
    print("=== Route Check ===")
    for r in required:
        status = "✅" if r in routes else "❌ MISSING"
        print(f"  {status}  /api{r}")
    if all(r in routes for r in required):
        print("\n✅ All routes registered correctly!")
    else:
        print("\n❌ Some routes missing — replace server/routers/excel.py with the new file")
except Exception as e:
    print(f"❌ Import error: {e}")
    print("Check that charts.py and ai.py exist in server/routers/")