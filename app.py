import json
import os
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, Request
from starlette.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend.api import router, PUBLIC

ROOT = Path(__file__).resolve().parent
IS_CLOUD = bool(os.getenv("RENDER") or os.getenv("PORT"))

allowed_hosts = ["localhost", "127.0.0.1", "testserver", "*.onrender.com"]
if os.getenv("RENDER_EXTERNAL_HOSTNAME"):
    allowed_hosts.append(os.environ["RENDER_EXTERNAL_HOSTNAME"])
if os.getenv("PROPER_ALLOWED_HOSTS"):
    allowed_hosts.extend(
        h.strip() for h in os.environ["PROPER_ALLOWED_HOSTS"].split(",") if h.strip()
    )
if IS_CLOUD:
    allowed_hosts = ["*"]

app = FastAPI(
    title="PROPER · аналитика Т-Авто", version="3.0", openapi_url=None, docs_url=None, redoc_url=None
)
app.add_middleware(GZipMiddleware, minimum_size=1200)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    if request.method not in ("GET", "HEAD"):
        return JSONResponse({"detail":"Только чтение"},405,headers={"Allow":"GET, HEAD"})
    o = request.headers.get("origin")
    if o:
        parsed = urlsplit(o)
        host = request.headers.get("host")
        if parsed.netloc != host or parsed.scheme not in ("http", "https"):
            return JSONResponse(
                {"detail": "Разрешены только запросы с того же домена приложения."}, 403
            )
    resp = await call_next(request)
    resp.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
    )
    resp.headers["Cache-Control"] = "no-cache"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    return resp


app.include_router(router, prefix="/api")
app.mount("/", StaticFiles(directory=PUBLIC, html=True), name="local")

HOST = "0.0.0.0" if IS_CLOUD else os.getenv("PROPER_HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8765"))
URL = f"http://127.0.0.1:{PORT}"


def open_ready():
    for _ in range(120):
        try:
            with urllib.request.urlopen(URL + "/api/health", timeout=1) as r:
                if json.load(r).get("ready"):
                    print("Готово. Откройте", URL, "Для остановки нажмите Ctrl+C.")
                    if not os.getenv("PROPER_NO_BROWSER") and not IS_CLOUD:
                        webbrowser.open(URL)
                    return
        except (OSError, ValueError):
            pass
        time.sleep(0.25)
    print(f"Сервер не ответил. Проверьте порт {PORT}.")


if __name__ == "__main__":
    if not IS_CLOUD:
        threading.Thread(target=open_ready, daemon=True).start()
    uvicorn.run(app, host=HOST, port=PORT, access_log=False)
