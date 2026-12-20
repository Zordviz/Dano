"""Only the packaged aggregate directory and the UI are web-accessible."""
from pathlib import Path

from fastapi import APIRouter, HTTPException

PUBLIC = Path(__file__).resolve().parents[1] / "frontend"
router = APIRouter()


@router.get("/health")
def health():
    for file in ("index.html", "app.js", "v3/meta.txt", "v3/sim3.txt", "v3/all-incoming-7.txt"):
        if not (PUBLIC / file).is_file():
            raise HTTPException(503, "Витрина не собрана")
    return {"ready": True, "service": "PROPER", "version": "3.0"}
