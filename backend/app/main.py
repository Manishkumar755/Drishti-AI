"""Drishti-AI HTTP API."""
from pathlib import Path

from fastapi import FastAPI, HTTPException

from cv_engine.events.clip_analysis import analyze_zone

app = FastAPI(title="Drishti-AI", version="0.1.0")

ROOT = Path(__file__).resolve().parents[2]
VIDEO = ROOT / "data" / "samples" / "traffic_clip.mp4"
MODEL = ROOT / "models" / "yolo11n.pt"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/zones/count")
def zones_count() -> dict:
    if not VIDEO.exists():
        raise HTTPException(status_code=404, detail="sample clip not found")
    return analyze_zone(str(VIDEO), str(MODEL))