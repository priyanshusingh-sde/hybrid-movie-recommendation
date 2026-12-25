"""Minimal FastAPI app entrypoint for the HMR demo backend."""

from __future__ import annotations

from fastapi import FastAPI

app = FastAPI(title="Hybrid Movie Recommendation Engine", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok", "service": "hybrid-movie-recommendation"}
