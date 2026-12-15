"""CreditWise AI API. Run with `uvicorn api.main:app`. Interactive docs are at /docs."""
from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from api.routes import model, portfolio, predict
from src.utils.config import load_config

log = logging.getLogger("creditwise.api")


class BodyLimit:
    """Reject oversized requests, including chunked ones that do not declare a length."""

    def __init__(self, app: ASGIApp, limit: int):
        self.app, self.limit = app, limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        chunks, size, more = [], 0, True
        while more:
            m = await receive()
            if m["type"] != "http.request":
                return None
            size += len(m.get("body", b""))
            if size > self.limit:
                return await JSONResponse({"detail": f"Request body is over {self.limit // 1_000_000} MB"}, 413)(scope, receive, send)
            chunks.append(m.get("body", b""))
            more = m.get("more_body", False)
        sent = False

        async def replay() -> Message:
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": b"".join(chunks), "more_body": False}

        return await self.app(scope, replay, send)


app = FastAPI(title="CreditWise AI", version="1.0.0",
              description="Credit risk decision support. Educational prototype trained on historical US loans, not a lending authority.")
app.add_middleware(BodyLimit, limit=load_config()["api"]["max_body_mb"] * 1_000_000)
for r in (model.router, predict.router, portfolio.router):
    app.include_router(r)


@app.exception_handler(Exception)
async def unexpected(request: Request, exc: Exception) -> JSONResponse:
    log.exception("Unhandled error on %s", request.url.path)
    return JSONResponse({"detail": "Unexpected server error"}, 500)
