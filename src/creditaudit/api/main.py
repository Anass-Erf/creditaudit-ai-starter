"""Local-only server factory. Configuration is explicit, no default credentials."""

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from creditaudit.api.routes import router
from creditaudit.api.schemas import ErrorResponse
from creditaudit.api.security import Credentials, ServiceError
from creditaudit.api.service import GraphService


class RequestBoundary:
    """Bound streamed bodies too; sanitize unexpected failures without logging inputs."""

    def __init__(self, app, limit=8192):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        chunks, size = [], 0
        headers = dict(scope["headers"])
        if b"origin" in headers:
            return await JSONResponse({"error": "BROWSER_ORIGIN_DENIED"}, 403)(scope, receive, send)
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            size += len(message.get("body", b""))
            if size > self.limit:
                return await JSONResponse({"error": "REQUEST_TOO_LARGE"}, 413)(scope, receive, send)
            chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                break
        delivered = False

        async def body():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": b"".join(chunks), "more_body": False}
            return await receive()

        async def safe_send(message):
            if message["type"] == "http.response.start":
                message["headers"] = [
                    *message["headers"],
                    (b"cache-control", b"no-store"),
                    (b"x-content-type-options", b"nosniff"),
                ]
            await send(message)

        try:
            await self.app(scope, body, safe_send)
        except Exception:
            await JSONResponse({"error": "INTERNAL_ERROR"}, 500)(scope, body, safe_send)


def create_app(service=None, credentials=None) -> FastAPI:
    credentials = credentials or Credentials.from_env()
    if service is None:
        if os.environ.get("CREDITAUDIT_TRUST_MODEL") != "yes":
            raise ValueError(
                "Explicit CREDITAUDIT_TRUST_MODEL=yes required for trusted local model"
            )
        service = GraphService(
            Path(os.environ.get("CREDITAUDIT_DATA", "data/raw/german.data")),
            Path(os.environ.get("CREDITAUDIT_ARTIFACTS", "artifacts")),
            Path(os.environ.get("CREDITAUDIT_STORE", "artifacts/application")),
            credentials.reviewer,
            trusted=True,
        )
    app = FastAPI(
        title="CreditAudit research demo",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        responses={
            code: {"model": ErrorResponse} for code in (401, 403, 404, 409, 413, 422, 429, 500)
        },
    )
    app.state.service, app.state.credentials = service, credentials
    app.add_middleware(RequestBoundary)
    hosts = ["127.0.0.1", "localhost"]
    if os.environ.get("CREDITAUDIT_CONTAINER_MODE") == "1":
        hosts.append("api")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)

    @app.exception_handler(ServiceError)
    async def domain_error(request, exc):
        headers = {"WWW-Authenticate": "Bearer"} if exc.status == 401 else {}
        return JSONResponse({"error": exc.code}, exc.status, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        return JSONResponse({"error": "INVALID_REQUEST"}, 422)

    app.include_router(router)
    return app


def main() -> None:
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=8000, workers=1, access_log=False)


if __name__ == "__main__":
    main()
