"""Входная граница HTTP с учётом фактически прочитанного тела."""

import logging

from starlette.responses import JSONResponse

from support_agent.audit import correlate

logger = logging.getLogger(__name__)


class RequestBoundary:
    def __init__(self, app, *, limit):
        self.app = app
        self.limit = limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        with correlate() as request_id:
            scope.setdefault("state", {})["correlation_id"] = request_id
            runtime = getattr(scope["app"].state, "runtime", None)
            started = False

            async def response_message(message):
                nonlocal started
                if message["type"] == "http.response.start":
                    started = True
                    message.setdefault("headers", []).append((b"x-request-id", request_id.encode()))
                    logger.info("request id=%s status=%s", request_id, message["status"])
                    if (
                        runtime is not None
                        and runtime.metrics is not None
                        and scope["path"].startswith("/api/")
                    ):
                        runtime.metrics.record_response(message["status"])
                await send(message)

            async def reject(status, detail, reason):
                if runtime is not None:
                    try:
                        runtime.audit.record(
                            "anonymous",
                            "request",
                            None,
                            "http_body",
                            "deny",
                            reason,
                            runtime.notification_access.policy().version,
                        )
                    except Exception:
                        logger.warning("body_audit_failed id=%s", request_id)
                await JSONResponse({"detail": detail}, status_code=status)(
                    scope, receive, response_message
                )

            lengths = [value for key, value in scope["headers"] if key == b"content-length"]
            if len(lengths) > 1 or (lengths and not lengths[0].isdigit()):
                await reject(400, "Некорректная длина запроса", "invalid_length")
                return
            if lengths and (len(lengths[0]) > 12 or int(lengths[0]) > self.limit):
                await reject(413, "Слишком большой запрос", "body_limit")
                return

            body = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                chunk = message.get("body", b"")
                if len(body) + len(chunk) > self.limit:
                    await reject(413, "Слишком большой запрос", "body_limit")
                    return
                body.extend(chunk)
                if not message.get("more_body"):
                    break

            delivered = False

            async def replay():
                nonlocal delivered
                if delivered:
                    return await receive()
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}

            try:
                await self.app(scope, replay, response_message)
            except Exception as error:
                logger.warning("request_failed id=%s type=%s", request_id, type(error).__name__)
                if started:
                    raise
                await JSONResponse({"detail": "Операция временно недоступна"}, status_code=500)(
                    scope, receive, response_message
                )
