"""Preserve downstream HTTP errors across verl's reward router."""

import asyncio
import logging

import aiohttp
from fastapi import Request
from fastapi.responses import JSONResponse, Response

from verl_omni_ext._patchkit import idempotent_patch

logger = logging.getLogger(__name__)


async def proxy_reward_request(self, request: Request, endpoint: str):
    """Keep worker selection/retries, forwarding the status and error body intact.

    In particular, a context overflow must stay a 400. Turning it into an ASGI
    exception (500) causes the scorer to retry the same invalid prompt five times.
    """
    if not self.worker_urls:
        return JSONResponse(status_code=503, content={"error": "No available workers"})
    body = await request.body()
    worker_url = self._select_worker(body if self.full_determinism else None)
    try:
        for attempt in range(self.max_attempts):
            try:
                async with self.client.request(
                    request.method, f"{worker_url}/{endpoint}",
                    data=body, headers=dict(request.headers),
                ) as response:
                    # aiohttp decompresses the body. Forward neither the original
                    # Content-Encoding nor Content-Length for the decoded bytes.
                    headers = {
                        key: response.headers[key]
                        for key in ("Content-Type", "Retry-After")
                        if key in response.headers
                    }
                    return Response(
                        content=await response.read(), status_code=response.status,
                        headers=headers,
                    )
            except (asyncio.TimeoutError, aiohttp.ClientConnectorError) as exc:
                logger.warning("Reward request to %s failed (attempt %s): %s", endpoint, attempt + 1, exc)
                if attempt == self.max_attempts - 1:
                    raise
                await asyncio.sleep(self.retry_delay * (2**attempt))
        raise RuntimeError(f"No reward request attempts configured for {endpoint}")
    finally:
        self._release_worker(worker_url)


@idempotent_patch(
    name="reward_router_http_status",
    target_module="verl.experimental.reward_loop.router.naive_router",
    target_attr="NaiveRouter",
    expected_signature="_make_async_request",
    fingerprint="verl NaiveRouter with _select_worker/_release_worker",
    probe_signature=True,
)
def patch_reward_router(original, __patch_signature__=None):
    return proxy_reward_request
