"""Minimal local web server serving index.html and generating LiveKit room tokens."""

import logging
import os
import uuid
from pathlib import Path

from aiohttp import web
from dotenv import load_dotenv
from livekit.api import AccessToken, VideoGrants

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("blen-ui-server")

BASE_DIR = Path(__file__).resolve().parent
INDEX_PATH = BASE_DIR / "index.html"


async def index_handler(_request: web.Request) -> web.FileResponse:
    """Serve the single-file frontend UI."""
    return web.FileResponse(INDEX_PATH)


async def token_handler(request: web.Request) -> web.Response:
    """Mint a short-lived LiveKit JWT token using credentials from .env."""
    livekit_url = os.environ.get("LIVEKIT_URL", "").strip()
    api_key = os.environ.get("LIVEKIT_API_KEY", "").strip()
    api_secret = os.environ.get("LIVEKIT_API_SECRET", "").strip()

    if not all([livekit_url, api_key, api_secret]):
        return web.json_response(
            {"error": "LIVEKIT_URL, LIVEKIT_API_KEY, and LIVEKIT_API_SECRET must be set in .env"},
            status=500,
        )

    room_name = request.query.get("room") or f"blen-{uuid.uuid4().hex[:8]}"
    identity = request.query.get("identity") or f"user-{uuid.uuid4().hex[:6]}"

    token = (
        AccessToken(api_key, api_secret)
        .with_identity(identity)
        .with_name("Blen User")
        .with_grants(VideoGrants(room_join=True, room=room_name))
        .to_jwt()
    )

    return web.json_response(
        {
            "token": token,
            "url": livekit_url,
            "room": room_name,
            "identity": identity,
        }
    )


def create_app() -> web.Application:
    """Build the aiohttp application."""
    app = web.Application()
    app.router.add_get("/", index_handler)
    app.router.add_get("/api/token", token_handler)
    return app


if __name__ == "__main__":
    port = int(os.environ.get("UI_PORT", "8000"))
    logger.info(f"Open http://localhost:{port} in Chrome or Edge")
    web.run_app(create_app(), host="127.0.0.1", port=port, print=None)
