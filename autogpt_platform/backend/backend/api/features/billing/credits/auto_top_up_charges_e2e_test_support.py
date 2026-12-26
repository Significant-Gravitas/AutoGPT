"""The platform and the people using it, for the end-to-end tests of what an
auto top-up save charges.

- `ApiWorker`: the platform's API as deployed, in a process of its own, so a
  test can run two of them on one database and Redis, and kill one.
- `Person`: someone signed in, using those workers over HTTP with a real,
  signed session token, checked against the key set `FakeStripe` serves."""

import asyncio
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from prisma.models import AuthUser

from backend.api.features.billing.credits.fake_stripe_test_support import (
    HANG_SECONDS,
    FakeStripe,
)

BACKEND = Path(__file__).parents[5]
STRIPE_KEY = "sk_test_auto_top_up_saves"  # pragma: allowlist secret
# A cap against a hang, never a wait a passing test sits through.
START_SECONDS = 180.0


class ApiWorker:
    """One API process, started as the deployment starts it."""

    def __init__(
        self, stripe: FakeStripe, log: Path, settings: dict[str, str] | None = None
    ) -> None:
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self._log = log
        with log.open("wb") as output:
            self._process = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "backend.api.rest_api:app"]
                + ["--host", "127.0.0.1", "--port", str(port)],
                cwd=BACKEND,
                env={
                    **os.environ,
                    "ENABLE_CREDIT": "true",
                    "STRIPE_API_KEY": STRIPE_KEY,
                    "STRIPE_API_BASE": stripe.url,
                    "JWT_JWKS_URL": f"{stripe.url}/jwks",
                    **(settings or {}),
                },
                stdout=output,
                stderr=subprocess.STDOUT,
            )

    async def ready(self) -> None:
        deadline = time.monotonic() + START_SECONDS
        async with httpx.AsyncClient(timeout=5) as client:
            while time.monotonic() < deadline and self._process.poll() is None:
                try:
                    if (await client.get(f"{self.url}/health")).status_code == 200:
                        return
                except httpx.TransportError:
                    await asyncio.sleep(0.2)
        raise RuntimeError(f"The API did not start:\n{self._log.read_text()[-4000:]}")

    def kill(self) -> None:
        """Gone at once, as when its machine is lost: nothing is cleaned up."""
        self._process.send_signal(signal.SIGKILL)
        self._process.wait(timeout=30)

    def stop(self) -> None:
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.kill()


class Person:
    """Someone signed in to the platform."""

    def __init__(self, stripe: FakeStripe) -> None:
        self.id = str(uuid4())
        self.email = f"{self.id}@example.com"
        self._session = str(uuid4())
        self._token = stripe.sign(
            {
                "sub": self.id,
                "sid": self._session,
                "email": self.email,
                "role": "authenticated",
                "aud": "authenticated",
                "exp": int(time.time()) + 3600,
            }
        )

    async def sign_in(self) -> None:
        """The rows the sign-in service writes: the person and their session."""
        await AuthUser.prisma().create(
            data={
                "id": self.id,
                "name": "Ada",
                "email": self.email,
                "emailVerified": True,
                "sessions": {
                    "create": [
                        {
                            "id": self._session,
                            "token": str(uuid4()),
                            "expiresAt": datetime.now(UTC) + timedelta(hours=1),
                        }
                    ]
                },
            }
        )

    async def sign_out(self) -> None:
        await AuthUser.prisma().delete_many(where={"id": self.id})

    async def call(
        self,
        worker: ApiWorker,
        method: str,
        path: str,
        body: Any = None,
        org: str | None = None,
        headers: dict[str, str] | None = None,
        within: float = HANG_SECONDS,
    ) -> httpx.Response:
        """*within*: how long they wait for an answer before giving up."""
        sent = {"Authorization": f"Bearer {self._token}", **(headers or {})}
        if org:
            sent["X-Org-Id"] = org
        async with httpx.AsyncClient(timeout=within) as client:
            return await client.request(
                method, f"{worker.url}{path}", json=body, headers=sent
            )
