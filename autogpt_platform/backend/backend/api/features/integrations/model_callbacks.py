"""Recover only the provider ID of a previously staged, platform-funded job."""

import base64
import hashlib
import hmac
import json
import re
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from fastapi import APIRouter, HTTPException, Request, Response

from backend.api.middleware.body_limit import MiB, request_body_limit
from backend.blocks.model_catalog.handoff import Dispatch
from backend.blocks.model_catalog.providers import REPLICATE, Catalog
from backend.integrations.credentials_store import replicate_credentials
from backend.util.request import Requests

router = APIRouter()


@router.post("/model-catalog/webhooks/{webhook_id}/ingress", include_in_schema=False)
@request_body_limit(25 * MiB)
async def recover_model_submission(webhook_id: str, request: Request) -> Response:
    # The single-use per-dispatch URL binds the signed message to a chat job.
    # Skip signature/key lookups entirely for completed, duplicate or unknown IDs.
    dispatch = await Dispatch.for_callback(webhook_id)
    if dispatch is None:
        return Response(status_code=204)
    try:
        if dispatch.receipt.provider == "fal":
            request_id = await _fal_request_id(request)
        else:
            request_id = await _replicate_request_id(request)
        if not isinstance(request_id, str) or not re.fullmatch(
            r"[a-zA-Z0-9_-]{1,256}", request_id
        ):
            raise ValueError
    except (KeyError, ValueError, TypeError, InvalidSignature):
        raise HTTPException(status_code=400, detail="Invalid model callback.") from None

    # Never trust callback outputs, job state or prices. Poll the original
    # provider account and use the ordinary settlement path for all three.
    await dispatch.confirm(request_id)
    return Response(status_code=204)


def _fresh(timestamp: str) -> None:
    if not timestamp.isdecimal() or abs(time.time() - int(timestamp)) > 300:
        raise ValueError


async def _fal_request_id(request: Request) -> str:
    headers = request.headers
    request_id = headers["x-fal-webhook-request-id"]
    user = headers["x-fal-webhook-user-id"]
    timestamp = headers["x-fal-webhook-timestamp"]
    _fresh(timestamp)
    signature = bytes.fromhex(headers["x-fal-webhook-signature"])
    body = await request.body()
    message = "\n".join(
        [request_id, user, timestamp, hashlib.sha256(body).hexdigest()]
    ).encode()
    response = await Requests().get(
        "https://rest.fal.ai/.well-known/jwks.json", allow_redirects=False, timeout=5
    )
    if not response.ok:
        raise HTTPException(status_code=503, detail="Fal verification unavailable.")
    for key in response.json()["keys"]:
        if key.get("crv") != "Ed25519" or key.get("kty") != "OKP":
            continue
        public = Ed25519PublicKey.from_public_bytes(
            base64.urlsafe_b64decode(key["x"] + "==")
        )
        try:
            public.verify(signature, message)
        except InvalidSignature:
            continue
        return request_id
    raise InvalidSignature


async def _replicate_request_id(request: Request) -> str:
    headers = request.headers
    timestamp = headers["webhook-timestamp"]
    _fresh(timestamp)
    signed = f"{headers['webhook-id']}.{timestamp}.".encode()
    signatures = headers["webhook-signature"].split()
    data = await Catalog("replicate", replicate_credentials.api_key).request(
        "GET", REPLICATE + "/webhooks/default/secret"
    )
    key = base64.b64decode(data["key"].removeprefix("whsec_"), validate=True)
    if not key:
        raise ValueError
    body = await request.body()
    digest = hmac.digest(key, signed + body, "sha256")
    expected = "v1," + base64.b64encode(digest).decode("ascii")
    if not any(hmac.compare_digest(expected, item) for item in signatures):
        raise InvalidSignature
    return json.loads(body)["id"]
