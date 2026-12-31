from typing import Annotated

from autogpt_libs.auth.service import frontend_service_claims
from fastapi import Depends, Header, Request

CLIENT_IP_SCOPE = "client-ip"
CLIENT_IP_TOKEN_HEADER = "X-Client-IP-Token"


# Documented in docs/platform/client-ip.md: update it with any change here.
async def client_ip(
    request: Request,
    # Not "token": a route may have that in its path.
    ip_token: Annotated[
        str | None, Header(alias=CLIENT_IP_TOKEN_HEADER, include_in_schema=False)
    ] = None,
) -> str:
    """The calling visitor's IP, for per-visitor limits on public routes.

    Browser calls arrive from the frontend's server, so the frontend signs the
    visitor's IP into a short-lived service token. Without a valid one, the
    caller is keyed by its connecting address, which uvicorn reads from
    X-Forwarded-For only when the peer is a proxy TRUSTED_PROXIES lists.
    """
    if ip_token:
        claims = await frontend_service_claims(ip_token, CLIENT_IP_SCOPE)
        ip = claims.get("ip") if claims else None
        if isinstance(ip, str) and ip:
            return ip
    return request.client.host if request.client else "unknown"


ClientIP = Annotated[str, Depends(client_ip)]
