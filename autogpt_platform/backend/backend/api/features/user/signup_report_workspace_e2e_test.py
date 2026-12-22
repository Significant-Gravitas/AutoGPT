"""The browser asks for its workspace (`GET /api/orgs/default`) the moment the
session exists, so that request can set the account's personal organization
up before the sign-up's own `POST /api/auth/user` does. The sign-up is still
reported, once, with its browser's answer. The other first requests, the
sign-ins after it and the rows from before the mark are in
signup_report_e2e_test.py.
"""

import httpx
import pytest

from backend.api.features.user.posthog_e2e_test_support import post_as, sign_in_as
from backend.api.features.user.signup_report_e2e_test import (
    ANSWERS,
    _assert_one_report,
    _settled,
    _signed_up,
    _signups,
)
from backend.util.test import SpinTestServer

pytestmark = pytest.mark.asyncio(loop_scope="session")


@ANSWERS
async def test_a_sign_up_the_workspace_lookup_set_up_first_is_reported_once(
    server: SpinTestServer,
    client: httpx.AsyncClient,
    fake_posthog: str,
    report: dict | None,
    expected: bool | None,
):
    account = await _signed_up()
    sign_in_as(account)
    workspace = await _settled(client.get("/api/orgs/default"))
    assert workspace.status_code == 200, workspace.text
    assert _signups(fake_posthog, account) == []

    signed_up = await _settled(post_as(client, account, "/api/auth/user", report))

    _assert_one_report(fake_posthog, account, signed_up, expected)
