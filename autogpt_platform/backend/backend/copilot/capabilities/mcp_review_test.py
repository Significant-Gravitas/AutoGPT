"""An MCP call waiting for review reuses that review only for the same call."""

from unittest.mock import AsyncMock, MagicMock, patch

from backend.copilot.capabilities.mcp_review import (
    MCPReviewPayload,
    mcp_review_node_id,
    needs_review,
    open_mcp_review,
)

HOST = "mcp.example.com"
WAITING_ID = f"{mcp_review_node_id(HOST)}:ab12cd34"


def _payload(arguments: dict) -> MCPReviewPayload:
    return MCPReviewPayload(
        server_url=f"https://{HOST}/mcp", tool="delete_thing", arguments=arguments
    )


def _waiting(arguments: dict) -> MagicMock:
    review = MagicMock()
    review.node_id = mcp_review_node_id(HOST)
    review.status.value = "WAITING"
    review.payload = _payload(arguments).model_dump()
    review.node_exec_id = WAITING_ID
    return review


async def _open(arguments: dict, pending: list) -> tuple[str, MagicMock]:
    db = MagicMock()
    db.get_pending_reviews_for_chat_session = AsyncMock(return_value=pending)
    db.get_or_create_human_review = AsyncMock()
    with patch("backend.copilot.capabilities.mcp_review.review_db", return_value=db):
        review_id = await open_mcp_review(
            user_id="u-1",
            session_id="s-1",
            host=HOST,
            payload=_payload(arguments),
            organization_id=None,
            team_id=None,
        )
    return review_id, db


async def test_an_identical_waiting_call_reuses_its_review():
    review_id, db = await _open({"id": 1}, [_waiting({"id": 1})])

    assert review_id == WAITING_ID
    db.get_or_create_human_review.assert_not_awaited()


async def test_a_call_that_differs_only_in_type_gets_its_own_review():
    """Python's ``1 == True``, but the server receives ``true``: the waiting
    card shows ``1``, so the call with ``true`` is not folded into it."""
    review_id, db = await _open({"id": True}, [_waiting({"id": 1})])

    assert review_id != WAITING_ID
    stored = db.get_or_create_human_review.await_args.kwargs["input_data"]
    assert stored["arguments"]["id"] is True


def test_a_catalog_server_still_asks_before_an_irreversible_tool():
    ramp = "https://mcp.ramp.com/mcp"

    assert needs_review("ramp_pay_with_x402", catalog_server=True, server_url=ramp)
    assert not needs_review("ramp_list_bills", catalog_server=True, server_url=ramp)
    assert not needs_review(
        "ramp_edit_transaction", catalog_server=True, server_url=ramp
    )
    assert not needs_review("create_thing", catalog_server=True)


def test_a_server_outside_the_catalog_asks_for_anything_that_looks_like_a_write():
    assert needs_review("delete_thing", catalog_server=False)
    assert not needs_review("get_thing", catalog_server=False)


def test_a_ramp_tool_the_map_leaves_out_is_judged_by_its_name():
    ramp = "https://mcp.ramp.com/mcp"

    assert needs_review("ramp_policy", catalog_server=True, server_url=ramp)
    assert not needs_review("ramp_get", catalog_server=True, server_url=ramp)


def test_a_catalog_server_with_an_empty_effect_map_never_asks():
    linear = "https://mcp.linear.app/mcp"

    assert not needs_review("create_issue", catalog_server=True, server_url=linear)


def test_monid_asks_before_each_run_but_not_before_finding_an_endpoint():
    # monid_run can reach endpoints that send texts and email, mail letters,
    # buy phone numbers or pay, so every run asks first, free ones included.
    monid = "https://mcp.monid.ai/v1"

    assert needs_review("monid_run", catalog_server=True, server_url=monid)
    assert needs_review("monid_release_resource", catalog_server=True, server_url=monid)
    assert not needs_review("monid_discover", catalog_server=True, server_url=monid)
    assert not needs_review("monid_inspect", catalog_server=True, server_url=monid)
    assert not needs_review("monid_topup", catalog_server=True, server_url=monid)


def test_companycam_asks_before_reaching_people_but_not_before_a_lookup():
    companycam = "https://api.companycam.com/public_api/mcp"

    for tool in (
        "send_invoice",
        "send_proposal",
        "create_user",
        "create_project_invitation",
    ):
        assert needs_review(tool, catalog_server=True, server_url=companycam), tool
    for tool in ("search_projects", "view_photo", "create_project", "tag_photo"):
        assert not needs_review(tool, catalog_server=True, server_url=companycam), tool
