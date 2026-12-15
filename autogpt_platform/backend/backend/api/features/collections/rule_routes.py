"""The owner's rules on a collection: list, set, switch on and off, delete.

Apart from routes.py because setting a rule matches the owner's credentials
to its workflow, which loads Otto's tool helpers."""

from typing import Annotated

import autogpt_libs.auth as autogpt_auth_lib
from fastapi import APIRouter, Depends, Path, Response, Security

from backend.copilot.rate_limit import enforce_payment_paywall
from backend.copilot.tools.collection_rule_prep import rule_workflow
from backend.data.collections import db, rule_store
from backend.data.collections.rule_model import CollectionRuleInfo, RuleSpec, RuleUpdate
from backend.util.exceptions import NotFoundError
from backend.util.feature_flag import Flag, is_feature_enabled

router = APIRouter(
    prefix="/collections",
    tags=["collections"],
    dependencies=[Security(autogpt_auth_lib.requires_user)],
)

CollectionID = Annotated[str, Path(max_length=64)]
RuleID = Annotated[str, Path(max_length=64)]


@router.get("/{collection_id}/rules", operation_id="list_collection_rules")
async def list_rules(
    collection_id: CollectionID,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
) -> list[CollectionRuleInfo]:
    await _owned(user_id, collection_id)
    return await rule_store.list_rules(user_id, collection_id)


@router.post(
    "/{collection_id}/rules",
    operation_id="set_collection_rule",
    dependencies=[Depends(enforce_payment_paywall)],
)
async def set_rule(
    collection_id: CollectionID,
    body: RuleSpec,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
) -> CollectionRuleInfo:
    """Add a rule, or replace the one of the same name."""
    await _owned(user_id, collection_id)
    workflow = await rule_workflow(user_id, body.workflow)
    return await rule_store.set_rule(user_id, collection_id, body, workflow)


@router.patch("/{collection_id}/rules/{rule_id}", operation_id="update_collection_rule")
async def update_rule(
    collection_id: CollectionID,
    rule_id: RuleID,
    body: RuleUpdate,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
) -> CollectionRuleInfo:
    await _owned(user_id, collection_id)
    return await rule_store.update_rule(user_id, collection_id, rule_id, body)


@router.delete(
    "/{collection_id}/rules/{rule_id}",
    operation_id="delete_collection_rule",
    status_code=204,
)
async def delete_rule(
    collection_id: CollectionID,
    rule_id: RuleID,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
) -> Response:
    await _owned(user_id, collection_id)
    if not await rule_store.delete_rule(user_id, collection_id, rule_id=rule_id):
        raise NotFoundError(f"Rule #{rule_id} not found")
    return Response(status_code=204)


async def _owned(user_id: str, collection_id: str) -> None:
    """A name or another user's id answers 404, as on the collection routes."""
    if not await is_feature_enabled(Flag.COLLECTIONS, user_id, default=False):
        raise NotFoundError("Not found")
    found = await db.get_collection(user_id, collection_id)
    if found is None or found.id != collection_id:
        raise NotFoundError(f"Collection #{collection_id} not found")
