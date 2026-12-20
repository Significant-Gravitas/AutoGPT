"""Who a Pages or collections request acts as: the signed-in user, in the
organization and team the request names, with a role there that covers the
organization's workflows. A page or collection outside that organization
answers as if it did not exist."""

from typing import Annotated

from autogpt_libs.auth import requires_resource_permission
from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import OrgAction, TeamAction
from fastapi import Security

ReadContext = Annotated[
    RequestContext,
    Security(
        requires_resource_permission(OrgAction.VIEW_RESOURCES, TeamAction.VIEW_AGENTS)
    ),
]
WriteContext = Annotated[
    RequestContext,
    Security(
        requires_resource_permission(
            OrgAction.CREATE_RESOURCES, TeamAction.CREATE_AGENTS
        )
    ),
]
