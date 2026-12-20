"""The workflow a collection rule names, read where the owner's credentials can
be matched to it, so the store can check the rule against the workflow and the
scheduler can start it without loading this tool registry."""

from backend.copilot.gate.subject import graph_cost_credits
from backend.data.collections.model import CollectionError, CollectionNotFoundError
from backend.data.collections.rule_model import RuleWorkflow
from backend.data.db_accessors import graph_db, library_db
from backend.data.graph import GraphModel
from backend.data.model import CredentialsMetaInput
from backend.util.exceptions import NotFoundError

from .expert_scope import (
    WORKFLOW_NOT_INSTALLED,
    annotate_expert_grants,
    expert_workflow_scope,
)
from .models import SetupInfo, SetupRequirementsResponse, UserReadiness
from .utils import build_missing_credentials_from_graph, match_user_credentials_to_graph


class AccountsMissing(CollectionError):
    """An account the workflow needs isn't connected, or several fit and the
    chat setting the rule picked none."""

    def __init__(
        self,
        message: str,
        name: str,
        graph: GraphModel,
        matched: dict[str, CredentialsMetaInput],
    ):
        super().__init__(message)
        self.name = name
        self.graph = graph
        self.matched = matched


async def rule_workflow(
    user_id: str,
    library_agent_id: str,
    expert_id: str | None = None,
    session_id: str | None = None,
    *,
    organization_id: str,
) -> RuleWorkflow:
    """*session_id*: the chat setting the rule, whose account picks apply;
    *organization_id* the collection's, where the rule's runs are made."""
    try:
        agent = await library_db().get_library_agent(library_agent_id, user_id)
    except NotFoundError as e:
        raise CollectionNotFoundError("No workflow with that id in your library") from e
    # An entry the startup bootstrap has not tagged yet is the owner's, as the library list reads it.
    if agent.organization_id not in (None, organization_id):
        raise CollectionError(
            f"'{agent.name}' is in another organization; a rule runs a workflow "
            "from its collection's organization"
        )
    if expert_id is not None:
        scope = await expert_workflow_scope(user_id, expert_id)
        if not scope.allows_agent(library_agent_id=agent.id, graph_id=agent.graph_id):
            raise CollectionError(WORKFLOW_NOT_INSTALLED.format(name=agent.name))
    graph = await graph_db().get_graph(
        agent.graph_id, agent.graph_version, user_id=user_id, include_subgraphs=True
    )
    if graph is None:
        raise CollectionNotFoundError("No workflow with that id in your library")
    name = agent.name or graph.name or "The workflow"
    # An expert's rule gets the credentials granted to it, as its runs do.
    credentials, missing = await match_user_credentials_to_graph(
        user_id, graph, expert_id, session_id=session_id
    )
    if missing:
        raise AccountsMissing(
            f"{name} needs {', '.join(missing)} connected before a rule can run it",
            name,
            graph,
            credentials,
        )
    schema = graph.input_schema
    return RuleWorkflow(
        library_agent_id=agent.id,
        name=name,
        input_names=sorted(schema.get("properties", {})),
        required_inputs=sorted(schema.get("required", [])),
        credentials={k: v.model_dump(mode="json") for k, v in credentials.items()},
        graph_id=graph.id,
        graph_version=graph.version,
        # A credit is a cent.
        preflight_cents=graph_cost_credits(graph),
        expert_id=expert_id,
    )


async def rule_graph(user_id: str, library_agent_id: str) -> GraphModel | None:
    """The workflow a rule names, with its sub-workflows, as a run of it loads
    it; None when it is no workflow in the user's library."""
    try:
        agent = await library_db().get_library_agent(library_agent_id, user_id)
    except NotFoundError:
        return None
    return await graph_db().get_graph(
        agent.graph_id, agent.graph_version, user_id=user_id, include_subgraphs=True
    )


async def accounts_card(
    user_id: str,
    expert_id: str | None,
    missing: AccountsMissing,
    session_id: str,
    then: str = "set the rule again",
) -> SetupRequirementsResponse:
    """The card run_agent shows for the same gap, so the user picks or connects
    the account in this chat and the rule is set with it."""
    graph = missing.graph
    needed = await annotate_expert_grants(
        user_id, expert_id, build_missing_credentials_from_graph(graph, missing.matched)
    )
    return SetupRequirementsResponse(
        message=(
            f"No rule was set: {missing.name} needs an account picked or "
            f"connected first. Ask the user with the card below, then {then}."
        ),
        session_id=session_id,
        setup_info=SetupInfo(
            agent_id=graph.id,
            agent_name=missing.name,
            user_readiness=UserReadiness(
                has_all_credentials=False,
                missing_credentials=needed,
                ready_to_run=False,
            ),
            requirements={
                "credentials": list(
                    build_missing_credentials_from_graph(graph, None).values()
                ),
                "inputs": [],
                "execution_modes": [],
            },
        ),
        graph_id=graph.id,
        graph_version=graph.version,
    ).from_outside()
