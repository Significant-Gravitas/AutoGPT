"""The workflow a collection rule names, read where the owner's credentials can
be matched to it, so the store can check the rule against the workflow and the
scheduler can start it without loading this tool registry."""

from backend.copilot.gate.subject import graph_cost_credits
from backend.data.collections.model import CollectionError, CollectionNotFoundError
from backend.data.collections.rule_model import RuleWorkflow
from backend.data.db_accessors import graph_db, library_db
from backend.util.exceptions import NotFoundError

from .utils import match_user_credentials_to_graph


async def rule_workflow(user_id: str, library_agent_id: str) -> RuleWorkflow:
    try:
        agent = await library_db().get_library_agent(library_agent_id, user_id)
    except NotFoundError as e:
        raise CollectionNotFoundError("No workflow with that id in your library") from e
    graph = await graph_db().get_graph(
        agent.graph_id, agent.graph_version, user_id=user_id, include_subgraphs=True
    )
    if graph is None:
        raise CollectionNotFoundError("No workflow with that id in your library")
    credentials, missing = await match_user_credentials_to_graph(user_id, graph)
    if missing:
        raise CollectionError(
            f"{agent.name} needs {', '.join(missing)} connected before a rule can "
            "run it"
        )
    schema = graph.input_schema
    return RuleWorkflow(
        library_agent_id=agent.id,
        name=agent.name or graph.name or "The workflow",
        input_names=sorted(schema.get("properties", {})),
        required_inputs=sorted(schema.get("required", [])),
        credentials={k: v.model_dump(mode="json") for k, v in credentials.items()},
        graph_id=graph.id,
        # A credit is a cent.
        preflight_cents=graph_cost_credits(graph),
    )
