"""Whether a step's connection is for the service that its inputs chose.

Another input can decide which service a step uses (`CredentialsFieldInfo.discriminator`),
most often its model. That can arrive over a link, or with the run, after the connection
was picked."""

from typing import Any

from backend.blocks.llm import LLMModel
from backend.data.dynamic_fields import sanitize_pin_name
from backend.data.execution import NodesInputMasks
from backend.data.graph import Node, selected_discriminator_value
from backend.data.model import CredentialsFieldInfo, CredentialsMetaInput
from backend.integrations.credentials_store import provider_matches
from backend.integrations.service_identity import provider_name


def for_another_service(
    node: Node,
    field: CredentialsFieldInfo,
    connection: CredentialsMetaInput,
    input_data: dict[str, Any],
    nodes_input_masks: NodesInputMasks | None = None,
) -> str | None:
    """What to tell the person, if *connection* isn't for the service that *input_data*
    chose. None if it fits, or if nothing says which service it is, such as a model that
    there is none of any more."""
    if not field.discriminator or not field.discriminator_mapping:
        return None
    chosen = input_data.get(field.discriminator)
    if chosen is None:
        chosen = selected_discriminator_value(node, field)
    try:
        [service] = field.discriminate(chosen).provider
    except (TypeError, ValueError):
        return None
    if provider_matches(connection.provider, service):
        return None
    if node.block.input_schema.takes_key_of(connection.provider, input_data):
        return None
    step = node.metadata.get("customized_name") or node.block.display_name
    needs, has = provider_name(service), provider_name(connection.provider)
    if field.discriminator != "model":
        return (
            f"“{step}” is set to use {needs}, but the step's connection is to {has}. "
            f"Choose a connection to {needs} for this step, or set the step to use {has}."
        )
    said = (
        f"“{step}” was given the model {_model_name(chosen)}, which is {needs}'s, but "
        f"the step's connection is to {has}. Choose a connection to {needs} for this "
        f"step, or one of {has}'s models."
    )
    if _from_elsewhere(node, field.discriminator, nodes_input_masks):
        said += " The model may come from another step or from the run's inputs."
    return said


def _from_elsewhere(
    node: Node, name: str, nodes_input_masks: NodesInputMasks | None
) -> bool:
    return name in ((nodes_input_masks or {}).get(node.id) or {}) or any(
        sanitize_pin_name(link.sink_name) == name for link in node.input_links
    )


def _model_name(model: Any) -> str:
    try:
        return LLMModel(model).metadata.display_name
    except (KeyError, ValueError):
        return str(model)
