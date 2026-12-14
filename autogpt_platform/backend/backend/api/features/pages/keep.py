"""Keeping a table a workflow's latest result shows on a page as a collection,
every row of the output rather than the ones the page shows."""

from pydantic import BaseModel, Field

from backend.data.collections import importing
from backend.data.collections.import_model import ImportResult
from backend.data.collections.model import MAX_NAME_CHARS, CollectionError
from backend.data.db_accessors import execution_db, library_db, pages_db
from backend.util.exceptions import NotFoundError

from .design import LatestResultSection
from .resolve import result_table
from .service import stored_design


class KeepResultTable(BaseModel):
    block: int = Field(ge=0, le=3, description="The table's place in the section.")
    run_id: str = Field(max_length=64, description="The run the page shows.")
    name: str = Field(min_length=1, max_length=MAX_NAME_CHARS)


async def keep_result_table(
    user_id: str,
    page_id: str,
    index: int,
    keep: KeepResultTable,
    *,
    organization_id: str,
    team_id: str | None = None,
) -> ImportResult:
    record = await pages_db().get_page(
        user_id, page_id, organization_id=organization_id
    )
    if record is None:
        raise NotFoundError(f"Page #{page_id} not found")
    sections = stored_design(record).sections
    section = sections[index] if index < len(sections) else None
    if not isinstance(section, LatestResultSection):
        raise NotFoundError("That section shows no workflow's result")
    agent = await library_db().get_library_agent(section.workflow, user_id)
    run = await execution_db().get_graph_execution(
        user_id=user_id, execution_id=keep.run_id
    )
    if run is None or run.graph_id != agent.graph_id:
        raise NotFoundError("That run is no longer available")
    table = result_table(section, run, keep.block)
    if table is None:
        raise CollectionError("That part of the result isn't a table")
    columns, rows = table
    return await importing.keep_table(
        user_id,
        keep.name,
        columns,
        rows,
        organization_id=organization_id,
        team_id=team_id,
    )
