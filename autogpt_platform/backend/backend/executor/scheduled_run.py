"""One start of a workflow's schedule, on the version it runs now.

A schedule keeps the version it was made on, and its maker may have the workflow by a
share with their team: then it runs what the team has now (`schedule_versions`).
"""

import asyncio
import logging

from backend.data import schedule_versions
from backend.data.execution import ExecutionTrigger, GraphExecutionWithNodes
from backend.data.schedule_versions import ScheduledWorkflow
from backend.executor import utils as execution_utils
from backend.executor.scheduler_models import GraphExecutionJobArgs
from backend.util.clients import get_database_manager_async_client
from backend.util.exceptions import GraphNotAccessibleError

logger = logging.getLogger(__name__)


class ScheduledRun:
    def __init__(self, args: GraphExecutionJobArgs) -> None:
        self._args = args
        # The one that was tried last, for whoever tells why a run didn't start.
        self.graph_version = args.graph_version

    async def start(self) -> GraphExecutionWithNodes:
        """Start the run. The share is checked again where the run is written, which a
        change of it waits for: a run refused there because the share changed meanwhile
        starts on what the team has since, once."""
        self.graph_version = await version_now(self._args)
        try:
            return await self._start()
        except GraphNotAccessibleError:
            since = await version_now(self._args)
            if since == self.graph_version:
                raise
        logger.info(
            f"Schedule {self._args.schedule_id} starts again on version {since} of "
            f"graph #{self._args.graph_id}: its share changed from "
            f"{self.graph_version} as it started"
        )
        self.graph_version = since
        return await self._start()

    async def _start(self) -> GraphExecutionWithNodes:
        args = self._args
        return await execution_utils.add_graph_execution(
            user_id=args.user_id,
            graph_id=args.graph_id,
            graph_version=self.graph_version,
            inputs=args.input_data,
            graph_credentials_inputs=args.input_credentials,
            organization_id=args.organization_id,
            team_id=args.team_id,
            expert_id=args.expert_id,
            trigger=ExecutionTrigger.SCHEDULE,
            trigger_ref=args.schedule_id,
            schedule_id=args.schedule_id,
        )


async def version_now(args: GraphExecutionJobArgs) -> int:
    """The version a run of this schedule starts on. The one it was made on while that
    can't be asked, also of a database service on an older release: the run's own check
    decides whether it may start. Asked once and not for long, without the retries of other calls, which
    would hold each start and edit for minutes while that service is being released."""
    db = get_database_manager_async_client(should_retry=False)
    try:
        async with asyncio.timeout(schedule_versions.ASK_TIMEOUT_SECONDS):
            [version] = await db.versions_to_run(
                [
                    ScheduledWorkflow(
                        user_id=args.user_id,
                        graph_id=args.graph_id,
                        graph_version=args.graph_version,
                        organization_id=args.organization_id or None,
                        team_id=args.team_id,
                    )
                ]
            )
        return version
    except Exception as e:
        logger.warning(
            f"Could not ask which version schedule {args.schedule_id} runs now; it "
            f"keeps version {args.graph_version}: {type(e).__name__}: {e}"
        )
        return args.graph_version
