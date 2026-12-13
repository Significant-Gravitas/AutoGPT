import { parseAsInteger, parseAsString, useQueryStates } from "nuqs";
import { Text } from "@/components/atoms/Text/Text";
import { useOrgPlanStatus } from "@/services/org-team/useOrgPlanStatus";
import { useBuilderTenantScope } from "../../hooks/useBuilderTenantScope";
import { AgentOutputs } from "./components/AgentOutputs/AgentOutputs";
import { RunGraph } from "./components/RunGraph/RunGraph";
import { ScheduleGraph } from "./components/ScheduleGraph/ScheduleGraph";
import { PublishToMarketplace } from "./components/PublishToMarketplace/PublishToMarketplace";
import { memo } from "react";

export const BuilderActions = memo(() => {
  const [{ flowID, flowVersion }] = useQueryStates({
    flowID: parseAsString,
    flowVersion: parseAsInteger,
  });
  // The workflow's own organization: while its plan has ended, the workflow
  // stays open to read and edit, but can't run or be scheduled.
  const { organizationId } = useBuilderTenantScope();
  const { readOnlyReason } = useOrgPlanStatus(organizationId);
  return (
    <div className="absolute bottom-4 left-[50%] z-canvas-toolbar flex -translate-x-1/2 flex-col items-center gap-2">
      {readOnlyReason ? (
        <div
          role="status"
          data-testid="builder-plan-ended-notice"
          className="max-w-[calc(100vw-2rem)] rounded-3xl bg-surface px-4 py-2 shadow-lg sm:max-w-xl"
        >
          <Text variant="small" tone="secondary" align="center">
            {readOnlyReason}
          </Text>
        </div>
      ) : null}
      <div
        data-id="builder-actions"
        className="flex items-center gap-4 rounded-pill bg-surface p-2 px-2 shadow-lg"
      >
        <AgentOutputs flowID={flowID} />
        <RunGraph flowID={flowID} blockedReason={readOnlyReason} />
        <ScheduleGraph flowID={flowID} blockedReason={readOnlyReason} />
        <PublishToMarketplace flowID={flowID} flowVersion={flowVersion} />
      </div>
    </div>
  );
});

BuilderActions.displayName = "BuilderActions";
