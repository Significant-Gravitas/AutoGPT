import { parseAsInteger, parseAsString, useQueryStates } from "nuqs";
import { useOrgPlanStatus } from "@/services/org-team/useOrgPlanStatus";
import { useBuilderTenantScope } from "../../hooks/useBuilderTenantScope";
import { AgentOutputs } from "./components/AgentOutputs/AgentOutputs";
import { BuilderPlanNotice } from "./components/BuilderPlanNotice/BuilderPlanNotice";
import { RunGraph } from "./components/RunGraph/RunGraph";
import { ScheduleGraph } from "./components/ScheduleGraph/ScheduleGraph";
import { PublishToMarketplace } from "./components/PublishToMarketplace/PublishToMarketplace";
import { memo } from "react";

interface Props {
  // A workflow shared with the person's team to run: they start it as it is,
  // since they can't save it.
  isShared?: boolean;
}

export const BuilderActions = memo(({ isShared = false }: Props) => {
  const [{ flowID, flowVersion }] = useQueryStates({
    flowID: parseAsString,
    flowVersion: parseAsInteger,
  });
  // The workflow's own organization's plan, as its banner tells of it: the
  // warning before the end date and the grace days only say so, and once the
  // plan has ended the workflow stays open to read and edit but can't run or
  // be scheduled.
  const { organizationId } = useBuilderTenantScope();
  const { status, readOnlyReason } = useOrgPlanStatus(organizationId);
  return (
    <div className="absolute bottom-4 left-[50%] z-canvas-toolbar flex -translate-x-1/2 flex-col items-center gap-2">
      <BuilderPlanNotice status={status} />
      <div
        data-id="builder-actions"
        className="flex items-center gap-4 rounded-pill bg-surface p-2 px-2 shadow-lg"
      >
        <AgentOutputs flowID={flowID} />
        <RunGraph
          flowID={flowID}
          blockedReason={readOnlyReason}
          isShared={isShared}
        />
        {isShared ? null : (
          <>
            <ScheduleGraph flowID={flowID} blockedReason={readOnlyReason} />
            <PublishToMarketplace flowID={flowID} flowVersion={flowVersion} />
          </>
        )}
      </div>
    </div>
  );
});

BuilderActions.displayName = "BuilderActions";
