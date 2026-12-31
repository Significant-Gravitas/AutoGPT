import { parseAsInteger, parseAsString, useQueryStates } from "nuqs";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useOrgPlanStatus } from "@/services/org-team/useOrgPlanStatus";
import { useOrgWork } from "@/services/org-team/useOrgWork";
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
  // The workflow's own organization's plan: the warning before the end date
  // and the grace days only say so. Once it has stopped, the workflow stays
  // open to read, and what the server would refuse is off.
  const { organizationId } = useBuilderTenantScope();
  const { status } = useOrgPlanStatus(organizationId);
  const { offReason, isLoading } = useOrgWork(organizationId);
  // Until these are known, controls the person won't keep can be on the page,
  // and a plan that has stopped looks like none.
  const { isUserLoading } = useAuth();
  const hasOrganizations = useOrgTeamStore((state) => state.isLoaded);
  const isSettled = !isUserLoading && hasOrganizations && !isLoading;
  return (
    <div className="absolute bottom-4 left-[50%] z-canvas-toolbar flex -translate-x-1/2 flex-col items-center gap-2">
      <BuilderPlanNotice organizationID={organizationId} status={status} />
      <div
        data-id="builder-actions"
        className="flex items-center gap-4 rounded-pill bg-surface p-2 px-2 shadow-lg"
      >
        <AgentOutputs flowID={flowID} />
        <RunGraph
          flowID={flowID}
          blockedReason={offReason}
          isShared={isShared}
          isSettled={isSettled}
        />
        {isShared ? null : (
          <>
            <ScheduleGraph flowID={flowID} blockedReason={offReason} />
            <PublishToMarketplace
              flowID={flowID}
              flowVersion={flowVersion}
              blockedReason={offReason}
            />
          </>
        )}
      </div>
    </div>
  );
});

BuilderActions.displayName = "BuilderActions";
