import { parseAsInteger, parseAsString, useQueryStates } from "nuqs";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useOrgPlanStatus } from "@/services/org-team/useOrgPlanStatus";
import { useBuilderTenantScope } from "../../hooks/useBuilderTenantScope";
import { AgentOutputs } from "./components/AgentOutputs/AgentOutputs";
import { BuilderPlanNotice } from "./components/BuilderPlanNotice/BuilderPlanNotice";
import { RunGraph } from "./components/RunGraph/RunGraph";
import { ScheduleGraph } from "./components/ScheduleGraph/ScheduleGraph";
import { PublishToMarketplace } from "./components/PublishToMarketplace/PublishToMarketplace";
import { memo } from "react";

interface Props {
  // A workflow the person may run and not change, such as one shared with
  // their team: they start it as it is, since they can't save it.
  isShared?: boolean;
  // They may schedule it too, as every member may a company-wide workflow.
  canSchedule?: boolean;
}

export const BuilderActions = memo(
  ({ isShared = false, canSchedule = !isShared }: Props) => {
    const [{ flowID, flowVersion }] = useQueryStates({
      flowID: parseAsString,
      flowVersion: parseAsInteger,
    });
    // The workflow's own organization's plan, as its banner tells of it: the
    // warning before the end date and the grace days only say so, and once the
    // plan has ended the workflow stays open to read and edit but can't run or
    // be scheduled.
    const { organizationId } = useBuilderTenantScope();
    const { status, readOnlyReason, isLoading } =
      useOrgPlanStatus(organizationId);
    // Until these are known, controls the person won't keep can be on the page,
    // and a plan that has ended looks like none.
    const { isUserLoading } = useAuth();
    const hasOrganizations = useOrgTeamStore((state) => state.isLoaded);
    const isSettled = !isUserLoading && hasOrganizations && !isLoading;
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
            isSettled={isSettled}
          />
          {canSchedule ? (
            <ScheduleGraph
              flowID={flowID}
              blockedReason={readOnlyReason}
              isShared={isShared}
            />
          ) : null}
          {isShared ? null : (
            <PublishToMarketplace flowID={flowID} flowVersion={flowVersion} />
          )}
        </div>
      </div>
    );
  },
);

BuilderActions.displayName = "BuilderActions";
