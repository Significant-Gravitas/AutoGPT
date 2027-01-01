import {
  Alert,
  AlertDescription,
  AlertTitle,
} from "@/components/molecules/Alert/Alert";
import Link from "next/link";
import { Text } from "@/components/atoms/Text/Text";
import {
  getGetV2GetLibraryAgentByGraphIdQueryKey,
  useGetV2GetLibraryAgentByGraphId,
} from "@/app/api/__generated__/endpoints/library/library";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { useQueryStates, parseAsString } from "nuqs";
import { useBuilderTenantScope } from "@/app/(platform)/build/hooks/useBuilderTenantScope";
import { useDropRunLink } from "@/app/(platform)/build/hooks/useDropRunLink";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { getLibraryAgentHref } from "@/services/org-team/builder";
import { useOrgPlanStatus } from "@/services/org-team/useOrgPlanStatus";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { BuilderPlanNotice } from "../../../BuilderActions/components/BuilderPlanNotice/BuilderPlanNotice";

export const TriggerAgentBanner = () => {
  const tenantScope = useBuilderTenantScope();
  const { status } = useOrgPlanStatus(tenantScope.organizationId);
  const { stoppedPlan } = useOrgWork(tenantScope.organizationId);
  // It starts by itself: there is no run button here.
  useDropRunLink(true);
  const [{ flowID }] = useQueryStates({
    flowID: parseAsString,
  });

  const { data: libraryAgent } = useGetV2GetLibraryAgentByGraphId(
    flowID ?? "",
    {},
    {
      query: {
        select: (x) => {
          return x.data as LibraryAgent;
        },
        enabled: !!flowID && tenantScope.isReady,
        queryKey: getTeamScopedQueryKey(
          getGetV2GetLibraryAgentByGraphIdQueryKey(flowID ?? "", {}),
          tenantScope.organizationId,
          tenantScope.teamId,
        ),
      },
      request: getTenantRequestInit(
        tenantScope.organizationId,
        tenantScope.teamId,
        tenantScope.isReady,
      ),
    },
  );

  return (
    <div className="absolute bottom-4 left-1/2 z-sticky flex -translate-x-1/2 flex-col items-center gap-2">
      <BuilderPlanNotice
        organizationID={tenantScope.organizationId}
        status={status}
      />
      <Alert shape="builder" className="w-auto select-none">
        <AlertTitle>You are building a Trigger Workflow</AlertTitle>
        <AlertDescription>
          {stoppedPlan ? null : (
            <>
              Your workflow will listen for its trigger and will run when the
              time is right.
              <br />
            </>
          )}
          You can view its activity in your{" "}
          <Link
            href={
              libraryAgent
                ? getLibraryAgentHref(
                    libraryAgent.id,
                    libraryAgent.organization_id ?? tenantScope.organizationId,
                    libraryAgent.team_id ?? tenantScope.teamId,
                  )
                : "/library"
            }
            className="underline"
          >
            <Text variant="body" leading="5" as="span" tone="inherit">
              Workflow Library
            </Text>
          </Link>
          .
        </AlertDescription>
      </Alert>
    </div>
  );
};
