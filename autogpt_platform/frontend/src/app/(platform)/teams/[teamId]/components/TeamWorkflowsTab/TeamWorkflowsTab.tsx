"use client";

import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { useRouter } from "next/navigation";

import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { LibraryAgentCard } from "@/app/(platform)/library/components/LibraryAgentCard/LibraryAgentCard";
import { FavoriteAnimationProvider } from "@/app/(platform)/library/context/FavoriteAnimationContext";
import {
  getAgentStatus,
  useAgentStatusMap,
} from "@/app/(platform)/library/hooks/useAgentStatus";
import { Button } from "@/components/atoms/Button/Button";
import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { InfiniteScroll } from "@/components/contextual/InfiniteScroll/InfiniteScroll";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { useOrgWork } from "@/services/org-team/useOrgWork";

import { teamInSentence } from "../../../helpers";
import { newWorkflowInTeam } from "../../startInTeam";
import { useTeamWorkflows } from "../../useTeamWorkflows";

interface Props {
  orgID: string;
  teamID: string;
  teamName: string;
}

export function TeamWorkflowsTab({ orgID, teamID, teamName }: Props) {
  const router = useRouter();
  const { offReason } = useOrgWork(orgID);
  const {
    workflows,
    hasNextPage,
    isFetchingNextPage,
    fetchNextPage,
    isLoading,
    isError,
    refetch,
  } = useTeamWorkflows({ orgID, teamID });
  const statusMap = useAgentStatusMap(workflows, { orgID, teamID });

  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center justify-between gap-3">
        <Text variant="small" tone="secondary">
          {workflows.length
            ? `Everyone in ${teamInSentence(teamName)} can use these.`
            : isLoading || isError
              ? null
              : "No workflows yet"}
        </Text>
        <ReadOnlyReasonTooltip reason={offReason}>
          <Button
            variant="secondary"
            size="small"
            leadingIcon={PlusSignIcon}
            disabled={offReason !== null}
            className="shrink-0"
            onClick={() => router.push(newWorkflowInTeam(orgID, teamID))}
          >
            New workflow
          </Button>
        </ReadOnlyReasonTooltip>
      </div>
      <PlanLine organizationID={orgID} />
      {isError ? (
        <ErrorCard
          context="workflows"
          responseError={{
            message: `We couldn't load ${teamName}'s workflows.`,
          }}
          onRetry={() => refetch()}
        />
      ) : isLoading ? (
        <Skeleton className="h-40 w-full" />
      ) : (
        <FavoriteAnimationProvider>
          <InfiniteScroll
            isFetchingNextPage={isFetchingNextPage}
            fetchNextPage={fetchNextPage}
            hasNextPage={hasNextPage}
            loader={<LoadingSpinner size="medium" />}
          >
            <div className="grid grid-cols-1 gap-6 sm:grid-cols-[repeat(auto-fill,minmax(21rem,1fr))]">
              {workflows.map((workflow) => (
                <LibraryAgentCard
                  key={workflow.id}
                  agent={workflow}
                  statusInfo={getAgentStatus(statusMap, workflow)}
                  draggable={false}
                />
              ))}
            </div>
          </InfiniteScroll>
        </FavoriteAnimationProvider>
      )}
    </div>
  );
}
