"use client";

import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { useRouter } from "next/navigation";
import { useId } from "react";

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
import { useReceivedGrants } from "@/services/org-team/useReceivedGrants";

import { teamInSentence } from "../../../helpers";
import { newWorkflowInTeam } from "../../startInTeam";
import { useTeamWorkflows } from "../../useTeamWorkflows";
import { CountedHeading } from "./components/CountedHeading";
import { SharedWithTeam } from "./components/SharedWithTeam";
import { useBriefWait } from "./useBriefWait";
import { useRunsAfterReconnect } from "./useRunsAfterReconnect";

interface Props {
  orgID: string;
  teamID: string;
  teamName: string;
}

export function TeamWorkflowsTab({ orgID, teamID, teamName }: Props) {
  const router = useRouter();
  const headingId = useId();
  const receivedGrants = useReceivedGrants({ orgId: orgID, isShown: true });
  const isWaiting = useBriefWait(receivedGrants.isFirstAsked);
  const {
    workflows,
    total,
    hasNextPage,
    isFetchingNextPage,
    fetchNextPage,
    isLoading,
    isError,
    refetch,
  } = useTeamWorkflows({ orgID, teamID });
  const statusMap = useAgentStatusMap(workflows, { orgID, teamID });
  const name = teamInSentence(teamName);
  useRunsAfterReconnect({ orgID, teamID });

  // What was shared comes first on the page, so the rest waits a moment for its
  // answer instead of being pushed down by it.
  if (isWaiting) return <Skeleton className="h-40 w-full" />;

  return (
    <div className="flex flex-col gap-8">
      <SharedWithTeam
        orgID={orgID}
        teamID={teamID}
        teamName={teamName}
        receivedGrants={receivedGrants}
      />
      <section className="flex flex-col gap-3" aria-labelledby={headingId}>
        <div className="flex items-center justify-between gap-3">
          <div className="min-w-0">
            <CountedHeading
              id={headingId}
              title={`Made in ${name}`}
              count={isLoading || isError ? null : total}
            />
            <Text variant="small" tone="secondary">
              {workflows.length
                ? `Everyone in ${name} can use these.`
                : isLoading || isError
                  ? null
                  : "No workflows yet"}
            </Text>
          </div>
          <Button
            variant="secondary"
            size="small"
            leadingIcon={PlusSignIcon}
            className="shrink-0"
            onClick={() => router.push(newWorkflowInTeam(orgID, teamID))}
          >
            New workflow
          </Button>
        </div>
        {isError ? (
          <ErrorCard
            context="workflows"
            responseError={{
              message: `We couldn't load ${name}'s workflows.`,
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
                    pageTeamId={teamID}
                  />
                ))}
              </div>
            </InfiniteScroll>
          </FavoriteAnimationProvider>
        )}
      </section>
    </div>
  );
}
