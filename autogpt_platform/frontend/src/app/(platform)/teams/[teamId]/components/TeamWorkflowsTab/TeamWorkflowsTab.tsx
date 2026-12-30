"use client";

import { LibraryAgentCard } from "@/app/(platform)/library/components/LibraryAgentCard/LibraryAgentCard";
import { FavoriteAnimationProvider } from "@/app/(platform)/library/context/FavoriteAnimationContext";
import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { InfiniteScroll } from "@/components/contextual/InfiniteScroll/InfiniteScroll";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";

import { useTeamWorkflowsTab } from "./useTeamWorkflowsTab";

interface Props {
  orgID: string;
  teamID: string;
  teamName: string;
}

export function TeamWorkflowsTab({ orgID, teamID, teamName }: Props) {
  const {
    agents,
    statusFor,
    hasNextPage,
    isFetchingNextPage,
    fetchNextPage,
    isLoading,
    isError,
    refetch,
  } = useTeamWorkflowsTab({ orgID, teamID });

  if (isError) {
    return (
      <ErrorCard
        context="workflows"
        responseError={{
          message: `We couldn't load ${teamName}'s workflows.`,
        }}
        onRetry={() => refetch()}
      />
    );
  }
  if (isLoading) return <Skeleton className="h-40 w-full" />;
  if (!agents.length) {
    return (
      <Text variant="body" tone="secondary">
        {teamName} has no workflows yet. Make one with New workflow.
      </Text>
    );
  }

  return (
    <FavoriteAnimationProvider>
      <InfiniteScroll
        isFetchingNextPage={isFetchingNextPage}
        fetchNextPage={fetchNextPage}
        hasNextPage={hasNextPage}
        loader={<LoadingSpinner size="medium" />}
      >
        <div className="grid grid-cols-1 gap-6 sm:grid-cols-[repeat(auto-fill,minmax(21rem,1fr))]">
          {agents.map((agent) => (
            <LibraryAgentCard
              key={agent.id}
              agent={agent}
              statusInfo={statusFor(agent)}
              draggable={false}
              pageTeamId={teamID}
            />
          ))}
        </div>
      </InfiniteScroll>
    </FavoriteAnimationProvider>
  );
}
