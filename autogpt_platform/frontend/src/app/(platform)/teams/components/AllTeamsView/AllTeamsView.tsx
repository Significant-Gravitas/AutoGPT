"use client";

import { PlusSignIcon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { useHasPlaceChip } from "@/app/(platform)/PlatformChrome/components/PlaceChip/useHasPlaceChip";
import { cn } from "@/lib/utils";

import { AllTeamsTotals } from "../AllTeamsTotals/AllTeamsTotals";
import { NewTeamDialog } from "../NewTeamDialog/NewTeamDialog";
import { TeamList } from "../TeamList/TeamList";
import { useAllTeamsView } from "./useAllTeamsView";

interface Props {
  orgID: string;
  orgName: string;
}

export function AllTeamsView({ orgID, orgName }: Props) {
  const {
    own,
    others,
    isAdminView,
    totals,
    isLoading,
    isError,
    refetch,
    joiningID,
    handleJoin,
    isOrgAdmin,
    isNewTeamOpen,
    setIsNewTeamOpen,
  } = useAllTeamsView({ orgID });
  const hasPlaceChip = useHasPlaceChip();

  return (
    <main className="mx-auto flex w-full max-w-[1180px] flex-col gap-5 px-4 pt-6 pb-16 sm:px-8 md:px-12">
      <header className="flex flex-col items-start justify-between gap-3 sm:flex-row">
        <div className="flex flex-col gap-1">
          {/* On a phone the name stands beside the organization's chip. */}
          <Text
            variant="h3"
            as="h1"
            className={cn(hasPlaceChip && "max-md:sr-only")}
          >
            All teams
          </Text>
          <Text variant="body" tone="secondary">
            {isAdminView
              ? `Every team in ${orgName}, private ones included.`
              : `Your teams, and the open teams anyone in ${orgName} can join. A private team shows only to its members.`}
          </Text>
        </div>
        {isOrgAdmin ? (
          <Button
            size="small"
            leadingIcon={PlusSignIcon}
            className="shrink-0"
            onClick={() => setIsNewTeamOpen(true)}
          >
            New team
          </Button>
        ) : null}
      </header>

      {isError ? (
        <ErrorCard
          context="teams"
          responseError={{ message: "We couldn't load the teams." }}
          onRetry={() => refetch()}
        />
      ) : isLoading ? (
        <Skeleton className="h-64 w-full" />
      ) : (
        <>
          {isAdminView ? <AllTeamsTotals totals={totals} /> : null}
          <TeamList
            title="Your teams"
            teams={own}
            showAdmins={isAdminView}
            joiningID={joiningID}
            onJoin={handleJoin}
          />
          {others.length ? (
            <TeamList
              title="Other teams"
              teams={others}
              showAdmins={isAdminView}
              joiningID={joiningID}
              onJoin={handleJoin}
            />
          ) : null}
        </>
      )}
      {isNewTeamOpen ? (
        <NewTeamDialog
          orgID={orgID}
          orgName={orgName}
          onClose={() => setIsNewTeamOpen(false)}
        />
      ) : null}
    </main>
  );
}
