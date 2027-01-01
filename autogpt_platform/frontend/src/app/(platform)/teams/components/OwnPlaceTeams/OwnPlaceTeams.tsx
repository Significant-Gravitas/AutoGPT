import { useState } from "react";

import { OrganizationTabTitle } from "@/app/(platform)/components/OrganizationTabTitle/OrganizationTabTitle";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { StartOrganizationDialog } from "@/components/contextual/StartOrganization/StartOrganizationDialog";

import { AskRow } from "./components/AskRow";
import { InvitationRow } from "./components/InvitationRow";
import { OrganizationRow } from "./components/OrganizationRow";
import { PlanRow } from "./components/PlanRow";
import { useOwnPlaceTeams } from "./useOwnPlaceTeams";

/** All teams in the person's own place, which has none: the ways to where
 *  teams are. */
export function OwnPlaceTeams() {
  const {
    organizations,
    invitations,
    hasOrganization,
    hasPlan,
    ask,
    isLoading,
    isEmpty,
  } = useOwnPlaceTeams();
  // Held here, as each row that opens it can go while somebody types.
  const [isStarting, setIsStarting] = useState(false);

  return (
    <main className="mx-auto flex w-full max-w-[1180px] flex-col gap-5 px-4 pt-4 pb-16 sm:px-8 md:px-12 md:pt-10">
      <OrganizationTabTitle page="All teams" otherwise="Teams" />
      <header className="flex flex-col gap-1">
        <Text variant="h3" as="h1">
          Teams
        </Text>
        <Text variant="body" tone="secondary" className="max-w-xl text-pretty">
          {hasOrganization
            ? "Teams are part of an organization. Right now you're in your personal account, where it's just you."
            : "Teams are part of an organization. Right now it's just you here."}
        </Text>
      </header>

      {isLoading ? (
        <Skeleton className="h-[4.625rem] w-full max-w-2xl rounded-2xl" />
      ) : isEmpty ? (
        <>
          <Text variant="body" tone="secondary">
            When an organization invites you, it shows on Home.
          </Text>
          <Button
            as="NextLink"
            href="/home"
            variant="secondary"
            size="small"
            className="self-start"
          >
            Go to Home
          </Button>
        </>
      ) : (
        <ul className="flex max-w-2xl flex-col divide-y divide-border-base rounded-2xl border border-border-base bg-surface">
          {invitations.map((invitation) => (
            <InvitationRow key={invitation.id} invitation={invitation} />
          ))}
          {hasPlan ? (
            <PlanRow
              isFirstStep={invitations.length === 0}
              onStart={() => setIsStarting(true)}
            />
          ) : null}
          {organizations.map((org) => (
            <OrganizationRow
              key={org.id}
              org={org}
              organizations={organizations}
              isFirstStep={invitations.length === 0 && !hasPlan}
            />
          ))}
          {ask ? (
            <AskRow offer={ask} onStart={() => setIsStarting(true)} />
          ) : null}
        </ul>
      )}
      <StartOrganizationDialog open={isStarting} onOpenChange={setIsStarting} />
    </main>
  );
}
