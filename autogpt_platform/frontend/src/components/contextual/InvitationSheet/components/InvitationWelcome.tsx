import { ArrowRight02Icon, SquareLock01Icon } from "@hugeicons/core-free-icons";
import { useEffect, useRef } from "react";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import Avatar, { AvatarFallback } from "@/components/atoms/Avatar/Avatar";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import {
  buttonWithName,
  invitedRole,
  type InvitedRole,
} from "@/services/org-team/invitation-words";

import {
  describeTeamSize,
  type toWelcomePeople,
  type toWelcomeTeams,
} from "../helpers";
import { useInvitationWelcome } from "./useInvitationWelcome";

interface Props {
  orgId: string;
  orgName: string;
  role: InvitedRole;
  /** Who sent the invitation, where the server says. */
  invitedBy?: string | null;
  /** The account meets the set-up questions before Home. */
  isNewAccount?: boolean;
  /** Leaves room for the ✕ of the sheet it is shown in. */
  isInSheet?: boolean;
  isEntering: boolean;
  /** Opens the organization, on Home or on a page of its own. */
  onEnter: (path?: string) => void;
}

export function InvitationWelcome({
  orgId,
  orgName,
  role,
  invitedBy = null,
  isNewAccount = false,
  isInSheet = false,
  isEntering,
  onEnter,
}: Props) {
  const { isLoading, teams, people } = useInvitationWelcome(orgId, invitedBy);
  const headingRef = useRef<HTMLDivElement>(null);

  // The button that was pressed is gone, so the reader starts at the news.
  useEffect(() => {
    headingRef.current?.focus();
  }, []);

  const firstTeam = isLoading ? null : (teams?.first ?? null);
  return (
    <div className="flex flex-col gap-5">
      <div
        ref={headingRef}
        tabIndex={-1}
        className={cn(
          "flex items-start gap-3 outline-none",
          isInSheet && "pr-10",
        )}
      >
        <OrgTile name={orgName} size="xlarge" />
        <div className="flex min-w-0 flex-1 flex-col">
          {/* The sheet's own title is its heading. */}
          <Text
            variant="h3"
            as={isInSheet ? "p" : "h1"}
            className="break-words"
          >
            You&apos;re in {orgName}
          </Text>
          <Text variant="small" tone="secondary">
            {invitedBy ? `${invitedBy} invited you. ` : null}
            You&apos;re {invitedRole(role)}.
          </Text>
        </div>
      </div>
      {isLoading ? (
        <LoadingLists />
      ) : (
        <>
          {teams ? <TeamsList teams={teams} /> : null}
          {people ? <PeopleLine people={people} /> : null}
        </>
      )}
      <div className="flex flex-wrap items-center gap-2">
        <Button
          loading={isEntering}
          rightIcon={<Icon icon={ArrowRight02Icon} size={18} />}
          onClick={() => onEnter()}
        >
          {isNewAccount ? "Continue" : buttonWithName("Open", orgName)}
        </Button>
        {firstTeam && !isNewAccount ? (
          <Button
            variant="ghost"
            tone="secondary"
            className="max-w-full min-w-0"
            disabled={isEntering}
            onClick={() =>
              onEnter(`/teams/${encodeURIComponent(firstTeam.id)}`)
            }
          >
            <span className="truncate">See {firstTeam.name}</span>
          </Button>
        ) : null}
      </div>
      {isNewAccount ? (
        <Text variant="small" tone="muted" className="-mt-2">
          A few questions first, so Otto knows your work. Then you&apos;re in{" "}
          {orgName}.
        </Text>
      ) : null}
    </div>
  );
}

function ListHeading({ label, count }: { label: string; count?: number }) {
  return (
    <div className="flex items-baseline gap-2">
      <Text variant="body" weight="medium" as="h3">
        {label}
      </Text>
      {count === undefined ? null : (
        <Text variant="small" tone="muted">
          {count}
        </Text>
      )}
    </div>
  );
}

function TeamsList({ teams }: { teams: ReturnType<typeof toWelcomeTeams> }) {
  return (
    <div className="flex flex-col gap-2">
      <ListHeading label="Your teams" count={teams.count} />
      <ul className="flex flex-col divide-y divide-separator rounded-lg border border-border-base">
        {teams.listed.map((team) => (
          <TeamRow key={team.id} team={team} />
        ))}
        {teams.more > 0 ? (
          <li className="px-3 py-2.5">
            <Text variant="small" tone="muted">
              and {teams.more} more
            </Text>
          </li>
        ) : null}
      </ul>
    </div>
  );
}

function TeamRow({ team }: { team: TeamResponse }) {
  return (
    <li className="flex items-center gap-3 px-3 py-2.5">
      <TeamTile teamId={team.id} name={team.name} isDefault={team.is_default} />
      <Text variant="body" weight="medium" className="min-w-0 flex-1 truncate">
        {team.name}
      </Text>
      <span className="flex shrink-0 items-center gap-1 text-foreground-secondary">
        {team.join_policy === "PRIVATE" ? (
          <Icon icon={SquareLock01Icon} size={14} />
        ) : null}
        <Text as="span" variant="small" tone="muted">
          {describeTeamSize(team)}
        </Text>
      </span>
    </li>
  );
}

function PeopleLine({
  people,
}: {
  people: ReturnType<typeof toWelcomePeople>;
}) {
  return (
    <div className="flex flex-col gap-2">
      <ListHeading label="Who's here" count={people.count} />
      <div className="flex items-center gap-3">
        <span className="flex shrink-0 -space-x-2">
          {people.faces.map((face) => (
            <span
              key={face.id}
              className="relative flex rounded-full ring-2 ring-surface"
            >
              <Avatar className="size-8">
                <AvatarFallback size={32}>{face.name}</AvatarFallback>
              </Avatar>
            </span>
          ))}
        </span>
        <Text variant="small" tone="secondary" className="min-w-0 break-words">
          {people.line}
        </Text>
      </div>
    </div>
  );
}

function LoadingLists() {
  return (
    <>
      <div className="flex flex-col gap-2">
        <ListHeading label="Your teams" />
        <div className="flex flex-col divide-y divide-separator rounded-lg border border-border-base">
          {[0, 1].map((row) => (
            <div key={row} className="flex items-center gap-3 px-3 py-2.5">
              <Skeleton className="size-6" />
              <Skeleton className="h-4 w-24" />
              <Skeleton className="ml-auto h-3 w-14" />
            </div>
          ))}
        </div>
      </div>
      <div className="flex flex-col gap-2">
        <ListHeading label="Who's here" />
        <div className="flex items-center gap-3">
          <span className="flex shrink-0 -space-x-2">
            {[0, 1, 2, 3].map((face) => (
              <span
                key={face}
                className="relative flex rounded-full ring-2 ring-surface"
              >
                <Skeleton className="size-8 rounded-full" />
              </span>
            ))}
          </span>
          <Skeleton className="h-3 w-40" />
        </div>
      </div>
    </>
  );
}
