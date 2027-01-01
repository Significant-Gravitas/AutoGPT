"use client";

import { UserMultipleIcon } from "@hugeicons/core-free-icons";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { getTeamBoxTone } from "@/components/atoms/TeamTile/helpers";
import { cn } from "@/lib/utils";

import { teamInSentence } from "../../../helpers";
import { BoxHeading } from "../TeamChatsTab/components/BoxHeading";
import { LoadFailed } from "../TeamChatsTab/components/RowList";
import { TeamMembersTab } from "../TeamMembersTab/TeamMembersTab";
import { RowsSkeleton } from "../TeamPlaceSkeleton";
import { ExpertsLookedAt } from "./components/ExpertsLookedAt";
import { JoinCard } from "./components/JoinCard";
import { LookingInCard } from "./components/LookingInCard";
import { useNotInTeam } from "./useNotInTeam";

interface Props {
  orgID: string;
  orgName: string;
  team: TeamResponse;
  // When the team was read, and whether reading it again failed since.
  readAt: number;
  isStale: boolean;
  onReadAgain: () => void;
  onAddPeople: () => void;
}

/** A team for someone who isn't in it: an open one they can join, or a
 *  private one the organization's owner and admins look after. */
export function NotInTeam({
  orgID,
  orgName,
  team,
  readAt,
  isStale,
  onReadAgain,
  onAddPeople,
}: Props) {
  const { isOpening, isLookingIn, isOrgAdmin, isOwner, askFor, sharing } =
    useNotInTeam({ orgID, orgName, team, readAt });
  const title = `Everyone in ${teamInSentence(team.name)}`;

  if (isOpening) {
    return isStale ? (
      <LoadFailed message="We couldn't load this team." onRetry={onReadAgain} />
    ) : (
      <RowsSkeleton />
    );
  }

  return (
    <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,26rem)] lg:gap-6">
      {isLookingIn ? (
        <LookingInCard
          teamName={team.name}
          orgName={orgName}
          isOwner={isOwner}
          askFor={askFor}
        />
      ) : (
        <JoinCard orgID={orgID} team={team} />
      )}
      <section
        aria-label={title}
        className={cn(
          "flex min-w-0 flex-col gap-3 rounded-2xl border p-4",
          getTeamBoxTone(team.id, team.is_default),
        )}
      >
        <BoxHeading
          icon={UserMultipleIcon}
          title={title}
          detail={sharing}
          onTint
        />
        <TeamMembersTab
          orgID={orgID}
          orgName={orgName}
          team={team}
          onAddPeople={onAddPeople}
        />
        {isOrgAdmin ? (
          <ExpertsLookedAt orgID={orgID} team={team} askFor={askFor} />
        ) : null}
      </section>
    </div>
  );
}
