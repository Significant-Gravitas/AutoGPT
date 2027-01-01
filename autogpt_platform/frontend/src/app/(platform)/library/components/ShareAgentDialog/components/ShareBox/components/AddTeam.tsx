"use client";

import { Search01Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";

import { Button } from "@/components/atoms/Button/Button";
import type { Team } from "@/services/org-team/store";

import { pickPills } from "../../../helpers";
import type { Terms } from "../useShareRequests";
import { BoxLabel } from "./BoxLabel";
import { PickedTeam, ShareFailed } from "./PickedTeam";
import { TeamPill } from "./TeamPill";
import { TeamSearch } from "./TeamSearch";

interface Props {
  /** The teams that don't have the workflow yet. */
  teams: Team[];
  organizationName: string;
  isSharing: boolean;
  /** While any team's access is being changed: one change at a time. */
  isDisabled: boolean;
  hasFailed: boolean;
  onPickAnother: () => void;
  onShare: (teamId: string, terms: Omit<Terms, "version">) => Promise<boolean>;
}

export function AddTeam({
  teams,
  organizationName,
  isSharing,
  isDisabled,
  hasFailed,
  onPickAnother,
  onShare,
}: Props) {
  const [pickedId, setPickedId] = useState<string | null>(null);
  const [isSearching, setIsSearching] = useState(false);
  // A team deleted meanwhile, or that has the workflow by now, isn't listed.
  const picked = teams.find((team) => team.id === pickedId);
  const { shown, more } = pickPills(teams);

  if (teams.length === 0 && !hasFailed) return null;

  function handlePick(teamId: string | null) {
    setPickedId(teamId);
    setIsSearching(false);
    onPickAnother();
  }

  async function handleShare(teamId: string, terms: Omit<Terms, "version">) {
    if (await onShare(teamId, terms)) setPickedId(null);
  }

  return (
    <section className="flex flex-col gap-2" aria-label="Add a team">
      <BoxLabel>Add a team</BoxLabel>
      {picked ? (
        <PickedTeam
          key={picked.id}
          team={picked}
          organizationName={organizationName}
          isSharing={isSharing}
          isDisabled={isDisabled}
          hasFailed={hasFailed}
          onChangeTeam={() => handlePick(null)}
          onShare={(terms) => handleShare(picked.id, terms)}
        />
      ) : (
        <>
          {hasFailed ? <ShareFailed /> : null}
          {isSearching ? (
            <TeamSearch
              teams={teams}
              organizationName={organizationName}
              onPick={handlePick}
            />
          ) : (
            <div className="flex flex-wrap gap-2">
              {shown.map((team) => (
                <TeamPill
                  key={team.id}
                  team={team}
                  onPick={() => handlePick(team.id)}
                />
              ))}
              {more > 0 ? (
                <Button
                  variant="secondary"
                  size="small"
                  leadingIcon={Search01Icon}
                  onClick={() => setIsSearching(true)}
                >
                  {more} more {more === 1 ? "team" : "teams"}
                </Button>
              ) : null}
            </div>
          )}
        </>
      )}
    </section>
  );
}
