"use client";

import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import { useId } from "react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { useOrgTeamStore } from "@/services/org-team/store";
import { sortTeams } from "@/services/org-team/team-order";
import { PlaceTile } from "./PlaceTile";
import { TeamMenu } from "./TeamMenu";
import { TeamsNotLoaded } from "./TeamsNotLoaded";
import type { useCreateTeamSelection } from "./useCreateTeamSelection";
import { findWorkPlace } from "./workPlace";

interface Props {
  label: string;
  selection: ReturnType<typeof useCreateTeamSelection>;
  /** The list's last row, which is the whole organization. */
  organizationDetail: (organizationName: string) => string;
  /** Under the field, for the picked team. */
  teamHint: (teamName: string, organizationName: string) => string;
}

/** A form's field for a team, where the team is not where the work goes. */
export function TeamField({
  label,
  selection,
  organizationDetail,
  teamHint,
}: Props) {
  const id = useId();
  const { teamId, setTeamId, hasTeams, teamsFailed, retryTeams } = selection;
  const orgs = useOrgTeamStore((state) => state.orgs);
  const allTeams = useOrgTeamStore((state) => state.teams);
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const listedTeamIDs = useOrgTeamStore((state) => state.listedTeamIDs);
  const teams = allTeams.filter((team) => team.orgId === activeOrgID);
  const organizationName =
    orgs.find((org) => org.id === activeOrgID)?.name ?? "";
  const place = findWorkPlace({ orgs, teams }, activeOrgID, teamId);

  if (teamsFailed) return <TeamsNotLoaded onRetry={retryTeams} />;
  if (!hasTeams || !place) return null;

  return (
    <div className="flex flex-col gap-2">
      <Text
        as="span"
        id={`${id}-label`}
        variant="large"
        weight="medium"
        tone="base"
      >
        {label}
      </Text>
      <TeamMenu
        title={label}
        teams={sortTeams(teams, listedTeamIDs ?? [])}
        selectedId={teamId}
        organizationName={organizationName}
        organizationDetail={organizationDetail(organizationName)}
        onSelect={setTeamId}
        isInDialog
        trigger={(props) => (
          <button
            type="button"
            id={`${id}-value`}
            aria-labelledby={`${id}-label ${id}-value`}
            aria-describedby={`${id}-hint`}
            {...props}
            className="flex h-[2.875rem] w-full items-center gap-2 rounded-xl border border-border-base bg-surface px-4 text-left outline-none focus-visible:border-foreground-subtle focus-visible:ring-1 focus-visible:ring-foreground-subtle"
          >
            <PlaceTile place={place} />
            <Text
              as="span"
              variant="body"
              tone="primary"
              className="min-w-0 flex-1 truncate"
            >
              <bdi>{place.name}</bdi>
            </Text>
            <Icon icon={ArrowDown01Icon} size={16} tone="secondary" />
          </button>
        )}
      />
      <Text id={`${id}-hint`} variant="small" tone="secondary">
        {place.team
          ? teamHint(place.name, organizationName)
          : organizationDetail(organizationName)}
      </Text>
    </div>
  );
}
