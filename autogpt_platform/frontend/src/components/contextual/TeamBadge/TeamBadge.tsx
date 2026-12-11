"use client";

import { Badge } from "@/components/atoms/Badge/Badge";
import { isTeamOrgActive } from "@/components/contextual/TeamPicker/helpers";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { useOrgTeamStore } from "@/services/org-team/store";

interface Props {
  teamId: string | null | undefined;
  size?: "small" | "medium";
  className?: string;
}

// Small badge naming the team a row belongs to. Renders nothing for org-home
// rows (null teamId), a team the store doesn't know about, or a personal
// organization, whose rows all sit in its one team.
export function TeamBadge({ teamId, size = "small", className }: Props) {
  const enabled = useGetFlag(Flag.SHOW_ORG_SETTINGS);
  const isTeamOrg = useOrgTeamStore(isTeamOrgActive);
  const teams = useOrgTeamStore((s) => s.teams);

  if (!enabled || !isTeamOrg || !teamId) return null;
  const team = teams.find((t) => t.id === teamId);
  if (!team) return null;

  return (
    <Badge variant="info" size={size} className={className}>
      {team.name}
    </Badge>
  );
}
