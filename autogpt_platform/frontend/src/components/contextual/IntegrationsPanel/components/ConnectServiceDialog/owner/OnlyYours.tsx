import { useQueries } from "@tanstack/react-query";

import { joinNames, personName } from "@/app/(platform)/teams/people";
import { getGetV2ListWorkspaceMembersQueryOptions } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { okData } from "@/app/api/helpers";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  orgID: string;
  // The teams they are in, where somebody else connects.
  teams: TeamResponse[];
}

/** In place of "Which team?" for somebody who can connect for nobody else. */
export function OnlyYours({ orgID, teams }: Props) {
  const lists = useQueries({
    queries: teams.map((team) =>
      getGetV2ListWorkspaceMembersQueryOptions(orgID, team.id, {
        query: { select: okData },
      }),
    ),
  });
  const who = teams.flatMap((team, index) => {
    const admins = (lists[index].data ?? []).filter(
      (member) => member.is_admin,
    );
    return admins.length > 0
      ? `${joinNames(admins.map(personName))} for ${team.name}`
      : [];
  });

  return (
    <div className="rounded-xl bg-surface-muted p-3">
      <Text variant="small" tone="secondary">
        <Text as="span" variant="small" weight="medium" tone="primary">
          Only you will be able to use it.
        </Text>
        {who.length > 0
          ? ` A team's admins connect for the team: ${who.join(", ")}.`
          : null}
      </Text>
    </div>
  );
}
