import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import { formatTeamSize } from "@/components/molecules/TeamRow/helpers";
import { TeamChoice } from "@/components/molecules/TeamRow/TeamChoice";
import { NamedRow, TeamRow } from "@/components/molecules/TeamRow/TeamRow";
import type { Org } from "@/services/org-team/store";

import type { ConnectOwner } from "./ConnectOwner";

interface Props {
  teams: TeamResponse[];
  // Null for somebody who may not connect for it.
  org: Org | null;
  orgName: string;
  chosenID: string | null;
  isDisabled?: boolean;
  onChoose: (owner: ConnectOwner) => void;
  /** What a team's row says, from its size: "Private · 3 members". */
  describeTeam: (size: string) => string;
  orgDetail: string;
}

/** The teams and the organization a connection can be for, inside a
 *  `radiogroup`. */
export function OwnerChoices({
  teams,
  org,
  orgName,
  chosenID,
  isDisabled = false,
  onChoose,
  describeTeam,
  orgDetail,
}: Props) {
  return (
    <>
      {teams.map((team) => {
        const row = toRow(team);
        return (
          <TeamChoice
            key={team.id}
            isDrawer
            isDisabled={isDisabled}
            isSelected={chosenID === team.id}
            onSelect={() =>
              onChoose({
                kind: "team",
                id: team.id,
                name: team.name,
                memberCount: team.member_count,
              })
            }
          >
            <TeamRow
              team={row}
              detail={describeTeam(formatTeamSize(row, orgName))}
            />
          </TeamChoice>
        );
      })}
      {org ? (
        <TeamChoice
          isDrawer
          isDisabled={isDisabled}
          isSelected={chosenID === org.id}
          onSelect={() =>
            onChoose({
              kind: "organization",
              id: org.id,
              name: org.name,
              memberCount: org.memberCount,
            })
          }
        >
          <NamedRow
            mark={<OrgTile name={org.name} avatarUrl={org.avatarUrl} />}
            name={org.name}
            detail={orgDetail}
          />
        </TeamChoice>
      ) : null}
    </>
  );
}

export function toRow(team: TeamResponse) {
  return {
    id: team.id,
    name: team.name,
    isDefault: team.is_default,
    joinPolicy: team.join_policy,
    memberCount: team.member_count,
  };
}
