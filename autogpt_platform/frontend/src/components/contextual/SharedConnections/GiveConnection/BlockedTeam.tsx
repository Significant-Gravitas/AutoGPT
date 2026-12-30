import { joinNames, personName } from "@/app/(platform)/teams/people";
import { useGetV2ListWorkspaceMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { okData } from "@/app/api/helpers";
import { toRow } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/OwnerChoices";
import { TeamChoice } from "@/components/molecules/TeamRow/TeamChoice";
import { TeamRow } from "@/components/molecules/TeamRow/TeamRow";

interface Props {
  orgID: string;
  team: TeamResponse;
}

/** A team the person is in and somebody else connects for. */
export function BlockedTeam({ orgID, team }: Props) {
  const { data: members } = useGetV2ListWorkspaceMembers(orgID, team.id, {
    query: { select: okData },
  });
  const admins = (members ?? []).filter((member) => member.is_admin);
  const who =
    admins.length > 0 && admins.length < 3
      ? joinNames(admins.map(personName), "or")
      : "A team admin";

  return (
    <div className="opacity-60">
      <TeamChoice
        isDrawer
        isDisabled
        isSelected={false}
        onSelect={() => undefined}
      >
        <TeamRow
          team={toRow(team)}
          detail={`${who} connects for ${team.name}.`}
        />
      </TeamChoice>
    </div>
  );
}
