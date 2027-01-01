import { Avatar, AvatarFallback } from "@/components/atoms/Avatar/Avatar";
import { Text } from "@/components/atoms/Text/Text";
import { formatTeamSize } from "@/components/molecules/TeamRow/helpers";
import { NamedRow, TeamRow } from "@/components/molecules/TeamRow/TeamRow";

import type { WorkflowOwner } from "../../../helpers";

interface Props {
  owner: WorkflowOwner;
  organizationName: string;
}

/** Who has the workflow before anybody shares it. */
export function OwnerRow({ owner, organizationName }: Props) {
  const { team, isTeams, isYours } = owner;
  if (!team && !isYours) return null;
  return (
    <li className="flex min-h-14 items-center gap-3 py-2">
      {team ? (
        <TeamRow
          team={team}
          detail={[
            isTeams && `${team.name}'s workflow`,
            formatTeamSize(team, organizationName),
          ]
            .filter(Boolean)
            .join(" · ")}
        />
      ) : (
        <NamedRow
          mark={
            <Avatar className="size-6">
              <AvatarFallback size={24}>You</AvatarFallback>
            </Avatar>
          }
          name="You"
          detail="your own workflow"
        />
      )}
      {isTeams || !team ? (
        <div className="shrink-0 px-2">
          <Text variant="small" tone="muted">
            Can change it
          </Text>
        </div>
      ) : null}
    </li>
  );
}
