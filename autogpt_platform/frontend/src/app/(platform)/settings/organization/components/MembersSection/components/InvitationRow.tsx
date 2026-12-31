import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { cn } from "@/lib/utils";

import { flagsToRole, roleLabel } from "../../../roleAccess";
import { endsSoon, invitedLine, isExpired, timeLeft } from "../helpers";
import { EnvelopeCircle } from "./EnvelopeCircle";
import { ListRow } from "./ListRow";

interface Props {
  invitation: InvitationResponse;
  teams: TeamResponse[];
  onOpen: () => void;
}

export function InvitationRow({ invitation, teams, onOpen }: Props) {
  const isOver = isExpired(invitation);
  return (
    <li data-testid="org-invitation-row">
      <ListRow
        onOpen={onOpen}
        picture={<EnvelopeCircle />}
        title={invitation.email}
        titleTone={isOver ? "muted" : "secondary"}
        detail={invitedLine(invitation, teams)}
        phoneShows="when"
        role={
          <span className="text-foreground-tertiary">
            {roleLabel(flagsToRole(invitation))}
          </span>
        }
        when={
          <span
            className={cn(
              isOver ? "text-foreground-tertiary" : "text-foreground-secondary",
              endsSoon(invitation) && "font-medium text-warning-foreground",
            )}
          >
            {timeLeft(invitation)}
          </span>
        }
      />
    </li>
  );
}
