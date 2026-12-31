"use client";

import { Cancel01Icon } from "@hugeicons/core-free-icons";

import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import {
  Alert,
  AlertDescription,
  AlertTitle,
} from "@/components/molecules/Alert/Alert";

import { teamAtStart } from "../../../../../helpers";
import { firstName, joinNames } from "../../../../../people";
import { useNotAddedStrip } from "./useNotAddedStrip";

interface Props {
  orgID: string;
  team: TeamResponse;
  members: TeamMemberResponse[];
}

/** Over the members of a team that was just made: who was picked for it and
 *  couldn't be added. */
export function NotAddedStrip({ orgID, team, members }: Props) {
  const { missing, added, total, isTrying, hasFailedAgain, tryAgain, dismiss } =
    useNotAddedStrip({ orgID, teamID: team.id, members });
  const who =
    missing.length > 2
      ? `${missing.length} people`
      : joinNames(missing.map(firstName));

  if (!missing.length) return null;

  return (
    <Alert variant="warning">
      <div className="flex items-start gap-3">
        <div className="min-w-0 flex-1 break-words">
          <AlertTitle>
            {who} {hasFailedAgain ? "still couldn't" : "couldn't"} be added
          </AlertTitle>
          <AlertDescription>
            {teamAtStart(team.name)} was made with {added} of its {total}{" "}
            members.{" "}
            <Button
              variant="link"
              size="inline"
              disabled={isTrying}
              onClick={() => void tryAgain()}
            >
              Try again
            </Button>
          </AlertDescription>
        </div>
        <Button
          variant="ghost"
          size="icon-2xs"
          tone="on-warning"
          className="shrink-0"
          aria-label="Dismiss"
          disabled={isTrying}
          onClick={dismiss}
        >
          <Icon icon={Cancel01Icon} size={14} />
        </Button>
      </div>
    </Alert>
  );
}
