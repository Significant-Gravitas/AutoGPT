"use client";

import { UserMultipleIcon, ViewOffSlashIcon } from "@hugeicons/core-free-icons";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { teamInSentence } from "../../../helpers";
import { useTeamSplit } from "../useTeamSplit";
import { PeopleGroup } from "./PeopleGroup";

interface Props {
  orgID: string;
  team: TeamResponse;
  onKeepOpen: () => void;
  onConfirm: () => void;
}

/** Who stays in an open team and who stops seeing it, before it goes private. */
export function GoingPrivate({ orgID, team, onKeepOpen, onConfirm }: Props) {
  const { members, outside } = useTeamSplit({ orgID, team });
  const teamName = teamInSentence(team.name);

  return (
    <div className="flex flex-col gap-2">
      <ul className="flex flex-col divide-y divide-separator">
        <PeopleGroup
          icon={UserMultipleIcon}
          title="Stay in it"
          detail="Nothing changes for them."
          people={members}
        />
        <PeopleGroup
          icon={ViewOffSlashIcon}
          title={`Stop seeing ${teamName}`}
          detail="It leaves their list of teams. They can't join until someone adds them."
          people={outside}
        />
      </ul>
      <Text variant="small" tone="muted">
        Nobody is removed and nothing is deleted. You can open it up again.
      </Text>
      <div className="flex flex-col-reverse gap-2 pt-3 lg:flex-row lg:justify-end">
        <Button variant="secondary" size="small" onClick={onKeepOpen}>
          Keep it open
        </Button>
        <Button size="small" onClick={onConfirm}>
          Make {teamName} private
        </Button>
      </div>
    </div>
  );
}
