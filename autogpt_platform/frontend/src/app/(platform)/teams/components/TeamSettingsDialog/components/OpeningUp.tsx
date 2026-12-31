"use client";

import { ViewIcon } from "@hugeicons/core-free-icons";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { teamAtStart, teamInSentence } from "../../../helpers";
import { useTeamSplit } from "../useTeamSplit";
import { PeopleGroup } from "./PeopleGroup";

interface Props {
  orgID: string;
  team: TeamResponse;
  onKeepPrivate: () => void;
  onConfirm: () => void;
}

/** Who starts seeing a private team, before it opens to everyone. */
export function OpeningUp({ orgID, team, onKeepPrivate, onConfirm }: Props) {
  const { outside } = useTeamSplit({ orgID, team });

  return (
    <div className="flex flex-col gap-2">
      <ul>
        <PeopleGroup
          icon={ViewIcon}
          title="Can see it and join"
          detail={`${teamAtStart(team.name)} joins their list of teams, with its name, what it's for and who is in it. Whoever joins can use its workflows, experts and connections.`}
          people={outside}
        />
      </ul>
      <Text variant="small" tone="muted">
        Nobody is added now. People who join stay in if you make it private
        again.
      </Text>
      <div className="flex flex-col-reverse gap-2 pt-3 lg:flex-row lg:justify-end">
        <Button variant="secondary" size="small" onClick={onKeepPrivate}>
          Keep it private
        </Button>
        <Button size="small" onClick={onConfirm}>
          Open {teamInSentence(team.name)}
        </Button>
      </div>
    </div>
  );
}
