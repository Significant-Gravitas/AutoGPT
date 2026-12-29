"use client";

import { useState } from "react";

import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import {
  Alert,
  AlertDescription,
  AlertTitle,
} from "@/components/molecules/Alert/Alert";

import { addPeople } from "../../../../../components/AddPeopleDialog/addPeople";
import { useNotAddedStore } from "../../../../../notAddedStore";
import { firstName, joinNames } from "../../../../../people";
import { useRefreshTeams } from "../../../../../useRefreshTeams";

interface Props {
  orgID: string;
  team: TeamResponse;
  members: TeamMemberResponse[];
}

/** Over the members of a team that was just made: who was picked for it and
 *  couldn't be added. */
export function NotAddedStrip({ orgID, team, members }: Props) {
  const { teamID, people, setNotAdded } = useNotAddedStore();
  const refreshTeams = useRefreshTeams(orgID);
  const [isTrying, setIsTrying] = useState(false);
  const missing =
    teamID === team.id
      ? people.filter(
          (person) =>
            !members.some((member) => member.user_id === person.user_id),
        )
      : [];

  if (!missing.length) return null;

  async function tryAgain() {
    setIsTrying(true);
    const left = await addPeople({ orgID, teamID: team.id, people: missing });
    await refreshTeams(team.id);
    setNotAdded(team.id, left);
    setIsTrying(false);
  }

  return (
    <Alert variant="warning">
      <AlertTitle>
        {joinNames(missing.map(firstName))} couldn&apos;t be added
      </AlertTitle>
      <AlertDescription>
        {team.name} was made with {members.length} of its{" "}
        {members.length + missing.length} members.{" "}
        <Button
          variant="link"
          size="inline"
          disabled={isTrying}
          onClick={() => void tryAgain()}
        >
          Try again
        </Button>
      </AlertDescription>
    </Alert>
  );
}
