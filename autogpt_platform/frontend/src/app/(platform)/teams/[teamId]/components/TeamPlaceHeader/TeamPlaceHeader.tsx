"use client";

import { Chatting01Icon, PlusSignIcon } from "@hugeicons/core-free-icons";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Link } from "@/components/atoms/Link/Link";
import { Text } from "@/components/atoms/Text/Text";

import { TeamTile } from "../../../components/TeamTile/TeamTile";
import { describeTeamPlace } from "../../helpers";
import { useTeamPlaceHeader } from "./useTeamPlaceHeader";

interface Props {
  team: TeamResponse;
  orgID: string;
  orgName: string;
  isMember: boolean;
}

export function TeamPlaceHeader({ team, orgID, orgName, isMember }: Props) {
  const { startChat, startWorkflow } = useTeamPlaceHeader({
    orgID,
    teamID: team.id,
  });

  return (
    <header className="flex flex-col gap-3">
      <Link href="/teams" variant="secondary">
        All teams
      </Link>
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex min-w-0 items-center gap-3">
          <TeamTile
            teamId={team.id}
            name={team.name}
            isDefault={team.is_default}
            size="large"
          />
          <div className="flex min-w-0 flex-col">
            <Text variant="h3" as="h1" className="truncate">
              {team.name}
            </Text>
            <Text variant="small" tone="secondary">
              {describeTeamPlace(team, orgName)}
            </Text>
          </div>
        </div>
        {isMember ? (
          <div className="flex flex-wrap gap-2">
            <Button
              variant="secondary"
              size="small"
              leadingIcon={Chatting01Icon}
              onClick={startChat}
            >
              New chat
            </Button>
            <Button
              variant="primary"
              size="small"
              leadingIcon={PlusSignIcon}
              onClick={startWorkflow}
            >
              New workflow
            </Button>
          </div>
        ) : null}
      </div>
    </header>
  );
}
