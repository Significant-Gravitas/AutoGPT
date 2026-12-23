"use client";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { useNotInTeam } from "./useNotInTeam";

interface Props {
  orgID: string;
  team: TeamResponse;
}

/** Someone who isn't in the team: an open team they can join, to open it. */
export function NotInTeam({ orgID, team }: Props) {
  const { join, isJoining } = useNotInTeam({ orgID, team });
  const isOpen = team.join_policy === "OPEN";

  return (
    <section className="flex flex-col items-start gap-3 rounded-lg border border-separator bg-surface p-6">
      <Text variant="h4" as="h2">
        You&apos;re not in {team.name}
      </Text>
      {isOpen ? (
        <>
          <Text variant="body" tone="secondary">
            Join {team.name} to open its chats, workflows and members. Its
            members will see that you joined.
          </Text>
          <Button loading={isJoining} onClick={() => void join()}>
            Join team
          </Button>
        </>
      ) : (
        <Text variant="body" tone="secondary">
          {team.name} is a private team: only its members can open it, and one
          of its admins can add you.
        </Text>
      )}
    </section>
  );
}
