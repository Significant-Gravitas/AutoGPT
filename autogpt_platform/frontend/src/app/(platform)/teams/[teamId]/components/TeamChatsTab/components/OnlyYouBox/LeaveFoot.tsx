"use client";

import { Logout03Icon } from "@hugeicons/core-free-icons";
import type { ReactNode } from "react";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

import { isLongTeamName, teamInSentence } from "../../../../../helpers";
import { useLeaveState } from "../../../../../useLeaveState";

interface Props {
  orgID: string;
  orgName: string;
  team: TeamResponse;
  onLeave: () => void;
}

/** Leaving the team, under what it deletes, or why the person can't. */
export function LeaveFoot({ orgID, orgName, team, onLeave }: Props) {
  const { state } = useLeaveState({ orgID, team });
  const teamName = teamInSentence(team.name);

  if (state === "loading") return null;
  if (state === "general") {
    return (
      <Text variant="small" tone="muted" className="mx-1">
        Everyone at {orgName} is in {team.name}, so there is no leaving it.
      </Text>
    );
  }
  if (state === "only-one") {
    return (
      <CannotLeave>
        You&apos;re the only one in {teamName}, so you can&apos;t leave yet. Add
        someone and make them a team admin first.
      </CannotLeave>
    );
  }
  if (state === "only-admin") {
    return (
      <CannotLeave>
        You&apos;re {teamName}&apos;s only team admin, so you can&apos;t leave
        yet.{" "}
        <Button
          variant="link"
          size="inline-xs"
          tone="secondary"
          onClick={onLeave}
        >
          Pick the next team admin
        </Button>
      </CannotLeave>
    );
  }
  return (
    <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 px-1">
      <Button
        variant="link-quiet"
        size="inline-xs"
        tone="error-strong"
        leadingIcon={Logout03Icon}
        onClick={onLeave}
      >
        {isLongTeamName(team.name) ? "Leave this team" : `Leave ${team.name}`}
      </Button>
      <Text variant="small" tone="muted">
        Deletes what is in this box, and more. You&apos;ll see the list first.
      </Text>
    </div>
  );
}

function CannotLeave({ children }: { children: ReactNode }) {
  return (
    <div className="flex items-start gap-2 px-1">
      <Icon
        icon={Logout03Icon}
        size={14}
        tone="muted"
        className="mt-0.5 shrink-0"
      />
      <Text variant="small" tone="muted">
        {children}
      </Text>
    </div>
  );
}
