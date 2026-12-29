"use client";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";

import type { TeamTab } from "../../helpers";
import { OnlyYouBox } from "./components/OnlyYouBox/OnlyYouBox";
import { TeamBox } from "./components/TeamBox/TeamBox";

interface Props {
  orgID: string;
  orgName: string;
  team: TeamResponse;
  onOpenTab: (tab: TeamTab) => void;
  onEdit: () => void;
  onAddPeople: () => void;
  onLeave: () => void;
}

/** What is yours in the team, and what everyone in it shares. */
export function TeamChatsTab({
  orgID,
  orgName,
  team,
  onOpenTab,
  onEdit,
  onAddPeople,
  onLeave,
}: Props) {
  return (
    <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,26rem)] lg:gap-6">
      <OnlyYouBox
        orgID={orgID}
        orgName={orgName}
        team={team}
        onLeave={onLeave}
      />
      <TeamBox
        orgID={orgID}
        orgName={orgName}
        team={team}
        onOpenTab={onOpenTab}
        onEdit={onEdit}
        onAddPeople={onAddPeople}
      />
    </div>
  );
}
