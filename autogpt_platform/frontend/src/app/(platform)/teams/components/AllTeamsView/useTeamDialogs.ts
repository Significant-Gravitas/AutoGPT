"use client";

import { useState } from "react";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";

import type { TeamDialog } from "../TeamRowMenu/TeamRowMenu";

/** What a team's three dots have opened over the list. */
export function useTeamDialogs(teams: TeamResponse[] | undefined) {
  const [opened, setOpened] = useState<{
    kind: TeamDialog;
    team: TeamResponse;
  } | null>(null);

  return {
    dialog: opened && {
      kind: opened.kind,
      // As the list has it now: a change made in the dialog shows in it. A
      // team that leaves the list doesn't take its dialog along.
      team: teams?.find((each) => each.id === opened.team.id) ?? opened.team,
    },
    openDialog: (kind: TeamDialog, team: TeamResponse) =>
      setOpened({ kind, team }),
    closeDialog: () => setOpened(null),
  };
}
