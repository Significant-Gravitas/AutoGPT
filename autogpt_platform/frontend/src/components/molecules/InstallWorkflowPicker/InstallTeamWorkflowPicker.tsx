"use client";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  nameInSentence,
  startSentence,
} from "@/components/molecules/TeamRow/helpers";
import { fitsOnButton } from "@/components/layout/Navbar/components/OrganizationSwitcher/helpers";
import { PickWorkflow } from "./components/PickWorkflow";
import { useInstallTeamWorkflowPicker } from "./useInstallTeamWorkflowPicker";

interface Props {
  expert: TeamExpert;
  teamName: string;
  isOpen: boolean;
  onClose: () => void;
}

/** Installs a workflow on a team's expert: one the team owns, or one from the
 *  Marketplace. A member's own would leave with them. */
export function InstallTeamWorkflowPicker({
  expert,
  teamName,
  isOpen,
  onClose,
}: Props) {
  const { search, options, hasTeamsOwn, pendingKey } =
    useInstallTeamWorkflowPicker({
      expert,
      teamName,
      isOpen,
      onClose,
    });
  const team = nameInSentence(teamName);
  const isTeams = search.source === "library";
  const emptyLine =
    !isTeams || search.isNarrowed
      ? "No workflows found."
      : hasTeamsOwn
        ? `${expert.name} has all of ${team}'s own workflows already.`
        : `${startSentence(team)} has no workflows of its own yet.`;

  return (
    <Dialog
      title={`Install a workflow on ${expert.name}`}
      variant="compact"
      styling={{ width: "480px", maxHeight: "70vh" }}
      controlled={{
        isOpen,
        set: (nextOpen) => {
          if (!nextOpen) onClose();
        },
      }}
    >
      <Dialog.Content>
        <PickWorkflow
          search={search}
          sources={[
            {
              id: "library",
              label: `${fitsOnButton(teamName) ? teamName : "The team"}'s workflows`,
            },
            { id: "marketplace", label: "Marketplace" },
          ]}
          placeholder={
            isTeams ? `Search ${team}'s workflows` : "Search the marketplace"
          }
          options={options}
          emptyLine={emptyLine}
          note={
            isTeams
              ? `Your own workflows can't be added. They would leave ${team} with you.`
              : undefined
          }
          pendingKey={pendingKey}
        />
      </Dialog.Content>
    </Dialog>
  );
}
