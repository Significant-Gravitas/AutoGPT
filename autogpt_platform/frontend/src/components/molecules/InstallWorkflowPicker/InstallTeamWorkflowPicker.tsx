"use client";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { PickTeamWorkflow } from "./components/PickTeamWorkflow";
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
  const { pendingKey, installTeams, installFromListing } =
    useInstallTeamWorkflowPicker({ expert, isOpen, onClose });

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
        <PickTeamWorkflow
          expert={expert}
          teamName={teamName}
          pendingKey={pendingKey}
          onInstallTeams={installTeams}
          onInstallListing={installFromListing}
        />
      </Dialog.Content>
    </Dialog>
  );
}
