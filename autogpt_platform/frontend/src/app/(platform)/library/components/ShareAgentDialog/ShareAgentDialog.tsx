"use client";

import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useEffect, useState } from "react";

import { useDuplicateWorkflow } from "../../hooks/useDuplicateWorkflow";
import { DuplicateWorkflowDialog } from "../LibraryAgentCard/components/DuplicateWorkflowDialog";
import { ShareBox } from "./components/ShareBox/ShareBox";

interface Props {
  agent: LibraryAgent;
  isOpen: boolean;
  setIsOpen: (open: boolean) => void;
}

export function ShareAgentDialog({ agent, isOpen, setIsOpen }: Props) {
  const isEnabled = useGetFlag(Flag.SHOW_ORG_SETTINGS);
  const orgId = useOrgTeamStore((state) => state.activeOrgID);

  const [isDuplicateOpen, setIsDuplicateOpen] = useState(false);
  // This box shows only where there are teams to pick from.
  const { duplicate, isDuplicating } = useDuplicateWorkflow({
    agent,
    asksForTeam: true,
  });

  async function handleDuplicate(request: RequestInit) {
    if (await duplicate(request)) setIsDuplicateOpen(false);
  }

  useEffect(() => {
    if (!isEnabled && isOpen) setIsOpen(false);
  }, [isEnabled, isOpen, setIsOpen]);

  if (!isEnabled || !orgId) return null;

  return (
    <>
      <Dialog
        controlled={{ isOpen, set: setIsOpen }}
        styling={{ maxWidth: "34rem" }}
        title={`Share “${agent.name}”`}
      >
        <Dialog.Content>
          <ShareBox
            agent={agent}
            orgId={orgId}
            onDuplicate={() => {
              setIsOpen(false);
              setIsDuplicateOpen(true);
            }}
          />
        </Dialog.Content>
      </Dialog>
      <DuplicateWorkflowDialog
        workflowName={agent.name}
        isOpen={isDuplicateOpen}
        setIsOpen={setIsDuplicateOpen}
        isDuplicating={isDuplicating}
        onDuplicate={handleDuplicate}
      />
    </>
  );
}
