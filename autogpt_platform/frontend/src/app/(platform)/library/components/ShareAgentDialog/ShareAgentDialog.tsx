"use client";

import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { isTeamOrgActive, useOrgTeamStore } from "@/services/org-team/store";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { useEffect, useState } from "react";

import { useDuplicateWorkflow } from "../../hooks/useDuplicateWorkflow";
import { DuplicateForm } from "../DuplicateWorkflowDialog/DuplicateForm";
import { ShareBox } from "./components/ShareBox/ShareBox";

interface Props {
  agent: LibraryAgent;
  /** On a team's own page, that team: a copy starts there. */
  pageTeamId?: string;
  isOpen: boolean;
  setIsOpen: (open: boolean) => void;
}

export function ShareAgentDialog({
  agent,
  pageTeamId,
  isOpen,
  setIsOpen,
}: Props) {
  const isEnabled = useGetFlag(Flag.SHOW_ORG_SETTINGS);
  const orgId = useOrgTeamStore((state) => state.activeOrgID);

  // Duplicating takes the box's place in one and the same dialog, so that
  // closing it gives focus back to what opened the box.
  const [isDuplicateShown, setIsDuplicateShown] = useState(false);
  const [wasOpen, setWasOpen] = useState(isOpen);
  if (isOpen !== wasOpen) {
    setWasOpen(isOpen);
    if (isOpen) setIsDuplicateShown(false);
  }
  // A link can open one of an organization that isn't open: the teams to pick
  // from would be the open one's, and the server doesn't find it there.
  const canDuplicate = useOrgTeamStore(
    (state) =>
      isTeamOrgActive(state) &&
      state.activeOrgID === (agent.organization_id ?? state.activeOrgID),
  );
  // Null asks nothing.
  const { offReason } = useOrgWork(
    isEnabled && isOpen ? (agent.organization_id ?? undefined) : null,
  );
  const { duplicate, isDuplicating } = useDuplicateWorkflow({
    agent,
    asksForTeam: canDuplicate,
    pageTeamId,
  });

  async function handleDuplicate(request: RequestInit) {
    if (await duplicate(request)) setIsOpen(false);
  }

  useEffect(() => {
    if (!isEnabled && isOpen) setIsOpen(false);
  }, [isEnabled, isOpen, setIsOpen]);

  if (!isEnabled || !orgId) return null;

  return (
    <Dialog
      controlled={{ isOpen, set: setIsOpen }}
      styling={{ maxWidth: "34rem" }}
      title={isDuplicateShown ? "Duplicate workflow" : `Share “${agent.name}”`}
    >
      <Dialog.Content>
        {isDuplicateShown ? (
          <DuplicateForm
            workflowName={agent.name}
            startTeamId={pageTeamId}
            isDuplicating={isDuplicating}
            onDuplicate={handleDuplicate}
          />
        ) : (
          <ShareBox
            agent={agent}
            orgId={orgId}
            onDuplicate={
              canDuplicate ? () => setIsDuplicateShown(true) : undefined
            }
            duplicateOffReason={offReason}
          />
        )}
      </Dialog.Content>
    </Dialog>
  );
}
