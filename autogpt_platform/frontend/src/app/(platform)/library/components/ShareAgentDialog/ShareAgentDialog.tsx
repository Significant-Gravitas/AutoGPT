"use client";

import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useEffect } from "react";

import { ShareBox } from "./components/ShareBox/ShareBox";

interface Props {
  agent: LibraryAgent;
  isOpen: boolean;
  setIsOpen: (open: boolean) => void;
}

export function ShareAgentDialog({ agent, isOpen, setIsOpen }: Props) {
  const isEnabled = useGetFlag(Flag.SHOW_ORG_SETTINGS);
  const orgId = useOrgTeamStore((state) => state.activeOrgID);

  useEffect(() => {
    if (!isEnabled && isOpen) setIsOpen(false);
  }, [isEnabled, isOpen, setIsOpen]);

  if (!isEnabled || !orgId) return null;

  return (
    <Dialog
      controlled={{ isOpen, set: setIsOpen }}
      styling={{ maxWidth: "34rem" }}
      title={`Share “${agent.name}”`}
    >
      <Dialog.Content>
        <ShareBox agent={agent} orgId={orgId} />
      </Dialog.Content>
    </Dialog>
  );
}
