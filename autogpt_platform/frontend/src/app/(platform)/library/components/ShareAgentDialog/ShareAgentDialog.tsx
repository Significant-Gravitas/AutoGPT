"use client";

import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { useEffect } from "react";

import { ShareArea } from "./components/ShareArea/ShareArea";
import { SharedWithList } from "./components/SharedWithList/SharedWithList";
import { whoMayShare } from "./helpers";
import { useShareAgentDialog } from "./useShareAgentDialog";

interface Props {
  agent: LibraryAgent;
  isOpen: boolean;
  setIsOpen: (open: boolean) => void;
}

export function ShareAgentDialog({ agent, isOpen, setIsOpen }: Props) {
  const {
    isEnabled,
    orgId,
    teams,
    view,
    isLoadingTeams,
    teamId,
    setTeamId,
    capability,
    setCapability,
    followLatest,
    setFollowLatest,
    grants,
    isLoadingGrants,
    isGrantsError,
    isSharing,
    canShare,
    handleShare,
    handleJoined,
    handleRevoke,
  } = useShareAgentDialog(agent, isOpen);

  useEffect(() => {
    if (!isEnabled && isOpen) setIsOpen(false);
  }, [isEnabled, isOpen, setIsOpen]);

  if (!isEnabled) return null;

  return (
    <Dialog
      controlled={{ isOpen, set: setIsOpen }}
      styling={{ maxWidth: "34rem" }}
      title="Share workflow"
    >
      <Dialog.Content>
        <div className="flex flex-col gap-4" data-testid="share-agent-dialog">
          <Text variant="body" tone="secondary">
            Share “{agent.name}” with a team in your organization.
          </Text>
          {view.kind === "not-allowed" ? (
            <Text variant="small" tone="muted" data-testid="share-not-allowed">
              {whoMayShare(agent.owner_type)}
            </Text>
          ) : (
            <>
              <ShareArea
                view={view}
                orgId={orgId}
                onJoined={handleJoined}
                form={{
                  agent,
                  teams,
                  isLoadingTeams,
                  teamId,
                  onTeamChange: setTeamId,
                  capability,
                  onCapabilityChange: setCapability,
                  followLatest,
                  onFollowLatestChange: setFollowLatest,
                  isSharing,
                  canShare,
                  onShare: handleShare,
                }}
              />
              <SharedWithList
                grants={grants}
                teams={teams}
                isLoading={isLoadingGrants}
                isError={isGrantsError}
                onRevoke={handleRevoke}
              />
            </>
          )}
        </div>
      </Dialog.Content>
    </Dialog>
  );
}
