"use client";

import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { useEffect } from "react";

import { JoinTeamToShare } from "./components/JoinTeamToShare/JoinTeamToShare";
import { ShareForm } from "./components/ShareForm/ShareForm";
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
    teamToJoin,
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
          {view === "not-allowed" ? (
            <Text variant="small" tone="muted" data-testid="share-not-allowed">
              {whoMayShare(agent.owner_type)}
            </Text>
          ) : (
            <>
              {view === "loading" ? (
                <Skeleton
                  className="h-40 w-full"
                  data-testid="share-form-loading"
                />
              ) : null}
              {view === "join" && teamToJoin ? (
                <JoinTeamToShare
                  orgId={orgId}
                  team={teamToJoin}
                  onJoined={handleJoined}
                />
              ) : null}
              {view === "cannot" ? (
                <Text
                  variant="small"
                  tone="muted"
                  data-testid="share-cannot-share"
                >
                  You can’t share this workflow.
                </Text>
              ) : null}
              {view === "form" ? (
                <ShareForm
                  agent={agent}
                  teams={teams}
                  isLoadingTeams={isLoadingTeams}
                  teamId={teamId}
                  onTeamChange={setTeamId}
                  capability={capability}
                  onCapabilityChange={setCapability}
                  followLatest={followLatest}
                  onFollowLatestChange={setFollowLatest}
                  isSharing={isSharing}
                  canShare={canShare}
                  onShare={handleShare}
                />
              ) : null}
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
