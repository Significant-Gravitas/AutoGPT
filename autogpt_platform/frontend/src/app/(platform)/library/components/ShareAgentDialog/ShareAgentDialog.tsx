"use client";

import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { Button } from "@/components/atoms/Button/Button";
import { Select } from "@/components/atoms/Select/Select";
import { Switch } from "@/components/atoms/Switch/Switch";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { useEffect } from "react";

import { JoinTeamToShare } from "./components/JoinTeamToShare/JoinTeamToShare";
import { SharedWithList } from "./components/SharedWithList";
import {
  capabilityOptions,
  GrantCapability,
  sharingRestriction,
  whoMayShare,
} from "./helpers";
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
    isNotAllowed,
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

  if (isNotAllowed) {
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
            <Text variant="small" tone="muted" data-testid="share-not-allowed">
              {whoMayShare(agent.owner_type)}
            </Text>
          </div>
        </Dialog.Content>
      </Dialog>
    );
  }

  const sharedWith = (
    <SharedWithList
      grants={grants}
      teams={teams}
      isLoading={isLoadingGrants}
      isError={isGrantsError}
      onRevoke={handleRevoke}
    />
  );

  if (teamToJoin) {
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
            <JoinTeamToShare
              orgId={orgId}
              team={teamToJoin}
              onJoined={handleJoined}
            />
            {sharedWith}
          </div>
        </Dialog.Content>
      </Dialog>
    );
  }

  const restriction = sharingRestriction(agent.owner_type);

  return (
    <Dialog
      controlled={{ isOpen, set: setIsOpen }}
      styling={{ maxWidth: "34rem" }}
      title="Share workflow"
    >
      <Dialog.Content>
        <div className="flex flex-col gap-4" data-testid="share-agent-dialog">
          <Text variant="body" className="text-foreground-secondary">
            Share “{agent.name}” with a team in your organization.
          </Text>
          {restriction ? (
            <Text variant="small" tone="muted" data-testid="share-restriction">
              {restriction}
            </Text>
          ) : null}

          <Select
            id="share-team"
            label="Team"
            value={teamId ?? ""}
            onValueChange={(value) => setTeamId(value || null)}
            placeholder="Select a team"
            disabled={isLoadingTeams}
            options={teams.map((team) => ({
              value: team.id,
              label: team.name,
            }))}
            size="small"
          />

          <div className="flex flex-col gap-1">
            <Select
              id="share-capability"
              label="Access"
              value={capability}
              onValueChange={setCapability}
              options={capabilityOptions}
              size="small"
            />
            {capability === GrantCapability.Execute ? (
              <Text variant="small" tone="muted">
                They run it with their own connections, or ones their team or
                organization lets them use.
              </Text>
            ) : null}
          </div>

          <div className="flex items-start justify-between gap-3">
            <div className="flex flex-col">
              <Text variant="body" weight="medium">
                Always share latest version
              </Text>
              <Text variant="small" className="text-foreground-tertiary">
                {followLatest
                  ? "The team always runs your newest version."
                  : `Pinned to the current version (v${agent.graph_version}).`}
              </Text>
            </div>
            <Switch
              checked={followLatest}
              onCheckedChange={setFollowLatest}
              aria-label="Always share latest version"
            />
          </div>

          <div className="flex justify-end">
            <Button
              onClick={handleShare}
              loading={isSharing}
              disabled={!canShare}
            >
              Share
            </Button>
          </div>

          {sharedWith}
        </div>
      </Dialog.Content>
    </Dialog>
  );
}
