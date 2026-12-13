"use client";

import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { Button } from "@/components/atoms/Button/Button";
import { Select } from "@/components/atoms/Select/Select";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Switch } from "@/components/atoms/Switch/Switch";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { useEffect } from "react";

import {
  capabilityLabel,
  capabilityOptions,
  GrantCapability,
  sharingRestriction,
  teamName,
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
    teams,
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

          <div className="flex flex-col gap-2 border-t border-separator pt-4">
            <Text variant="body" weight="medium">
              Shared with
            </Text>
            {isLoadingGrants ? (
              <Skeleton className="h-8 w-full" />
            ) : isGrantsError ? (
              <Text variant="small" className="text-error-foreground">
                Couldn’t load existing shares. Please try again.
              </Text>
            ) : grants.length === 0 ? (
              <Text variant="small" className="text-foreground-tertiary">
                Not shared with any teams yet.
              </Text>
            ) : (
              <ul className="flex flex-col divide-y divide-separator">
                {grants.map((grant) => (
                  <li
                    key={grant.id}
                    className="flex items-center justify-between gap-2 py-2"
                    data-testid="share-grant-row"
                  >
                    <div className="flex min-w-0 items-center gap-2">
                      <Text
                        variant="small"
                        weight="medium"
                        className="truncate"
                      >
                        {teamName(teams, grant.principal_id)}
                      </Text>
                      <Text
                        variant="small"
                        className="truncate text-foreground-tertiary"
                      >
                        {capabilityLabel(grant.capability)} ·{" "}
                        {grant.follow_latest
                          ? "latest"
                          : `v${grant.agent_graph_version}`}
                      </Text>
                    </div>
                    <Button
                      variant="ghost"
                      size="small"
                      onClick={() => handleRevoke(grant.id)}
                    >
                      Revoke
                    </Button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </Dialog.Content>
    </Dialog>
  );
}
