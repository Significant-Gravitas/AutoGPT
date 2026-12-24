import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Select } from "@/components/atoms/Select/Select";
import { Switch } from "@/components/atoms/Switch/Switch";
import { Text } from "@/components/atoms/Text/Text";

import {
  capabilityOptions,
  GrantCapability,
  sharingRestriction,
} from "../../helpers";

interface Props {
  agent: LibraryAgent;
  teams: TeamResponse[];
  isLoadingTeams: boolean;
  teamId: string | null;
  onTeamChange: (teamId: string | null) => void;
  capability: string;
  onCapabilityChange: (capability: string) => void;
  followLatest: boolean;
  onFollowLatestChange: (followLatest: boolean) => void;
  isSharing: boolean;
  canShare: boolean;
  onShare: () => void;
}

export function ShareForm({
  agent,
  teams,
  isLoadingTeams,
  teamId,
  onTeamChange,
  capability,
  onCapabilityChange,
  followLatest,
  onFollowLatestChange,
  isSharing,
  canShare,
  onShare,
}: Props) {
  const restriction = sharingRestriction(agent.owner_type);

  return (
    <>
      {restriction ? (
        <Text variant="small" tone="muted" data-testid="share-restriction">
          {restriction}
        </Text>
      ) : null}

      <Select
        id="share-team"
        label="Team"
        value={teamId ?? ""}
        onValueChange={(value) => onTeamChange(value || null)}
        placeholder="Select a team"
        disabled={isLoadingTeams}
        options={teams.map((team) => ({ value: team.id, label: team.name }))}
        size="small"
      />

      <div className="flex flex-col gap-1">
        <Select
          id="share-capability"
          label="Access"
          value={capability}
          onValueChange={onCapabilityChange}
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
          <Text variant="small" tone="muted">
            {followLatest
              ? "The team always runs your newest version."
              : `Pinned to the current version (v${agent.graph_version}).`}
          </Text>
        </div>
        <Switch
          checked={followLatest}
          onCheckedChange={onFollowLatestChange}
          aria-label="Always share latest version"
        />
      </div>

      <div className="flex justify-end">
        <Button onClick={onShare} loading={isSharing} disabled={!canShare}>
          Share
        </Button>
      </div>
    </>
  );
}
