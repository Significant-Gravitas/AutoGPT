"use client";

import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { OwnerType } from "@/app/api/__generated__/models/ownerType";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { useOrgTeamStore } from "@/services/org-team/store";

import {
  activeOrganizationName,
  cannotShareCopy,
  organizationPossessive,
  shareRows,
  sortForSharing,
  teamsWithoutIt,
  whoCanShareAgain,
  whoMayShare,
} from "../../helpers";
import { JoinTeamToShare } from "../JoinTeamToShare/JoinTeamToShare";
import { EveryonesWorkflow, MarketplacesWorkflow } from "../NotShareable";
import { PlainNote } from "../PlainNote";
import { WhoCanShare } from "../WhoCanShare/WhoCanShare";
import { AddTeam } from "./components/AddTeam";
import { OwnConnections } from "./components/OwnConnections";
import { ShareBoxLoading } from "./components/ShareBoxLoading";
import { SharedWith } from "./components/SharedWith";
import { useShareActions } from "./useShareActions";
import { useShareBox } from "./useShareBox";

interface Props {
  agent: LibraryAgent;
  orgId: string;
  /** For one that can't be shared: a copy for one of their teams instead. Left
   *  out where it can't be made. */
  onDuplicate?: () => void;
  /** Why a copy can't be made now, if it can't. */
  duplicateOffReason: string | null;
}

/** Who has the workflow, and adding a team. What was just done stays said
 *  until the dialog closes, which unmounts this. */
export function ShareBox({
  agent,
  orgId,
  onDuplicate,
  duplicateOffReason,
}: Props) {
  const box = useShareBox(orgId, agent);
  const actions = useShareActions({
    orgId,
    graphId: agent.graph_id,
    refresh: box.refresh,
    refreshTeams: box.refreshTeams,
  });
  const organizationName = useOrgTeamStore(activeOrganizationName);
  const { view, owner, teams } = box;
  const rows = shareRows(box.grants, actions.stopped);
  const { failure, busyTeamId } = actions;
  const addableTeams = sortForSharing(
    teamsWithoutIt({ teams, rows, ownTeamId: owner.teamId }),
  );
  // A team with a row says there what went wrong, or has it after all.
  const hasShareFailed =
    failure?.action === "share" &&
    !rows.some(({ grant }) => grant.principal_id === failure.teamId);

  if (view.kind === "everyones") {
    // Once refused, what this box remembers of a stop proves nothing.
    const hasRows = view.canSeeShares && rows.length > 0;
    return (
      <div className="flex flex-col gap-5">
        {hasRows ? (
          <SharedWith
            owner={owner}
            rows={rows}
            teams={teams}
            versions={box.versions}
            members={box.members ?? []}
            organizationName={organizationName}
            mayShare={box.mayShare}
            whoCanShareAgain={null}
            actions={actions}
          />
        ) : null}
        <EveryonesWorkflow
          organizationName={organizationName}
          hasShares={box.grants.length > 0}
        />
        {!view.canSeeShares && failure ? (
          <Text variant="small" tone="error-strong" role="alert">
            We couldn&apos;t change who has this. Only{" "}
            {organizationPossessive(organizationName)} owner and admins can.
          </Text>
        ) : null}
        {hasRows ? (
          <OwnConnections organizationName={organizationName} />
        ) : null}
      </div>
    );
  }
  if (view.kind === "marketplace") {
    return (
      <MarketplacesWorkflow
        isTeams={agent.owner_type === OwnerType.TEAM}
        teamName={teams.find(({ id }) => id === agent.team_id)?.name ?? null}
        onDuplicate={onDuplicate}
        offReason={duplicateOffReason}
      />
    );
  }
  if (view.kind === "gone") {
    return (
      <PlainNote>
        This workflow can&apos;t be shared. It may have been deleted or taken
        off the Marketplace.
      </PlainNote>
    );
  }
  if (view.kind === "not-allowed") {
    return owner.isTeams && owner.team ? (
      <WhoCanShare
        orgId={orgId}
        graphId={agent.graph_id}
        team={owner.team}
        orgMembers={box.members}
        isLoadingOrgMembers={box.isLoadingMembers}
        makerId={owner.makerId}
        organizationName={organizationName}
      />
    ) : (
      <PlainNote>{whoMayShare(box.ownerType)}</PlainNote>
    );
  }
  if (view.kind === "error") {
    return (
      <div className="flex items-center justify-between gap-3 rounded-2xl border border-border-base p-3">
        <Text variant="body" role="alert" className="min-w-0 flex-1">
          We couldn&apos;t load who has this.
        </Text>
        <Button
          variant="secondary"
          size="small"
          loading={box.isRetrying}
          onClick={box.retry}
          className="shrink-0"
        >
          Try again
        </Button>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-5" data-testid="share-agent-dialog">
      {owner.line ? (
        <Text variant="small" tone="muted">
          {owner.line}
        </Text>
      ) : null}
      {view.kind === "loading" ? (
        <ShareBoxLoading />
      ) : (
        <SharedWith
          owner={owner}
          rows={rows}
          teams={teams}
          versions={box.versions}
          members={box.members ?? []}
          organizationName={organizationName}
          mayShare={view.kind === "form"}
          whoCanShareAgain={whoCanShareAgain(view)}
          actions={actions}
        />
      )}
      {view.kind === "form" ? (
        <AddTeam
          teams={addableTeams}
          organizationName={organizationName}
          isSharing={addableTeams.some(({ id }) => id === busyTeamId)}
          isDisabled={busyTeamId !== null}
          hasFailed={hasShareFailed}
          onPickAnother={actions.clearFailure}
          onShare={actions.share}
        />
      ) : null}
      {view.kind === "join" ? (
        <JoinTeamToShare
          orgId={orgId}
          team={view.team}
          hasShares={box.grants.length > 0}
          onJoined={box.handleJoined}
        />
      ) : null}
      {view.kind === "cannot" ? (
        <PlainNote>
          {cannotShareCopy({
            reason: view.reason,
            ownerType: box.ownerType,
            hasShares: view.hasShares,
          })}
        </PlainNote>
      ) : null}
      <OwnConnections organizationName={organizationName} />
    </div>
  );
}
