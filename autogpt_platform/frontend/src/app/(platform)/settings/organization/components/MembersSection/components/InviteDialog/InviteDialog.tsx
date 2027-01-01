"use client";

import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { InviteForm } from "./components/InviteForm";
import { InviteResults } from "./components/InviteResults";
import { TeamsStep } from "./components/TeamsStep";
import { onlyNotEmailed, resultTitle } from "./results";
import { useInviteDialog } from "./useInviteDialog";

interface Props {
  org: OrgResponse;
  members: OrgMemberResponse[];
  invitations: InvitationResponse[];
  teams: TeamResponse[];
  plan: OrgPlanResponse | undefined;
  isOwner: boolean;
  ownerName: string | null;
  isOpen: boolean;
  onClose: () => void;
}

export function InviteDialog({
  org,
  members,
  invitations,
  teams,
  plan,
  isOwner,
  ownerName,
  isOpen,
  onClose,
}: Props) {
  const invite = useInviteDialog({
    org,
    members,
    invitations,
    plan,
    isOwner,
    ownerName,
  });
  const { results, isChoosingTeams } = invite;
  const isBusy = invite.sending !== null || invite.retrying !== null;
  // Everyone joins General, so it isn't offered.
  const teamsOffered = teams.filter((team) => !team.is_default);

  function handleClose() {
    if (isChoosingTeams) invite.setIsChoosingTeams(false);
    else onClose();
  }

  return (
    <Dialog
      title={
        results
          ? onlyNotEmailed(results)
            ? "We couldn't email this one"
            : resultTitle(results)
          : isChoosingTeams
            ? "Choose teams"
            : `Invite people to ${org.name}`
      }
      styling={{ maxWidth: "35rem" }}
      forceOpen={isOpen && isBusy}
      controlled={{
        isOpen,
        set: (open) => {
          if (!open && !isBusy) handleClose();
        },
      }}
    >
      <Dialog.Content>
        {results ? (
          <InviteResults
            results={results}
            orgName={org.name}
            plan={plan}
            retrying={invite.retrying}
            onRetry={invite.handleRetry}
            onInviteMore={invite.handleInviteMore}
            onDone={onClose}
          />
        ) : isChoosingTeams ? (
          <TeamsStep
            teams={teamsOffered}
            chosenIds={invite.teamIds}
            onToggle={invite.toggleTeam}
            onDone={() => invite.setIsChoosingTeams(false)}
          />
        ) : (
          <InviteForm
            invite={invite}
            teams={teamsOffered}
            isOwner={isOwner}
            ownerName={ownerName}
          />
        )}
      </Dialog.Content>
    </Dialog>
  );
}
