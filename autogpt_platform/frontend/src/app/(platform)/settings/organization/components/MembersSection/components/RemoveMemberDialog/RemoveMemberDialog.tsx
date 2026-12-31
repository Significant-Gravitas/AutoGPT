"use client";

import { getTeamHref, teamInSentence } from "@/app/(platform)/teams/helpers";
import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import {
  Alert,
  AlertDescription,
  AlertTitle,
} from "@/components/molecules/Alert/Alert";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import {
  firstName,
  joinNames,
  MEMBERS_SECTION_ID,
  memberRowId,
  personName,
  wordsFor,
} from "../../helpers";
import { seatCount } from "../../plan";
import { DialogFoot } from "../DialogFoot";
import { Outcomes } from "../Outcomes";
import { ReturnFocusTo } from "../ReturnFocusTo";
import { removalOutcomes, seatsFreed } from "./helpers";
import { useRemoveMemberDialog } from "./useRemoveMemberDialog";

interface Props {
  org: OrgResponse;
  member: OrgMemberResponse;
  plan: OrgPlanResponse | undefined;
  // Those nobody has accepted yet. Null while they aren't known.
  waiting: InvitationResponse[] | null;
  // "you" for the owner, whose first name an admin reads.
  ownerForReader: string;
  isOpen: boolean;
  onClose: () => void;
}

export function RemoveMemberDialog({
  org,
  member,
  plan,
  waiting,
  ownerForReader,
  isOpen,
  onClose,
}: Props) {
  const { isRemoving, isRemoved, refusal, teamsToHandOver, handleRemove } =
    useRemoveMemberDialog({ org, member, onRemoved: onClose });
  const { They, them, verb } = wordsFor(member);
  const seats = seatCount(plan);

  return (
    <Dialog
      title={
        <span className="flex flex-col gap-2 pr-10 leading-snug [overflow-wrap:anywhere]">
          <span>Remove {personName(member)}?</span>
          {member.name ? (
            <Text variant="small" as="span" tone="muted" className="break-all">
              {member.email}
            </Text>
          ) : null}
        </span>
      }
      styling={{ maxWidth: "35rem" }}
      controlled={{
        isOpen,
        set: (open) => {
          if (!open && !isRemoving) onClose();
        },
      }}
    >
      <Dialog.Content>
        <ReturnFocusTo
          elementId={isRemoved ? MEMBERS_SECTION_ID : memberRowId(member)}
        />
        {teamsToHandOver.length > 0 ? (
          <div className="lg:pb-3">
            <OnlyTeamAdmin member={member} teams={teamsToHandOver} />
          </div>
        ) : (
          <div className="flex flex-col gap-3">
            <Text variant="body" tone="secondary">
              {They} {verb("loses", "lose")} access to {org.name} right away.
              This can&apos;t be undone.
            </Text>
            <Outcomes
              outcomes={removalOutcomes(member, ownerForReader, waiting)}
            />
          </div>
        )}
        <DialogFoot>
          {teamsToHandOver.length === 0 ? (
            <Text variant="small" tone="muted">
              {seats ? `${seatsFreed(member, seats, waiting)} ` : null}
              {They} {verb("keeps", "keep")} their own AutoGPT account and{" "}
              {verb("isn't", "aren't")} told by email.
            </Text>
          ) : null}
          {refusal && teamsToHandOver.length === 0 ? (
            <Alert variant="error">
              <AlertDescription>{refusal}</AlertDescription>
            </Alert>
          ) : null}
          <div className="flex flex-col-reverse gap-2 lg:flex-row lg:justify-end">
            <Button variant="secondary" disabled={isRemoving} onClick={onClose}>
              Keep {them}
            </Button>
            {teamsToHandOver.length > 0 ? (
              <GoToTeams teams={teamsToHandOver} />
            ) : (
              <Button
                variant="destructive"
                loading={isRemoving}
                onClick={handleRemove}
              >
                Remove {them}
              </Button>
            )}
          </div>
        </DialogFoot>
      </Dialog.Content>
    </Dialog>
  );
}

// Where a team's admins are changed.
function GoToTeams({ teams }: { teams: TeamResponse[] }) {
  const [team, ...others] = teams;
  return others.length > 0 ? (
    <Button as="NextLink" href="/teams">
      Go to All teams
    </Button>
  ) : (
    <Button as="NextLink" href={`${getTeamHref(team.id)}?tab=members`}>
      Go to {teamInSentence(team.name, "the team")}
    </Button>
  );
}

function OnlyTeamAdmin({
  member,
  teams,
}: {
  member: OrgMemberResponse;
  teams: TeamResponse[];
}) {
  const { them } = wordsFor(member);
  const teamNames = joinNames(teams.map((team) => team.name));
  return (
    <Alert variant="warning">
      <AlertTitle>
        <span className="block leading-snug [overflow-wrap:anywhere]">
          {firstName(member)} is the only team admin of {teamNames}
        </span>
      </AlertTitle>
      <AlertDescription>
        Give {teams.length === 1 ? teamNames : "them"} another team admin, then
        come back and remove {them}. Nothing has been deleted.
      </AlertDescription>
    </Alert>
  );
}
