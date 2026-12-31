"use client";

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
  joinNames,
  MEMBERS_SECTION_ID,
  memberRowId,
  personName,
  wordsFor,
} from "../../helpers";
import { seatCount } from "../../plan";
import { Outcomes } from "../Outcomes";
import { ReturnFocusTo } from "../ReturnFocusTo";
import { removalOutcomes, seatsFreed } from "./helpers";
import { useRemoveMemberDialog } from "./useRemoveMemberDialog";

interface Props {
  org: OrgResponse;
  member: OrgMemberResponse;
  plan: OrgPlanResponse | undefined;
  // "you" for the owner, whose first name an admin reads.
  ownerForReader: string;
  isOpen: boolean;
  onClose: () => void;
}

export function RemoveMemberDialog({
  org,
  member,
  plan,
  ownerForReader,
  isOpen,
  onClose,
}: Props) {
  const { isRemoving, isRemoved, refusal, teamsToHandOver, handleRemove } =
    useRemoveMemberDialog({ org, member, onRemoved: onClose });
  const isBlocked = teamsToHandOver.length > 0;
  const { They, them, verb } = wordsFor(
    member,
    isBlocked ? personName(member) : undefined,
  );
  const countsSeats = seatCount(plan) !== null;

  return (
    <Dialog
      title={
        <span className="flex flex-col gap-2 pr-10 [overflow-wrap:anywhere]">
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
        {isBlocked ? (
          <OnlyTeamAdmin
            name={personName(member)}
            them={them}
            teams={teamsToHandOver}
          />
        ) : (
          <div className="flex flex-col gap-3">
            <Text variant="body" tone="secondary">
              {They} {verb("loses", "lose")} access to {org.name} right away.
              This can&apos;t be undone.
            </Text>
            <Outcomes outcomes={removalOutcomes(member, ownerForReader)} />
            <Text variant="small" tone="muted">
              {countsSeats ? `${seatsFreed(member)} ` : null}
              {They} {verb("keeps", "keep")} their own AutoGPT account and{" "}
              {verb("isn't", "aren't")} told by email.
            </Text>
            {refusal ? (
              <Alert variant="error">
                <AlertDescription>{refusal}</AlertDescription>
              </Alert>
            ) : null}
          </div>
        )}
        <div className="flex flex-col-reverse gap-2 pt-6 lg:flex-row lg:justify-end">
          <Button variant="secondary" disabled={isRemoving} onClick={onClose}>
            Keep {them}
          </Button>
          {isBlocked ? (
            // Where a team's admins are changed.
            <Button as="NextLink" href="/settings/organization?tab=teams">
              Go to Teams
            </Button>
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
      </Dialog.Content>
    </Dialog>
  );
}

function OnlyTeamAdmin({
  name,
  them,
  teams,
}: {
  name: string;
  them: string;
  teams: TeamResponse[];
}) {
  const teamNames = joinNames(teams.map((team) => team.name));
  return (
    <Alert variant="warning">
      <AlertTitle>
        <span className="[overflow-wrap:anywhere]">
          {name} is the only team admin of {teamNames}
        </span>
      </AlertTitle>
      <AlertDescription>
        Give {teams.length === 1 ? teamNames : "them"} another team admin, then
        come back and remove {them}. Nothing has been deleted.
      </AlertDescription>
    </Alert>
  );
}
