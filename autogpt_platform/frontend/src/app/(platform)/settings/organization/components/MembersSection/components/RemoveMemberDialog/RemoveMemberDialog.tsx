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
  firstName,
  joinNames,
  memberRowId,
  nameOnButton,
  personName,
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
  const { isRemoving, refusal, teamsToHandOver, handleRemove } =
    useRemoveMemberDialog({ org, member, onRemoved: onClose });
  const name = firstName(member);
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
        <ReturnFocusTo elementId={memberRowId(member)} />
        {teamsToHandOver.length > 0 ? (
          <OnlyTeamAdmin name={name} teams={teamsToHandOver} />
        ) : (
          <div className="flex flex-col gap-3">
            <Text variant="body" tone="secondary">
              {name} loses access to {org.name} right away. This can&apos;t be
              undone.
            </Text>
            <Outcomes outcomes={removalOutcomes(member, ownerForReader)} />
            <Text variant="small" tone="muted">
              {countsSeats ? `${seatsFreed(member)} ` : null}
              {name} keeps their own AutoGPT account and isn&apos;t told by
              email.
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
            Keep {nameOnButton(member)}
          </Button>
          {teamsToHandOver.length > 0 ? (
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
              Remove {nameOnButton(member)}
            </Button>
          )}
        </div>
      </Dialog.Content>
    </Dialog>
  );
}

function OnlyTeamAdmin({
  name,
  teams,
}: {
  name: string;
  teams: TeamResponse[];
}) {
  const teamNames = joinNames(teams.map((team) => team.name));
  return (
    <Alert variant="warning">
      <AlertTitle>
        {name} is the only team admin of {teamNames}
      </AlertTitle>
      <AlertDescription>
        Give {teams.length === 1 ? teamNames : "them"} another team admin, then
        come back and remove {name}. Nothing has been deleted.
      </AlertDescription>
    </Alert>
  );
}
