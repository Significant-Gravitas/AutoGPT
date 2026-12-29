"use client";

import {
  BubbleChatIcon,
  Calendar03Icon,
  FlowConnectionIcon,
  Folder01Icon,
  Link01Icon,
  PlayCircleIcon,
  UserMultiple02Icon,
} from "@hugeicons/core-free-icons";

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

import { firstName, joinNames, personName } from "../../helpers";
import { seatCount } from "../../plan";
import { Outcomes, type Outcome } from "../Outcomes";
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
  const seats = seatCount(plan);

  return (
    <Dialog
      title={
        <span className="flex flex-col gap-2 pr-10">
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
        {teamsToHandOver.length > 0 ? (
          <OnlyTeamAdmin name={name} teams={teamsToHandOver} />
        ) : (
          <div className="flex flex-col gap-3">
            <Text variant="body" tone="secondary">
              {name} loses access to {org.name} right away. This can&apos;t be
              undone.
            </Text>
            <Outcomes outcomes={removalOutcomes(name, ownerForReader)} />
            <Text variant="small" tone="muted">
              {seats
                ? `This frees a seat: ${seats.taken - 1} of ${seats.total} will be taken. `
                : null}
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
            Keep {name}
          </Button>
          {teamsToHandOver.length > 0 ? (
            <GoToTeams teams={teamsToHandOver} />
          ) : (
            <Button
              variant="destructive"
              loading={isRemoving}
              onClick={handleRemove}
            >
              Remove {name}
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

function GoToTeams({ teams }: { teams: TeamResponse[] }) {
  if (teams.length === 1)
    return (
      <Button as="NextLink" href={`/teams/${teams[0].id}?tab=members`}>
        Go to {teams[0].name}
      </Button>
    );
  return (
    <Button as="NextLink" href="/teams">
      Go to All teams
    </Button>
  );
}

function removalOutcomes(name: string, ownerForReader: string): Outcome[] {
  const deleted = { badge: "Deleted", isLost: true };
  return [
    { icon: BubbleChatIcon, title: `${name}'s chats`, ...deleted },
    { icon: Folder01Icon, title: `${name}'s files`, ...deleted },
    {
      icon: PlayCircleIcon,
      title: `${name}'s runs and their results`,
      ...deleted,
    },
    {
      icon: Calendar03Icon,
      title: `${name}'s schedules, triggers and templates`,
      ...deleted,
    },
    { icon: UserMultiple02Icon, title: `${name}'s own experts`, ...deleted },
    {
      icon: Link01Icon,
      title: `Accounts ${name} connected for themselves`,
      ...deleted,
    },
    {
      icon: FlowConnectionIcon,
      title: "Workflows other people here use",
      detail: `Handed to ${ownerForReader} or a teammate`,
      badge: "Kept",
    },
  ];
}
