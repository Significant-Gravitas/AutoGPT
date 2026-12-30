"use client";

import { UserMultipleIcon, ViewOffSlashIcon } from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";

import {
  useGetV2ListOrganizationMembers,
  useGetV2ListWorkspaceMembers,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

import { teamInSentence } from "../../../helpers";
import { FaceRow, type Face } from "../../FaceRow/FaceRow";

interface Props {
  orgID: string;
  team: TeamResponse;
  onKeepOpen: () => void;
  onConfirm: () => void;
}

/** Who stays in an open team and who stops seeing it, before it goes private.
 *  The organization's owner and admins still see every team, so those who
 *  aren't in it are in neither group. */
export function GoingPrivate({ orgID, team, onKeepOpen, onConfirm }: Props) {
  const { data: members } = useGetV2ListWorkspaceMembers(orgID, team.id, {
    query: { select: okData },
  });
  const { data: everyone } = useGetV2ListOrganizationMembers(orgID, {
    query: { select: okData },
  });
  const inTeam = new Set(members?.map((member) => member.user_id));
  const outside =
    members &&
    everyone?.filter(
      (person) =>
        !inTeam.has(person.user_id) && !person.is_owner && !person.is_admin,
    );
  const teamName = teamInSentence(team.name);

  return (
    <div className="flex flex-col gap-2">
      <ul className="flex flex-col divide-y divide-separator">
        <Group
          icon={UserMultipleIcon}
          title="Stay in it"
          detail="Nothing changes for them."
          people={members}
        />
        <Group
          icon={ViewOffSlashIcon}
          title={`Stop seeing ${teamName}`}
          detail="It leaves their list of teams. They can't join until someone adds them."
          people={outside}
        />
      </ul>
      <Text variant="small" tone="muted">
        Nobody is removed and nothing is deleted. You can open it up again.
      </Text>
      <div className="flex flex-col-reverse gap-2 pt-3 lg:flex-row lg:justify-end">
        <Button variant="secondary" size="small" onClick={onKeepOpen}>
          Keep it open
        </Button>
        <Button size="small" onClick={onConfirm}>
          Make {teamName} private
        </Button>
      </div>
    </div>
  );
}

interface GroupProps {
  icon: IconSvgElement;
  title: string;
  detail: string;
  // Undefined while they load, or when they can't be read.
  people: Face[] | undefined;
}

function Group({ icon, title, detail, people }: GroupProps) {
  return (
    <li className="flex items-start gap-3 py-3">
      <span className="mt-0.5 flex size-8 shrink-0 items-center justify-center rounded-lg border border-border-base text-foreground-secondary">
        <Icon icon={icon} size={16} />
      </span>
      <div className="flex min-w-0 flex-1 flex-col gap-1.5">
        <div className="flex items-baseline gap-2">
          <Text variant="body" weight="medium">
            {title}
          </Text>
          {people ? (
            <Text variant="small" tone="muted" tabular>
              {people.length}
            </Text>
          ) : null}
        </div>
        <Text variant="small" tone="secondary">
          {detail}
        </Text>
        {people?.length ? <FaceRow people={people} /> : null}
      </div>
    </li>
  );
}
